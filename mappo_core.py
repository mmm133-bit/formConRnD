"""
mappo_core.py - shared training / evaluation code for the three formation-control scripts.

Plain PyTorch + numpy (no TorchRL / PettingZoo / SuperSuit).

Algorithm : MAPPO
  * one actor shared by all robots (parameter sharing), decentralised execution: each robot's
    action depends only on its own observation
  * policy is a tanh-squashed Gaussian, a = tanh(z) with z ~ N(mu(obs), std^2): actions are exactly
    bounded and the log-density is exact. The pre-squash sample z is STORED in the rollout buffer
    and the PPO log-probability is recomputed from it (no atanh round trip, which is not invertible
    once |a| rounds to 1 in float32)
  * one centralised critic: input = all robots' observations + a one-hot robot id, output = the
    value of that robot (rewards are per robot)
  * PPO-clip, GAE, advantage normalisation, PopArt-style value normalisation (the critic output is
    rescaled when the running statistics change), KL early stop, linear learning-rate decay
  * time-limit truncation is NOT a terminal state: the return is bootstrapped from the critic
  * warm start by behaviour cloning of the analytic controller (small exploration std afterwards)
    followed by critic-only iterations, so the critic is not random when the actor starts to move

Evaluation is paired: the learned policy, the BC-only policy and the analytic controller are run on
IDENTICAL start states. --num_seeds trains independent runs and reports mean/std across them.

The environment interface expected (numpy, vectorised):
    env.num_envs, env.N, env.obs_dim, env.act_dim, env.dt, env.max_steps, env.tol, env.cfg
    env.reset(seed=None)            -> obs (B,N,D)
    env.step(actions (B,N,A))       -> obs, rewards (B,N), terminated (B,), truncated (B,), info
    env.expert_action()             -> (B,N,A) analytic controller, used for BC (label in the policy's action space)
    env.analytic_action()           -> (optional) full analytic controller used as the baseline (default: expert_action)
    info keys: err, speed, success, min_sep, ep_len, final_obs
"""
import copy
import json
import math
import os
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import dataclasses




def add_common_args(p):
    def add(group, flag, typ, default, help_):
        group.add_argument("--" + flag, type=typ, default=default, help=f"{help_} (default: {default})")

    g = p.add_argument_group("run")
    g.add_argument("--out_dir", default="runs", help="results go to <out_dir>/<experiment>[/seed_N]")
    g.add_argument("--seed", type=int, default=0, help="first training seed")
    g.add_argument("--num_seeds", type=int, default=1,
                   help="independent training runs with seeds seed, seed+1, ...; also writes mean/std across runs")
    g.add_argument("--device", default="cpu")
    g.add_argument("--eval_only", default=None, metavar="CKPT", help="skip training, evaluate this checkpoint")
    g.add_argument("--run_name", default=None, help="results go to <out_dir>/<experiment>/<run_name>, so runs do not overwrite each other")
    g.add_argument("--terminate_on_success", action="store_true",
                   help="legacy behaviour: end TRAINING episodes 0.5 s after success. Default is full-length episodes, so the policy must keep the formation instead of coasting into the tolerance ball and ending the episode")
    g.add_argument("--bc_avoid_scale", type=float, default=1.0, help="scale avoid_radius/avoid_dist during BC demo collection only (default: 1.0 = no change)")

    g = p.add_argument_group("PPO")
    add(g, "iters", int, 600, "PPO iterations")
    add(g, "num_envs", int, 64, "parallel environments for training")
    add(g, "rollout_len", int, 150, "steps per environment per iteration")
    add(g, "epochs", int, 8, "optimisation epochs per iteration")
    add(g, "num_minibatches", int, 8, "minibatches per epoch")
    add(g, "gamma", float, 0.99, "discount")
    add(g, "gae_lambda", float, 0.95, "GAE lambda")
    add(g, "clip", float, 0.2, "PPO clip range")
    add(g, "ent_coef", float, 0.0, "entropy bonus (0 = off)")
    add(g, "vf_coef", float, 0.5, "value-loss weight")
    add(g, "max_grad_norm", float, 0.5, "gradient clipping")
    add(g, "target_kl", float, 0.02, "stop the epochs early when the KL exceeds 1.5x this")
    add(g, "actor_lr", float, 3e-4, "actor learning rate (linearly decayed to 10%)")
    add(g, "critic_lr", float, 1e-3, "critic learning rate (linearly decayed to 10%)")
    add(g, "hidden", int, 128, "hidden units per layer")
    add(g, "init_std", float, 0.3, "initial exploration std (pre-tanh) when training without BC")
    add(g, "critic_warmup", int, 10, "critic-only iterations before the actor is updated")

    g = p.add_argument_group("behaviour cloning warm start")
    g.add_argument("--no_bc", action="store_true", help="train PPO from scratch")
    add(g, "bc_steps", int, 300, "demonstration steps (per environment) collected for BC")
    add(g, "bc_epochs", int, 30, "BC epochs")
    add(g, "dagger_iters", int, 0, "DAgger rounds after BC: roll out the student, label its states with the teacher, retrain (0 = off; try 5)")
    add(g, "dagger_steps", int, 100, "steps per environment collected in each DAgger round")
    add(g, "bc_noise", float, 0.2, "noise injected while collecting demos, so the data covers states the policy will visit")
    add(g, "bc_std", float, 0.05, "pre-tanh exploration std right after BC")

    g = p.add_argument_group("evaluation")
    add(g, "eval_every", int, 10, "iterations between deterministic evaluations")
    add(g, "eval_envs", int, 32, "episodes per in-training evaluation (fixed start states)")
    add(g, "final_eval_envs", int, 200, "episodes in the final evaluation (separate seeds)")


def layer_init(layer, gain=math.sqrt(2.)):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Actor(nn.Module):
    """Shared decentralised policy: a = tanh(z), z ~ N(mu(obs), std^2). Actions are exactly in (-1, 1)."""

    def __init__(self, obs_dim, act_dim, hidden=128, init_log_std=-1.2):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), gain=0.01),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    @staticmethod
    def _log_jac(z):
        """log(1 - tanh(z)^2), written so that it does not cancel catastrophically near saturation."""
        return 2 * (math.log(2) - z - nn.functional.softplus(-2 * z))

    def _normal(self, obs):
        mu = self.net(obs)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def mean(self, obs):
        """Deterministic action (also what behaviour cloning fits)."""
        return torch.tanh(self.net(obs))

    def sample(self, obs, deterministic=False):
        """Returns (action, pre-squash sample z, log-prob of the action). Store z for PPO."""
        normal = self._normal(obs)
        z = normal.mean if deterministic else normal.sample()
        return torch.tanh(z), z, (normal.log_prob(z) - self._log_jac(z)).sum(-1)

    def act(self, obs, deterministic=False):
        a, _, logp = self.sample(obs, deterministic)
        return a, logp

    def log_prob_z(self, obs, z):
        """Log-density of the action tanh(z) under the CURRENT policy, given the stored sample z."""
        return (self._normal(obs).log_prob(z) - self._log_jac(z)).sum(-1)

    def entropy_proxy(self, obs):
        """Monte-Carlo entropy of the squashed policy; gradients flow through mu and std."""
        normal = self._normal(obs)
        z = normal.rsample()
        return (normal.entropy() + self._log_jac(z)).sum(-1).mean()


class Critic(nn.Module):
    def __init__(self, n_agents, obs_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(layer_init(nn.Linear(n_agents*obs_dim+n_agents,hidden)),nn.Tanh(),
                                 layer_init(nn.Linear(hidden,hidden)),nn.Tanh(),
                                 layer_init(nn.Linear(hidden,1),gain=1.))
    def forward(self, obs):
        lead = tuple(obs.shape[:-2])
        n,d = obs.shape[-2:]
        glob = obs.reshape(*lead,1,n*d).expand(*lead,n,n*d)
        ids = torch.eye(n,device=obs.device,dtype=obs.dtype).expand(*lead,n,n)
        return self.net(torch.cat([glob,ids],dim=-1)).squeeze(-1)


class ValueNorm:
    """Running normalized targets; PopArt-style output preservation when stats change."""
    def __init__(self,beta=.9,eps=1e-5):
        self.beta,self.eps=beta,eps
        self.mean=self.sq=self.debias=0.
    def update(self,x,critic=None):
        old_m,old_s=self.stats()
        x=x.detach().float()
        b=self.beta
        self.mean=b*self.mean+(1-b)*x.mean().item()
        self.sq=b*self.sq+(1-b)*x.pow(2).mean().item()
        self.debias=b*self.debias+(1-b)
        new_m,new_s=self.stats()
        if critic is not None:
            # Preserve unnormalized V: old_s * old_output + old_m == new_s * new_output + new_m
            layer=critic.net[-1]
            with torch.no_grad():
                layer.weight.mul_(old_s/new_s)
                layer.bias.mul_(old_s/new_s).add_((old_m-new_m)/new_s)
    def stats(self):
        if self.debias<self.eps: return 0.,1.
        m=self.mean/self.debias
        v=self.sq/self.debias-m*m
        return m,math.sqrt(max(v,1e-4))
    def normalize(self,x):
        m,s=self.stats();return (x-m)/s
    def denormalize(self,x):
        m,s=self.stats();return x*s+m
    def state_dict(self): return dict(mean=self.mean,sq=self.sq,debias=self.debias)
    def load_state_dict(self,d): self.mean,self.sq,self.debias=d['mean'],d['sq'],d['debias']


def collect_rollout(env,actor,critic,vnorm,obs,T,gamma,device):
    B,N,D=obs.shape
    f32=dict(dtype=torch.float32,device=device)
    buf={k:torch.zeros(T,B,N,*tail,**f32) for k,tail in
         [('obs',(D,)),('z',(env.act_dim,)),('logp',()),('val',()),('rew',())]}
    buf['done']=torch.zeros(T,B,**f32)
    stats=dict(err=[],succ=[],len=[])
    obs_t=torch.as_tensor(obs,**f32)
    for t in range(T):
        with torch.no_grad():
            act,z,logp=actor.sample(obs_t)
            val=vnorm.denormalize(critic(obs_t))
        next_obs,rew,term,trunc,info=env.step(act.cpu().numpy())
        rew_t=torch.as_tensor(rew,**f32).clone()
        done=term|trunc
        timeout=trunc&~term
        if timeout.any():
            mask=torch.as_tensor(timeout,device=device)
            with torch.no_grad():
                fin=torch.as_tensor(info['final_obs'][timeout],**f32)
                rew_t[mask]+=gamma*vnorm.denormalize(critic(fin))
        buf['obs'][t],buf['z'][t],buf['logp'][t]=obs_t,z,logp
        buf['val'][t],buf['rew'][t]=val,rew_t
        buf['done'][t]=torch.as_tensor(done,**f32)
        if done.any():
            stats['err'].extend(info['err'][done].tolist())
            stats['succ'].extend(info['success'][done].tolist())
            stats['len'].extend(info['ep_len'][done].tolist())
        obs_t=torch.as_tensor(next_obs,**f32)
    with torch.no_grad(): last_val=vnorm.denormalize(critic(obs_t))
    return buf,next_obs,last_val,stats


def compute_gae(rew,val,done,last_val,gamma,lam):
    T=rew.shape[0]
    adv=torch.zeros_like(rew)
    last=torch.zeros_like(last_val)
    for t in reversed(range(T)):
        nonterminal=(1-done[t]).unsqueeze(-1)
        next_val=last_val if t==T-1 else val[t+1]
        delta=rew[t]+gamma*next_val*nonterminal-val[t]
        last=delta+gamma*lam*nonterminal*last
        adv[t]=last
    return adv,adv+val


def ppo_update(actor,critic,opt,vnorm,buf,adv,ret,args,update_actor):
    T,B,N,D=buf['obs'].shape
    M=T*B
    obs=buf['obs'].reshape(M,N,D)
    z=buf['z'].reshape(M,N,-1)
    logp_old=buf['logp'].reshape(M,N)
    adv=adv.reshape(M,N)
    ret=ret.reshape(M,N)
    adv=(adv-adv.mean())/(adv.std()+1e-8)
    vnorm.update(ret,critic=critic)
    ret_n=vnorm.normalize(ret)
    params=list(actor.parameters())+list(critic.parameters())
    log=dict(pg=[],v=[],ent=[],kl=[])
    for _ in range(args.epochs):
        perm=torch.randperm(M,device=obs.device)
        epoch_kl=[]
        for idx in torch.tensor_split(perm,args.num_minibatches):
            if idx.numel()==0:continue
            v_loss=.5*(critic(obs[idx])-ret_n[idx]).pow(2).mean()
            loss=args.vf_coef*v_loss
            log['v'].append(v_loss.item())
            if update_actor:
                logp=actor.log_prob_z(obs[idx],z[idx])
                log_ratio=logp-logp_old[idx]
                ratio=log_ratio.exp()
                a_mb=adv[idx]
                pg_loss=-torch.min(ratio*a_mb,ratio.clamp(1-args.clip,1+args.clip)*a_mb).mean()
                ent=actor.entropy_proxy(obs[idx]) if args.ent_coef else torch.zeros((),device=obs.device)
                loss=loss+pg_loss-args.ent_coef*ent
                with torch.no_grad():epoch_kl.append(((ratio-1)-log_ratio).mean().item())
                log['pg'].append(pg_loss.item());log['ent'].append(ent.item())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params,args.max_grad_norm)
            opt.step()
            with torch.no_grad():actor.log_std.clamp_(-4.,.5)
        if update_actor and epoch_kl:
            log['kl'].append(float(np.mean(epoch_kl)))
            if log['kl'][-1]>1.5*args.target_kl:break
    return {k:float(np.mean(v)) if v else float('nan') for k,v in log.items()}


def behaviour_cloning(env,actor,args,device):
    rng=np.random.default_rng(args.seed+7)
    obs=env.reset(seed=args.seed+7)
    xs,ys=[],[]
    for _ in range(args.bc_steps):
        a_exp=env.expert_action()
        xs.append(obs.reshape(-1,obs.shape[-1]))
        ys.append(a_exp.reshape(-1,a_exp.shape[-1]).astype(np.float32))
        a_exec=np.clip(a_exp+rng.normal(0,args.bc_noise,a_exp.shape),-1,1)
        obs,*_=env.step(a_exec)
    opt=torch.optim.Adam(actor.net.parameters(),lr=1e-3)

    def fit(epochs,tag):
        X=torch.as_tensor(np.concatenate(xs),dtype=torch.float32,device=device)
        Y=torch.as_tensor(np.concatenate(ys),dtype=torch.float32,device=device)
        print(f'[{tag}] {len(X)} (obs, expert action) pairs')
        for epoch in range(1,epochs+1):
            perm=torch.randperm(len(X),device=device)
            total=0.
            for idx in perm.split(2048):
                loss=nn.functional.mse_loss(actor.mean(X[idx]),Y[idx])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                total+=loss.item()*len(idx)
            if epoch%10==0 or epoch==1 or epoch==epochs:
                print(f'[{tag}] epoch {epoch}/{epochs} mse {total/len(X):.6f}')

    fit(args.bc_epochs,'BC')

    # DAgger: the student drives, the teacher labels. This adds the states the STUDENT actually visits
    # (e.g. close to a neighbour), which a safe teacher almost never visits in plain BC demos.
    # Labels come from expert_action(), i.e. the teacher on the TRUE state; the student input is the
    # (possibly noisy) observation.
    for k in range(1,args.dagger_iters+1):
        obs=env.reset(seed=args.seed+100+k)
        for _ in range(args.dagger_steps):
            a_exp=env.expert_action()
            xs.append(obs.reshape(-1,obs.shape[-1]))
            ys.append(a_exp.reshape(-1,a_exp.shape[-1]).astype(np.float32))
            with torch.no_grad():
                a_stu=actor.mean(torch.as_tensor(obs,dtype=torch.float32,device=device)).cpu().numpy()
            a_exec=np.clip(a_stu+rng.normal(0,0.5*args.bc_noise,a_stu.shape),-1,1)
            obs,*_=env.step(a_exec)
        fit(max(args.bc_epochs//2,1),f'DAgger {k}/{args.dagger_iters}')
    with torch.no_grad():actor.log_std.fill_(math.log(args.bc_std))
    env.reset(seed=args.seed)


def make_policy_fn(actor,device):
    def fn(obs):
        with torch.no_grad():
            a,_=actor.act(torch.as_tensor(obs,dtype=torch.float32,device=device),deterministic=True)
        return a.cpu().numpy()
    return fn


def rollout_eval(env,policy_fn,seed):
    obs=env.reset(seed=seed)
    targets=env.targets.copy() if hasattr(env,'targets') else None
    pos,acts,errs,succ,rews,seps,speeds=[env.pos.copy()],[],[],[],[],[],[]
    for _ in range(env.max_steps):
        a=np.clip(policy_fn(obs),-1,1)
        obs,r,_,_,info=env.step(a)
        pos.append(env.pos.copy());acts.append(a);errs.append(info['err'])
        succ.append(info['success']);rews.append(r);seps.append(info['min_sep']);speeds.append(info['speed'])
    return dict(pos=np.array(pos),act=np.array(acts),err=np.array(errs),success=np.array(succ),
                rew=np.array(rews),min_sep=np.array(seps),speed=np.array(speeds),targets=targets)


def selection_score(s):
    """Higher is better: task success, then FEWER collision episodes, then held-at-end, then return.
    One function for the initial (BC) checkpoint AND every candidate, so the tuples always have the same shape."""
    return (s['success_rate_%'],-round(s['collision_violation_episodes_%'],1),s['success_held_at_end_%'],s['episode_return'])


def summarize(res,env):
    succ=res['success'];ever=succ.any(axis=0)
    t_first=np.where(ever,(succ.argmax(axis=0)+1)*env.dt,np.nan)
    final_err=res['err'][-1]
    final_speed=res['speed'][-1]
    act=res['act']
    violation=res['min_sep']<env.cfg.safe_dist
    depth=np.maximum(env.cfg.safe_dist-res['min_sep'],0.)   # how far INTO the safe zone, per step
    return {
        'success_rate_%':float(100*ever.mean()),
        'success_held_at_end_%':float(100*succ[-1].mean()),
        'within_tolerance_at_end_%':float(100*(final_err<=env.tol).mean()),
        'position_and_speed_at_end_%':float(100*((final_err<=env.tol)&(final_speed<=env.cfg.vel_tol)).mean()),
        'collision_violation_episodes_%':float(100*violation.any(axis=0).mean()),
        'collision_violation_steps_%':float(100*violation.mean()),
        'collision_depth_mean_m':float(depth.max(axis=0).mean()),   # deepest intrusion per episode, averaged
        'collision_depth_p95_m':float(np.percentile(depth.max(axis=0),95)),
        'final_error_mean_m':float(final_err.mean()),
        'final_error_max_m':float(final_err.max()),
        'time_to_success_mean_s':float(np.nanmean(t_first)) if ever.any() else float('nan'),
        'time_to_success_p90_s':float(np.nanpercentile(t_first,90)) if ever.any() else float('nan'),
        'control_effort_|a|^2':float((act**2).sum(-1).mean()),
        'action_rate_|da|^2':float(((act[1:]-act[:-1])**2).sum(-1).mean()),
        'min_robot_separation_m':float(res['min_sep'].min()),
        'episode_return':float(res['rew'].sum(0).mean()),
    }


def _plot_traj(ax,pos,title,targets=None):
    for i in range(pos.shape[1]):
        c=f'C{i}'
        if targets is not None:
            ax.scatter(*targets[i],color=c,marker='X',s=110,alpha=.55,zorder=4,
                       label='target' if i==0 else None)
        ax.plot(pos[:,i,0],pos[:,i,1],color=c,lw=1.6,label=f'robot {i}')
        ax.scatter(*pos[0,i],color=c,marker='o',s=45)
        ax.scatter(*pos[-1,i],color=c,marker='*',s=170,edgecolor='k',zorder=5)
    tri=np.vstack([pos[-1],pos[-1,:1]])
    ax.plot(tri[:,0],tri[:,1],'k--',lw=1,label='final formation')
    ax.set_aspect('equal');ax.grid(alpha=.3);ax.set_title(title)
    ax.set_xlabel('x [m]');ax.set_ylabel('y [m]');ax.legend(fontsize=7)


def plot_eval(results,env,out_path,title):
    names=list(results)
    T=env.max_steps;time_axis=np.arange(1,T+1)*env.dt
    fig,axes=plt.subplots(2,3,figsize=(17,9.5));fig.suptitle(title,fontsize=13)
    # Show learned and analytic controller trajectories, and all controller curves.
    trajectory_names=[n for n in names if n in ('MAPPO policy','Analytic controller')]
    if len(trajectory_names)<2:trajectory_names=names[:2]
    for col,name in enumerate(trajectory_names[:2]):
        tg=results[name].get('targets')
        _plot_traj(axes[0,col],results[name]['pos'][:,0],f'{name}: trajectories (episode 0)',
                   None if tg is None else tg[0])
        act0=results[name]['act'][:,0]
        for i in range(act0.shape[1]):
            axes[1,col].plot(time_axis,np.linalg.norm(act0[:,i],axis=-1),label=f'robot {i}')
        axes[1,col].set_title(f'{name}: |a| (episode 0)')
        axes[1,col].set_xlabel('time [s]');axes[1,col].set_ylim(-.05,1.5)
        axes[1,col].grid(alpha=.3);axes[1,col].legend(fontsize=7)
    for name,res in results.items():
        err=np.maximum(res['err'],1e-6)
        q10,q50,q90=np.percentile(err,[10,50,90],axis=1)
        line,=axes[0,2].plot(time_axis,q50,label=f'{name} (median)')
        axes[0,2].fill_between(time_axis,q10,q90,alpha=.13,color=line.get_color())
        rate=np.linalg.norm(res['act'][1:]-res['act'][:-1],axis=-1).mean(-1)
        axes[1,2].semilogy(time_axis[1:],np.maximum(np.median(rate,axis=1),1e-8),label=name)
    axes[0,2].axhline(env.tol,color='k',ls=':',label='tolerance')
    axes[0,2].set_yscale('log');axes[0,2].set_title('worst formation error vs time (10-90% band)')
    axes[0,2].set_xlabel('time [s]');axes[0,2].set_ylabel('error [m]')
    axes[1,2].set_title('median action change per step');axes[1,2].set_xlabel('time [s]')
    for ax in (axes[0,2],axes[1,2]):ax.grid(alpha=.3,which='both');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out_path,dpi=130);plt.close(fig)


def plot_training(history,out_path,title):
    it=[h['iter'] for h in history if 'train_reward' in h]
    ev=[h for h in history if 'eval_return' in h]
    fig,ax=plt.subplots(2,2,figsize=(12,8));fig.suptitle(title)
    ax[0,0].plot(it,[h['train_reward'] for h in history if 'train_reward' in h])
    ax[0,0].set_title('training reward per step per robot')
    for axis,key,title_ in [(ax[0,1],'eval_return','deterministic eval: episode return'),
                            (ax[1,0],'eval_success','deterministic eval: success rate [%]'),
                            (ax[1,1],'eval_final_err','deterministic eval: final error [m]')]:
        y=[h[key] for h in ev]
        if key=='eval_final_err':axis.semilogy([h['iter'] for h in ev],np.maximum(y,1e-6),marker='o',ms=3)
        else:axis.plot([h['iter'] for h in ev],y,marker='o',ms=3)
        axis.set_title(title_)
    for axis in ax.flat:axis.set_xlabel('iteration');axis.grid(alpha=.3)
    fig.tight_layout();fig.savefig(out_path,dpi=130);plt.close(fig)


def save_checkpoint(path,actor,critic,vnorm,args):
    torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),vnorm=vnorm.state_dict(),
                    args=vars(args)),path)


def load_checkpoint(path,actor,critic,vnorm,device):
    ck=torch.load(path,map_location=device,weights_only=False)
    actor.load_state_dict(ck['actor']);critic.load_state_dict(ck['critic']);vnorm.load_state_dict(ck['vnorm'])


def _run_one(name,make_env,args,seed,out_dir):
    torch.manual_seed(seed);np.random.seed(seed)
    device=torch.device(args.device)
    os.makedirs(out_dir,exist_ok=True)
    if not args.eval_only and os.path.exists(os.path.join(out_dir,'best.pt')):
        print(f'WARNING: {out_dir}/best.pt exists and will be overwritten (use --run_name to keep old runs)')
    env=make_env(num_envs=args.num_envs,seed=seed,terminate_on_success=args.terminate_on_success)
    eval_env=make_env(num_envs=args.eval_envs,seed=seed+1000,auto_reset=False,terminate_on_success=False)
    actor=Actor(env.obs_dim,env.act_dim,args.hidden,math.log(args.init_std)).to(device)
    critic=Critic(env.N,env.obs_dim,args.hidden).to(device)
    vnorm=ValueNorm()




    policy_fn=make_policy_fn(actor,device)
    
    def quick_eval():return summarize(rollout_eval(eval_env,policy_fn,seed+1000),eval_env)
    history=[];best_path=os.path.join(out_dir,'best.pt')
    bc_state=None
    if args.eval_only:
        load_checkpoint(args.eval_only,actor,critic,vnorm,device)
        print(f'Loaded {args.eval_only}')
    else:
        if not args.no_bc:
            # Use seed-matched demos across independent runs.
            bc_args=copy.copy(args);bc_args.seed=seed

            orig_cfg = env.cfg
            if args.bc_avoid_scale != 1.0:
                env.cfg = dataclasses.replace(orig_cfg,
                    avoid_radius=orig_cfg.avoid_radius * args.bc_avoid_scale,
                    avoid_dist=orig_cfg.avoid_dist * args.bc_avoid_scale)

            behaviour_cloning(env,actor,bc_args,device)
            env.cfg = orig_cfg
            bc_state=copy.deepcopy(actor.state_dict())
            torch.save(dict(actor=bc_state,args=vars(args)),os.path.join(out_dir,'bc_only.pt'))
        s0=quick_eval()
        print(f'[init] success {s0["success_rate_%"]:.0f}% err {s0["final_error_mean_m"]:.4f} return {s0["episode_return"]:.1f}')
        best_score=selection_score(s0);best_iter=0
        best_state=(copy.deepcopy(actor.state_dict()),copy.deepcopy(critic.state_dict()),copy.deepcopy(vnorm.state_dict()))
        history.append(dict(iter=0,eval_return=s0['episode_return'],eval_success=s0['success_rate_%'],
                            eval_final_err=s0['final_error_mean_m']))
        opt=torch.optim.Adam([dict(params=actor.parameters(),lr=args.actor_lr),
                              dict(params=critic.parameters(),lr=args.critic_lr)])
        base_lrs=[args.actor_lr,args.critic_lr]
        obs=env.reset(seed=seed)
        t0=time.time()
        for it in range(1,args.iters+1):
            frac=max(1-(it-1)/max(args.iters,1),.1)
            for g,lr in zip(opt.param_groups,base_lrs):g['lr']=lr*frac
            buf,obs,last_val,st=collect_rollout(env,actor,critic,vnorm,obs,args.rollout_len,args.gamma,device)
            adv,ret=compute_gae(buf['rew'],buf['val'],buf['done'],last_val,args.gamma,args.gae_lambda)
            upd=ppo_update(actor,critic,opt,vnorm,buf,adv,ret,args,update_actor=it>args.critic_warmup)
            rec=dict(iter=it,train_reward=buf['rew'].mean().item(),
                     train_success=float(np.mean(st['succ'])*100) if st['succ'] else float('nan'),
                     train_err=float(np.mean(st['err'])) if st['err'] else float('nan'),
                     std=actor.log_std.exp().mean().item(),**upd)
            line=(f'it {it:4d}/{args.iters} | rew/step {rec["train_reward"]:8.4f} | '
                  f'ep succ {rec["train_success"]:5.1f}% err {rec["train_err"]:.3f} | '
                  f'std {rec["std"]:.3f} | v {upd["v"]:.3f} kl {upd["kl"]:.4f}')
            if it%args.eval_every==0 or it==args.iters:
                s=quick_eval()
                rec.update(eval_return=s['episode_return'],eval_success=s['success_rate_%'],
                           eval_final_err=s['final_error_mean_m'])
                line+=f' || EVAL succ {s["success_rate_%"]:5.1f}% held {s["success_held_at_end_%"]:5.1f}% err {s["final_error_mean_m"]:.4f} ret {s["episode_return"]:.1f}'
                # Task success is primary, sustained success secondary, return tie-breaker.
                score=selection_score(s)
                if score>best_score and it>args.critic_warmup:
                    best_score=score;best_iter=it
                    best_state=(copy.deepcopy(actor.state_dict()),copy.deepcopy(critic.state_dict()),copy.deepcopy(vnorm.state_dict()))
                    save_checkpoint(best_path,actor,critic,vnorm,args)
                    line+=' *best*'
            history.append(rec)
            print(line+f' [{time.time()-t0:.0f}s]')
        save_checkpoint(os.path.join(out_dir,'last.pt'),actor,critic,vnorm,args)
        actor.load_state_dict(best_state[0]);critic.load_state_dict(best_state[1]);vnorm.load_state_dict(best_state[2])
        save_checkpoint(best_path,actor,critic,vnorm,args)
        with open(os.path.join(out_dir,'history.json'),'w') as f:json.dump(history,f,indent=1)
        with open(os.path.join(out_dir,'selected.json'),'w') as f:
            json.dump(dict(selected_iter=best_iter,is_bc_init=best_iter==0,score=list(best_score)),f,indent=1)
        print(f'[select] saved model = iteration {best_iter}'+(' (the BC starting point: no PPO iterate beat it)' if best_iter==0 else ''))
        plot_training(history,os.path.join(out_dir,'training_curves.png'),f'{name}: MAPPO training')

    final_env=make_env(num_envs=args.final_eval_envs,seed=seed+2000,
                       auto_reset=False,terminate_on_success=False)
    res={'MAPPO policy':rollout_eval(final_env,policy_fn,seed+2000)}
    if bc_state is not None:
        bc_actor=Actor(env.obs_dim,env.act_dim,args.hidden,math.log(args.init_std)).to(device)
        bc_actor.load_state_dict(bc_state)
        res['BC only']=rollout_eval(final_env,make_policy_fn(bc_actor,device),seed+2000)
    res['Analytic controller']=rollout_eval(final_env,lambda obs:getattr(final_env,'analytic_action',final_env.expert_action)(),seed+2000)
    summaries={k:summarize(v,final_env) for k,v in res.items()}
    print(f'\nFINAL EVALUATION (seed {seed}, {args.final_eval_envs} matched episodes)')
    for label,metrics in summaries.items():
        print(f'[{label}]')
        for k,v in metrics.items():print(f'  {k}: {v:.4f}')
    with open(os.path.join(out_dir,'final_metrics.json'),'w') as f:json.dump(summaries,f,indent=1)
    plot_eval(res,final_env,os.path.join(out_dir,'evaluation.png'),f'{name}: policy vs baselines')
    return summaries


def run_experiment(name,make_env,args):
    if args.num_seeds<1:raise ValueError('--num_seeds must be >= 1')
    if args.eval_only and args.num_seeds!=1:
        raise ValueError('--eval_only requires --num_seeds 1')
    all_runs=[]
    base_dir=os.path.join(args.out_dir,name,*([args.run_name] if args.run_name else []))
    for i in range(args.num_seeds):
        seed=args.seed+i
        out_dir=base_dir
        if args.num_seeds>1:out_dir=os.path.join(out_dir,f'seed_{seed}')
        print(f'\n=== {name} | seed {seed} ({i+1}/{args.num_seeds}) ===')
        all_runs.append(_run_one(name,make_env,args,seed,out_dir))
    if args.num_seeds>1:
        # Across-seed mean/std of independently trained controllers, not only episodes.
        agg={}
        for controller in all_runs[0]:
            agg[controller]={}
            for metric in all_runs[0][controller]:
                x=np.array([run[controller][metric] for run in all_runs],dtype=float)
                finite=x[np.isfinite(x)]
                agg[controller][metric]={'mean':float(finite.mean()) if len(finite) else float('nan'),
                                         'std':float(finite.std(ddof=1)) if len(finite)>1 else 0.,
                                         'per_seed':x.tolist()}
        path=os.path.join(base_dir,'multi_seed_summary.json')
        with open(path,'w') as f:json.dump(dict(seeds=list(range(args.seed,args.seed+args.num_seeds)),
                                                summary=agg),f,indent=2)
        print(f'Across-seed summary written to {path}')
