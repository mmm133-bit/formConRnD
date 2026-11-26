"""Sanity-check reward ordering and safety metrics for all three environments.

Run: python test_envs.py  (requires numpy only)
This test reports results; it does NOT assert that the expert must win every metric.
'expert' uses the collision-avoiding controller (safety.py); the 'avoidance OFF' row is the plain law.
"""
import dataclasses

import numpy as np
from distance_formation import DistanceFormationEnv, DistanceFormationConfig
from displacement_formation import DisplacementFormationEnv, DisplacementFormationConfig
from target_tracking import TargetTrackingEnv, TargetTrackingConfig


def run(env_cls,cfg,policy,B=200,seed=0,label=''):
    env=env_cls(num_envs=B,seed=seed,auto_reset=False,terminate_on_success=False,cfg=cfg)
    obs=env.reset(seed=seed)
    R,A,E,S,V,SEP=[],[],[],[],[],[]
    for _ in range(env.max_steps):
        a=np.clip(policy(env,obs),-1,1)
        obs,r,_,_,info=env.step(a)
        R.append(r);A.append(a);E.append(info['err']);S.append(info['success'])
        V.append(info['speed']);SEP.append(info['min_sep'])
    R,A,E,S,V,SEP=map(np.array,(R,A,E,S,V,SEP))
    ever=S.any(axis=0)
    first=np.where(ever,S.argmax(axis=0)+1,np.nan)*env.dt
    t_success=np.nanmean(first) if ever.any() else float('nan')
    rate=((A[1:]-A[:-1])**2).sum(-1).mean()
    safety=(SEP<cfg.safe_dist).any(axis=0).mean()*100
    held=S[-1].mean()*100
    ret=R.sum(axis=0).mean()
    print(f'{label:28s} succ={ever.mean()*100:5.1f}% held={held:5.1f}% '
          f'final_err={E[-1].mean():.4f} t_succ={t_success:5.2f}s '
          f'ret={ret:8.2f} |a|^2={(A**2).sum(-1).mean():.3f} '
          f'rate={rate:.5f} min_sep={SEP.min():.2f} '
          f'unsafe_eps={safety:5.1f}%')
    return dict(return_mean=float(ret),success_rate=float(ever.mean()),
                held_at_end=float(S[-1].mean()),unsafe_episode_rate=float(safety/100),
                min_separation=float(SEP.min()))


def main():
    expert=lambda env,obs:env.expert_action()
    zero=lambda env,obs:np.zeros((env.num_envs,env.N,env.act_dim))
    def scaled(g):return lambda env,obs:np.clip(env.expert_action()*g,-1,1)
    bang=lambda env,obs:np.sign(env.expert_action())
    for name,cls,cfgc in [('DISTANCE',DistanceFormationEnv,DistanceFormationConfig),
                          ('DISPLACEMENT',DisplacementFormationEnv,DisplacementFormationConfig),
                          ('TARGET TRACKING',TargetTrackingEnv,TargetTrackingConfig)]:
        print('===== '+name)
        cfg=cfgc()
        # Reset RNG for each scenario, ensuring repeatability across calls.
        rng=np.random.default_rng(1)
        randp=lambda env,obs:rng.uniform(-1,1,(env.num_envs,env.N,env.act_dim))
        noisy=lambda env,obs:env.expert_action()+rng.normal(0,.3,(env.num_envs,env.N,env.act_dim))
        results={}
        results['expert, avoidance OFF']=run(cls,dataclasses.replace(cfg,expert_avoidance=False),expert,
                                             label='expert, avoidance OFF')
        for label,policy in [('expert',expert),('expert x0.4 (sluggish)',scaled(.4)),
                             ('expert x2.5 (aggressive)',scaled(2.5)),('expert + noise(0.3)',noisy),
                             ('bang-bang sign()',bang),('do nothing',zero),('random',randp)]:
            results[label]=run(cls,cfg,policy,label=label)
        if results['expert']['unsafe_episode_rate']>0:
            print('WARNING: the analytic controller still enters the unsafe zone; the BC teacher is not safe')
        if results['expert']['success_rate']<results['do nothing']['success_rate']:
            print('WARNING: expert success rate is worse than do-nothing controller')
        if results['expert']['return_mean']<results['do nothing']['return_mean']:
            print('WARNING: expert return is worse than do-nothing controller; inspect reward weights')

if __name__=='__main__':main()
