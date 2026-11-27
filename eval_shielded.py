import numpy as np
from displacement_formation import DisplacementFormationEnv, DisplacementFormationConfig
from mappo_core import Actor, Critic, ValueNorm, load_checkpoint, make_policy_fn, rollout_eval, summarize
from safety import apply_avoidance

ckpt = "runs/displacement_based/best.pt"   # point at whichever checkpoint you're checking
seed = 2000
cfg = DisplacementFormationConfig()

env = DisplacementFormationEnv(num_envs=200, seed=seed, auto_reset=False,
                                terminate_on_success=False, cfg=cfg)
actor = Actor(env.obs_dim, env.act_dim, hidden=128)
critic = Critic(env.N, env.obs_dim, hidden=128)
vnorm = ValueNorm()
load_checkpoint(ckpt, actor, critic, vnorm, "cpu")
raw_policy_fn = make_policy_fn(actor, "cpu")

def make_shielded_policy_fn(env, policy_fn):
    def fn(obs):
        a = np.clip(policy_fn(obs), -1, 1)
        rel, _, dist = env._geometry()
        a_safe = apply_avoidance(a * env.cfg.max_speed, rel, dist, env.cfg)
        return np.clip(a_safe / env.cfg.max_speed, -1, 1)
    return fn

shielded_fn = make_shielded_policy_fn(env, raw_policy_fn)

print("UNSHIELDED:", summarize(rollout_eval(env, raw_policy_fn, seed), env))
print("SHIELDED:  ", summarize(rollout_eval(env, shielded_fn, seed), env))