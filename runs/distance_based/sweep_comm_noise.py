import dataclasses, json, math, torch
from displacement_formation import DisplacementFormationEnv, DisplacementFormationConfig
from mappo_core import Actor, Critic, ValueNorm, load_checkpoint, make_policy_fn, rollout_eval, summarize

ckpt = "runs/displacement_based/best.pt"
sigmas = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
seed = 2000
n_envs = 200

base_cfg = DisplacementFormationConfig()
probe_env = DisplacementFormationEnv(num_envs=1, cfg=base_cfg)
actor = Actor(probe_env.obs_dim, probe_env.act_dim, hidden=128)
critic = Critic(probe_env.N, probe_env.obs_dim, hidden=128)
vnorm = ValueNorm()
load_checkpoint(ckpt, actor, critic, vnorm, "cpu")
policy_fn = make_policy_fn(actor, "cpu")

results = {}
for sigma in sigmas:
    cfg = dataclasses.replace(base_cfg, comm_noise_std=sigma)
    env = DisplacementFormationEnv(num_envs=n_envs, seed=seed, auto_reset=False,
                                    terminate_on_success=False, cfg=cfg)
    res = rollout_eval(env, policy_fn, seed)
    results[sigma] = summarize(res, env)
    print(f"sigma={sigma:5.3f}  succ={results[sigma]['success_rate_%']:6.2f}%  "
          f"final_err={results[sigma]['final_error_mean_m']:.4f}  "
          f"collisions={results[sigma]['collision_violation_episodes_%']:5.2f}%")

json.dump(results, open("runs/displacement_based/comm_noise_sweep.json", "w"), indent=2)