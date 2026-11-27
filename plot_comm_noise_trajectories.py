import dataclasses
import matplotlib.pyplot as plt
from displacement_formation import DisplacementFormationEnv, DisplacementFormationConfig
from mappo_core import Actor, Critic, ValueNorm, load_checkpoint, make_policy_fn, rollout_eval, _plot_traj

ckpt = "runs/displacement_based/best.pt"
sigmas = [0.0, 0.05, 0.1, 0.2]
seed = 2000

base_cfg = DisplacementFormationConfig()
probe_env = DisplacementFormationEnv(num_envs=1, cfg=base_cfg)
actor = Actor(probe_env.obs_dim, probe_env.act_dim, hidden=128)
critic = Critic(probe_env.N, probe_env.obs_dim, hidden=128)
vnorm = ValueNorm()
load_checkpoint(ckpt, actor, critic, vnorm, "cpu")
policy_fn = make_policy_fn(actor, "cpu")

# --- panel 1: one example trajectory per noise level ---
fig, axes = plt.subplots(1, len(sigmas), figsize=(5 * len(sigmas), 5))
for ax, sigma in zip(axes, sigmas):
    cfg = dataclasses.replace(base_cfg, comm_noise_std=sigma)
    env = DisplacementFormationEnv(num_envs=8, seed=seed, auto_reset=False,
                                    terminate_on_success=False, cfg=cfg)
    res = rollout_eval(env, policy_fn, seed)
    _plot_traj(ax, res['pos'][:, 0], f"sigma={sigma}")
fig.suptitle("MAPPO trajectories under comm noise (episode 0)")
fig.tight_layout()
fig.savefig("runs/displacement_based/comm_noise_trajectories.png", dpi=130)

# --- panel 2: error-vs-time, all sigmas overlaid ---
fig2, ax2 = plt.subplots(figsize=(7, 5))
for sigma in sigmas:
    cfg = dataclasses.replace(base_cfg, comm_noise_std=sigma)
    env = DisplacementFormationEnv(num_envs=200, seed=seed, auto_reset=False,
                                    terminate_on_success=False, cfg=cfg)
    res = rollout_eval(env, policy_fn, seed)
    time_axis = (1 + __import__("numpy").arange(env.max_steps)) * env.dt
    med = __import__("numpy").median(res['err'], axis=1)
    ax2.plot(time_axis, __import__("numpy").maximum(med, 1e-6), label=f"sigma={sigma}")
ax2.axhline(probe_env.tol, color='k', ls=':', label='tolerance')
ax2.set_yscale('log'); ax2.set_xlabel('time [s]'); ax2.set_ylabel('error [m]')
ax2.set_title('median formation error vs time, by comm noise level')
ax2.grid(alpha=.3, which='both'); ax2.legend(fontsize=8)
fig2.tight_layout()
fig2.savefig("runs/displacement_based/comm_noise_error_vs_time.png", dpi=130)

print("saved both plots in runs/displacement_based/")