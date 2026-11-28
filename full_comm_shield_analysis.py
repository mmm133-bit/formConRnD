import dataclasses
import numpy as np
import matplotlib.pyplot as plt
from displacement_formation import DisplacementFormationEnv, DisplacementFormationConfig
from mappo_core import Actor, Critic, ValueNorm, load_checkpoint, make_policy_fn, rollout_eval, summarize, _plot_traj
from safety import apply_avoidance

ckpt = "runs/displacement_based/best.pt"
sigmas = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
seed = 2000
n_envs_metrics = 200
n_envs_traj = 8
base_cfg = DisplacementFormationConfig()

probe_env = DisplacementFormationEnv(num_envs=1, cfg=base_cfg)
actor = Actor(probe_env.obs_dim, probe_env.act_dim, hidden=128)
critic = Critic(probe_env.N, probe_env.obs_dim, hidden=128)
vnorm = ValueNorm()
load_checkpoint(ckpt, actor, critic, vnorm, "cpu")
raw_policy_fn = make_policy_fn(actor, "cpu")

def make_shielded_policy_fn(env, policy_fn):
    """Shield uses ONLY what's in obs — the same (possibly noisy) info the agent received.
    No calls to env._geometry() here: that would be oracle/ground-truth access, which defeats
    the point of testing robustness under a degraded communication channel."""
    def fn(obs):
        a = np.clip(policy_fn(obs), -1, 1)
        B, N, D = obs.shape
        rel_recv = (obs[..., :4] * 4.0).reshape(B, N, 2, 2)      # undo the /4 scaling done in _obs()
        dist_recv = np.linalg.norm(rel_recv, axis=-1)
        a_safe = apply_avoidance(a * env.cfg.max_speed, rel_recv, dist_recv, env.cfg)
        return np.clip(a_safe / env.cfg.max_speed, -1, 1)
    return fn

# ---------------------------------------------------------------- collect everything
metrics_unshielded, metrics_shielded = {}, {}
traj_unshielded, traj_shielded = {}, {}
timeseries_unshielded, timeseries_shielded = {}, {}

for sigma in sigmas:
    cfg = dataclasses.replace(base_cfg, comm_noise_std=sigma)

    env_m = DisplacementFormationEnv(num_envs=n_envs_metrics, seed=seed, auto_reset=False,
                                      terminate_on_success=False, cfg=cfg)
    shielded_fn_m = make_shielded_policy_fn(env_m, raw_policy_fn)
    res_u = rollout_eval(env_m, raw_policy_fn, seed)
    res_s = rollout_eval(env_m, shielded_fn_m, seed)
    # NOTE: success/collision scoring in `summarize()` still uses the simulator's TRUE state
    # (info['min_sep'], info['err'] come from env.step()'s internal _geometry() call) —
    # that's correct and necessary: grading must use reality, only the CONTROLLER's decision-making
    # is restricted to obs.
    metrics_unshielded[sigma] = summarize(res_u, env_m)
    metrics_shielded[sigma]   = summarize(res_s, env_m)
    timeseries_unshielded[sigma] = dict(err=res_u['err'], min_sep=res_u['min_sep'])
    timeseries_shielded[sigma]   = dict(err=res_s['err'], min_sep=res_s['min_sep'])

    env_t = DisplacementFormationEnv(num_envs=n_envs_traj, seed=seed, auto_reset=False,
                                      terminate_on_success=False, cfg=cfg)
    shielded_fn_t = make_shielded_policy_fn(env_t, raw_policy_fn)
    traj_unshielded[sigma] = rollout_eval(env_t, raw_policy_fn, seed)
    traj_shielded[sigma]   = rollout_eval(env_t, shielded_fn_t, seed)

    print(f"sigma={sigma:5.3f} | unshielded succ={metrics_unshielded[sigma]['success_rate_%']:6.2f}% "
          f"coll={metrics_unshielded[sigma]['collision_violation_episodes_%']:5.2f}% "
          f"| shielded succ={metrics_shielded[sigma]['success_rate_%']:6.2f}% "
          f"coll={metrics_shielded[sigma]['collision_violation_episodes_%']:5.2f}%")

# ---------------------------------------------------------------- PLOT 1: metrics vs sigma
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for label, m, style in [("unshielded", metrics_unshielded, "o--"), ("shielded", metrics_shielded, "s-")]:
    axes[0,0].plot(sigmas, [m[s]['success_rate_%'] for s in sigmas], style, label=label)
    axes[0,1].plot(sigmas, [m[s]['final_error_mean_m'] for s in sigmas], style, label=label)
    axes[1,0].plot(sigmas, [m[s]['collision_violation_episodes_%'] for s in sigmas], style, label=label)
    axes[1,1].plot(sigmas, [m[s]['min_robot_separation_m'] for s in sigmas], style, label=label)
axes[0,0].set_title('success_rate_%'); axes[0,1].set_title('final_error_mean_m')
axes[1,0].set_title('collision_violation_episodes_%'); axes[1,1].set_title('min_robot_separation_m')
for ax in axes.flat:
    ax.set_xlabel('comm noise sigma [m]'); ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.suptitle('Policy performance vs comm noise (shield uses obs-only info)')
fig.tight_layout()
fig.savefig("runs/displacement_based/comm_noise_metrics_sweep.png", dpi=130)

# ---------------------------------------------------------------- PLOT 2: trajectory grid
fig2, axes2 = plt.subplots(2, len(sigmas), figsize=(4*len(sigmas), 8))
for col, sigma in enumerate(sigmas):
    _plot_traj(axes2[0, col], traj_unshielded[sigma]['pos'][:, 0], f"unshielded, sigma={sigma}")
    _plot_traj(axes2[1, col], traj_shielded[sigma]['pos'][:, 0],   f"shielded, sigma={sigma}")
fig2.suptitle('Trajectories (episode 0) across comm noise levels')
fig2.tight_layout()
fig2.savefig("runs/displacement_based/comm_noise_trajectory_grid.png", dpi=130)

# ---------------------------------------------------------------- PLOT 3: error vs time (shielded)
fig3, ax3 = plt.subplots(figsize=(8, 5))
time_axis = (1 + np.arange(probe_env.max_steps)) * probe_env.dt
for sigma in sigmas:
    med = np.median(timeseries_shielded[sigma]['err'], axis=1)
    ax3.plot(time_axis, np.maximum(med, 1e-6), label=f"sigma={sigma}")
ax3.axhline(probe_env.tol, color='k', ls=':', label='tolerance')
ax3.set_yscale('log'); ax3.set_xlabel('time [s]'); ax3.set_ylabel('error [m]')
ax3.set_title('Median formation error vs time (obs-only shield), by noise level')
ax3.grid(alpha=.3, which='both'); ax3.legend(fontsize=8)
fig3.tight_layout()
fig3.savefig("runs/displacement_based/comm_noise_error_vs_time_shielded.png", dpi=130)

# ---------------------------------------------------------------- PLOT 4: min-sep vs time
fig4, ax4 = plt.subplots(1, 2, figsize=(14, 5))
for sigma in sigmas:
    ax4[0].plot(time_axis, timeseries_unshielded[sigma]['min_sep'].min(axis=1), label=f"sigma={sigma}")
    ax4[1].plot(time_axis, timeseries_shielded[sigma]['min_sep'].min(axis=1),   label=f"sigma={sigma}")
for a, title in zip(ax4, ["unshielded", "shielded (obs-only)"]):
    a.axhline(base_cfg.safe_dist, color='k', ls=':', label='safe_dist')
    a.set_xlabel('time [s]'); a.set_ylabel('min separation [m]'); a.set_title(title)
    a.grid(alpha=.3); a.legend(fontsize=7)
fig4.suptitle('Minimum inter-robot separation vs time, by noise level')
fig4.tight_layout()
fig4.savefig("runs/displacement_based/comm_noise_min_sep_vs_time.png", dpi=130)

print("\nSaved 4 plots to runs/displacement_based/")