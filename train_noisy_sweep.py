"""Train at several comm-noise levels, cross-evaluate on all test sigmas (shielded/unshielded),
save JSON + CSV + plots.   Usage: python train_noisy_sweep.py [--skip_train]"""
import dataclasses, json, os, subprocess, sys, csv
import numpy as np
import matplotlib.pyplot as plt
from displacement_formation import DisplacementFormationEnv, DisplacementFormationConfig
from mappo_core import Actor, Critic, ValueNorm, load_checkpoint, make_policy_fn, rollout_eval, summarize
from safety import apply_avoidance

TRAIN_SIGMAS = [0.02, 0.05, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2]
TEST_SIGMAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25]
CLEAN_CKPT = "runs/displacement_based/best.pt"      # original clean-trained model
OUT = "runs/noisy_sweep"
SEED, N_ENVS = 2000, 200
os.makedirs(OUT, exist_ok=True)

# ---------------- 1. train one model per sigma (separate out_dir each)
if "--skip_train" not in sys.argv:
    for s in TRAIN_SIGMAS:
        subprocess.run([sys.executable, "displacement_formation.py",
                        "--comm_noise_std", str(s), "--out_dir", f"{OUT}/train_s{s}"], check=True)

models = {"clean": CLEAN_CKPT}
models.update({f"train_s{s}": f"{OUT}/train_s{s}/displacement_based/best.pt" for s in TRAIN_SIGMAS})

# ---------------- 2. cross-evaluation
base = DisplacementFormationConfig()
probe = DisplacementFormationEnv(num_envs=1, cfg=base)

def shield(env, fn):
    def f(obs):
        a = np.clip(fn(obs), -1, 1)
        B, N, D = obs.shape
        rel_recv = (obs[..., :4] * 4.0).reshape(B, N, 2, 2)
        dist_recv = np.linalg.norm(rel_recv, axis=-1)
        a_safe = apply_avoidance(a * env.cfg.max_speed, rel_recv, dist_recv, env.cfg)
        return np.clip(a_safe / env.cfg.max_speed, -1, 1)
    return f

R, TS = {}, {}   # R[model][shield][sigma] = metrics ; TS = time series
for name, path in models.items():
    actor = Actor(probe.obs_dim, probe.act_dim, hidden=128)
    critic = Critic(probe.N, probe.obs_dim, hidden=128)
    load_checkpoint(path, actor, critic, ValueNorm(), "cpu")
    pf = make_policy_fn(actor, "cpu")
    R[name], TS[name] = {"raw": {}, "shielded": {}}, {"raw": {}, "shielded": {}}
    for s in TEST_SIGMAS:
        cfg = dataclasses.replace(base, comm_noise_std=s)
        for mode in ("raw", "shielded"):
            env = DisplacementFormationEnv(num_envs=N_ENVS, seed=SEED, auto_reset=False,
                                           terminate_on_success=False, cfg=cfg)
            fn = pf if mode == "raw" else shield(env, pf)
            res = rollout_eval(env, fn, SEED)
            R[name][mode][s] = summarize(res, env)
            TS[name][mode][s] = (np.median(res["err"], axis=1), res["min_sep"].min(axis=1))
        m = R[name]["raw"][s]
        print(f"{name:11s} test_sigma={s:5.3f} raw succ={m['success_rate_%']:6.2f}% "
              f"coll={m['collision_violation_episodes_%']:5.2f}%")

# ---------------- 3. store
json.dump({n: {m: {str(s): v for s, v in d.items()} for m, d in r.items()} for n, r in R.items()},
          open(f"{OUT}/all_metrics.json", "w"), indent=2)
keys = list(R["clean"]["raw"][0.0].keys())
with open(f"{OUT}/all_metrics.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["train", "mode", "test_sigma"] + keys)
    for n in R:
        for m in R[n]:
            for s in TEST_SIGMAS:
                w.writerow([n, m, s] + [R[n][m][s][k] for k in keys])

# ---------------- 4. plots
mets = ["success_rate_%", "final_error_mean_m", "collision_violation_episodes_%", "min_robot_separation_m"]
for mode in ("raw", "shielded"):
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    for a, k in zip(ax.flat, mets):
        for n in R:
            a.plot(TEST_SIGMAS, [R[n][mode][s][k] for s in TEST_SIGMAS], "o-", label=n)
        a.set_title(k); a.set_xlabel("test noise sigma [m]"); a.grid(alpha=.3)
    ax[0, 0].legend(fontsize=8)
    fig.suptitle(f"Train-vs-test noise ({mode})"); fig.tight_layout()
    fig.savefig(f"{OUT}/metrics_vs_test_sigma_{mode}.png", dpi=130)

t = (1 + np.arange(probe.max_steps)) * probe.dt
for mode in ("raw", "shielded"):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for n in R:
        s = 0.1   # fixed test sigma for the time-series comparison
        ax[0].plot(t, np.maximum(TS[n][mode][s][0], 1e-6), label=n)
        ax[1].plot(t, TS[n][mode][s][1], label=n)
    ax[0].set_yscale("log"); ax[0].axhline(probe.tol, color="k", ls=":")
    ax[1].axhline(base.safe_dist, color="k", ls=":")
    ax[0].set_ylabel("median error [m]"); ax[1].set_ylabel("min separation [m]")
    for a in ax: a.set_xlabel("time [s]"); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle(f"Time series at test sigma=0.1 ({mode})"); fig.tight_layout()
    fig.savefig(f"{OUT}/timeseries_{mode}.png", dpi=130)

# heatmap: success, raw, train x test
names = list(R)
M = np.array([[R[n]["raw"][s]["success_rate_%"] for s in TEST_SIGMAS] for n in names])
fig, a = plt.subplots(figsize=(8, 4))
im = a.imshow(M, vmin=0, vmax=100, cmap="viridis")
a.set_xticks(range(len(TEST_SIGMAS))); a.set_xticklabels(TEST_SIGMAS)
a.set_yticks(range(len(names))); a.set_yticklabels(names)
for i in range(len(names)):
    for j in range(len(TEST_SIGMAS)):
        a.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", color="w", fontsize=8)
a.set_xlabel("test sigma"); a.set_title("Success rate % (raw policy)"); fig.colorbar(im)
fig.tight_layout(); fig.savefig(f"{OUT}/success_heatmap.png", dpi=130)
print("Saved to", OUT)