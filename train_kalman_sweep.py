"""Train one KF+MAPPO model per noise level and cross-evaluate every model.

Default: train with Kalman filtering; evaluate filtered and filtered+shielded.
--skip_train: evaluate your previously trained KF models.
--eval_existing: evaluate your original noise-trained models, with and without KF.
--include_raw: additionally evaluate unfiltered observations with the KF-trained models.
"""
import argparse
import csv
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TRAIN_SIGMAS = [0.02, 0.05, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2]
TEST_SIGMAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--skip_train", action="store_true", help="reuse KF-trained checkpoints")
    group.add_argument("--eval_existing", action="store_true", help="reuse original noisy sweep checkpoints")
    p.add_argument("--include_raw", action="store_true", help="also test the KF-trained actor without KF")
    p.add_argument("--train_sigmas", type=float, nargs="+", default=TRAIN_SIGMAS)
    p.add_argument("--test_sigmas", type=float, nargs="+", default=TEST_SIGMAS)
    p.add_argument("--clean_ckpt", default="runs/displacement_based/best.pt")
    p.add_argument("--no_clean", action="store_true", help="omit original clean baseline")
    p.add_argument("--existing_dir", default="runs/noisy_sweep")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--kalman_accel_std", type=float, default=2.0)
    p.add_argument("--kalman_init_vel_std", type=float, default=1.0)
    p.add_argument("--train_seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=2000, help="evaluation seed")
    p.add_argument("--num_envs", type=int, default=200, help="evaluation episodes per condition")
    p.add_argument("--iters", type=int, default=400, help="MAPPO iterations per trained model")
    p.add_argument("--train_envs", type=int, default=64, help="parallel environments during training")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    for vals in (args.train_sigmas, args.test_sigmas):
        if not np.isfinite(vals).all() or min(vals) < 0:
            p.error("noise standard deviations must be finite and nonnegative")
    if args.num_envs < 1 or args.train_envs < 1 or args.iters < 1:
        p.error("num_envs, train_envs and iters must be positive")
    if (not np.isfinite([args.kalman_accel_std, args.kalman_init_vel_std]).all()
            or args.kalman_accel_std < 0 or args.kalman_init_vel_std <= 0):
        p.error("kalman_accel_std must be nonnegative and kalman_init_vel_std positive")
    args.train_sigmas = sorted(set(args.train_sigmas))
    args.test_sigmas = sorted(set(args.test_sigmas))
    return args


def model_paths(args, out):
    root = Path(args.existing_dir) if args.eval_existing else out
    models = {} if args.no_clean else {"clean": Path(args.clean_ckpt)}
    for s in args.train_sigmas:
        models[f"train_s{s}"] = root / f"train_s{s}" / "displacement_based" / "best.pt"
    return models


def train_models(args, out):
    for s in args.train_sigmas:
        target = out / f"train_s{s}"
        print(f"\nTraining with Kalman, sigma={s}", flush=True)
        subprocess.run([
            sys.executable, str(Path(__file__).with_name("displacement_formation.py")),
            "--comm_noise_std", str(s), "--kalman",
            "--kalman_accel_std", str(args.kalman_accel_std),
            "--kalman_init_vel_std", str(args.kalman_init_vel_std),
            "--out_dir", str(target), "--seed", str(args.train_seed),
            "--iters", str(args.iters), "--num_envs", str(args.train_envs),
            "--device", args.device
        ], check=True)


def evaluate(args, models):
    import torch
    from displacement_formation import DisplacementFormationConfig, DisplacementFormationEnv
    from mappo_core import Actor, make_policy_fn, rollout_eval, summarize
    from safety import apply_avoidance

    base = DisplacementFormationConfig(
        kalman_accel_std=args.kalman_accel_std,
        kalman_init_vel_std=args.kalman_init_vel_std,
    )
    modes = {"kalman": (True, False), "kalman_shielded": (True, True)}
    if args.include_raw or args.eval_existing:
        modes.update({"raw": (False, False), "shielded": (False, True)})

    R, TS = {}, {}
    for name, path in models.items():
        # Load only trusted local checkpoints. Actor alone is sufficient for evaluation.
        ck = torch.load(path, map_location=args.device, weights_only=False)
        hidden = ck["actor"]["net.0.weight"].shape[0]
        actor = Actor(DisplacementFormationEnv.obs_dim, DisplacementFormationEnv.act_dim,
                      hidden=hidden).to(args.device)
        actor.load_state_dict(ck["actor"])
        actor.eval()
        pf = make_policy_fn(actor, args.device)
        R[name] = {mode: {} for mode in modes}
        TS[name] = {mode: {} for mode in modes}
        for s in args.test_sigmas:
            for mode, (kf_on, shield_on) in modes.items():
                cfg = dataclasses.replace(base, comm_noise_std=s, use_kalman=kf_on)
                # Recreate env for paired initial states and noise draws.
                env = DisplacementFormationEnv(num_envs=args.num_envs, seed=args.seed,
                                               auto_reset=False, terminate_on_success=False,
                                               cfg=cfg)
                sq_error = []

                def policy(obs):
                    rel_recv = (obs[..., :4] * 4.0).reshape(args.num_envs, env.N, 2, 2)
                    # True state is accessed ONLY for scoring; not used to choose actions.
                    sq_error.append(np.mean((rel_recv - env._geometry()[0])**2))
                    a = np.clip(pf(obs), -1, 1)
                    if shield_on:
                        dist = np.linalg.norm(rel_recv, axis=-1)
                        a = apply_avoidance(a * cfg.max_speed, rel_recv, dist, cfg) / cfg.max_speed
                    return np.clip(a, -1, 1)

                res = rollout_eval(env, policy, args.seed)
                m = summarize(res, env)
                m["relative_position_rmse_per_coordinate_m"] = float(np.sqrt(np.mean(sq_error)))
                R[name][mode][s] = m
                TS[name][mode][s] = (np.median(res["err"], axis=1),
                                       res["min_sep"].min(axis=1))
                print(f"{name:12s} {mode:16s} test_sigma={s:5.3f} "
                      f"success={m['success_rate_%']:6.2f}% "
                      f"held={m['success_held_at_end_%']:6.2f}% "
                      f"coll={m['collision_violation_episodes_%']:5.2f}% "
                      f"obs_RMSE={m['relative_position_rmse_per_coordinate_m']:.4f} m",
                      flush=True)
    return R, TS, base, list(modes)


def save_results(args, out, models, R, TS, base, modes):
    def clean_metrics(m):
        return {k: None if isinstance(v, float) and not np.isfinite(v) else v
                for k, v in m.items()}

    with (out / "all_metrics.json").open("w") as f:
        json.dump({n: {m: {str(s): clean_metrics(v) for s, v in d.items()}
                       for m, d in r.items()} for n, r in R.items()}, f, indent=2)
    keys = list(R[next(iter(R))][modes[0]][args.test_sigmas[0]])
    with (out / "all_metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["train", "mode", "test_sigma"] + keys)
        for n in R:
            for m in modes:
                for s in args.test_sigmas:
                    metrics = clean_metrics(R[n][m][s])
                    w.writerow([n, m, s] + [metrics[k] for k in keys])
    with (out / "sweep_settings.json").open("w") as f:
        json.dump(dict(args=vars(args), checkpoints={n: str(p) for n, p in models.items()},
                       config=dataclasses.asdict(base), modes=modes,
                       training_source="original_NO_KF" if args.eval_existing else "KF_trained",
                       note="clean row is the original clean-trained checkpoint"), f, indent=2)

    mets = [("success_rate_%", "Success rate [%]"),
            ("success_held_at_end_%", "Success held at end [%]"),
            ("final_error_mean_m", "Mean final error [m]"),
            ("collision_violation_episodes_%", "Safety violation episodes [%]"),
            ("min_robot_separation_m", "Minimum separation [m]"),
            ("relative_position_rmse_per_coordinate_m", "Observation RMSE per coordinate [m]")]
    names = list(R)
    # Use sigma=0.1 if present, otherwise nearest available test sigma.
    time_sigma = min(args.test_sigmas, key=lambda s: abs(s - 0.1))
    t = (1 + np.arange(base.max_steps)) * base.dt

    for mode in modes:
        fig, ax = plt.subplots(2, 3, figsize=(15, 9))
        for a, (k, label) in zip(ax.flat, mets):
            for n in R:
                a.plot(args.test_sigmas, [R[n][mode][s][k] for s in args.test_sigmas],
                       "o-", label=n)
            a.set_title(label); a.set_xlabel("Test noise sigma [m]"); a.grid(alpha=.3)
            if k == "min_robot_separation_m":
                a.axhline(base.safe_dist, color="k", ls=":")
        ax[0, 0].legend(fontsize=8)
        fig.suptitle(f"Train-vs-test noise ({mode})"); fig.tight_layout()
        fig.savefig(out / f"metrics_vs_test_sigma_{mode}.png", dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        for n in R:
            err, sep = TS[n][mode][time_sigma]
            ax[0].plot(t, np.maximum(err, 1e-6), label=n)
            ax[1].plot(t, sep, label=n)
        ax[0].set_yscale("log"); ax[0].axhline(base.tol, color="k", ls=":")
        ax[1].axhline(base.safe_dist, color="k", ls=":")
        ax[0].set_ylabel("Median formation error [m]"); ax[1].set_ylabel("Minimum separation [m]")
        for a in ax:
            a.set_xlabel("Time [s]"); a.grid(alpha=.3); a.legend(fontsize=8)
        fig.suptitle(f"Time series at test sigma={time_sigma} ({mode})"); fig.tight_layout()
        fig.savefig(out / f"timeseries_{mode}.png", dpi=130)
        plt.close(fig)

        M = np.array([[R[n][mode][s]["success_rate_%"] for s in args.test_sigmas] for n in names])
        fig, a = plt.subplots(figsize=(9, 5))
        im = a.imshow(M, vmin=0, vmax=100, cmap="viridis", aspect="auto")
        a.set_xticks(range(len(args.test_sigmas)), labels=args.test_sigmas)
        a.set_yticks(range(len(names)), labels=names)
        for i in range(len(names)):
            for j in range(len(args.test_sigmas)):
                a.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center",
                       color="black" if M[i, j] > 65 else "white", fontsize=8)
        a.set_xlabel("Test sigma [m]"); a.set_ylabel("Training model")
        a.set_title(f"Success rate [%] ({mode})"); fig.colorbar(im)
        fig.tight_layout(); fig.savefig(out / f"success_heatmap_{mode}.png", dpi=130)
        plt.close(fig)


def main():
    args = parse_args()
    out = Path(args.out_dir or ("runs/kalman_existing_sweep" if args.eval_existing else
                               "runs/kalman_noisy_sweep"))
    if out.resolve() == Path(args.existing_dir).resolve() or out.resolve() == Path("runs/noisy_sweep").resolve():
        raise SystemExit("Choose a different out_dir so original noisy sweep results are preserved.")
    models = model_paths(args, out)

    if not args.no_clean and not models["clean"].is_file():
        raise SystemExit(f"Missing clean checkpoint: {models['clean']} (or use --no_clean)")
    if args.skip_train or args.eval_existing:
        missing = [str(p) for p in models.values() if not p.is_file()]
        if missing:
            raise SystemExit("Missing checkpoints:\n" + "\n".join(missing))
    else:
        # Avoid accidentally overwriting completed training runs. --skip_train can reuse them.
        existing = [str(p) for n, p in models.items() if n != "clean" and p.is_file()]
        if existing:
            raise SystemExit("KF checkpoints already exist. Use --skip_train for evaluation, "
                             "a new --out_dir for retraining, or --train_sigmas to train only missing levels.\n"
                             + "\n".join(existing))
        out.mkdir(parents=True, exist_ok=True)
        train_models(args, out)
    out.mkdir(parents=True, exist_ok=True)
    R, TS, base, modes = evaluate(args, models)
    save_results(args, out, models, R, TS, base, modes)
    print("Saved results to", out)


if __name__ == "__main__":
    main()
