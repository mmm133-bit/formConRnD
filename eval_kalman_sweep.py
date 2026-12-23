"""Evaluate a fixed displacement-formation checkpoint with/without the KF.

Example:
    python eval_kalman_sweep.py --checkpoint runs/displacement_based/best.pt

Pass --shield to include two additional runs with the existing observation-only
avoidance function. No training or checkpoint modification is performed.
"""
import argparse
import csv
import dataclasses
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from displacement_formation import DisplacementFormationConfig, DisplacementFormationEnv
from mappo_core import Actor, make_policy_fn, rollout_eval, summarize
from safety import apply_avoidance


def evaluate(actor_fn, cfg, seed, n_envs, shielded):
    # Fresh environment for every condition: paired starting states and noise draws.
    env = DisplacementFormationEnv(num_envs=n_envs, seed=seed, auto_reset=False,
                                  terminate_on_success=False, cfg=cfg)
    squared_errors = []

    def policy(obs):
        rel_recv = (obs[..., :4] * 4.0).reshape(n_envs, env.N, 2, 2)
        # True geometry is used ONLY to score the estimate, not for control.
        squared_errors.append(np.mean((rel_recv - env._geometry()[0])**2))
        a = actor_fn(obs)
        if shielded:
            dist_recv = np.linalg.norm(rel_recv, axis=-1)
            a = apply_avoidance(np.clip(a, -1, 1) * cfg.max_speed,
                                rel_recv, dist_recv, cfg) / cfg.max_speed
        return np.clip(a, -1, 1)

    result = rollout_eval(env, policy, seed)
    metrics = summarize(result, env)
    metrics["relative_position_rmse_per_coordinate_m"] = float(np.sqrt(np.mean(squared_errors)))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="trusted best.pt or bc_only.pt")
    parser.add_argument("--sigmas", type=float, nargs="+",
                        default=[0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25])
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--num_envs", type=int, default=200)
    parser.add_argument("--kalman_accel_std", type=float, default=2.0)
    parser.add_argument("--kalman_init_vel_std", type=float, default=1.0)
    parser.add_argument("--shield", action="store_true", help="also evaluate with existing avoidance shield")
    parser.add_argument("--out_dir", default="runs/kalman_sweep")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.num_envs < 1 or not np.isfinite(args.sigmas).all() or min(args.sigmas) < 0:
        parser.error("num_envs must be positive and sigmas must be finite and nonnegative")
    if not np.isfinite([args.kalman_accel_std, args.kalman_init_vel_std]).all() or args.kalman_accel_std < 0 or args.kalman_init_vel_std <= 0:
        parser.error("kalman_accel_std must be nonnegative and kalman_init_vel_std positive")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Only the actor is needed for deterministic evaluation. The critic isn't used.
    # Load exclusively checkpoints you trust (torch.load uses Python pickle).
    ck = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    saved_args = ck.get("args", {})
    # Respect the formation template used by the original training script.
    base = DisplacementFormationConfig(
        side=saved_args.get("side", 1.5),
        angle=saved_args.get("angle", 0.0),
        randomize_template=saved_args.get("random_template", False),
        kalman_accel_std=args.kalman_accel_std,
        kalman_init_vel_std=args.kalman_init_vel_std,
    )
    hidden = ck["actor"]["net.0.weight"].shape[0]
    actor = Actor(DisplacementFormationEnv.obs_dim, DisplacementFormationEnv.act_dim,
                  hidden=hidden).to(args.device)
    actor.load_state_dict(ck["actor"])
    actor.eval()
    fn = make_policy_fn(actor, args.device)

    modes = [("raw", False, False), ("kalman", True, False)]
    if args.shield:
        modes += [("shielded", False, True), ("kalman_shielded", True, True)]

    rows = []
    for sigma in sorted(set(args.sigmas)):
        for mode, use_kalman, shielded in modes:
            cfg = dataclasses.replace(base, comm_noise_std=sigma, use_kalman=use_kalman)
            metrics = evaluate(fn, cfg, args.seed, args.num_envs, shielded)
            rows.append(dict(test_sigma=sigma, mode=mode, **metrics))
            print(f"{mode:16s} sigma={sigma:.3f} "
                  f"success={metrics['success_rate_%']:6.2f}% "
                  f"held={metrics['success_held_at_end_%']:6.2f}% "
                  f"coll={metrics['collision_violation_episodes_%']:6.2f}% "
                  f"obs_RMSE={metrics['relative_position_rmse_per_coordinate_m']:.4f} m")

    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def json_safe(row):
        return {k: None if isinstance(v, float) and not np.isfinite(v) else v
                for k, v in row.items()}

    with (out / "metrics.json").open("w") as f:
        json.dump(dict(settings=vars(args), env_config=dataclasses.asdict(base),
                       results=[json_safe(row) for row in rows]), f, indent=2)

    keys = [
        ("success_rate_%", "Success rate [%]"),
        ("success_held_at_end_%", "Success held at end [%]"),
        ("final_error_mean_m", "Mean final formation error [m]"),
        ("collision_violation_episodes_%", "Episodes with safety violation [%]"),
        ("min_robot_separation_m", "Minimum separation [m]"),
        ("relative_position_rmse_per_coordinate_m", "Observation RMSE per coordinate [m]"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (key, label) in zip(axes.flat, keys):
        for mode, _, _ in modes:
            selected = [r for r in rows if r["mode"] == mode]
            ax.plot([r["test_sigma"] for r in selected], [r[key] for r in selected],
                    "o-", label=mode)
        if key == "min_robot_separation_m":
            ax.axhline(base.safe_dist, color="k", linestyle=":", label="safety threshold")
        ax.set_xlabel("Test noise sigma [m]")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "kalman_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved results to", out)


if __name__ == "__main__":
    main()
