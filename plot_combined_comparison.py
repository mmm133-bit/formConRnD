"""Compare six MAPPO deployment/training variants from two saved CSV sweeps.

Run from formation_control:
    python plot_combined_comparison.py
    python plot_combined_comparison.py --train_sigma 0.18
    python plot_combined_comparison.py --train_sigma clean

Requires numpy, pandas and matplotlib. No training/evaluation is performed.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


APPROACHES = [
    ("Plain MAPPO", "#3775B5"),
    ("Plain + KF at evaluation", "#249368"),
    ("KF-trained MAPPO", "#8B60B6"),
]
# (approach index, shield on/off)
VARIANTS = {
    (0, False): ("existing", "raw"),
    (0, True): ("existing", "shielded"),
    (1, False): ("existing", "kalman"),
    (1, True): ("existing", "kalman_shielded"),
    (2, False): ("kf_trained", "kalman"),
    (2, True): ("kf_trained", "kalman_shielded"),
}
# Metric, title, unit, higher is better, annotation format, output filename
METRICS = [
    ("collision_violation_episodes_%", "Episodes with safety violations", "%", False, ".1f", "01_safety_violations"),
    ("final_error_mean_m", "Mean final formation error", "m", False, ".3f", "02_final_error"),
    ("action_rate_|da|^2", "Mean squared action change", "", False, ".2g", "03_action_variation"),
    ("relative_position_rmse_per_coordinate_m", "Observation RMSE per coordinate", "m", False, ".3f", "04_observation_rmse"),
    ("success_held_at_end_%", "Formation held at episode end", "%", True, ".1f", "05_formation_held"),
]


def train_sigma(label):
    label = str(label)
    if label == "clean":
        return -1.0
    if label.startswith("train_s"):
        return float(label.removeprefix("train_s"))
    return float(label)


def train_label(sigma):
    return "clean" if sigma < 0 else f"{sigma:g}"


def load_sweep(path, source):
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}. Pass its path as a command-line argument.")
    d = pd.read_csv(path)
    required = {"train", "test_sigma", "mode"}
    if not required <= set(d.columns):
        raise ValueError(f"{path}: missing columns {sorted(required - set(d.columns))}")
    d["train_sigma"] = d["train"].map(train_sigma)
    d["test_sigma"] = pd.to_numeric(d["test_sigma"], errors="raise")
    d["source"] = source
    # The KF-trained sweep includes the original clean checkpoint; do not
    # mistake this for a separately KF-trained model.
    if source == "kf_trained":
        d = d[(d["train_sigma"] >= 0) & d["mode"].isin(["kalman", "kalman_shielded"])]
    else:
        d = d[d["mode"].isin(["raw", "shielded", "kalman", "kalman_shielded"])]
    if d.duplicated(["train_sigma", "test_sigma", "mode"]).any():
        raise ValueError(f"{path} contains duplicate condition rows. Resolve them before plotting.")
    return d


def select(d, approach, shield):
    source, mode = VARIANTS[approach, shield]
    return d[(d["source"] == source) & (d["mode"] == mode)]


def heatmap(d, metric, title, unit, higher, fmt, output, trains, tests):
    finite = pd.to_numeric(d[metric], errors="coerce").dropna()
    finite = finite[np.isfinite(finite)]
    if finite.empty:
        print(f"Skipping {metric}: no numeric data")
        return
    vmax = 100.0 if higher and unit == "%" else max(float(finite.max()), 1e-12)
    norm = Normalize(vmin=0, vmax=vmax)
    cmap = plt.get_cmap("YlGn" if higher else "YlOrRd").copy()
    cmap.set_bad("#e7e8eb")
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), layout="constrained")
    for row in range(2):
        for col, (name, _) in enumerate(APPROACHES):
            ax = axes[row, col]
            q = select(d, col, bool(row))
            table = q.pivot(index="train_sigma", columns="test_sigma", values=metric)
            vals = table.reindex(index=trains, columns=tests).to_numpy(dtype=float)
            im = ax.imshow(np.ma.masked_invalid(vals), aspect="auto", norm=norm, cmap=cmap)
            ax.set_title(f"{name} | {'shielded' if row else 'no shield'}", fontsize=11, weight="bold")
            ax.set_xticks(range(len(tests)), [f"{s:g}" for s in tests])
            ax.set_yticks(range(len(trains)), [train_label(s) for s in trains])
            ax.set_xlabel("Test noise std. (m)")
            ax.set_ylabel("Training noise std. (m)")
            ax.tick_params(length=0, labelsize=9)
            ax.set_xticks(np.arange(-.5, len(tests), 1), minor=True)
            ax.set_yticks(np.arange(-.5, len(trains), 1), minor=True)
            ax.grid(which="minor", color="white", lw=0.6)
            ax.tick_params(which="minor", bottom=False, left=False)
            for i in range(len(trains)):
                for j in range(len(tests)):
                    v = vals[i, j]
                    if np.isfinite(v):
                        color = "white" if norm(v) > .72 else "#202936"
                        label = format(v, fmt)
                    else:
                        color, label = "#777a80", "–"
                    ax.text(j, i, label, ha="center", va="center", fontsize=8, color=color)
    label = f"{title} ({unit})" if unit else title
    cb = fig.colorbar(im, ax=axes, shrink=.86, pad=.016)
    cb.set_label(label)
    fig.suptitle(f"{label}  •  {'Higher' if higher else 'Lower'} is better\nShared colour scale across six configurations; grey = unavailable", fontsize=14, weight="bold")
    fig.savefig(output, dpi=165, bbox_inches="tight")
    plt.close(fig)


def line_comparison(d, metrics, target, output):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5), layout="constrained")
    for ax, (metric, title, unit, higher, _, _) in zip(axes.flat, metrics):
        for col, (name, color) in enumerate(APPROACHES):
            for shield in [False, True]:
                q = select(d, col, shield)
                q = q[np.isclose(q["train_sigma"], target)].sort_values("test_sigma")
                if q.empty or not q[metric].notna().any():
                    continue
                ax.plot(q["test_sigma"], q[metric], color=color,
                        linestyle="-" if shield else "--",
                        marker="o" if shield else "s", ms=4,
                        lw=1.8, label=name + (" + shield" if shield else ""))
        ax.set_title(title, fontsize=11, weight="bold")
        ax.set_xlabel("Test noise std. (m)")
        ax.set_ylabel(unit or "Mean squared change")
        ax.set_ylim(bottom=0)
        if higher and unit == "%":
            ax.set_ylim(0, 103)
        ax.grid(alpha=.25)
    for ax in axes.flat[len(metrics):-1]:
        ax.axis("off")
    # A single shared legend rather than one for every panel.
    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    legend_ax.text(.05, .95, "Configuration", fontsize=12, weight="bold", transform=legend_ax.transAxes)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if not handles:
        for ax in axes.flat[:-1]:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                break
    legend_ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(.03, .85), frameon=False, fontsize=10)
    fig.suptitle(f"MAPPO noise robustness | training σ = {train_label(target)}\nSolid = shielded; dashed = no shield", fontsize=15, weight="bold")
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--existing", type=Path, default=Path("runs/kalman_existing_sweep/all_metrics.csv"))
    p.add_argument("--kf_trained", type=Path, default=Path("runs/kalman_noisy_sweep/all_metrics.csv"))
    p.add_argument("--out_dir", type=Path, default=Path("runs/combined_plots"))
    p.add_argument("--train_sigma", type=train_sigma, default=.2, help="Training noise level for line plots, or clean")
    args = p.parse_args()
    d = pd.concat([load_sweep(args.existing, "existing"), load_sweep(args.kf_trained, "kf_trained")], ignore_index=True)
    trains = sorted(d["train_sigma"].unique())
    tests = sorted(d["test_sigma"].unique())
    metrics = []
    for spec in METRICS:
        key = spec[0]
        if key not in d:
            print(f"Warning: {key} not present in either CSV; skipping")
            continue
        d[key] = pd.to_numeric(d[key], errors="coerce")
        if not np.isfinite(d[key]).any():
            print(f"Warning: no finite values for {key}; skipping")
            continue
        metrics.append(spec)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for spec in metrics:
        key, title, unit, higher, fmt, stem = spec
        output = args.out_dir / (stem + "_heatmap.png")
        heatmap(d, key, title, unit, higher, fmt, output, trains, tests)
        print(f"Saved {output}")
    if not np.isclose(trains, args.train_sigma).any():
        print(f"No checkpoint at training sigma = {train_label(args.train_sigma)}. Available: {list(map(train_label, trains))}")
    elif metrics:
        path = args.out_dir / f"selected_train_{train_label(args.train_sigma)}.png"
        line_comparison(d, metrics, args.train_sigma, path)
        print(f"Saved {path}")
    print("Done. Original CSV files are unchanged.")


if __name__ == "__main__":
    main()
