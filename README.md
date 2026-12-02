# Formation control with MAPPO (3 robots, no communication)

| File | Purpose |
|---|---|
| `distance_formation.py` | Distance-based task: environment, reward, entry point |
| `displacement_formation.py` | Displacement-based task |
| `target_tracking.py` | Absolute target-position tracking |
| `mappo_core.py` | Shared MAPPO + behaviour cloning + evaluation + plots (PyTorch) |
| `safety.py` | Collision avoidance for the analytic controllers (BC teacher / baseline) |
| `test_envs.py` | NumPy-only sanity test of the rewards and safety metrics |

Keep all files in one folder. Needs numpy, matplotlib, and torch for training.

## Run
    python distance_formation.py                 # train + evaluate + plots -> runs/distance_based/
    python displacement_formation.py --random_template
    python target_tracking.py --random_targets
    python distance_formation.py --num_seeds 5   # 5 independent runs, mean/std across seeds
    python distance_formation.py --eval_only runs/distance_based/best.pt
    python test_envs.py                          # numpy only

Quick smoke test of the training code (should take a minute or so; not timed):

    python distance_formation.py --iters 3 --num_envs 8 --rollout_len 30 --bc_steps 30 --bc_epochs 2 \
        --critic_warmup 1 --eval_every 1 --eval_envs 8 --final_eval_envs 8 --out_dir /tmp/smoke

## What changed relative to `formation_control_updated.zip`
1. **Collision-aware analytic controller** (`safety.py`, flag `expert_avoidance`). Before, the displacement and
   target-tracking controllers came within 0.4 m of each other in about 44% of episodes (minimum separation about
   1 cm), and BC cloned that. Now: 0% unsafe episodes in 1000 episodes per task, success still 100%, about 0.4-0.6 s
   slower. Distance-based was already safe and is essentially unchanged (under 0.1 s slower).
2. **`w_collision` 20 -> 600.** With 20, the unsafe controller scored HIGHER return than the safe one, so PPO was
   rewarded for cutting through. At 600 the safe controller scores higher on held-out seeds.
3. **Pre-tanh sample is stored in the rollout buffer** and the PPO log-probability is recomputed from it. The previous
   `atanh(clamp(a))` round trip breaks the PPO ratio once the pre-tanh mean reaches about 6 (37% of samples mismatch at
   6, 89% at 7). Removed the unused `Actor.dist`.
4. **Docstrings and argparse help restored** (observation layout and scaling, what each task leaves free, reward terms).

## Known limitations
- The learned policy does not receive the safety filter; it learns safety from BC demonstrations and the collision
  penalty. Check `collision_violation_episodes_%` in `final_metrics.json`.
- Training terminates an episode 0.5 s after success, so the policy never practises staying in formation. Compare
  `success_held_at_end_%` with `success_rate_%`; if held is lower, increase `hold_steps`.
- `mappo_core.py` was desk-checked and statically checked but not executed where this was prepared (no PyTorch
  available). Run the smoke test above first.

## Patch notes (selection fix, DAgger, full-length training episodes)
- **Selection bug fixed.** The initial (BC) checkpoint's score was a 3-tuple while PPO candidates were 4-tuples, so no PPO
  checkpoint could ever replace BC. Both now use `selection_score()`; `selected.json` and a `[select]` log line say which
  iteration was saved (0 = BC starting point).
- **Training episodes are full length by default** (the formation must be held, not just touched). The old behaviour,
  ending an episode 0.5 s after success, is `--terminate_on_success`.
- **DAgger** (`--dagger_iters 5`): the student drives, the teacher labels, so close-range states are covered. Off by default.
- **`reset(seed)` also reseeds the channel noise** in the displacement environment, so a seed gives identical noise.
- New metrics: `collision_depth_mean_m`, `collision_depth_p95_m` (how far into the safe zone, not only whether).
- `--run_name NAME` keeps results in `runs/<task>/NAME/` instead of overwriting; a warning is printed if `best.pt` exists.
- Under channel noise the analytic controller and `eval_shielded.py` use the TRUE state, so they are oracles, not baselines.
