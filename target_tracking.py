"""
TARGET-POSITION TRACKING FORMATION  (3 robots, single integrator with limited acceleration)

Task
----
Robot i must reach its own ASSIGNED ABSOLUTE TARGET POSITION q_i in the world frame.
The three targets form the formation (default: equilateral triangle, side 1.5 m, at the
same coordinates as your original environment). Unlike the other two formulations,
the formation is anchored in the world: translation, rotation and mirroring are NOT free.

    distance-based      : only inter-robot distances are specified      (shape)
    displacement-based  : relative vectors are specified                (shape + orientation)
    target tracking     : absolute positions are specified              (shape + orientation + place)

Observation (10, per robot)
    displacement to own target                   2   (scaled by 1/4)
    relative position to the 2 neighbours        4   (scaled by 1/4)
    own absolute position                        2   (scaled by 1/4)
    own velocity                                 2   (in units of max_speed)

Action (2, per robot): normalised velocity command in [-1, 1].

Reward (per robot, from that robot's own target only, so credit assignment is exact)
    - w_track  * huber(|p_i - q_i|)               smooth, bounded slope, precise near 0
    - w_effort * |a|^2                            do not use more speed than needed
    - w_rate   * |a - a_prev|^2                   smooth / non-jerky commands
    - w_coll   * sum_j relu(safe - |p_i - p_j|)^2 keep robots apart (paths can cross because
                                                  the target assignment is fixed)
    + success_bonus once, when all robots have held their targets for hold_steps steps

Run:   python target_tracking.py                     (train + evaluate + plots)
       python target_tracking.py --random_targets    (new target triangle every episode)
       python target_tracking.py --eval_only runs/target_tracking/best.pt
"""
from dataclasses import dataclass

import numpy as np

from safety import apply_avoidance


@dataclass
class TargetTrackingConfig:
    # ---- simulation ----
    dt: float = 0.05
    max_steps: int = 300
    max_speed: float = 1.0
    max_accel: float = 2.0
    spawn_range: float = 3.0
    min_init_separation: float = 0.5
    # ---- targets: equilateral triangle, same coordinates as the original environment ----
    side: float = 1.5
    randomize_targets: bool = False     # if True: random centre, rotation and size each episode
    side_range: tuple = (1.0, 2.0)
    center_range: float = 1.0           # random centre ~ U[-1, 1]^2
    # ---- success ----
    tol: float = 0.05                   # max distance to own target [m]
    vel_tol: float = 0.25
    hold_steps: int = 10
    # ---- reward ----
    w_track: float = 1.0
    huber_delta: float = 0.1
    w_effort: float = 0.02
    w_rate: float = 0.2
    w_collision: float = 600.0      # large on purpose: must outweigh the time lost by detouring
    safe_dist: float = 0.4
    success_bonus: float = 5.0
    # ---- analytic expert (BC warm start and baseline): proportional control ----
    expert_gain: float = 2.5
    # ---- collision avoidance of the analytic controller (see safety.py) ----
    expert_avoidance: bool = True
    avoid_radius: float = 0.8       # weak repulsion + sidestep inside this distance [m]
    avoid_gain: float = 1.0
    avoid_swirl: float = 1.0        # sideways / radial ratio, breaks head-on deadlocks
    avoid_brake: float = 1.5        # assumed braking deceleration for the approach-speed limit [m/s^2]
    avoid_dist: float = 0.5         # robots are never allowed to approach closer than this [m]


class TargetTrackingEnv:
    """Vectorised (num_envs parallel copies) numpy environment."""

    N = 3
    act_dim = 2
    obs_dim = 10
    NEIGH = np.array([[1, 2], [0, 2], [0, 1]])

    def __init__(self, num_envs=64, seed=0, auto_reset=True,
                 terminate_on_success=True, cfg=None):
        self.cfg = cfg or TargetTrackingConfig()
        self.num_envs = num_envs
        self.auto_reset = auto_reset
        self.terminate_on_success = terminate_on_success
        self.rng = np.random.default_rng(seed)

        B, N = num_envs, self.N
        self.pos = np.zeros((B, N, 2))
        self.vel = np.zeros((B, N, 2))
        self.prev_act = np.zeros((B, N, 2))
        self.targets = np.zeros((B, N, 2))
        self.t = np.zeros(B, dtype=int)
        self.hold = np.zeros(B, dtype=int)
        self.bonus_given = np.zeros(B, dtype=bool)

        self.dt = self.cfg.dt
        self.max_steps = self.cfg.max_steps
        self.tol = self.cfg.tol
        self.reset()

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_idx(np.arange(self.num_envs))
        return self._obs()

    def _sample_targets(self, n):
        cfg = self.cfg
        base = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0]])
        if not cfg.randomize_targets:
            return np.broadcast_to(cfg.side * base, (n, self.N, 2)).copy()   # original coordinates
        centred = base - base.mean(axis=0)
        side = self.rng.uniform(*cfg.side_range, size=n)
        ang = self.rng.uniform(0.0, 2.0 * np.pi, size=n)
        centre = self.rng.uniform(-cfg.center_range, cfg.center_range, size=(n, 2))
        c, s = np.cos(ang), np.sin(ang)
        R = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)       # (n,2,2)
        return side[:, None, None] * np.einsum("nij,kj->nki", R, centred) + centre[:, None, :]

    def _sample_positions(self, n):
        cfg = self.cfg
        pos = np.empty((n, self.N, 2))
        todo = np.arange(n)
        while todo.size:
            c = self.rng.uniform(-cfg.spawn_range, cfg.spawn_range, size=(todo.size, self.N, 2))
            d01 = np.linalg.norm(c[:, 0] - c[:, 1], axis=-1)
            d12 = np.linalg.norm(c[:, 1] - c[:, 2], axis=-1)
            d02 = np.linalg.norm(c[:, 0] - c[:, 2], axis=-1)
            ok = np.minimum(np.minimum(d01, d12), d02) >= cfg.min_init_separation
            pos[todo[ok]] = c[ok]
            todo = todo[~ok]
        return pos

    def _reset_idx(self, idx):
        n = len(idx)
        self.pos[idx] = self._sample_positions(n)
        self.vel[idx] = 0.0
        self.prev_act[idx] = 0.0
        self.targets[idx] = self._sample_targets(n)
        self.t[idx] = 0
        self.hold[idx] = 0
        self.bonus_given[idx] = False

    # ------------------------------------------------------------ observation
    def _obs(self):
        B, N = self.num_envs, self.N
        rel = self.pos[:, self.NEIGH] - self.pos[:, :, None, :]            # (B,N,2,2)
        to_target = self.targets - self.pos                                # (B,N,2)
        obs = np.concatenate(
            [to_target / 4.0, (rel / 4.0).reshape(B, N, 4), self.pos / 4.0,
             self.vel / self.cfg.max_speed],
            axis=-1,
        )
        return obs.astype(np.float32)

    # ----------------------------------------------------------------- expert
    def expert_action(self):
        """Proportional controller toward the assigned target (plus collision avoidance)."""
        u = self.cfg.expert_gain * (self.targets - self.pos)
        if self.cfg.expert_avoidance:
            rel = self.pos[:, self.NEIGH] - self.pos[:, :, None, :]
            u = apply_avoidance(u, rel, np.linalg.norm(rel, axis=-1), self.cfg)
        return np.clip(u / self.cfg.max_speed, -1.0, 1.0)

    # ------------------------------------------------------------------- step
    def step(self, actions):
        cfg = self.cfg
        a = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)

        dv = a * cfg.max_speed - self.vel
        mag = np.linalg.norm(dv, axis=-1, keepdims=True)
        dv *= np.minimum(1.0, cfg.max_accel * cfg.dt / np.maximum(mag, 1e-12))
        self.vel += dv
        self.pos += cfg.dt * self.vel
        self.t += 1

        target_err = np.linalg.norm(self.targets - self.pos, axis=-1)      # (B,N)
        rel = self.pos[:, self.NEIGH] - self.pos[:, :, None, :]
        dist = np.linalg.norm(rel, axis=-1)                                # (B,N,2)

        max_err = target_err.max(axis=1)
        speed = np.linalg.norm(self.vel, axis=-1).max(axis=1)
        ok = (max_err <= cfg.tol) & (speed <= cfg.vel_tol)
        self.hold = np.where(ok, self.hold + 1, 0)
        success = self.hold >= cfg.hold_steps
        terminated = success & self.terminate_on_success
        truncated = (self.t >= cfg.max_steps) & ~terminated

        d = cfg.huber_delta
        track = d * (np.sqrt(1.0 + (target_err / d) ** 2) - 1.0)           # (B,N)
        effort = (a ** 2).sum(axis=-1)
        rate = ((a - self.prev_act) ** 2).sum(axis=-1)
        collision = (np.maximum(cfg.safe_dist - dist, 0.0) ** 2).sum(axis=-1)
        reward = (-cfg.w_track * track - cfg.w_effort * effort
                  - cfg.w_rate * rate - cfg.w_collision * collision)
        first_success = success & ~self.bonus_given
        reward = reward + cfg.success_bonus * first_success[:, None]
        self.bonus_given |= success
        self.prev_act = a

        final_obs = self._obs()
        info = {
            "err": max_err,
            "speed": speed,
            "success": success,
            "min_sep": dist.min(axis=(1, 2)),
            "ep_len": self.t.copy(),
            "final_obs": final_obs,
        }

        done = terminated | truncated
        if self.auto_reset and done.any():
            self._reset_idx(np.flatnonzero(done))
            obs = self._obs()
        else:
            obs = final_obs
        return obs, reward.astype(np.float32), terminated, truncated, info


def main():
    import argparse
    from mappo_core import add_common_args, run_experiment

    parser = argparse.ArgumentParser(description="Target-position tracking formation with MAPPO")
    add_common_args(parser)
    parser.add_argument("--side", type=float, default=1.5, help="target triangle side length [m]")
    parser.add_argument("--random_targets", action="store_true",
                        help="random target triangle (centre, rotation, size) every episode")
    args = parser.parse_args()

    cfg = TargetTrackingConfig(side=args.side, randomize_targets=args.random_targets)

    def make_env(**kw):
        return TargetTrackingEnv(cfg=cfg, **kw)

    run_experiment("target_tracking", make_env, args)


if __name__ == "__main__":
    main()
