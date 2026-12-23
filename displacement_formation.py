"""
DISPLACEMENT-BASED FORMATION CONTROL  (3 robots, single integrator with limited acceleration)

Task
----
Robots must reach prescribed RELATIVE DISPLACEMENT VECTORS:  p_j - p_i = c_j - c_i
for a formation template c. Because the vectors (not just their lengths) are specified,
the formation has a fixed ORIENTATION in a common reference frame; only its translation
is free. No absolute target positions exist, so the group may settle anywhere.
(Distance-based control, by contrast, leaves rotation and reflection free.)

Robots sense the relative positions of the other two robots in the common frame and know
the template, so they can compute their displacement errors.

Observation (10, per robot)
    relative position to the 2 neighbours        4   (scaled by 1/4)
    displacement error vectors to the neighbours 4   (scaled by 1/2)
    own velocity                                 2   (in units of max_speed)

Action (2, per robot): normalised velocity command in [-1, 1].

Reward (per robot, uses only that robot's own two edges, so credit assignment is exact)
    - w_track  * sum_edges huber(|displacement error|)
    - w_effort * |a|^2
    - w_rate   * |a - a_prev|^2                         smooth / non-jerky commands
    - w_coll   * sum_edges relu(safe - distance)^2
    + success_bonus once, when the formation has been held for hold_steps steps

Run:   python displacement_formation.py                      (train + evaluate + plots)
       python displacement_formation.py --random_template    (random size + rotation per episode)
       python displacement_formation.py --eval_only runs/displacement_based/best.pt
"""
from dataclasses import dataclass

import numpy as np

from safety import apply_avoidance
from kalman_filter import RelativePositionKalman


@dataclass
class DisplacementFormationConfig:
    # ---- simulation ----
    dt: float = 0.05
    max_steps: int = 300
    max_speed: float = 1.0
    max_accel: float = 2.0
    spawn_range: float = 3.0
    min_init_separation: float = 0.5
    # ---- desired formation (equilateral triangle template) ----
    side: float = 1.5
    angle: float = 0.0              # template orientation [rad] in the common frame
    randomize_template: bool = False
    side_range: tuple = (1.0, 2.0)  # used only when randomize_template (angle ~ U[0, 2pi))

    #---comms--
    comm_noise_std: float = 0.0 # AWGN std [m] on the communicated relative-position
    use_kalman: bool = False
    kalman_accel_std: float = 2.0  # assumed relative acceleration std [m/s^2]
    kalman_init_vel_std: float = 1.0  # initial relative velocity uncertainty [m/s]
    
    # ---- success ----
    tol: float = 0.05               # max |displacement error| [m]
    vel_tol: float = 0.25           # loose enough to stay reachable while exploring
    hold_steps: int = 10
    # ---- reward ----
    w_track: float = 1.0
    huber_delta: float = 0.1
    w_effort: float = 0.02
    w_rate: float = 0.2
    w_collision: float = 600.0      # large on purpose: must outweigh the time lost by detouring
    safe_dist: float = 0.4
    success_bonus: float = 5.0
    # ---- analytic expert (BC warm start and baseline) ----
    expert_gain: float = 1.0
    # ---- collision avoidance of the analytic controller (see safety.py) ----
    expert_avoidance: bool = True
    avoid_radius: float = 0.8       # weak repulsion + sidestep inside this distance [m]
    avoid_gain: float = 1.0
    avoid_swirl: float = 1.0        # sideways / radial ratio, breaks head-on deadlocks
    avoid_brake: float = 1.5        # assumed braking deceleration for the approach-speed limit [m/s^2]
    avoid_dist: float = 0.5         # robots are never allowed to approach closer than this [m]


class DisplacementFormationEnv:
    """Vectorised (num_envs parallel copies) numpy environment."""

    N = 3
    act_dim = 2
    obs_dim = 10
    NEIGH = np.array([[1, 2], [0, 2], [0, 1]])

    def __init__(self, num_envs=64, seed=0, auto_reset=True,
                 terminate_on_success=True, cfg=None):
        self.cfg = cfg or DisplacementFormationConfig()
        self.num_envs = num_envs
        self.auto_reset = auto_reset
        self.terminate_on_success = terminate_on_success
        self.rng = np.random.default_rng(seed)

        self.rng = np.random.default_rng(seed)
        self.comm_rng = np.random.default_rng(seed + 10_000_003)

        B, N = num_envs, self.N
        self.pos = np.zeros((B, N, 2))
        self.vel = np.zeros((B, N, 2))
        self.prev_act = np.zeros((B, N, 2))
        self.template = np.zeros((B, N, 2))
        self.t = np.zeros(B, dtype=int)
        self.hold = np.zeros(B, dtype=int)
        self.bonus_given = np.zeros(B, dtype=bool)

        self.dt = self.cfg.dt
        self.max_steps = self.cfg.max_steps
        self.tol = self.cfg.tol
        # A zero-noise channel already gives exact relative positions; bypass the KF.
        self.kalman = None
        if self.cfg.use_kalman and self.cfg.comm_noise_std > 0:
            self.kalman = RelativePositionKalman(
                B, N, self.NEIGH.shape[1], self.dt,
                measurement_std=self.cfg.comm_noise_std,
                accel_std=self.cfg.kalman_accel_std,
                init_vel_std=self.cfg.kalman_init_vel_std,
            )
        self.reset()

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_idx(np.arange(self.num_envs))
        return self._obs()

    def _sample_template(self, n):
        cfg = self.cfg
        if cfg.randomize_template:
            side = self.rng.uniform(*cfg.side_range, size=n)
            ang = self.rng.uniform(0.0, 2.0 * np.pi, size=n)
        else:
            side = np.full(n, cfg.side)
            ang = np.full(n, cfg.angle)
        base = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0]])
        base = base - base.mean(axis=0)                                   # centre on centroid
        c, s = np.cos(ang), np.sin(ang)
        R = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)   # (n,2,2)
        return side[:, None, None] * np.einsum("nij,kj->nki", R, base)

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
        self.template[idx] = self._sample_template(n)
        self.t[idx] = 0
        self.hold[idx] = 0
        self.bonus_given[idx] = False
        if self.kalman is not None:
            pos = self.pos[idx]
            rel = pos[:, self.NEIGH] - pos[:, :, None, :]
            self.kalman.reset(idx, self._noisy_relative_position(rel))

    # --------------------------------------------------------------- geometry
    def _geometry(self):
        rel = self.pos[:, self.NEIGH] - self.pos[:, :, None, :]            # (B,N,2,2) p_j - p_i
        rel_des = self.template[:, self.NEIGH] - self.template[:, :, None, :]
        err = rel - rel_des                                                # displacement error
        dist = np.linalg.norm(rel, axis=-1)
        return rel, err, dist

    def _noisy_relative_position(self, rel):
        if self.cfg.comm_noise_std > 0:
            return rel + self.comm_rng.normal(0.0, self.cfg.comm_noise_std, size=rel.shape)
        return rel

    def _obs(self):
        rel, err, _ = self._geometry()                       # TRUE state
        if self.kalman is None:
            rel_obs = self._noisy_relative_position(rel)
        else:
            # Read only: the filter advances in step(), never when obs is read.
            rel_obs = self.kalman.position
        rel_des = self.template[:, self.NEIGH] - self.template[:, :, None, :]
        err_obs = rel_obs - rel_des                            # error as perceived through noisy comms

        B, N = self.num_envs, self.N
        obs = np.concatenate(
            [(rel_obs / 4.0).reshape(B, N, 4), (err_obs / 2.0).reshape(B, N, 4),
            self.vel / self.cfg.max_speed],
            axis=-1,
        )
        return obs.astype(np.float32)

    # ----------------------------------------------------------------- expert
    def expert_action(self):
        """Classic displacement-based consensus law: u_i = k * sum_j [(p_j - p_i) - (c_j - c_i)]."""
        rel, err, dist = self._geometry()
        u = self.cfg.expert_gain * err.sum(axis=2)
        if self.cfg.expert_avoidance:
            u = apply_avoidance(u, rel, dist, self.cfg)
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

        rel, err, dist = self._geometry()
        err_norm = np.linalg.norm(err, axis=-1)                            # (B,N,2)

        max_err = err_norm.max(axis=(1, 2))
        speed = np.linalg.norm(self.vel, axis=-1).max(axis=1)
        ok = (max_err <= cfg.tol) & (speed <= cfg.vel_tol)
        self.hold = np.where(ok, self.hold + 1, 0)
        success = self.hold >= cfg.hold_steps
        terminated = success & self.terminate_on_success
        truncated = (self.t >= cfg.max_steps) & ~terminated

        d = cfg.huber_delta
        huber = d * (np.sqrt(1.0 + (err_norm / d) ** 2) - 1.0)
        track = huber.sum(axis=-1)
        effort = (a ** 2).sum(axis=-1)
        rate = ((a - self.prev_act) ** 2).sum(axis=-1)
        collision = (np.maximum(cfg.safe_dist - dist, 0.0) ** 2).sum(axis=-1)
        reward = (-cfg.w_track * track - cfg.w_effort * effort
                  - cfg.w_rate * rate - cfg.w_collision * collision)
        first_success = success & ~self.bonus_given
        reward = reward + cfg.success_bonus * first_success[:, None]
        self.bonus_given |= success
        self.prev_act = a

        # One noisy observation and exactly one KF update per physical timestep.
        if self.kalman is not None:
            self.kalman.update(self._noisy_relative_position(rel))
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

    parser = argparse.ArgumentParser(description="Displacement-based formation control with MAPPO")
    add_common_args(parser)
    parser.add_argument("--side", type=float, default=1.5, help="triangle side length [m]")
    parser.add_argument("--angle", type=float, default=0.0, help="template orientation [rad]")
    parser.add_argument("--random_template", action="store_true", help="random template size and rotation every episode")
    parser.add_argument("--comm_noise_std", type=float, default=0.0, help="AWGN std [m] on communicated relative positions")
    parser.add_argument("--kalman", action="store_true", help="filter incoming relative positions")
    parser.add_argument("--kalman_accel_std", type=float, default=2.0,
                        help="assumed relative acceleration std [m/s^2] for process noise")
    parser.add_argument("--kalman_init_vel_std", type=float, default=1.0,
                        help="initial relative velocity uncertainty [m/s]")
    args = parser.parse_args()

    cfg = DisplacementFormationConfig(side=args.side, angle=args.angle,
                                  randomize_template=args.random_template,
                                  comm_noise_std=args.comm_noise_std,
                                  use_kalman=args.kalman,
                                  kalman_accel_std=args.kalman_accel_std,
                                  kalman_init_vel_std=args.kalman_init_vel_std)

    def make_env(**kw):
        return DisplacementFormationEnv(cfg=cfg, **kw)

    run_experiment("displacement_based", make_env, args)


if __name__ == "__main__":
    main()