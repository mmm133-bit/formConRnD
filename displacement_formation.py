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

Extensions (all optional, default OFF so earlier results are reproducible)
    --control_mode residual   the policy outputs a CORRECTION added to the analytic safe controller
                              evaluated on what the robot actually measures (noisy rel. positions).
                              The repulsion / approach-speed limit is therefore built in, not cloned.
    --shield_in_loop          the avoidance filter (safety.py), fed with the MEASURED state, is applied to
                              the command inside env.step, in training AND evaluation. The policy learns
                              the shielded dynamics; w_shield penalises how much the shield had to change
                              the command, so the policy learns to stay away from the boundary itself.
    --w_barrier B             long-range smooth barrier  B * (1/d - 1/d0)^2  for d < d0 (barrier_dist), so
                              there is a gradient well before the 0.4 m hinge of w_collision acts.

Run:   python displacement_formation.py                      (train + evaluate + plots)
       python displacement_formation.py --random_template    (random size + rotation per episode)
       python displacement_formation.py --eval_only runs/displacement_based/best.pt
"""
from dataclasses import dataclass

import numpy as np

from safety import apply_avoidance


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
    
    # ---- success ----
    tol: float = 0.05               # max |displacement error| [m]
    vel_tol: float = 0.25           # loose enough to stay reachable while exploring
    hold_steps: int = 10
    # ---- reward ----
    w_track: float = 1.0
    huber_delta: float = 0.1
    w_effort: float = 0.02
    w_rate: float = 0.2
    w_collision: float = 2000.0      # large on purpose: must outweigh the time lost by detouring
    safe_dist: float = 0.4
    success_bonus: float = 5.0
    # ---- extensions: built-in repulsion ----
    control_mode: str = "direct"    # "direct": policy = command | "residual": command = safe analytic + scale * policy
    residual_scale: float = 0.5     # max size of the learned correction (fraction of max_speed)
    shield_in_loop: bool = False    # avoidance filter on the executed command (uses the MEASURED state)
    w_shield: float = 0.5           # penalty on |executed - requested|^2 (shield intervention)
    w_barrier: float = 0.0          # long-range barrier weight (0 = off)
    barrier_dist: float = 0.9       # barrier range d0 [m]; keep below the formation spacing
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
        self.comm_rng = np.random.default_rng(seed + 10_000_003)   # channel noise stream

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
        self.reset()

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.comm_rng = np.random.default_rng(seed + 10_000_003)   # same noise for the same seed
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

    # --------------------------------------------------------------- geometry
    def _geometry(self):
        rel = self.pos[:, self.NEIGH] - self.pos[:, :, None, :]            # (B,N,2,2) p_j - p_i
        rel_des = self.template[:, self.NEIGH] - self.template[:, :, None, :]
        err = rel - rel_des                                                # displacement error
        dist = np.linalg.norm(rel, axis=-1)
        return rel, err, dist

    def _obs(self):
        rel, err, _ = self._geometry()                       # TRUE state
        cfg = self.cfg
        rel_obs = rel
        if cfg.comm_noise_std > 0:
            rel_obs = rel + self.comm_rng.normal(0.0, cfg.comm_noise_std, size=rel.shape)
        rel_des = self.template[:, self.NEIGH] - self.template[:, :, None, :]
        err_obs = rel_obs - rel_des                            # error as perceived through noisy comms
        self._meas_rel = rel_obs                               # what the robots measure (used by base / shield)

        B, N = self.num_envs, self.N
        obs = np.concatenate(
            [(rel_obs / 4.0).reshape(B, N, 4), (err_obs / 2.0).reshape(B, N, 4),
            self.vel / self.cfg.max_speed],
            axis=-1,
        )
        return obs.astype(np.float32)

    # ----------------------------------------------------------------- expert
    def _nominal(self, rel, err, dist):
        """Analytic law (+ avoidance) evaluated on whatever (rel, err, dist) it is given, in units of max_speed."""
        u = self.cfg.expert_gain * err.sum(axis=2)
        if self.cfg.expert_avoidance:
            u = apply_avoidance(u, rel, dist, self.cfg)
        return np.clip(u / self.cfg.max_speed, -1.0, 1.0)

    def _measured(self):
        """(rel, err, dist) as MEASURED by the robots (noisy if comm_noise_std > 0)."""
        rel = self._meas_rel
        rel_des = self.template[:, self.NEIGH] - self.template[:, :, None, :]
        return rel, rel - rel_des, np.linalg.norm(rel, axis=-1)

    def analytic_action(self):
        """Full analytic controller on the TRUE state (baseline and teacher). Always a command in [-1,1]."""
        return self._nominal(*self._geometry())

    def expert_action(self):
        """Label in the POLICY's action space. direct: the analytic command. residual: the correction that
        turns the base controller (measured state) into the analytic command (true state)."""
        target = self.analytic_action()
        if self.cfg.control_mode != "residual":
            return target
        base = self._nominal(*self._measured())
        return np.clip((target - base) / self.cfg.residual_scale, -1.0, 1.0)

    # ------------------------------------------------------------------- step
    def step(self, actions):
        cfg = self.cfg
        a_pol = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
        rel_m, err_m, dist_m = self._measured()                            # measured state, as in the observation
        if cfg.control_mode == "residual":
            a = np.clip(self._nominal(rel_m, err_m, dist_m) + cfg.residual_scale * a_pol, -1.0, 1.0)
        else:
            a = a_pol
        intervention = np.zeros(self.num_envs)
        shield_pen = np.zeros(a.shape[:2])
        if cfg.shield_in_loop:
            a_safe = np.clip(apply_avoidance(a * cfg.max_speed, rel_m, dist_m, cfg) / cfg.max_speed, -1.0, 1.0)
            shield_pen = ((a_safe - a) ** 2).sum(axis=-1)
            intervention = np.linalg.norm(a_safe - a, axis=-1).max(axis=1)
            a = a_safe                                                     # executed command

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
        d0 = cfg.barrier_dist
        barrier = np.where(dist < d0, (1.0 / np.maximum(dist, 0.05) - 1.0 / d0) ** 2, 0.0).sum(axis=-1)
        reward = (-cfg.w_track * track - cfg.w_effort * effort
                  - cfg.w_rate * rate - cfg.w_collision * collision
                  - cfg.w_barrier * barrier - cfg.w_shield * shield_pen)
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
            "intervention": intervention,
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
    parser.add_argument("--control_mode", choices=["direct", "residual"], default="direct",
                        help="residual: policy output is a correction added to the safe analytic controller")
    parser.add_argument("--residual_scale", type=float, default=0.5, help="max residual (fraction of max_speed)")
    parser.add_argument("--shield_in_loop", action="store_true", help="avoidance filter inside env.step (train + eval)")
    parser.add_argument("--w_shield", type=float, default=0.5, help="penalty on shield intervention")
    parser.add_argument("--w_barrier", type=float, default=0.0, help="long-range barrier weight (0 = off)")
    parser.add_argument("--barrier_dist", type=float, default=0.9, help="barrier range [m]")
    args = parser.parse_args()

    cfg = DisplacementFormationConfig(side=args.side, angle=args.angle,
                                  randomize_template=args.random_template,
                                  comm_noise_std=args.comm_noise_std,
                                  control_mode=args.control_mode, residual_scale=args.residual_scale,
                                  shield_in_loop=args.shield_in_loop, w_shield=args.w_shield,
                                  w_barrier=args.w_barrier, barrier_dist=args.barrier_dist)

    def make_env(**kw):
        return DisplacementFormationEnv(cfg=cfg, **kw)

    run_experiment("displacement_based", make_env, args)


if __name__ == "__main__":
    main()
