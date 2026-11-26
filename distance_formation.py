"""
DISTANCE-BASED FORMATION CONTROL  (3 robots, single integrator with limited acceleration)

Task
----
Robots must reach prescribed INTER-AGENT DISTANCES d*_ij. Nothing else is specified:
no absolute target positions, no orientation. The final triangle may sit anywhere,
point in any direction, and may be mirrored. This is what distinguishes distance-based
control from displacement-based control (see displacement_formation.py).

Each robot only senses the RELATIVE positions of the other two robots, never its own
absolute position, so the learned policy is translation-invariant by construction.

Observation (10, per robot)
    relative position to the 2 neighbours        4   (scaled by 1/4)
    desired distances to the 2 neighbours        2   (scaled by 1/2)
    distance errors to the 2 neighbours          2   (scaled by 1/2)
    own velocity                                 2   (in units of max_speed)

Action (2, per robot): normalised velocity command in [-1, 1].

Reward (per robot, uses only that robot's own two edges, so credit assignment is exact)
    - w_track  * sum_edges huber(distance error)       smooth, bounded slope, precise near 0
    - w_effort * |a|^2                                 do not use more speed than needed
    - w_rate   * |a - a_prev|^2                        smooth / non-jerky commands
    - w_coll   * sum_edges relu(safe - distance)^2     keep robots apart
    + success_bonus once, when the formation has been held for hold_steps steps

Run:   python distance_formation.py                     (train + evaluate + plots)
       python distance_formation.py --random_shape      (random triangles each episode)
       python distance_formation.py --eval_only runs/distance_based/best.pt
"""
from dataclasses import dataclass

import numpy as np

from safety import apply_avoidance


@dataclass
class DistanceFormationConfig:
    # ---- simulation ----
    dt: float = 0.05
    max_steps: int = 300            # 15 s of simulated time
    max_speed: float = 1.0          # m/s
    max_accel: float = 2.0          # m/s^2, limits how fast velocity can change
    spawn_range: float = 3.0        # initial positions ~ U[-3, 3]^2
    min_init_separation: float = 0.5
    min_init_area: float = 0.3      # avoid (near-)collinear starts: a known bad
                                    # equilibrium of distance-based gradient control
    # ---- desired formation ----
    side: float = 1.5               # equilateral triangle side (fixed-shape mode)
    randomize_shape: bool = False   # if True: random triangle each episode
    side_range: tuple = (1.0, 2.5)
    min_triangle_slack: float = 0.4  # a+b-c margin, keeps random triangles non-degenerate
    # ---- success ----
    tol: float = 0.05               # max |distance error| [m]
    vel_tol: float = 0.25           # max speed [m/s] (loose enough to stay reachable while exploring)
    hold_steps: int = 10            # must hold tol/vel_tol this long (0.5 s)
    # ---- reward ----
    w_track: float = 1.0
    huber_delta: float = 0.1
    w_effort: float = 0.02
    w_rate: float = 0.2
    w_collision: float = 600.0      # large on purpose: must outweigh the time lost by detouring
    safe_dist: float = 0.4
    success_bonus: float = 5.0
    # ---- analytic expert (used for BC warm start and as a baseline) ----
    expert_gain: float = 1.5
    # ---- collision avoidance of the analytic controller (see safety.py) ----
    expert_avoidance: bool = True
    avoid_radius: float = 0.8       # weak repulsion + sidestep inside this distance [m]
    avoid_gain: float = 1.0
    avoid_swirl: float = 1.0        # sideways / radial ratio, breaks head-on deadlocks
    avoid_brake: float = 1.5        # assumed braking deceleration for the approach-speed limit [m/s^2]
    avoid_dist: float = 0.5         # robots are never allowed to approach closer than this [m]


class DistanceFormationEnv:
    """Vectorised (num_envs parallel copies) numpy environment."""

    N = 3
    act_dim = 2
    obs_dim = 10
    NEIGH = np.array([[1, 2], [0, 2], [0, 1]])   # neighbours of robot i

    def __init__(self, num_envs=64, seed=0, auto_reset=True,
                 terminate_on_success=True, cfg=None):
        self.cfg = cfg or DistanceFormationConfig()
        self.num_envs = num_envs
        self.auto_reset = auto_reset
        self.terminate_on_success = terminate_on_success
        self.rng = np.random.default_rng(seed)

        B, N = num_envs, self.N
        self.pos = np.zeros((B, N, 2))
        self.vel = np.zeros((B, N, 2))
        self.prev_act = np.zeros((B, N, 2))
        self.d_des = np.zeros((B, N, N))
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

    def _sample_sides(self, n):
        cfg = self.cfg
        if not cfg.randomize_shape:
            return np.full((n, 3), cfg.side)
        sides = np.empty((n, 3))
        todo = np.arange(n)
        while todo.size:
            s = self.rng.uniform(*cfg.side_range, size=(todo.size, 3))
            ss = np.sort(s, axis=1)
            ok = (ss[:, 0] + ss[:, 1] - ss[:, 2]) >= cfg.min_triangle_slack
            sides[todo[ok]] = s[ok]
            todo = todo[~ok]
        return sides

    def _sample_positions(self, n):
        cfg = self.cfg
        pos = np.empty((n, self.N, 2))
        todo = np.arange(n)
        while todo.size:
            c = self.rng.uniform(-cfg.spawn_range, cfg.spawn_range, size=(todo.size, self.N, 2))
            d01 = np.linalg.norm(c[:, 0] - c[:, 1], axis=-1)
            d12 = np.linalg.norm(c[:, 1] - c[:, 2], axis=-1)
            d02 = np.linalg.norm(c[:, 0] - c[:, 2], axis=-1)
            u, v = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
            area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
            ok = (np.minimum(np.minimum(d01, d12), d02) >= cfg.min_init_separation) \
                 & (area >= cfg.min_init_area)
            pos[todo[ok]] = c[ok]
            todo = todo[~ok]
        return pos

    def _reset_idx(self, idx):
        n = len(idx)
        self.pos[idx] = self._sample_positions(n)
        self.vel[idx] = 0.0
        self.prev_act[idx] = 0.0
        s = self._sample_sides(n)
        D = np.zeros((n, self.N, self.N))
        D[:, 0, 1] = D[:, 1, 0] = s[:, 0]
        D[:, 1, 2] = D[:, 2, 1] = s[:, 1]
        D[:, 0, 2] = D[:, 2, 0] = s[:, 2]
        self.d_des[idx] = D
        self.t[idx] = 0
        self.hold[idx] = 0
        self.bonus_given[idx] = False

    # --------------------------------------------------------------- geometry
    def _geometry(self):
        B, N = self.num_envs, self.N
        rel = self.pos[:, self.NEIGH] - self.pos[:, :, None, :]            # (B,N,2,2)
        dist = np.linalg.norm(rel, axis=-1)                                # (B,N,2)
        d_nb = np.take_along_axis(self.d_des, np.broadcast_to(self.NEIGH, (B, N, 2)), axis=2)
        return rel, dist, d_nb

    def _obs(self):
        rel, dist, d_nb = self._geometry()
        err = dist - d_nb
        B, N = self.num_envs, self.N
        obs = np.concatenate(
            [(rel / 4.0).reshape(B, N, 4), d_nb / 2.0, err / 2.0, self.vel / self.cfg.max_speed],
            axis=-1,
        )
        return obs.astype(np.float32)

    # ----------------------------------------------------------------- expert
    def expert_action(self):
        """Classic distance-based gradient law: u_i = k * sum_j (|p_ij| - d*_ij) * unit(p_ij)."""
        rel, dist, d_nb = self._geometry()
        err = dist - d_nb
        unit = rel / np.maximum(dist, 1e-9)[..., None]
        u = self.cfg.expert_gain * (err[..., None] * unit).sum(axis=2)
        if self.cfg.expert_avoidance:
            u = apply_avoidance(u, rel, dist, self.cfg)
        return np.clip(u / self.cfg.max_speed, -1.0, 1.0)

    # ------------------------------------------------------------------- step
    def step(self, actions):
        cfg = self.cfg
        a = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)

        # velocity command -> acceleration-limited velocity -> single integrator
        dv = a * cfg.max_speed - self.vel
        mag = np.linalg.norm(dv, axis=-1, keepdims=True)
        dv *= np.minimum(1.0, cfg.max_accel * cfg.dt / np.maximum(mag, 1e-12))
        self.vel += dv
        self.pos += cfg.dt * self.vel
        self.t += 1

        rel, dist, d_nb = self._geometry()
        err = dist - d_nb

        # ---- success (formation held for hold_steps) ----
        max_err = np.abs(err).max(axis=(1, 2))
        speed = np.linalg.norm(self.vel, axis=-1).max(axis=1)
        ok = (max_err <= cfg.tol) & (speed <= cfg.vel_tol)
        self.hold = np.where(ok, self.hold + 1, 0)
        success = self.hold >= cfg.hold_steps
        terminated = success & self.terminate_on_success
        truncated = (self.t >= cfg.max_steps) & ~terminated

        # ---- reward ----
        d = cfg.huber_delta
        huber = d * (np.sqrt(1.0 + (err / d) ** 2) - 1.0)                  # (B,N,2)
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

    parser = argparse.ArgumentParser(description="Distance-based formation control with MAPPO")
    add_common_args(parser)
    parser.add_argument("--side", type=float, default=1.5, help="equilateral side length [m]")
    parser.add_argument("--random_shape", action="store_true",
                        help="sample a random triangle (side lengths) every episode")
    args = parser.parse_args()

    cfg = DistanceFormationConfig(side=args.side, randomize_shape=args.random_shape)

    def make_env(**kw):
        return DistanceFormationEnv(cfg=cfg, **kw)

    run_experiment("distance_based", make_env, args)


if __name__ == "__main__":
    main()
