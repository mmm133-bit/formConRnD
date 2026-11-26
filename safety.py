"""
safety.py - collision avoidance for the ANALYTIC controllers (the baseline and the BC teacher).

Why this exists
---------------
Without it, the plain proportional / consensus controllers of the displacement and target-tracking
tasks let robots pass within ~1 cm of each other in roughly 40% of episodes. Behaviour cloning would
copy that, and the soft collision penalty in the reward is too weak for PPO to unlearn it.

How it works (three steps, applied to the nominal velocity command u of one robot)
    1. saturate the nominal command to max_speed (so the safety terms are never drowned out by a
       huge distance-proportional command);
    2. add a weak repulsion plus a sideways "swirl" inside `avoid_radius`; the swirl breaks the
       symmetric head-on deadlock, where two robots would otherwise just push on each other;
    3. approach-speed limit (control-barrier-function style): the speed at which a robot may move
       TOWARD a neighbour is capped at sqrt(avoid_brake * (distance - avoid_dist)). That is the
       speed from which it can still stop before reaching `avoid_dist`, assuming the neighbour
       brakes too (so each robot uses only half of the gap). Inside `avoid_dist` the robot is
       pushed away.

The shared limits matter because velocity is acceleration-limited (max_accel): a robot cannot stop
instantly, so repulsion alone, which only acts once robots are already close, is not enough.

All quantities are the TRUE state: this is a teacher / baseline, not something the policy sees.
"""
import numpy as np


def _clip_norm(u, max_norm):
    n = np.linalg.norm(u, axis=-1, keepdims=True)
    return u * np.minimum(1.0, max_norm / np.maximum(n, 1e-9))


def apply_avoidance(u, rel, dist, cfg):
    """
    u    : (B,N,2) nominal velocity command [m/s]
    rel  : (B,N,2,2) vectors from robot i to its two neighbours
    dist : (B,N,2)   their lengths
    cfg  : needs max_speed, avoid_radius, avoid_gain, avoid_swirl, avoid_brake, avoid_dist
    returns the safe velocity command [m/s], norm <= max_speed
    """
    u = _clip_norm(u, cfg.max_speed)

    toward = rel / np.maximum(dist, 1e-9)[..., None]               # unit vector robot -> neighbour
    away = -toward
    depth = np.clip((cfg.avoid_radius - dist) / cfg.avoid_radius, 0.0, None)   # 0 at the radius, 1 at d=0
    swirl = np.stack([-away[..., 1], away[..., 0]], axis=-1)       # `away` rotated by +90 degrees
    u = u + cfg.avoid_gain * (depth[..., None] * (away + cfg.avoid_swirl * swirl)).sum(axis=2)

    for _ in range(2):                                             # 2 passes: 2nd neighbour may undo the 1st
        for k in range(2):
            n_k, gap = toward[:, :, k], dist[:, :, k] - cfg.avoid_dist
            limit = np.where(gap > 0.0, np.sqrt(cfg.avoid_brake * np.maximum(gap, 0.0)), 3.0 * gap)
            u = u - np.maximum((u * n_k).sum(-1) - limit, 0.0)[..., None] * n_k

    return _clip_norm(u, cfg.max_speed)
