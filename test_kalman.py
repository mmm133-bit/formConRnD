"""NumPy-only regression tests; run python test_kalman.py."""
import unittest
import dataclasses
import numpy as np
from displacement_formation import DisplacementFormationConfig, DisplacementFormationEnv
from kalman_filter import RelativePositionKalman


class KalmanTests(unittest.TestCase):
    def test_static_and_constant_velocity(self):
        rng = np.random.default_rng(42)
        kf = RelativePositionKalman(16, 3, 2, 0.05, 0.15)
        shape = (16, 3, 2, 2)
        initial = rng.normal(0, 1, shape)
        velocity = rng.normal(0, 0.3, shape)
        kf.reset(np.arange(16), initial + rng.normal(0, 0.15, shape))
        raw, filt = [], []
        for k in range(1, 301):
            truth = initial + velocity * (0.05 * k)
            z = truth + rng.normal(0, 0.15, shape)
            est = kf.update(z)
            if k > 20:
                raw.append(np.mean((z - truth)**2))
                filt.append(np.mean((est - truth)**2))
        raw_rmse, kf_rmse = np.sqrt(np.mean(raw)), np.sqrt(np.mean(filt))
        print(f"\nSynthetic relative-position RMSE: raw={raw_rmse:.4f} m, KF={kf_rmse:.4f} m")
        self.assertLess(kf_rmse, raw_rmse)
        self.assertTrue(np.all(np.linalg.eigvalsh(kf.P) >= -1e-12))

    def test_observation_layout_and_true_metrics(self):
        base = DisplacementFormationConfig(comm_noise_std=0.2)
        raw = DisplacementFormationEnv(4, seed=8, cfg=base, auto_reset=False)
        kf = DisplacementFormationEnv(4, seed=8, cfg=dataclasses.replace(base, use_kalman=True),
                                      auto_reset=False)
        np.testing.assert_array_equal(raw.reset(seed=9), kf.reset(seed=9))
        rng = np.random.default_rng(123)
        for _ in range(30):
            action = rng.uniform(-1, 1, (4, 3, 2))
            _, rr, rt, rx, ri = raw.step(action)
            obs, kr, kt, kx, ki = kf.step(action)
            self.assertEqual(obs.shape, (4, 3, 10))
            self.assertEqual(obs.dtype, np.float32)
            rel = obs[..., :4].reshape(4, 3, 2, 2) * 4
            err = obs[..., 4:8].reshape(4, 3, 2, 2) * 2
            desired = kf.template[:, kf.NEIGH] - kf.template[:, :, None, :]
            np.testing.assert_allclose(rel, kf.kalman.position, atol=1e-6)
            np.testing.assert_allclose(err, rel - desired, atol=1e-6)
            np.testing.assert_allclose(obs[..., 8:], kf.vel / base.max_speed, atol=1e-6)
            for x, y in [(rr, kr), (rt, kt), (rx, kx),
                         (ri["err"], ki["err"]), (ri["min_sep"], ki["min_sep"])]:
                np.testing.assert_array_equal(x, y)
            self.assertTrue(np.isfinite(obs).all())

    def test_partial_auto_reset_and_cached_observation(self):
        cfg = DisplacementFormationConfig(use_kalman=True, comm_noise_std=0.15, max_steps=5)
        env = DisplacementFormationEnv(3, seed=11, cfg=cfg, terminate_on_success=False)
        for _ in range(3):
            env.step(np.zeros((3, 3, 2)))
        env.t[1] = cfg.max_steps - 1
        obs, _, _, truncated, info = env.step(np.zeros((3, 3, 2)))
        self.assertEqual(truncated.tolist(), [False, True, False])
        np.testing.assert_array_equal(env.kalman.x[1, ..., 1], 0.0)
        np.testing.assert_allclose(env.kalman.P[1], np.broadcast_to(env.kalman.P0, env.kalman.P[1].shape))
        self.assertFalse(np.allclose(env.kalman.P[0], env.kalman.P[1]))
        np.testing.assert_array_equal(info["final_obs"][[0, 2]], obs[[0, 2]])
        x, P = env.kalman.x.copy(), env.kalman.P.copy()
        np.testing.assert_array_equal(env._obs(), obs)
        np.testing.assert_array_equal(env.kalman.x, x)
        np.testing.assert_array_equal(env.kalman.P, P)

    def test_zero_noise_bypass(self):
        raw = DisplacementFormationEnv(2, seed=1)
        kf = DisplacementFormationEnv(2, seed=1, cfg=DisplacementFormationConfig(use_kalman=True))
        self.assertIsNone(kf.kalman)
        np.testing.assert_array_equal(raw.reset(seed=2), kf.reset(seed=2))
        for _ in range(10):
            a = np.ones((2, 3, 2)) * 0.1
            np.testing.assert_array_equal(raw.step(a)[0], kf.step(a)[0])


if __name__ == "__main__":
    unittest.main()
