"""Batched linear Kalman filter for noisy 2-D relative positions.

One independent filter per (environment, receiving robot, neighbour).
For each spatial axis the state is [relative position, relative velocity].
Only the noisy relative-position measurement is used; velocity is inferred.
"""
import numpy as np


class RelativePositionKalman:
    def __init__(self, num_envs, num_agents, num_neighbours, dt,
                 measurement_std, accel_std=2.0, init_vel_std=1.0):
        if not np.isfinite([dt, measurement_std, accel_std, init_vel_std]).all():
            raise ValueError("Kalman parameters must be finite")
        if dt <= 0 or measurement_std <= 0 or accel_std < 0 or init_vel_std <= 0:
            raise ValueError("dt, measurement_std and init_vel_std must be positive; accel_std >= 0")

        self.F = np.array([[1.0, dt], [0.0, 1.0]])
        self.H = np.array([1.0, 0.0])
        G = np.array([0.5 * dt**2, dt])
        self.Q = accel_std**2 * np.outer(G, G)
        self.R = measurement_std**2
        self.P0 = np.diag([self.R, init_vel_std**2])

        # x[..., axis, state]; axes = x/y, state = position/velocity.
        # Both axes have the same covariance, so store just one 2x2 P per link.
        shape = (num_envs, num_agents, num_neighbours)
        self.x = np.zeros((*shape, 2, 2))
        self.P = np.zeros((*shape, 2, 2))

    def reset(self, idx, measurement):
        """Initialise selected environments from their first noisy readings."""
        self.x[idx] = 0.0
        self.x[idx, ..., 0] = measurement
        self.P[idx] = self.P0

    def update(self, measurement):
        """Advance every environment by one dt, then assimilate one new reading."""
        # Prediction
        self.x = self.x @ self.F.T
        self.P = self.F @ self.P @ self.F.T + self.Q

        # Correction (scalar measurement for each spatial axis)
        innovation = measurement - self.x[..., 0]
        K = self.P[..., :, 0] / (self.P[..., 0, 0] + self.R)[..., None]
        self.x += innovation[..., None] * K[..., None, :]

        # Joseph covariance update keeps the covariance numerically stable.
        A = np.eye(2) - K[..., :, None] * self.H
        self.P = A @ self.P @ np.swapaxes(A, -1, -2) + self.R * (
            K[..., :, None] * K[..., None, :]
        )
        return self.position

    @property
    def position(self):
        """Filtered relative position, shape (B, N, neighbours, 2)."""
        return self.x[..., 0]
