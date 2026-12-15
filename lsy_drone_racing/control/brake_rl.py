"""RL brake policy that stops the drone after the race and holds hover.

The real environment hands the drone to this policy when a deployment ends (track finished, safety
limits left or controller finished), before the high-level commander returns it to the start.

`BrakeRL` loads the actor weights in `brake_rl.npz` and runs the actor with JAX on the CPU. The
actor is compiled when `BrakeRL` is created, so the first command at takeover has no compile delay.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation as R

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray


@jax.jit
def actor(layers: list[tuple[Array, Array]], x: Array) -> Array:
    """Actor forward pass. Every layer, including the output, is tanh."""
    for W, b in layers:
        x = jnp.tanh(W @ x + b)
    return jnp.clip(x, -1.0, 1.0)


class BrakeRL:
    """RL brake policy.

    Call `reset` once at takeover, then `compute_control` at 50 Hz until `stopped` returns True.
    """

    MAX_TILT_CMD = np.pi / 3
    MIN_HEIGHT = 0.10  # Training floor: lower counts as a crash
    STOP_VEL = 0.1
    STOP_ANG_VEL = 1.0
    STOP_COS_TILT = float(np.cos(np.deg2rad(5.0)))

    def __init__(self, drone_params: dict):
        """Load the actor weights.

        Args:
            drone_params: Crazyflow drone parameters (needs mass, thrust_min, thrust_max).
        """
        w = np.load(Path(__file__).parent / "brake_rl.npz")
        # Weights committed to the CPU make the actor run there, even if JAX defaults to a GPU
        self.device = jax.devices("cpu")[0]
        self.layers = jax.device_put([(w[f"W{i}"], w[f"b{i}"]) for i in range(3)], self.device)
        self.thrust_min = float(drone_params["thrust_min"]) * 4
        self.thrust_max = float(drone_params["thrust_max"]) * 4
        hover = float(drone_params["mass"]) * 9.81
        self.hover_act = 2 * (hover - self.thrust_min) / (self.thrust_max - self.thrust_min) - 1
        self.yaw0 = 0.0
        self.p0 = np.zeros(3)
        self.d_max = 0.0
        self.act1 = self.act2 = np.array([0.0, 0.0, self.hover_act])
        # Compile now: at takeover the drone may still be flying fast
        jax.block_until_ready(actor(self.layers, np.zeros(self.layers[0][0].shape[1])))

    def reset(self, obs: dict[str, NDArray]) -> None:
        """Latch the takeover point and heading and clear the action history."""
        rot = R.from_quat(obs["quat"]).as_matrix()
        self.yaw0 = float(np.arctan2(rot[1, 0], rot[0, 0]))
        self.p0 = np.asarray(obs["pos"], dtype=np.float64).copy()
        self.d_max = 0.0
        self.act1 = self.act2 = np.array([0.0, 0.0, self.hover_act])

    def compute_control(self, obs: dict[str, NDArray]) -> tuple[NDArray, float]:
        """Return the attitude command [roll, pitch, yaw] in rad and the collective thrust in N."""
        pos = np.asarray(obs["pos"], dtype=np.float64)
        rot = R.from_quat(obs["quat"]).as_matrix()
        self.d_max = max(self.d_max, float(np.linalg.norm(pos[:2] - self.p0[:2])))
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        rz_t = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        x = np.concatenate(
            [
                rz_t @ np.asarray(obs["vel"], dtype=np.float64),
                (rz_t @ rot).ravel(),
                np.asarray(obs["ang_vel"], dtype=np.float64),
                pos[2:3],
                rz_t @ (pos - self.p0),
                [self.d_max],
                self.act1,
                self.act2,
            ]
        )
        act = np.asarray(actor(self.layers, x), dtype=np.float64)
        self.act2, self.act1 = self.act1, act
        thrust = (act[2] + 1) / 2 * (self.thrust_max - self.thrust_min) + self.thrust_min
        rpy = np.array([act[0] * self.MAX_TILT_CMD, act[1] * self.MAX_TILT_CMD, self.yaw0])
        return rpy, float(thrust)

    @classmethod
    def stopped(cls, obs: dict[str, NDArray]) -> bool:
        """Whether the drone is slow, barely rotating and nearly level."""
        cos_tilt = R.from_quat(obs["quat"]).as_matrix()[2, 2]
        return bool(
            np.linalg.norm(obs["vel"]) < cls.STOP_VEL
            and np.linalg.norm(obs["ang_vel"]) < cls.STOP_ANG_VEL
            and cos_tilt > cls.STOP_COS_TILT
        )
