"""RL brake policy that stops the drone after the race and holds hover.

The real environment hands the drone to this policy when a deployment ends (track finished, outside
of the boundary or controller finished), before the high-level commander returns it to the start.

`BrakeController` loads the actor weights and runs the actor with JAX on the CPU.

Training setup:
    Simulation: Crazyflow, first_principles dynamics, cf21B_500, 500 Hz physics.

    Action (3, in [-1, 1]): roll and pitch commands scaled by MAX_TILT_CMD, collective thrust mapped
    linearly onto [4 * thrust_min, 4 * thrust_max] of the drone parameters. Yaw is held at its value
    at takeover. Sent as an attitude command at 50 Hz.

    Observation (26), in the frame rotated by the current yaw:
        0:3    linear velocity
        3:12   rotation matrix, row-major
        12:15  body angular velocity (not rotated)
        15     height z
        16:19  position relative to the takeover point
        19     d_max, largest horizontal distance from the takeover point so far
        20:23  last action
        23:26  action before that
    At takeover both action slots hold [0, 0, normalized hover thrust].

    Reward per step:
        -0.5  * tanh(|v| / 0.3)                speed
        -10   * (d_max - previous d_max)       braking distance
        -2    * max(0.35 - z, 0)               flying low
        -0.1  * (1 - cos(tilt))                tilt
        -0.02 * |angular velocity|             rotation
        -0.05 * |action - previous action|^2   smoothness
    Failure (z < 0.15 m, z > 2.0 m or tilt > 90 deg) ends the episode with -100 instead of the step
    reward; -300 in a second run fine-tuned from the first.
    Episodes last 3 s; the time limit is bootstrapped.

    Takeover states: speed 0.5-7 m/s in any horizontal direction, velocity elevation +-0.3 rad,
    height 0.4-1.5 m, roll/pitch +-0.6 rad, any yaw, angular velocity up to 3 rad/s per axis.
    Domain randomization, per episode: mass +-5 g, thrust gain +-15% (thrust clipped after), 0-1
    step action delay (observation and smoothness use the undelayed action). Gaussian observation
    noise std 0.005 m / 0.03 m/s. World-frame disturbance force uniform in +-0.1 N per axis,
    resampled every physics step.
    Observations and rewards are not normalized.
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


class BrakeController:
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
        w = np.load(Path(__file__).parent / "brake_controller_weights.npz")
        # Weights committed to the CPU make the policy run there
        device = jax.devices("cpu")[0]
        self.layers = jax.device_put([(w[f"W{i}"], w[f"b{i}"]) for i in range(3)], device)
        self.thrust_min = float(drone_params["thrust_min"]) * 4
        self.thrust_max = float(drone_params["thrust_max"]) * 4
        hover = float(drone_params["mass"]) * 9.81
        self.hover_act = 2 * (hover - self.thrust_min) / (self.thrust_max - self.thrust_min) - 1
        self.yaw0 = 0.0
        self.p0 = np.zeros(3)
        self.d_max = 0.0
        self.act1 = self.act2 = np.array([0.0, 0.0, self.hover_act])
        # Compile now
        obs = {
            "pos": np.zeros(3),
            "quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "vel": np.zeros(3),
            "ang_vel": np.zeros(3),
        }
        jax.block_until_ready(
            self.policy(self.layers, obs, self.p0, self.d_max, self.act1, self.act2)
        )

    def reset(self, obs: dict[str, NDArray]) -> None:
        """Latch the takeover point and heading and clear the action history."""
        rot = R.from_quat(obs["quat"]).as_matrix()
        self.yaw0 = float(np.arctan2(rot[1, 0], rot[0, 0]))
        self.p0 = obs["pos"].copy()
        self.d_max = 0.0
        self.act1 = self.act2 = np.array([0.0, 0.0, self.hover_act])

    def compute_control(self, obs: dict[str, NDArray]) -> tuple[NDArray, float]:
        """Return the attitude command [roll, pitch, yaw] in rad and the collective thrust in N."""
        self.d_max = max(self.d_max, float(np.linalg.norm(obs["pos"][:2] - self.p0[:2])))
        act = np.asarray(self.policy(self.layers, obs, self.p0, self.d_max, self.act1, self.act2))
        self.act2, self.act1 = self.act1, act
        thrust = (act[2] + 1) / 2 * (self.thrust_max - self.thrust_min) + self.thrust_min
        rpy = np.array([act[0] * self.MAX_TILT_CMD, act[1] * self.MAX_TILT_CMD, self.yaw0])
        return rpy, float(thrust)

    @staticmethod
    @jax.jit
    def policy(
        layers: list[tuple[Array, Array]],
        obs: dict[str, Array],
        p0: Array,
        d_max: float,
        act1: Array,
        act2: Array,
    ) -> Array:
        """Compute the action from the drone state and the controller memory."""
        x = BrakeController.actor_obs(obs, p0, d_max, act1, act2)
        return BrakeController.actor(layers, x)

    @staticmethod
    def actor_obs(
        obs: dict[str, Array], p0: Array, d_max: float, act1: Array, act2: Array
    ) -> Array:
        """Assemble the actor observation in the frame rotated by the current yaw."""
        rot = R.from_quat(obs["quat"])
        yaw_inv = R.from_euler("z", rot.as_euler("xyz")[2]).inv()
        return jnp.concatenate(
            [
                yaw_inv.apply(obs["vel"]),
                (yaw_inv * rot).as_matrix().ravel(),
                obs["ang_vel"],
                obs["pos"][2:3],
                yaw_inv.apply(obs["pos"] - p0),
                jnp.array([d_max]),
                act1,
                act2,
            ]
        )

    @staticmethod
    def actor(layers: list[tuple[Array, Array]], x: Array) -> Array:
        """Actor forward pass. Every layer, including the output, is tanh."""
        for W, b in layers:
            x = jnp.tanh(W @ x + b)
        return jnp.clip(x, -1.0, 1.0)

    @classmethod
    def stopped(cls, obs: dict[str, NDArray]) -> bool:
        """Whether the drone is slow, barely rotating and nearly level."""
        cos_tilt = R.from_quat(obs["quat"]).as_matrix()[2, 2]
        return bool(
            np.linalg.norm(obs["vel"]) < cls.STOP_VEL
            and np.linalg.norm(obs["ang_vel"]) < cls.STOP_ANG_VEL
            and cos_tilt > cls.STOP_COS_TILT
        )
