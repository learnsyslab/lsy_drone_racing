"""This file contains types used throughout the repository."""

from typing import NewType, Protocol

import numpy as np
from jax import Array
from numpy.typing import NDArray

ObservationDict = NewType("ObservationDict", dict[str, NDArray[np.floating]])
State = NewType("State", NDArray)

Trajectory = NewType("Trajectory", NDArray[np.floating])  # (H, 6) [x, y, z, vx, vy, vz]

StateCommand = NewType("StateCommand", NDArray[np.floating])  # (16, ) [x, y, z, vx, ..., wz]
AttitudeCommand = NewType(
    "AttitudeCommand", NDArray[np.floating]
)  # (4, ) [thrust, roll, pitch, yaw]


class SampleFunction(Protocol):
    """Defines the interface for sampling action sequences around a nominal one in MPPI."""

    def __call__(self, key: Array, U_nom: Array) -> Array:
        """Sample action sequences around the nominal sequence.

        Args:
            key: JAX PRNG key.
            U_nom: Nominal action sequence with shape (H, 4).

        Returns:
            The sampled action sequences with shape (N, H, 4), within the input limits. N is fixed
            by the sampler, as it sets the shapes of the jitted update.
        """


class CostFunction(Protocol):
    """Defines the interface for a cost function used in MPPI."""

    def __call__(self, X: Array, U: Array) -> Array:
        """Cost of one rollout.

        Args:
            X: State trajectory with shape (H + 1, 13).
            U: Action sequence with shape (H, 4).

        Returns:
            The scalar cost.
        """


class RolloutFunction(Protocol):
    """Defines the interface for rolling out an action sequence."""

    def __call__(self, x0: Array, U: Array) -> Array:
        """Rollout action sequence from an initial state.

        Args:
            x0: Initial state (13, )
            U: Action sequence with shape (H, 4)

        Returns:
            X: The states sequence resulting from applying the action sequence from x0 (H + 1, 13).
        """
