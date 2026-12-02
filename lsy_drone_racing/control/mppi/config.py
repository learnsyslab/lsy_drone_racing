"""Parameters of the MPPI controller: the schema and the loader.

The dataclasses define which parameters exist, their types, defaults and meaning. The values live
in a TOML file. The loader merges, in this order:

1. the defaults of the dataclasses,
2. the controller's TOML file,
3. overrides, e.g. the `[controller.mppi]` section of a race config or a benchmark's settings.

Unknown keys and values of the wrong type raise an error.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import toml
from omegaconf import OmegaConf

if TYPE_CHECKING:
    from collections.abc import Mapping

CONFIG_DIR = Path(__file__).parents[3] / "config" / "controllers"
DEFAULT_CONFIG_FILE = CONFIG_DIR / "attitude_mppi.toml"


@dataclass
class PlannerConfig:
    """Parameters of the reference path and of how the controller follows it.

    Covers the high-level planner that builds the path through the gates and the
    path tracker that follows the drone's progress along it.
    """

    # Progress is tracked state by state along a rollout, so that it cannot jump to a later part
    # of the path that passes close by: from one state to the next it may advance by at most
    # progress_max_speed * dt and go back by at most progress_back meters
    progress_max_speed: float
    # Window of the reference path in which a rollout's progress is measured, around the drone's
    # progress. Its ends are given in multiples of the reach, the distance a rollout covers at
    # progress_max_speed over the horizon; the window is sampled every progress_ds meters
    progress_behind: float
    progress_ahead: float
    progress_ds: float


@dataclass
class CostConfig:
    """Weights and constants of the racing cost."""

    progress_weight: float  # Reward per meter of progress along the path
    contouring_weight: float  # Weight for the distance to the path
    smoothness_weight: float  # Weight for control smoothness cost
    gate_weight: float  # Weight for states inside a gate's frame
    gate_miss_weight: float  # Weight for missing the next gate
    obstacle_weight: float  # Weight for coming close to an obstacle

    # Exponential discount for running costs, 0 for none.
    discount_tau: float

    contouring_tolerance: float  # Tolerance in meters for the distance to the path
    smoothness_tolerance: float  # Tolerance for control smoothness in multiples of sigma
    # Largest distance in meters from a gate's center at which crossing its plane counts as a
    # miss; further away the plane is crossed elsewhere on the track, not at the gate
    gate_miss_radius: float
    obstacle_margin: float
    # Fraction of the largest position offset by which unrevealed obstacles are inflated
    # (1.0 covers every possible position, 0.0 disables the inflation)
    obstacle_inflation: float


@dataclass
class DisturbanceConfig:
    """Online estimate of a constant disturbance acceleration, fed to the rollouts.

    A low-pass filter of the gap between the observed and the predicted velocity change, see
    `AttitudeMPPI._update_disturbance`.
    """

    alpha: float  # Filter gain per control step in (0, 1], 0 disables the estimate
    max: float  # Limit of the estimate per axis in m/s^2
    # Mask of the estimated axes (x, y, z); x and y add noise without a measurable bias
    axes: tuple[float, float, float]


@dataclass
class MPPIConfig:
    """Parameters of the MPPI controller."""

    horizon: int
    n_samples: int
    sigma: tuple[float, float, float, float]
    target_ess: float
    rng_seed: int
    costs: CostConfig
    planner: PlannerConfig
    disturbance: DisturbanceConfig


def load_mppi_config(
    path: Path | str | None = DEFAULT_CONFIG_FILE,
    overrides: Mapping | None = None,
    dotlist: list[str] | None = None,
) -> MPPIConfig:
    """Load the MPPI parameters from a TOML file and apply overrides.

    Args:
        path: The controller's TOML file, None for the dataclass defaults only.
        overrides: Nested overrides with the structure of `MPPIConfig`, e.g. the `[controller.mppi]`
            section of a race config (a `ConfigDict` works too) or a benchmark's settings.
        dotlist: Overrides as `key=value` strings applied last, e.g. `["costs.gate_weight=20"]`.

    Returns:
        The parameters.

    Raises:
        omegaconf.errors.ConfigKeyError: If a key does not exist in `MPPIConfig`.
        omegaconf.errors.ValidationError: If a value cannot be converted to the field's type.
    """
    layers = [OmegaConf.structured(MPPIConfig)]
    if path is not None:
        with open(path) as f:
            layers.append(OmegaConf.create(toml.load(f)))
    if overrides:
        # ml_collections' ConfigDict is not a plain dict, OmegaConf needs one
        overrides = overrides.to_dict() if hasattr(overrides, "to_dict") else dict(overrides)
        layers.append(OmegaConf.create(overrides))
    if dotlist:
        layers.append(OmegaConf.from_dotlist(dotlist))
    return OmegaConf.to_object(OmegaConf.merge(*layers))
