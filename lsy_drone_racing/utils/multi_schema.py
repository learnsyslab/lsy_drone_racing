"""Schema and defaults for multi-drone race configs (``MultiDroneRacing-v0``).

Fields shared by the multi-drone levels, including the standard track and the two racers, have
their defaults here, so a level file only states what makes it different. Disturbances and
randomizations are switched on per target with ``true``, which selects the standard spec in ``Env``.
"""

from __future__ import annotations

from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    Field,
    NonNegativeFloat,
    PositiveInt,
    field_validator,
    model_validator,
)
from pydantic import ConfigDict as ModelConfig

Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]
ControlMode = Literal["state", "attitude"]
DisturbanceTarget = Literal["action", "dynamics"]
RandomizationTarget = Literal[
    "drone_pos", "drone_rpy", "drone_mass", "drone_inertia", "gate_pos", "gate_rpy", "obstacle_pos"
]


class _Strict(BaseModel):
    model_config = ModelConfig(extra="forbid")


class Controller(BaseModel):
    """Controller of one drone. Controllers may read additional keys of their own."""

    model_config = ModelConfig(extra="allow")

    file: str


class DeployDrone(_Strict):
    """A real drone used during deployment."""

    id: int
    channel: int
    drone: str


class Deploy(_Strict):
    """Settings only relevant for deployment."""

    check_race_track: bool
    check_drone_start_pos: bool
    real_track_objects: bool
    connection: Literal["radio", "udp"]
    drones: list[DeployDrone] = Field(min_length=1)


class CamConfig(_Strict):
    """World-view camera, used when ``sim.camera == -1``."""

    distance: float = 5.0
    azimuth: float = 180.0
    elevation: float = -25.0
    lookat: Vec3 = [0.0, 0.0, 0.0]


class Sim(_Strict):
    """Simulation settings."""

    dynamics: str = Field(
        default="first_principles",
        description="first_principles, so_rpy, so_rpy_rotor or so_rpy_rotor_drag.",
    )
    drone: str = Field(default="cf21B_500", description="Drone model; the course uses cf21B_500.")
    freq: PositiveInt = Field(default=500, description="Simulation frequency in Hz.")
    attitude_freq: PositiveInt = Field(
        default=500, description="Onboard attitude controller frequency."
    )
    render: bool = Field(default=True, description="Enable or disable the Crazyflow GUI.")
    camera: int | str = Field(
        default=-1, description='Camera id or name such as "fpv_cam:0"; -1 is world.'
    )
    cam_config: list[CamConfig] = [CamConfig()]
    xml_path: str | None = None


class Gate(_Strict):
    """Gate pose. Tall gates are 1.195 m and short gates 0.695 m high at their center."""

    pos: Vec3
    rpy: Vec3


class Obstacle(_Strict):
    """Obstacle position. Obstacles are 1.52 m tall cylinders with a 0.03 m diameter."""

    pos: Vec3


class Drone(_Strict):
    """Drone start state."""

    pos: Vec3
    rpy: Vec3 = [0.0, 0.0, 0.0]
    vel: Vec3 = [0.0, 0.0, 0.0]
    ang_vel: Vec3 = [0.0, 0.0, 0.0]


class SafetyLimits(_Strict):
    """A real run is stopped when a drone leaves these bounds."""

    pos_limit_low: Vec3 = [-2.5, -1.5, -1e-3]
    pos_limit_high: Vec3 = [2.5, 1.5, 2.0]

    @model_validator(mode="after")
    def _check_bounds(self) -> SafetyLimits:
        if any(lo >= hi for lo, hi in zip(self.pos_limit_low, self.pos_limit_high)):
            raise ValueError("pos_limit_low must be smaller than pos_limit_high")
        return self


class Track(_Strict):
    """Race track. The defaults are the standard track with two racers."""

    randomize: bool = Field(
        default=False,
        description="Randomize gate, obstacle and drone x, y and yaw within the limits.",
    )
    gate_order: list[int] = Field(
        default=[1, 2, 3, 4],
        min_length=1,
        description="Signed one-based gate numbers; -1 passes the first gate in reverse.",
    )
    gates: list[Gate] = [
        Gate(pos=[0.5, 0.25, 0.7], rpy=[0.0, 0.0, -0.78]),
        Gate(pos=[1.05, 0.75, 1.2], rpy=[0.0, 0.0, 2.35]),
        Gate(pos=[-1.0, -0.25, 0.7], rpy=[0.0, 0.0, 3.14]),
        Gate(pos=[0.0, -0.75, 1.2], rpy=[0.0, 0.0, 0.0]),
    ]
    obstacles: list[Obstacle] = [
        Obstacle(pos=[0.0, 0.75, 1.55]),
        Obstacle(pos=[1.0, 0.25, 1.55]),
        Obstacle(pos=[-1.5, -0.25, 1.55]),
        Obstacle(pos=[-0.5, -0.75, 1.55]),
    ]
    drones: list[Drone] = Field(
        default=[Drone(pos=[-1.5, 0.55, 0.01]), Drone(pos=[-1.5, 0.95, 0.01])], min_length=1
    )
    safety_limits: SafetyLimits = SafetyLimits()

    @model_validator(mode="after")
    def _check_gate_order(self) -> Track:
        if any(gate == 0 or abs(gate) > len(self.gates) for gate in self.gate_order):
            raise ValueError(f"gate_order entries must be nonzero and at most {len(self.gates)}")
        unused = set(range(1, len(self.gates) + 1)) - {abs(gate) for gate in self.gate_order}
        if unused:
            raise ValueError(f"gate_order must pass every gate, missing {sorted(unused)}")
        return self


class RngSpec(_Strict):
    """A ``jax.random`` function, scaled and offset."""

    fn: str
    scale: float | list[float] | None = None
    offset: float | list[float] | None = None
    kwargs: dict[str, Any] | None = None


def _uniform(minval: float | list[float], maxval: float | list[float]) -> RngSpec:
    return RngSpec(fn="uniform", kwargs={"minval": minval, "maxval": maxval})


def _expand(
    switches: dict[str, RngSpec | bool] | None, standard: dict[str, RngSpec]
) -> dict[str, RngSpec] | None:
    """Replace ``true`` with the standard spec and drop disabled targets."""
    if switches is None:
        return None
    expanded = {}
    for target, spec in switches.items():
        if spec is False:
            continue
        if spec is True:
            spec = standard[target].model_copy(deep=True)
        expanded[target] = spec
    return expanded


class DroneEnvKwargs(_Strict):
    """Environment settings of one drone."""

    freq: PositiveInt
    sensor_range: NonNegativeFloat = Field(
        default=0.7, description="Distance at which gates and obstacles report their true pose."
    )
    control_mode: ControlMode


class Env(_Strict):
    """Multi-drone environment."""

    id: Literal["MultiDroneRacing-v0"]
    seed: int = Field(default=-1, description="-1 for a random seed.")
    kwargs: list[DroneEnvKwargs] = Field(min_length=1)
    track: Track = Track()
    disturbances: dict[DisturbanceTarget, RngSpec | bool] | None = Field(
        default=None, description="`true` uses the standard spec; a target left out is disabled."
    )
    randomizations: dict[RandomizationTarget, RngSpec | bool] | None = Field(
        default=None, description="`true` uses the standard spec; a target left out is disabled."
    )

    STANDARD_DISTURBANCES: ClassVar[dict[str, RngSpec]] = {
        "action": RngSpec(fn="normal", scale=0.001),
        "dynamics": _uniform([-0.02, -0.02, -0.02], [0.02, 0.02, 0.02]),
    }
    STANDARD_RANDOMIZATIONS: ClassVar[dict[str, RngSpec]] = {
        "drone_pos": _uniform([-0.02, -0.02, 0.0], [0.02, 0.02, 0.02]),
        "drone_rpy": _uniform([-0.1, -0.1, -0.1], [0.1, 0.1, 0.1]),
        "drone_mass": _uniform(-0.002, 0.002),
        "drone_inertia": _uniform(
            [-0.000001, -0.000001, -0.000001], [0.000001, 0.000001, 0.000001]
        ),
        "gate_pos": _uniform([-0.02, -0.02, -0.01], [0.02, 0.02, 0.01]),
        "gate_rpy": _uniform([-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]),
        "obstacle_pos": _uniform([-0.02, -0.02, -0.01], [0.02, 0.02, 0.01]),
    }

    @field_validator("disturbances")
    @classmethod
    def _expand_disturbances(cls, value: dict | None) -> dict | None:
        return _expand(value, cls.STANDARD_DISTURBANCES)

    @field_validator("randomizations")
    @classmethod
    def _expand_randomizations(cls, value: dict | None) -> dict | None:
        return _expand(value, cls.STANDARD_RANDOMIZATIONS)


class MultiRaceConfig(_Strict):
    """Multi-drone race configuration with one controller, env entry and drone per racer."""

    controller: list[Controller]
    deploy: Deploy
    sim: Sim = Sim()
    env: Env

    @model_validator(mode="after")
    def _check_drone_count(self) -> MultiRaceConfig:
        counts = {
            "controller": len(self.controller),
            "env.kwargs": len(self.env.kwargs),
            "env.track.drones": len(self.env.track.drones),
            "deploy.drones": len(self.deploy.drones),
        }
        if len(set(counts.values())) != 1:
            raise ValueError(f"Drone counts must match: {counts}")
        return self
