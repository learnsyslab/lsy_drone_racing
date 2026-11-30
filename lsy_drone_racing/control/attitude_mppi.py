"""Sampling-based MPC (MPPI) for drone racing using the collective thrust and attitude interface.

The controller plans over the fitted second-order `so_rpy_rotor_drag` dynamics model, i.e. `so_rpy`
with a first-order lag on the collective thrust and a linear body-frame drag. At each step it
samples perturbed control sequences around a nominal sequence, simulates them in parallel, and
updates the nominal sequence with a cost-weighted average of the perturbations.

State and input conventions follow `attitude_mpc.py`, with the thrust state appended:

    x = [pos(3), rpy(3), vel(3), drpy(3), thrust(1)]  (thrust is the lagged collective thrust in N)
    u = [roll, pitch, yaw, thrust]  (thrust is the commanded total collective thrust in N)
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from crazyflow.dynamics.utils.rotation import ang_vel2rpy_rates
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.mid_level.path_tracker import PathTracker
from lsy_drone_racing.control.mppi.cost import trajectory_cost
from lsy_drone_racing.control.mppi.dynamics import action_limits, discretize, hover_thrust, rollout
from lsy_drone_racing.control.mppi.sampling import gaussian_samples
from lsy_drone_racing.control.mppi.update import mppi_update
from lsy_drone_racing.control.mppi.visualization import RolloutPreview, Visualizer, rollout_preview
from lsy_drone_racing.control.planner.high_level_planner import SplinePlanner
from lsy_drone_racing.control.utils.utils import drone_collision_radius, gate_geometry

if TYPE_CHECKING:
    from crazyflow import Sim
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.utils.types import ObservationDict, SampleFunction


class StepInfo(NamedTuple):
    """What `mppi_step` returns besides the action sequence, for logging and visualization.

    Only small values: everything returned is copied off the device every step, so the full
    rollouts stay inside the jitted step.
    """

    ess: Array  # effective sample size of the update
    lam: Array  # softmin temperature chosen for the update
    preview: RolloutPreview | None  # rollouts to draw, None when not rendering


COST_CONSTANTS = {
    "deviation_tolerance": 0.13,  # Tolerance in meters for a deviation from the reference
    "contouring_tolerance": 0.13,  # Tolerance in meters for the distance to the path
    "velocity_tolerance": 0.5,  # Tolerance in m/s for flying faster than the reference speed
    "smoothness_tolerance": 0.3,  # Tolerance for control smoothness in multiples of sigma
    # Largest distance in meters from a gate's center at which crossing its plane counts as a
    # miss; further away the plane is crossed elsewhere on the track, not at the gate
    "gate_miss_radius": 1.0,
    # Window of the reference path in which a rollout's progress is measured, around the drone's
    # progress. Its ends are given in multiples of the reach, the distance a rollout covers at
    # progress_max_speed over the horizon; the window is sampled every progress_ds meters
    "progress_behind": 0.1,
    "progress_ahead": 1.0,
    "progress_ds": 0.05,
    # Progress is tracked state by state along a rollout, so that it cannot jump to a later part
    # of the path that passes close by: from one state to the next it may advance by at most
    # progress_max_speed * dt and go back by at most progress_back meters
    "progress_max_speed": 10.0,
    "progress_back": 0.1,
    "obstacle_radius": 0.2,  # Radius in meters of the penalty tube around an obstacle
}

COST_WEIGHTS = {
    "progress_weight": 30.0,  # Reward per meter of progress along the path, see `progress_cost`
    "contouring_weight": 0.4,  # Weight for the distance to the path, see `contouring_cost`
    "smoothness_weight": 0.01,  # Weight for control smoothness
    "gate_weight": 1.0,  # Weight for states inside a gate's frame
    "gate_miss_weight": 300.0,  # Weight for missing the next gate, see `gate_miss_cost`
    "obstacle_weight": 100.0,  # Weight for coming close to an obstacle
}

DEFAULT_PARAMS = {
    "horizon": 30,  # planning steps, 0.6 s at 50 Hz
    "n_samples": 1024,  # sampled control sequences per step
    "sigma": [0.9, 0.9, 0.0, 0.3],  # noise std: roll, pitch, yaw (rad), thrust (N)
    "target_ess": 0.05,  # fraction of samples that should effectively contribute to the update
    "rng_seed": 0,  # seed of the sampling noise
    # Time constant in seconds of an exponential discount of the running costs, 0 for none. The
    # spread of the rollouts grows with time, so undiscounted far-future costs dominate the cost
    # differences between samples and drown the near-term terms that decide the next gate
    "discount_tau": 0.3,
    # Disturbance estimate: low-pass filter of the gap between the observed and the predicted
    # velocity change, fed to the rollouts as a constant acceleration
    "dist_alpha": 0.05,  # filter gain per control step in (0, 1], 0 disables the estimate
    "dist_max": 3.0,  # limit of the estimate per axis in m/s^2
    # mask of the estimated axes (x, y, z); x and y add noise without a measurable bias
    "dist_axes": [0.0, 0.0, 1.0],
}


def mppi_step(
    key: Array,
    x0: Array,
    U_nom: Array,
    u_prev: Array,
    gates: Array,
    target_gate: Array,
    path_window: Array,
    obstacles_pos: Array,
    dist_acc: Array,
    *,
    sample_fn: SampleFunction,
    params: dict,
    grid: dict,
    cc: dict,
    cw: dict,
    sigma: Array,
    target_ess: float,
    render: bool,
) -> tuple[Array, StepInfo]:
    """One MPPI step of the controller, jitted as a whole in `AttitudeMPPI.__init__`.

    Binds the step's data into the cost and the rollout, runs the generic `mppi_update`, and, when
    rendering, selects the rollouts to draw. The arguments before `*` change every step. Those
    after it are fixed for the controller's lifetime and bound with `functools.partial` before
    jitting, so they are compile-time constants: changing one requires a new jitted step.

    Args:
        key: JAX PRNG key for the sampling noise.
        x0: Current state [pos, rpy, vel, drpy, thrust] with shape (13,).
        U_nom: Nominal action sequence, shifted from the last step, with shape (H, 4).
        u_prev: Last applied action with shape (4,), for the smoothness cost.
        gates: Position and normal of every gate with shape (n_gates, 6).
        target_gate: The next gate of the race with shape (7,), see `gate_miss_cost`.
        path_window: The reference path around the drone's progress with shape (P, 4).
        obstacles_pos: Obstacle positions with shape (n_obstacles, 3).
        dist_acc: Estimated disturbance acceleration with shape (3,), or None.
        sample_fn: Sampler of the action sequences, see `SampleFunction`.
        params: Drone parameters of the prediction model.
        grid: Time grid of the horizon: `dts`, `w` and `disc`, see `discretize`.
        cc: Cost constants, see `COST_CONSTANTS`.
        cw: Cost weights, see `COST_WEIGHTS`.
        sigma: Per-channel noise standard deviation with shape (4,), for the smoothness cost.
        target_ess: Desired effective sample size as a fraction of the number of samples.
        render: Whether to select the rollouts to draw (static).

    Returns:
        - U_new: The updated nominal action sequence with shape (H, 4).
        - info: ESS, temperature and, when rendering, the preview, see `StepInfo`.
    """
    cost_fn = partial(
        trajectory_cost,
        u_prev=u_prev,
        gates=gates,
        target_gate=target_gate,
        path_window=path_window,
        obstacles_pos=obstacles_pos,
        sigma=sigma,
        cc=cc,
        cw=cw,
        w=grid["w"],
    )
    rollout_fn = partial(
        rollout, params=params, dts=grid["dts"], disc=grid["disc"], dist_acc=dist_acc
    )

    U_new, info = mppi_update(
        key=key,
        x0=x0,
        U_nom=U_nom,
        sample_fn=sample_fn,
        cost_fn=cost_fn,
        rollout_fn=rollout_fn,
        target_ess=target_ess,
    )
    preview = rollout_preview(info, rollout_fn(x0, U_new)[..., :3]) if render else None
    return U_new, StepInfo(ess=info.ess, lam=info.lam, preview=preview)


class AttitudeMPPI(Controller):
    """Sampling-based MPC using the collective thrust and attitude interface."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the controller.

        Args:
            obs: The initial observation of the environment's state.
            info: Additional environment information from the reset.
            config: The race configuration.
        """
        super().__init__(obs, info, config)
        # Tunables, overridable through `config.controller.mppi` (used by the benchmark harness)
        overrides = dict(config.controller.get("mppi", {}))
        p = {**DEFAULT_PARAMS, **{k: v for k, v in overrides.items() if k in DEFAULT_PARAMS}}
        unknown = set(overrides) - set(DEFAULT_PARAMS) - {"cost_constants", "cost_weights"}
        if unknown:
            raise ValueError(f"Unknown MPPI parameters: {sorted(unknown)}")
        self._p = p
        gate = gate_geometry()
        geometry = {
            "gate_inner": gate.inner,
            "gate_outer": gate.outer,
            "gate_half_depth": gate.half_depth,
            "drone_radius": drone_collision_radius(config.sim.drone),
        }
        self._cc = {**COST_CONSTANTS, **geometry, **dict(overrides.get("cost_constants", {}))}
        self._cw = {**COST_WEIGHTS, **dict(overrides.get("cost_weights", {}))}

        self._freq = config.env.freq
        self._dt = 1 / self._freq
        self._horizon = int(p["horizon"])  # number of planning steps

        self._n_samples = int(p["n_samples"])  # sampled control sequences per step
        self._sigma = jnp.asarray(p["sigma"], dtype=jnp.float32)  # noise std: r, p, y, thrust
        # fraction of samples that should effectively contribute to the update
        self._target_ess = float(p["target_ess"])

        self._cc["progress_max_step"] = self._cc["progress_max_speed"] * self._dt
        self._dts = np.full(self._horizon, self._dt, dtype=np.float32)

        # Running costs further ahead weigh less, see `discount_tau`
        w = np.ones(self._horizon + 1)
        if p["discount_tau"] > 0:
            w = np.exp(-self._dt * np.arange(self._horizon + 1) / p["discount_tau"])

        self._grid = {
            "dts": jnp.asarray(self._dts),
            "w": jnp.asarray(w, dtype=jnp.float32),
            "disc": None,  # set below, once the drone parameters are loaded
        }

        self._params = load_params(Dynamics.so_rpy_rotor_drag, config.sim.drone)
        self._grid["disc"] = discretize(self._params, self._dts)
        self._grid = jax.device_put(self._grid)

        self._U_hover = jnp.tile(
            jnp.array([0.0, 0.0, 0.0, hover_thrust(self._params)]), (self._horizon, 1)
        )

        # The path from the high level planner and the drone's progress on it; the path window
        # around the progress reaches as far as a rollout can get at progress_max_speed
        self._tracker = PathTracker(
            SplinePlanner(obs, config),
            window_speed=self._cc["progress_max_speed"],
            window_behind=self._cc["progress_behind"],
            window_ahead=self._cc["progress_ahead"],
            window_ds=self._cc["progress_ds"],
        )

        self._visualizer = Visualizer(config.sim, gate, self._cc["obstacle_radius"], self._tracker)

        # Disturbance estimate and the one-step prediction it is updated from
        self._dist_alpha = float(p["dist_alpha"])
        self._dist_max = float(p["dist_max"])
        self._dist_axes = np.asarray(p["dist_axes"], dtype=np.float32)
        self._dist = np.zeros(3, dtype=np.float32)
        self._vel_pred = None  # velocity predicted for the next observation
        # The ground holds the drone before takeoff, which the model does not know about, so the
        # estimate is only updated once the drone is airborne
        self._z_takeoff = float(obs["pos"][2]) + 0.05

        # TODO(check)
        # def predict_vel(x: Array, u: Array, dist_acc: Array) -> Array:
        #    disc0 = jax.tree.map(lambda a: a[0], self._grid["disc"])
        #    return dynamics_step(x, u, self._params, self._grid["dts"][0], disc0, dist_acc)[6:9]

        # self._predict_vel = jax.jit(predict_vel)
        lo, hi = action_limits(self._params)
        self._sample_fn = partial(
            gaussian_samples,
            sigma=self._sigma,
            n_samples=self._n_samples,
            lo=lo,
            hi=hi,
            U_hover=self._U_hover,
        )
        self._step = jax.jit(
            partial(
                mppi_step,
                sample_fn=self._sample_fn,
                params=self._params,
                grid=self._grid,
                cc=self._cc,
                cw=self._cw,
                sigma=self._sigma,
                target_ess=self._target_ess,
                render=config.sim.render,
            )
        )

        self._key = jax.random.key(int(p["rng_seed"]))
        # Warm start: hold hover thrust with level attitude
        self._U_nom = self._U_hover
        self._u_prev = self._U_nom[0]
        # The thrust is not observed, so it is estimated by passing the commands through the lag
        self._thrust = 0.0
        self.thrust_dyn_coef = float(self._params["thrust_dyn_coef"])

        self._finished = False

        # DEBUGGING INFO
        self._ess = float("nan")
        self._step_ms = []  # wall time of every MPPI update, for benchmarking
        self._lam = float("nan")  # softmin temperature, adapted every step to reach the target ESS

        # Initialize tracking
        self._tracker.update(obs, self._horizon, self._dt)

        # Warm-up call so the jit compilation happens here and not in the first control step
        jax.block_until_ready(self._run_step(self._key, obs))

    def compute_control(
        self, obs: ObservationDict, info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute the next roll, pitch, yaw and collective thrust command.

        Args:
            obs: The current observation of the environment.
            info: Optional additional information as a dictionary.

        Returns:
            The command [roll, pitch, yaw, thrust] as a numpy array.
        """
        self._tracker.update(obs, self._horizon, self._dt)
        if self._tracker.progress >= self._tracker.reference.length:
            self._finished = True

        # TODO(check) Correct the disturbance estimate with the error of the last step's prediction
        self._update_disturbance(obs)

        # Fresh noise every step: split the key, keep one half and use the other
        self._key, subkey = jax.random.split(self._key)
        U_new, step_info = jax.block_until_ready(self._run_step(subkey, obs))

        self._u_prev = U_new[0]
        self._U_nom = jnp.vstack((U_new[1:], U_new[-1:]))
        action = np.asarray(U_new[0], dtype=np.float32)

        self._thrust += self.thrust_dyn_coef * (action[3] - self._thrust) * self._dt

        self._visualizer.update(obs, step_info.preview)

        """ debugging info
        t_start = time.perf_counter() TODO relocate to start
        self._step_ms.append(1e3 * (time.perf_counter() - t_start))
        self._ess = float(ess)
        self._lam = float(lam)
        """
        """
        TODO(check)
        x_now = self._state(obs)
        if self._dist_alpha > 0:
            # Prediction that the next step's `_update_disturbance` compares with the observation
            self._vel_pred = np.asarray(
                self._predict_vel(x_now, jnp.asarray(action), jnp.asarray(self._dist))
            )
        """
        return action

    def _update_disturbance(self, obs: ObservationDict):
        """Low-pass filter the velocity prediction error into a constant disturbance acceleration.

        This is the only correction of the nominal model (see `mppi/dynamics.py`). It absorbs
        constant or slowly drifting errors along the estimated axes: a mass other than nominal,
        a thrust offset between the model and the simulator or drone, battery sag. Zero-mean noise
        averages out, and errors of the attitude response are not captured.

        The loop over two control steps:
        1. The end of `compute_control` predicts the velocity at the next observation from the
           applied action, with the current estimate (`_vel_pred`).
        2. Here, at the start of the next step, the observed velocity is compared with it.

        The prediction already contains the current estimate, so its error is the part of the
        disturbance that is not yet explained: `d += alpha * (v_obs - v_pred) / dt`.
        """
        if self._dist_alpha <= 0 or self._vel_pred is None or obs["pos"][2] < self._z_takeoff:
            return
        residual = (np.asarray(obs["vel"]) - self._vel_pred) / self._dt
        self._dist = self._dist + self._dist_alpha * self._dist_axes * residual
        self._dist = np.clip(self._dist, -self._dist_max, self._dist_max).astype(np.float32)

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: ObservationDict,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Increment the tick counter.

        Returns:
            True if the controller is finished, False otherwise.
        """
        # `or`, not `|`: `|` binds tighter than `==` and compared `finished | n_passed` to the count
        return self._finished or int(obs["n_gates_passed"]) == len(obs["gate_sequence"])

    def render_callback(self, sim: Sim):
        """Draw the path and its window, the sampled rollouts by weight and the mean action path.

        Items that no longer fit into the viewer's scene are skipped, the rollouts first.
        """
        self._visualizer.draw(sim)

    def episode_callback(self):
        """Reset the internal state."""
        self._finished = False
        self._U_nom = self._U_hover
        self._u_prev = self._U_nom[0]
        self._thrust = 0.0
        self._dist = np.zeros(3, dtype=np.float32)
        self._vel_pred = None

    def _run_step(self, key: Array, obs: ObservationDict) -> tuple[Array, StepInfo]:
        """Wrapper for calling jitted step from new observations."""
        return self._step(
            key=key,
            x0=self._state(obs),
            U_nom=self._U_nom,
            u_prev=self._u_prev,
            gates=self._get_gates_pos_and_normal(obs),
            target_gate=self._target_gate(obs),
            path_window=jnp.asarray(self._tracker.path_window(), dtype=jnp.float32),
            obstacles_pos=jnp.asarray(obs["obstacles_pos"], dtype=jnp.float32),
            dist_acc=jnp.asarray(self._dist) if self._dist_alpha > 0 else None,
        )

    def _state(self, obs: ObservationDict) -> Array:
        """Convert an observation to the planning state [pos, rpy, vel, drpy, thrust]."""
        rpy = R.from_quat(obs["quat"]).as_euler("xyz")
        # The model uses roll/pitch/yaw rates, the observation gives the body angular velocity
        drpy = ang_vel2rpy_rates(obs["quat"], obs["ang_vel"])
        return jnp.asarray(
            np.concatenate((obs["pos"], rpy, obs["vel"], drpy, [self._thrust])), dtype=jnp.float32
        )

    def _get_gates_pos_and_normal(self, obs: ObservationDict) -> Array:
        """Return the position and the normal vector of every gate with shape (n_gates, 6)."""
        # The gate normal is the gate's local x-axis in the world frame
        gates_normal = R.from_quat(obs["gates_quat"]).apply([1, 0, 0])
        return jnp.hstack([obs["gates_pos"], gates_normal])

    def _target_gate(self, obs: ObservationDict) -> Array:
        """Position, normal in the passing direction and validity flag of the next gate, (7,)."""
        n_passed = int(obs["n_gates_passed"])
        if not 0 <= n_passed < len(obs["gate_sequence"]):
            return jnp.zeros(7)  # race finished: no gate to miss
        gate = int(obs["gate_sequence"][n_passed])
        direction = float(obs["gate_sequence_direction"][n_passed])
        normal = direction * R.from_quat(obs["gates_quat"][gate]).apply([1.0, 0.0, 0.0])
        center = jnp.asarray(obs["gates_pos"][gate])
        return jnp.concatenate([center, jnp.asarray(normal), jnp.ones(1)])
