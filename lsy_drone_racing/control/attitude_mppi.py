"""Sampling-based MPC (MPPI) for drone racing using the collective thrust and attitude interface.

The controller plans over the fitted second-order `so_rpy_rotor_drag` dynamics model, i.e. `so_rpy`
with a first-order lag on the collective thrust and a linear body-frame drag. At each step it
samples perturbed action sequences around a nominal sequence, simulates them in parallel, and
updates the nominal sequence with a cost-weighted average of the perturbations. Its parameters are
loaded from a config file and can be overridden per race config.

State and input conventions follow the attitude MPC controller, with the thrust state appended:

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
from lsy_drone_racing.control.mppi.config import MPPIConfig, load_mppi_config
from lsy_drone_racing.control.mppi.cost import CostGeometry, discount_weights, trajectory_cost
from lsy_drone_racing.control.mppi.dynamics import (
    TimeGrid,
    action_limits,
    discretize,
    dynamics_step,
    hover_thrust,
    rollout,
)
from lsy_drone_racing.control.mppi.sampling import gaussian_samples
from lsy_drone_racing.control.mppi.update import mppi_update
from lsy_drone_racing.control.mppi.visualization import RolloutPreview, Visualizer, rollout_preview
from lsy_drone_racing.control.planner.high_level_planner import SplinePlanner
from lsy_drone_racing.control.utils.utils import (
    drone_collision_radius,
    gate_geometry,
    obstacle_position_uncertainty,
    obstacle_radius,
)

if TYPE_CHECKING:
    from crazyflow import Sim
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.utils.types import ObservationDict, SampleFunction


class StepInfo(NamedTuple):
    """What one MPPI step returns besides the action sequence, for logging and visualization.

    Only small values: everything returned is copied off the device every step, so the full
    rollouts stay inside the jitted step.
    """

    ess: Array  # effective sample size of the update
    lam: Array  # softmin temperature chosen for the update
    preview: RolloutPreview | None  # rollouts to draw, None when not rendering


def mppi_step(
    key: Array,
    x0: Array,
    U_nom: Array,
    u_prev: Array,
    gates: Array,
    target_gate: Array,
    path_window: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    dist_acc: Array,
    *,
    sample_fn: SampleFunction,
    params: dict,
    grid: TimeGrid,
    cfg: MPPIConfig,
    cg: CostGeometry,
    max_steps: Array,
    sigma: Array,
    target_ess: float,
    render: bool,
) -> tuple[Array, StepInfo]:
    """One MPPI step of the controller, meant to be jitted as a whole.

    Binds the step's data into the cost and the rollout, runs the MPPI update, and, when rendering,
    selects the rollouts to draw. The arguments before `*` change every step. Those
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
        obstacles_inflation: Largest offset in meters of every obstacle from its observed position
            with shape (n_obstacles,), 0 once its true position is revealed.
        dist_acc: Estimated disturbance acceleration in the world frame with shape (3,), zeros
            when the estimate is disabled.
        sample_fn: Sampler of the action sequences, see `SampleFunction`.
        params: Drone parameters of the prediction model.
        grid: Time grid of the horizon: the step lengths and the model's discretization per step.
        cfg: Parameters of the controller, for the cost and the progress tracking.
        cg: Sizes of the drone, the gates and the obstacles, see `CostGeometry`.
        max_steps: Largest progress in meters of a rollout from one state to the next.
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
        obstacles_inflation=obstacles_inflation,
        sigma=sigma,
        cc=cfg.costs,
        cg=cg,
        w=discount_weights(grid.dts, cfg.costs.discount_tau),
        max_steps=max_steps,
        progress_behind=cfg.planner.progress_behind,
    )
    rollout_fn = partial(rollout, params=params, dts=grid.dts, disc=grid.disc, dist_acc=dist_acc)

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

        cfg = self._cfg = load_mppi_config(overrides=config.controller.get("mppi", {}))
        self._params = load_params(Dynamics.so_rpy_rotor_drag, config.sim.drone)

        self._freq: float = config.env.freq
        self._dt: float = 1.0 / self._freq

        self._key = jax.random.key(cfg.rng_seed)
        # Warm start: hold hover thrust with level attitude
        self._U_hover = jnp.tile(
            jnp.array([0.0, 0.0, 0.0, hover_thrust(self._params)]), (cfg.horizon, 1)
        )
        self._U_nom = self._U_hover
        self._u_prev = self._U_nom[0]
        # The thrust is not observed, so it is estimated by passing the commands through the lag
        self._thrust = 0.0
        self._thrust_dyn_coef = float(self._params["thrust_dyn_coef"])

        self._finished = False

        self._tracker = PathTracker(
            SplinePlanner(obs, config),
            window_speed=cfg.planner.progress_max_speed,
            window_behind=cfg.planner.progress_behind,
            window_ahead=cfg.planner.progress_ahead,
            window_ds=cfg.planner.progress_ds,
        )

        # Largest offset of an obstacle from its nominal position, by which the obstacle cost
        # inflates every obstacle whose true position is not revealed yet
        self._obstacle_uncertainty = obstacle_position_uncertainty(config)

        dts = np.full(cfg.horizon, self._dt, dtype=np.float32)
        self._grid = TimeGrid(dts=jnp.asarray(dts), disc=discretize(self._params, dts))

        drone_radius = drone_collision_radius(config.sim.drone)
        cost_geometry = CostGeometry(
            drone_radius=drone_radius,
            gate=gate_geometry(),
            obstacle_contact=drone_radius + obstacle_radius(),
        )
        sigma = jnp.asarray(cfg.sigma, dtype=jnp.float32)  # noise std: r, p, y, thrust
        lo, hi = action_limits(self._params)

        self._sample_fn = partial(
            gaussian_samples,
            sigma=sigma,
            n_samples=cfg.n_samples,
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
                cfg=self._cfg,
                cg=cost_geometry,
                max_steps=cfg.planner.progress_max_speed * self._dt,
                sigma=sigma,
                target_ess=cfg.target_ess,
                render=config.sim.render,
            )
        )

        # DEBUGGING INFO
        self._ess = float("nan")
        self._step_ms = []  # wall time of every MPPI update, for benchmarking
        self._lam = float("nan")  # softmin temperature, adapted every step to reach the target ESS

        self._visualizer = Visualizer(
            config.sim,
            cost_geometry.gate,
            cost_geometry.obstacle_contact + cfg.costs.obstacle_margin,
            self._tracker,
        )

        # Disturbance estimate and the one-step prediction it is updated from
        self._dist_cfg = cfg.disturbance
        self._dist_axes = np.asarray(cfg.disturbance.axes, dtype=np.float32)
        self._dist = np.zeros(3, dtype=np.float32)
        self._vel_pred = None  # velocity predicted for the next observation
        # The ground holds the drone before takeoff, which the model does not know about, so the
        # estimate is only updated once the drone is airborne
        self._z_takeoff = float(obs["pos"][2]) + 0.05
        disc0 = jax.tree.map(lambda a: a[0], self._grid.disc)  # the first step's discretization
        self._predict_vel = jax.jit(
            lambda x, u, d: dynamics_step(x, u, self._params, self._grid.dts[0], disc0, d)[6:9]
        )

        # Initialize tracking
        self._tracker.update(obs, cfg.horizon, self._dt)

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
        # Correct the disturbance estimate with the error of the last step's prediction
        self._update_disturbance(obs)

        self._tracker.update(obs, self._cfg.horizon, self._dt)
        if self._tracker.progress >= self._tracker.reference.length:
            self._finished = True

        # Fresh noise every step: split the key, keep one half and use the other
        self._key, subkey = jax.random.split(self._key)
        U_new, step_info = jax.block_until_ready(self._run_step(subkey, obs))

        self._u_prev = U_new[0]
        self._U_nom = jnp.vstack((U_new[1:], U_new[-1:]))
        action = np.asarray(U_new[0], dtype=np.float32)

        if self._dist_cfg.alpha > 0:
            # Prediction that the next step's `_update_disturbance` compares with the observation,
            # from the state this step planned from (before the thrust estimate advances)
            self._vel_pred = np.asarray(
                self._predict_vel(self._state(obs), jnp.asarray(action), jnp.asarray(self._dist))
            )

        self._thrust += self._thrust_dyn_coef * (action[3] - self._thrust) * self._dt

        self._visualizer.update(obs, step_info.preview)

        """ debugging info
        t_start = time.perf_counter() TODO relocate to start
        self._step_ms.append(1e3 * (time.perf_counter() - t_start))
        self._ess = float(ess)
        self._lam = float(lam)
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
        if self._dist_cfg.alpha <= 0 or self._vel_pred is None or obs["pos"][2] < self._z_takeoff:
            return
        residual = (np.asarray(obs["vel"]) - self._vel_pred) / self._dt
        self._dist = self._dist + self._dist_cfg.alpha * self._dist_axes * residual
        self._dist = np.clip(self._dist, -self._dist_cfg.max, self._dist_cfg.max).astype(np.float32)

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: ObservationDict,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Check whether the controller is done: the path's end is reached or all gates passed.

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
        """Run one jitted MPPI step with the per-step data taken from the observation."""
        return self._step(
            key=key,
            x0=self._state(obs),
            U_nom=self._U_nom,
            u_prev=self._u_prev,
            gates=self._get_gates_pos_and_normal(obs),
            target_gate=self._target_gate(obs),
            path_window=jnp.asarray(self._tracker.path_window(), dtype=jnp.float32),
            obstacles_pos=jnp.asarray(obs["obstacles_pos"], dtype=jnp.float32),
            obstacles_inflation=jnp.asarray(
                np.where(obs["obstacles_visited"], 0.0, self._obstacle_uncertainty),
                dtype=jnp.float32,
            ),
            dist_acc=jnp.asarray(self._dist),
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
