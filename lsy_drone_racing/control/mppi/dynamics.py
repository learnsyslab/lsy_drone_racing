"""Prediction model of the MPPI: crazyflow's fitted `so_rpy_rotor_drag` dynamics.

The model is deterministic and nominal: no noise, the nominal mass, and none of the simulator's
disturbances. The only correction for the gap to the real drone (or to the simulator's own model)
is `dist_acc`, a constant world-frame acceleration added to every step. It is estimated online in
`AttitudeMPPI._update_disturbance`.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics.so_rpy_rotor_drag.dynamics import dynamics_euler
from jax import Array
from numpy.typing import NDArray


class Discretization(NamedTuple):
    """Exact zero-order-hold discretization of the attitude and thrust dynamics, per step."""

    Ad: Array  # (H, 3, 2, 2)
    Bd: Array  # (H, 3, 2)
    thrust_gain: Array  # (H,)


class TimeGrid(NamedTuple):
    """Step lengths of the horizon and the model's discretization for each step."""

    dts: Array  # (H,)
    disc: Discretization


def state_derivative(x: Array, u: Array, params: dict) -> Array:
    """Continuous-time derivative of the so_rpy_rotor_drag model.

    Args:
        x: State [pos, rpy, vel, drpy, thrust] with shape (13,).
        u: Input [roll, pitch, yaw, thrust] with shape (4,).
        params: Drone parameters as returned by `crazyflow.dynamics.load_params`.

    Returns:
        The state derivative with shape (13,).
    """
    pos, rpy, vel, drpy, thrust = jnp.split(x, [3, 6, 9, 12])
    return jnp.concatenate(
        dynamics_euler(
            pos=pos,
            rpy=rpy,
            vel=vel,
            rpy_rates=drpy,
            cmd=u,
            rotor_vel=thrust,  # the model stores the lagged thrust in its rotor_vel state
            mass=params["mass"],
            gravity_vec=params["gravity_vec"],
            thrust_dyn_coef=params["thrust_dyn_coef"],
            acc_coef=params["acc_coef"],
            cmd_f_coef=params["cmd_f_coef"],
            cmd_rpy_coef=params["cmd_rpy_coef"],
            rpy_coef=params["rpy_coef"],
            rpy_rates_coef=params["rpy_rates_coef"],
            drag_matrix=params["drag_matrix"],
        )
    )


def discretize(params: dict, dts: NDArray) -> Discretization:
    """Exact zero-order-hold discretization of the linear attitude and thrust dynamics.

    Every attitude axis is the linear system
    `[a, a_dot]' = [[0, 1], [k_a, k_r]] [a, a_dot] + [0, k_c] u`
    and the thrust a first-order lag with rate `k_t`. Both are discretized exactly for each step
    length with a matrix exponential, which is stable and exact for any step length (Euler diverges
    for the roll/pitch dynamics near 0.12 s and is poor already at 0.06 s).

    Args:
        params: Drone parameters.
        dts: Step lengths with shape (H,).

    Returns:
        Dict with `Ad` (H, 3, 2, 2), `Bd` (H, 3, 2) and `thrust_gain` (H,), the fraction of the gap
        between command and thrust that is closed within a step.
    """
    from scipy.linalg import expm

    # NOTE: Currently we use a uniform dts, therefore all Ad, Bd will be equal.
    # We still keep this general version to test reimplementing nonuniform grid.

    k_a, k_r, k_c = (np.asarray(params[k]) for k in ("rpy_coef", "rpy_rates_coef", "cmd_rpy_coef"))
    Ad = np.zeros((len(dts), 3, 2, 2))
    Bd = np.zeros((len(dts), 3, 2))
    for i, dt in enumerate(dts):
        for axis in range(3):
            M = np.zeros((3, 3))
            M[0, 1] = 1.0
            M[1] = [k_a[axis], k_r[axis], k_c[axis]]
            E = expm(M * dt)
            Ad[i, axis], Bd[i, axis] = E[:2, :2], E[:2, 2]
    thrust_gain = 1 - np.exp(-float(params["thrust_dyn_coef"]) * np.asarray(dts))

    return Discretization(
        Ad=jnp.asarray(Ad, dtype=jnp.float32),
        Bd=jnp.asarray(Bd, dtype=jnp.float32),
        thrust_gain=jnp.asarray(thrust_gain, dtype=jnp.float32),
    )


def dynamics_step(
    x: Array,
    u: Array,
    params: dict,
    dt: Array,
    step_disc: Discretization,
    dist_acc: Array | None = None,
) -> Array:
    """Advance the so_rpy_rotor_drag model by one time step.

    The input is held constant over the step (zero-order hold), as the environment applies it.
    The model is then split by what can be solved in closed form:

    - Attitude and thrust are linear, so their zero-order-hold solution is exact (`step_disc`,
      precomputed with the matrix exponential). It is stable for any step length, where Euler on
      the attitude diverges near 0.12 s.
    - The translation is nonlinear, as the thrust direction rotates with the attitude, and has no
      closed form. Its acceleration is evaluated at both ends of the step, with the exact end
      attitude and thrust, and assumed to change linearly in between: the trapezoidal rule for the
      velocity and its double integral for the position. The local error is O(dt^3), small while
      the step is short against the thrust lag (88 ms) and the attitude response.

    A plain RK4 step on the whole state would be the straightforward alternative and about as
    accurate at 20 ms steps, but needs four model evaluations instead of two and only approximates
    the attitude. In closed-loop benchmarks it brought no gain over this scheme.

    Args:
        x: State [pos, rpy, vel, drpy, thrust] with shape (13,).
        u: Input [roll, pitch, yaw, thrust] with shape (4,).
        params: Drone parameters as returned by `crazyflow.dynamics.load_params`.
        dt: Step length in seconds.
        step_disc: This step's slice of `discretize` (`Ad` (3, 2, 2), `Bd` (3, 2), `thrust_gain`).
        dist_acc: Constant disturbance acceleration in the world frame with shape (3,), or None.

    Returns:
        The next state with shape (13,).
    """

    def acc(x: Array) -> Array:
        a = state_derivative(x, u, params)[6:9]
        return a if dist_acc is None else a + dist_acc

    pos, rpy, vel, drpy, thrust = jnp.split(x, [3, 6, 9, 12])
    att = jnp.stack((rpy, drpy), axis=-1)  # (3, 2): angle and rate per axis
    att_next = jnp.einsum("aij,aj->ai", step_disc.Ad, att) + step_disc.Bd * u[:3, None]

    thrust_next = thrust + step_disc.thrust_gain * (u[3] - thrust)
    acc0 = acc(x)
    # Acceleration at the end of the step. The end velocity is only predicted by Euler: it enters
    # the acceleration only through the small drag term, while attitude and thrust are exact
    x_end = jnp.concatenate((pos, att_next[:, 0], vel + dt * acc0, att_next[:, 1], thrust_next))
    acc1 = acc(x_end)
    vel_next = vel + 0.5 * dt * (acc0 + acc1)
    # exact for an acceleration that changes linearly over the step
    pos_next = pos + dt * vel + dt**2 / 6 * (2 * acc0 + acc1)
    return jnp.concatenate((pos_next, att_next[:, 0], vel_next, att_next[:, 1], thrust_next))


def rollout(
    x0: Array,
    U: Array,
    params: dict,
    dts: Array,
    disc: Discretization,
    dist_acc: Array | None = None,
) -> Array:
    """Simulate a control sequence starting from x0.

    Args:
        x0: Initial state with shape (13,).
        U: Control sequence with shape (H, 4). Input `k` is held for `dts[k]` seconds.
        params: Drone parameters.
        dts: Step lengths with shape (H,).
        disc: Discretization of every step, see `discretize`.
        dist_acc: Constant disturbance acceleration in the world frame with shape (3,), or None.

    Returns:
        The state trajectory with shape (H + 1, 13), including x0.
    """

    def step_fn(x: Array, inputs: tuple) -> tuple[Array, Array]:
        u, dt, d = inputs
        x_next = dynamics_step(x, u, params, dt, d, dist_acc)
        return x_next, x_next

    _, outputs = jax.lax.scan(step_fn, x0, (U, dts, disc))
    return jnp.vstack((x0, outputs))


def hover_thrust(params: dict) -> float:
    """Thrust command that holds the drone's weight.

    Inverted from force = acc_coef + cmd_f_coef * cmd.
    """
    return float(
        (params["mass"] * -params["gravity_vec"][-1] - params["acc_coef"]) / params["cmd_f_coef"]
    )


def action_limits(params: dict) -> tuple[Array, Array]:
    """Lower and upper limits of [roll, pitch, yaw, thrust]."""
    lo = jnp.array([-1.0, -1.0, -1.0, 4 * params["thrust_min"]])
    hi = jnp.array([1.0, 1.0, 1.0, 4 * params["thrust_max"]])
    return (lo, hi)
