"""The MPPI update: weight sampled action sequences by their cost and average them.

The update is independent of the task and the model: the sampler, the rollout and the cost are
passed in as functions (see `SampleFunction`, `RolloutFunction` and `CostFunction` in
`control/utils/types.py`). The softmin temperature is adapted every step so that the weights reach
a target effective sample size (`adaptive_lambda`).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from lsy_drone_racing.control.utils.types import CostFunction, RolloutFunction, SampleFunction


class MPPIInfo(NamedTuple):
    """Holds information from mppi rollouts."""

    rollouts: Array  # (N, H + 1, 13) all sampled trajectories
    costs: Array  # (N, )
    weights: Array  # (N, ) softmin weights
    lam: Array  # softmin temperature
    ess: Array  # effective sample size


def mppi_update(
    key: Array,
    x0: Array,
    U_nom: Array,
    sample_fn: SampleFunction,
    cost_fn: CostFunction,
    rollout_fn: RolloutFunction,
    target_ess: float,
) -> tuple[Array, MPPIInfo]:
    """Perform one MPPI iteration.

    Samples action sequences around `U_nom`, simulates and scores them, and returns their
    softmin-weighted average. The softmin temperature is chosen every step such that the weights
    reach the target effective sample size.

    Args:
        key: JAX PRNG key.
        x0: Current state with shape (13,).
        U_nom: Nominal action sequence with shape (H, 4).
        sample_fn: Samples N action sequences around `U_nom`, see `SampleFunction`.
        cost_fn: Cost of one rollout, see `CostFunction`.
        rollout_fn: Simulates one action sequence from `x0`, see `RolloutFunction`.
        target_ess: Desired effective sample size as a fraction of N.

    Returns:
        - U_new: The updated nominal action sequence with shape (H, 4).
        - info: Rollouts, costs, weights, temperature and ESS of this update, for logging and
          visualization.
    """
    sampled_actions = sample_fn(key=key, U_nom=U_nom)
    rollouts = jax.vmap(rollout_fn, in_axes=(None, 0))(x0, sampled_actions)
    costs = jax.vmap(cost_fn)(rollouts, sampled_actions)

    # weighting the runs by costs
    lam = adaptive_lambda(costs, target_ess)
    weights = jax.nn.softmax(-costs / lam)

    # calculate effective sample size (ESS) for debugging and logging
    ess = 1 / jnp.sum(weights**2)

    U_new = jnp.sum(weights[:, None, None] * sampled_actions, axis=0)

    return U_new, MPPIInfo(rollouts, costs, weights, lam, ess)


def adaptive_lambda(costs: Array, target_ess: float, n_iter: int = 30) -> Array:
    """Find the softmin temperature at which the weights reach a target effective sample size.

    The ESS grows monotonically with the temperature, so it is found by bisection in log-space.

    Args:
        costs: Rollout costs with shape (n_samples,).
        target_ess: Desired effective sample size as a fraction of n_samples, in (0, 1].
        n_iter: Number of bisection steps.

    Returns:
        The temperature lambda.
    """
    costs = costs - jnp.min(costs)
    target = target_ess * costs.shape[0]

    def ess(log_lam: Array) -> Array:
        weights = jax.nn.softmax(-costs / jnp.exp(log_lam))
        return 1 / jnp.sum(weights**2)

    def bisect(_, bounds: tuple[Array, Array]) -> Array:
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        too_peaked = ess(mid) < target
        return jnp.where(too_peaked, mid, lo), jnp.where(too_peaked, hi, mid)

    lo, hi = jax.lax.fori_loop(0, n_iter, bisect, (jnp.log(1e-6), jnp.log(1e6)))
    return jnp.exp(0.5 * (lo + hi))
