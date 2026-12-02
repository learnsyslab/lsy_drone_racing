"""Racing cost of the MPPI controller.

`trajectory_cost` scores one rollout as a weighted sum of terms, each a function in this module:

- progress along the reference path at the end of the rollout (rewarded),
- distance to the reference path (contouring),
- smoothness of the actions,
- states inside a gate's frame, and missing the next gate,
- states close to an obstacle.

The progress and the distance to the path are measured by following the rollout state by state
along a window of the reference path around the drone's progress. The cost depends on tunable
weights and constants, and on the sizes of the drone, the gates and the obstacles, which are
measured rather than tuned. All functions score a single rollout; scoring many samples is left to
the caller.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from lsy_drone_racing.control.mppi.config import CostConfig
from lsy_drone_racing.control.utils.utils import GateGeometry


class CostGeometry(NamedTuple):
    """Sizes the cost needs, measured from the MuJoCo models rather than tuned."""

    drone_radius: float  # Radius in meters of the drone's collision sphere
    gate: GateGeometry  # Frame geometry of the gates
    obstacle_contact: float  # Horizontal distance in meters from a pole's axis at contact


def trajectory_cost(
    X: Array,
    U: Array,
    u_prev: Array,
    gates: Array,
    target_gate: Array,
    path_window: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    sigma: Array,
    cc: CostConfig,
    cg: CostGeometry,
    w: Array,
    max_steps: Array,
    progress_behind: float,
) -> Array:
    """Cost of a single rollout: the weighted sum of the terms in this module.

    Args:
        X: State trajectory with shape (H + 1, 13).
        U: Action sequence with shape (H, 4).
        u_prev: Last applied action with shape (4,), for the smoothness of the first action.
        gates: Position and normal vector of every gate with shape (n_gates, 6).
        target_gate: The next gate of the race with shape (7,), see `gate_miss_cost`.
        path_window: Points of the reference path around the drone's progress with shape (P, 4):
            positions and their progress relative to the drone's, in meters.
        obstacles_pos: Observed obstacle positions with shape (n_obstacles, 3).
        obstacles_inflation: Largest offset in meters of every obstacle from its observed position
            with shape (n_obstacles,), 0 once its true position is revealed.
        sigma: Per-channel standard deviation of the sampling noise with shape (4,), the scale of
            the smoothness cost.
        cc: Weights and tunable constants of the cost.
        cg: Sizes of the drone, the gates and the obstacles.
        w: Weight of every state's running costs with shape (H + 1,), e.g. a discount over time.
        max_steps: Largest progress in meters from one state to the next.
        progress_behind: Largest step back in meters of the progress from one state to the next.

    Returns:
        The scalar cost.
    """
    pos = X[:, :3]  # Positions of the rollout

    # Cost for control smoothness
    U_including_prev = jnp.vstack(
        (u_prev, U)
    )  # Include previous control input for smoothness calculation
    control_diff = jnp.diff(
        U_including_prev, axis=0
    )  # Compute differences between consecutive control inputs
    control_diff /= cc.smoothness_tolerance * jnp.maximum(1e-6, sigma)
    smoothness_cost = jnp.sum(jnp.linalg.norm(control_diff, axis=1))

    path_s, path_dist_sq = _track_path(pos, path_window, progress_behind, max_steps)
    progress = progress_cost(path_s)
    contouring = contouring_cost(path_dist_sq, cc, w)
    gate_cost = gate_frame_cost(pos, gates, cg, w)
    miss_cost = gate_miss_cost(pos, target_gate, cc, cg)
    obstacles_cost = obstacle_cost(pos, obstacles_pos, obstacles_inflation, cc, cg, w)

    return (
        cc.progress_weight * progress
        + cc.contouring_weight * contouring
        + cc.smoothness_weight * smoothness_cost
        + cc.gate_weight * gate_cost
        + cc.gate_miss_weight * miss_cost
        + cc.obstacle_weight * obstacles_cost
    )


def progress_cost(path_s: Array) -> Array:
    """Negative progress along the reference path at the end of the rollout, in meters.

    As the softmin weights only depend on cost differences, rewarding progress is the same as
    penalizing the lack of it: hovering or flying backwards costs more than every rollout that
    advances.

    Args:
        path_s: Progress (H,) in meters of the rollout's states after the first.

    Returns:
        The scalar cost, the negative progress.
    """
    return -path_s[-1]


def contouring_cost(path_dist_sq: Array, cc: CostConfig, w: Array) -> Array:
    """Cost of the distance to the reference path, independent of time.

    Unlike the deviation from the time-indexed reference, it does not care where along the path
    a state is, so it does not pull a rollout towards a reference that runs ahead or behind.

    Args:
        path_dist_sq: Squared distance (H,) of the rollout's states after the first to the
            path.
        cc: Weights and tunable constants of the cost.
        w: Weight of every state's running costs with shape (H + 1,).

    Returns:
        The scalar cost.
    """
    tol = jnp.maximum(1e-6, cc.contouring_tolerance)
    return jnp.sum(w[1:] * path_dist_sq / tol**2)


def gate_frame_cost(pos: Array, gates: Array, cg: CostGeometry, w: Array) -> Array:
    """Cost of the states inside a gate's frame, for every gate.

    The frame is a square ring around the opening, inflated by the drone's radius. States in the
    opening or beside the frame are free. Inside the inflated frame, the cost rises from 1 at its
    edges with the depth into it, in multiples of the drone's radius.

    Args:
        pos: Positions of the rollout with shape (H + 1, 3).
        gates: Position and normal vector of every gate with shape (n_gates, 6).
        cg: Sizes of the drone and the gates.
        w: Weight of every state's running costs with shape (H + 1,).

    Returns:
        The scalar cost.
    """
    r = cg.drone_radius
    inner, outer = cg.gate.inner - r, cg.gate.outer + r
    along_normal, in_plane = _gate_frame_coordinates(
        pos[:, None, :] - gates[None, :, :3], gates[None, :, 3:]
    )  # (H + 1, n_gates)
    in_frame = (
        (jnp.abs(along_normal) < cg.gate.half_depth + r) & (in_plane > inner) & (in_plane < outer)
    )
    depth = jnp.minimum(in_plane - inner, outer - in_plane) / r
    return jnp.sum(w[:, None] * jnp.where(in_frame, (1 + depth) ** 2, 0.0))


def gate_miss_cost(pos: Array, target_gate: Array, cc: CostConfig, cg: CostGeometry) -> Array:
    """Cost of missing the next gate: crossing its plane outside the opening.

    Only the next gate of the race is checked, in the direction it has to be passed. A crossing
    outside the safe opening (the opening minus the drone's radius), but close enough to the
    gate's center to belong to it, is a miss, which includes flying past the gate. Rollouts that
    do not reach the plane are not judged here, how fast to get there is left to the other costs.

    A miss is not discounted like the running costs: it decides the race wherever in the horizon
    it happens, and a discounted miss far ahead would be cheaper than slowing down now to avoid
    it.

    Args:
        pos: Positions of the rollout with shape (H + 1, 3).
        target_gate: Position, normal in the passing direction and a validity flag (1 if there is
            a next gate, else 0) of the next gate, shape (7,).
        cc: Weights and tunable constants of the cost.
        cg: Sizes of the drone and the gates.

    Returns:
        The scalar cost, 1 if the rollout misses the gate, else 0.
    """
    center, normal, valid = target_gate[:3], target_gate[3:6], target_gate[6]
    opening = cg.gate.inner - cg.drone_radius

    # steps (H,) that cross the plane forwards, and where between the two states they cross it
    x = (pos - center) @ normal
    forward = (x[:-1] < 0) & (x[1:] >= 0)
    t = x[:-1] / jnp.where(forward, x[:-1] - x[1:], 1.0)
    crossing_pos = pos[:-1] + t[:, None] * (pos[1:] - pos[:-1])
    _, in_plane = _gate_frame_coordinates(crossing_pos - center, normal)

    miss = forward & (in_plane > opening) & (in_plane < cc.gate_miss_radius)
    return valid * jnp.any(miss)


def obstacle_cost(
    pos: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    cc: CostConfig,
    cg: CostGeometry,
    w: Array,
) -> Array:
    """Cost of coming close to an obstacle, for every obstacle.

    Obstacles are vertical poles, so the distance is checked in the x-y plane. An unrevealed pole
    can be anywhere within a disk around its observed nominal position, of which a tunable fraction
    is covered: the clearance is measured from the edge of that disk. Around it is a penalty tube
    with the radius at which drone and pole touch, plus a tunable margin. The cost of a state is 0
    outside the tube and rises quadratically to 1 at the disk's edge, and further inside it.

    Args:
        pos: Positions of the rollout with shape (H + 1, 3).
        obstacles_pos: Observed obstacle positions with shape (n_obstacles, 3).
        obstacles_inflation: Largest offset in meters of every obstacle from its observed position
            with shape (n_obstacles,), 0 once its true position is revealed.
        cc: Weights and tunable constants of the cost.
        cg: Sizes of the drone and the obstacles.
        w: Weight of every state's running costs with shape (H + 1,).

    Returns:
        The scalar cost.
    """
    obstacle_xy_distance = jnp.linalg.norm(pos[:, None, :2] - obstacles_pos[None, :, :2], axis=-1)
    clearance = obstacle_xy_distance - cc.obstacle_inflation * obstacles_inflation[None, :]
    # 0 outside the tube radius, rising to 1 at the disk's edge (and beyond, inside it)
    tube_penetration = jnp.maximum(1 - clearance / (cg.obstacle_contact + cc.obstacle_margin), 0)
    return jnp.sum(w[:, None] * tube_penetration**2)


def discount_weights(dts: Array, tau: float) -> Array:
    """Weight of every state's running costs, exp(-t / tau) at the state's time, shape (H + 1,).

    tau = 0 disables the discount (all weights 1).
    """
    t = jnp.concatenate((jnp.zeros(1), jnp.cumsum(dts)))
    return jnp.exp(-t / tau) if tau > 0 else jnp.ones_like(t)


def _gate_frame_coordinates(offset: Array, normal: Array) -> tuple[Array, Array]:
    """Split offsets from a gate's center into the distance to its plane and the in-plane offset.

    Args:
        offset: Offsets from the gate's center with shape (..., 3).
        normal: The gate's unit normal with shape (..., 3), broadcastable to offset.

    Returns:
        The signed distance to the plane along the normal, and the in-plane offset in the
        max-norm of the gate's horizontal and vertical axis (the frame is square), both (...).
    """
    horizontal_axis = jnp.cross(normal, jnp.array([0.0, 0.0, 1.0]))
    horizontal_axis /= jnp.maximum(jnp.linalg.norm(horizontal_axis, axis=-1, keepdims=True), 1e-9)
    along_normal = jnp.sum(offset * normal, axis=-1)
    in_plane = jnp.maximum(
        jnp.abs(jnp.sum(offset * horizontal_axis, axis=-1)), jnp.abs(offset[..., 2])
    )
    return along_normal, in_plane


def _track_path(
    pos: Array, path_window: Array, progress_behind: float, max_steps: Array
) -> tuple[Array, Array]:
    """Follow a rollout along the reference path: its progress and distance to the path per state.

    The progress is tracked state by state, starting at the drone's progress (0) at the first
    state: every state is projected onto the nearest window point within a short step behind and
    ahead of the previous state's progress. Projecting onto the whole
    window instead would let a rollout claim a later part of the path that passes close by, e.g.
    behind a gate it never flew through.

    The distance to the path is the offset from that window point without its component along
    the path's tangent there, so the spacing of the window's points does not add to it.

    Args:
        pos: Positions of the rollout with shape (H + 1, 3).
        path_window: Points of the reference path with shape (P, 4): positions and their
            progress relative to the drone's current progress, in meters.
        progress_behind: Largest step back in meters of the progress from one state to the next.
        max_steps: Largest progress in meters from one state to the next.

    Returns:
        Progress (H,) in meters relative to the drone's progress and squared distance (H,) to the
        path, of the states after the first.
    """
    points, offsets = path_window[:, :3], path_window[:, 3]
    tangents = jnp.diff(points, axis=0, append=2 * points[-1:] - points[-2:-1])
    tangents /= jnp.maximum(jnp.linalg.norm(tangents, axis=-1, keepdims=True), 1e-9)

    def step(s_prev: Array, p: Array) -> tuple[Array, tuple[Array, Array]]:
        reachable = (offsets >= s_prev - progress_behind) & (offsets <= s_prev + max_steps)
        nearest = jnp.argmin(
            jnp.where(reachable, jnp.sum(jnp.square(points - p), axis=-1), jnp.inf)
        )
        d = p - points[nearest]
        lateral = d - jnp.dot(d, tangents[nearest]) * tangents[nearest]
        return offsets[nearest], (offsets[nearest], jnp.sum(jnp.square(lateral)))

    _, (s, dist_sq) = jax.lax.scan(step, jnp.asarray(0.0, dtype=offsets.dtype), pos[1:])
    return s, dist_sq
