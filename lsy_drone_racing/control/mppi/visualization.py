"""Visualization of the MPPI controller in the simulator's viewer.

Two parts, split by where their data lives:

- `rollout_preview` runs inside the jitted MPPI step. It picks the few rollouts worth drawing on
  the device, so only those are copied to the host, and only when rendering.
- `Visualizer` runs on the host. It keeps the latest preview and the history of perceived gate and
  obstacle poses, and draws them together with the reference path in `draw`.

The viewer's scene holds a limited number of geoms, so the drawing helpers skip what no longer fits.
"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow import Sim
from crazyflow.sim import visualize
from jax import Array
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.mid_level.path_tracker import PathTracker
from lsy_drone_racing.control.mppi.update import MPPIInfo
from lsy_drone_racing.control.utils.types import ObservationDict
from lsy_drone_racing.control.utils.utils import GateGeometry, drone_collision_radius

COLORS = {"cyan": (0.0, 0.9, 1.0, 1.0), "orange": (1.0, 0.5, 0.0, 0.4)}
VIS_MAX_GEOM = 4000  # geoms the viewer's scene can hold; every line segment and point is one geom
N_VIS_BEST = 10  # lowest-cost rollouts that are drawn
N_VIS_RANDOM = 30  # additional evenly strided rollouts that are drawn


class RolloutPreview(NamedTuple):
    """The part of an MPPI update that is drawn, see `rollout_preview`."""

    pos: Array  # (K, H + 1, 3) positions of the drawn rollouts
    weights: Array  # (K,) their softmin weights
    mean_path: Array  # (H + 1, 3) positions of the rollout of the updated nominal sequence


def rollout_preview(info: MPPIInfo, mean_rollout: Array) -> RolloutPreview:
    """Select the rollouts to draw from an MPPI update.

    Runs inside the jitted step, so the full rollouts stay on the device. The selection is the
    N_VIS_BEST lowest-cost rollouts and N_VIS_RANDOM evenly strided ones, which show the spread of
    the samples.

    Args:
        info: The update's rollouts, costs and weights.
        mean_rollout: State trajectory of the updated nominal sequence with shape (H + 1, 13).

    Returns:
        The positions and weights of K = N_VIS_BEST + N_VIS_RANDOM rollouts, and the positions of
        the mean rollout.
    """
    n_samples = info.rollouts.shape[0]
    best = jax.lax.top_k(-info.costs, N_VIS_BEST)[1]
    strided = jnp.arange(N_VIS_RANDOM) * (n_samples // N_VIS_RANDOM)
    vis_idx = jnp.concatenate((best, strided))
    vis_pos = info.rollouts[vis_idx, :, :3]
    vis_weights = info.weights[vis_idx]

    return RolloutPreview(vis_pos, vis_weights, mean_rollout[:, :3])


class Visualizer:
    """Draws the MPPI controller's plan and perception into the simulator's viewer.

    `update` is called every control step with the observation and the step's preview, `draw` from
    the controller's render callback. Drawing only reads the stored state.
    """

    def __init__(
        self, sim_config: dict, gate: GateGeometry, obstacle_radius: float, tracker: PathTracker
    ):
        """Initialize the visualizer.

        Args:
            sim_config: The simulation configuration, for the drone model.
            gate: Frame geometry of the gates.
            obstacle_radius: Radius in meters of the obstacle cost's penalty tube.
            tracker: The controller's path tracker, for the reference path and the progress.
        """
        # static attributes
        self.gate = gate
        self.drone_radius = drone_collision_radius(sim_config.drone)
        self.obstacle_radius = obstacle_radius

        self._tracker = tracker

        # stateful attributes
        self._gate_now = None  # (positions, quaternions) of the currently perceived gates
        self._gate_old = []  # per gate, the poses that were perceived before the current one
        self._obstacle_now = None  # positions of the currently perceived obstacles
        self._obstacle_old = []  # per obstacle, the positions perceived before the current one

        self._current_rollout_preview: RolloutPreview = None

    def update(self, obs: ObservationDict, preview: RolloutPreview | None):
        """Store the step's preview and track changes of the perceived gates and obstacles.

        Args:
            obs: The current observation.
            preview: The step's rollouts to draw, or None when not rendering. It is copied to the
                host here, once per step, so `draw` works on numpy arrays.
        """
        self._track_gate_perception(obs)
        self._track_obstacle_perception(obs)
        self._current_rollout_preview = None if preview is None else jax.device_get(preview)

    def reset(self):
        """Forget the perception history and the tracker for a new episode."""
        self._gate_now = None
        self._gate_old = []
        self._obstacle_now = None
        self._obstacle_old = []

    def draw(self, sim: Sim):
        """Draw the reference path, its window, the progress, and the rollouts by weight.

        Items that no longer fit into the viewer's scene are skipped, the rollouts first, so the
        mean path is always drawn.

        Args:
            sim: The simulation whose viewer is drawn into.
        """
        if sim.viewer is None:
            # The viewer is created after the first callback and sizes its scene from this value
            sim.max_visual_geom = max(sim.max_visual_geom, VIS_MAX_GEOM)
            return

        # Reference path from high level planner
        _, ref_path = self._tracker.reference.sample_u(num_samples=200)
        draw_line(sim, ref_path, rgba=(0.0, 1.0, 0.0, 1.0))

        # Window of the path in which the rollouts' progress and distance are measured
        window = self._tracker.path_window()[:, :3]
        draw_line(sim, window, rgba=(1.0, 0.9, 0.0, 1.0), start_size=3.0, end_size=3.0)

        # The drone's progress on the path
        draw_points(
            sim,
            self._tracker.reference(self._tracker.progress)[None],
            rgba=(1.0, 0.9, 0.0, 1.0),
            size=0.03,
        )

        """
        self._draw_gate_perception(sim)
        self._draw_obstacle_perception(sim)

        if self._current_rollout_preview is None:
            return

        # Rollout tree: opaque, thick and bright for high weight, faint and thin for low weight
        # (sqrt compresses the weights, which span orders of magnitude)
        vis_weights = self._current_rollout_preview.weights
        vis_pos = self._current_rollout_preview.pos
        mean_path = self._current_rollout_preview.mean_path
        w = np.sqrt(vis_weights / vis_weights.max())
        reserved = 2 * len(mean_path)  # geoms kept free for the mean path's line and points
        for pos, wi in zip(vis_pos, w):
            if _free_geoms(sim) - reserved < len(pos[::2]) - 1:
                break  # the scene is full, so the remaining rollouts are left out
            draw_line(
                sim,
                pos[::2],
                rgba=(0.1, 1.0, 0.1, 0.1 + 0.9 * wi),
                start_size=1.0 + 3.0 * wi,
                end_size=1.0 + 3.0 * wi,
            )
        # Chosen mean action sequence, drawn last so it is on top
        draw_line(sim, mean_path, rgba=(1.0, 0.0, 1.0, 1.0), start_size=4.5, end_size=4.5)
        draw_points(sim, mean_path, rgba=(1.0, 0.0, 1.0, 1.0), size=0.01)
        """

    def _track_gate_perception(self, obs: ObservationDict):
        """Store the previously perceived pose of every gate whose observed pose just changed."""
        pos, quat = np.array(obs["gates_pos"]), np.array(obs["gates_quat"])
        if self._gate_now is None:
            self._gate_old = [[] for _ in pos]
        else:
            for i in range(len(pos)):
                same = np.allclose(pos[i], self._gate_now[0][i], atol=1e-6) and np.allclose(
                    quat[i], self._gate_now[1][i], atol=1e-6
                )
                if not same:
                    self._gate_old[i].append((self._gate_now[0][i], self._gate_now[1][i]))
        self._gate_now = (pos, quat)

    def _track_obstacle_perception(self, obs: dict[str, NDArray[np.floating]]):
        """Store the previously perceived position of every updated obstacle."""
        pos = np.array(obs["obstacles_pos"])
        if self._obstacle_now is None:
            self._obstacle_old = [[] for _ in pos]
        else:
            for i in range(len(pos)):
                if not np.allclose(pos[i], self._obstacle_now[i], atol=1e-6):
                    self._obstacle_old[i].append(self._obstacle_now[i])
        self._obstacle_now = pos

    def _draw_gate_perception(self, sim: Sim):
        """Draw the current gate perception boldly and earlier perceptions faintly with a link."""
        if self._gate_now is None:
            return
        # half width of the opening the drone's center can pass without touching the frame
        safe = self.gate.inner - self.drone_radius
        for i, (pos, quat) in enumerate(zip(*self._gate_now)):
            # Earlier perceptions, linked to where the gate is perceived now
            for old_pos, old_quat in self._gate_old[i]:
                draw_line(
                    sim,
                    gate_outline(old_pos, old_quat, self.gate.inner),
                    rgba=COLORS["orange"],
                    start_size=1.5,
                    end_size=1.5,
                )
                draw_line(
                    sim,
                    np.stack((old_pos, pos)),
                    rgba=COLORS["orange"],
                    start_size=1.5,
                    end_size=1.5,
                )
            # Current perception: opening and the square inside it the gate cost treats as free
            draw_line(
                sim,
                gate_outline(pos, quat, self.gate.inner),
                rgba=COLORS["cyan"],
                start_size=4.0,
                end_size=4.0,
            )
            draw_line(
                sim,
                gate_outline(pos, quat, safe),
                rgba=COLORS["cyan"],
                start_size=2.0,
                end_size=2.0,
            )

    def _draw_obstacle_perception(self, sim: Sim):
        """Draw each obstacle's pole and penalty tube, current boldly and earlier ones faintly."""
        if self._obstacle_now is None:
            return
        # tube is drawn at the height of the path at the drone's progress
        z_tube = float(self._tracker.reference(self._tracker.progress)[2])
        for i, pos in enumerate(self._obstacle_now):
            # Earlier perceptions, linked to where the obstacle is perceived now
            for old_pos in self._obstacle_old[i]:
                pole = np.array([[*old_pos[:2], 0.0], old_pos])
                draw_line(sim, pole, rgba=COLORS["orange"], start_size=1.5, end_size=1.5)
                draw_line(
                    sim,
                    circle_outline(old_pos[:2], z_tube, self.obstacle_radius),
                    rgba=COLORS["orange"],
                    start_size=1.5,
                    end_size=1.5,
                )
                draw_line(
                    sim,
                    np.stack(([*old_pos[:2], z_tube], [*pos[:2], z_tube])),
                    rgba=COLORS["orange"],
                    start_size=1.5,
                    end_size=1.5,
                )
            # Current perception: the pole and the tube radius the obstacle cost penalizes
            draw_line(
                sim,
                np.array([[*pos[:2], 0.0], pos]),
                rgba=COLORS["cyan"],
                start_size=4.0,
                end_size=4.0,
            )
            draw_line(
                sim,
                circle_outline(pos[:2], z_tube, self.obstacle_radius),
                rgba=COLORS["cyan"],
                start_size=2.0,
                end_size=2.0,
            )


def _free_geoms(sim: Sim) -> int:
    """Return how many more markers fit into the viewer's scene this frame."""
    viewer = getattr(sim.viewer, "viewer", None)
    if viewer is None:
        return 0
    # The scene also holds the model's own geoms, and the markers queued so far for this frame
    return viewer.scn.maxgeom - sim.mj_model.ngeom - len(viewer._markers)


def draw_line(sim: Sim, points: NDArray, **kwargs: Any) -> bool:
    """Draw a line like `crazyflow.sim.visualize.draw_line`, but skip it if the scene is full.

    Returns:
        True if the line was drawn, False if it was skipped.
    """
    if sim.viewer is None or _free_geoms(sim) < len(points) - 1:
        return False
    visualize.draw_line(sim, points, **kwargs)
    return True


def draw_points(sim: Sim, points: NDArray, **kwargs: Any) -> bool:
    """Draw points like `crazyflow.sim.visualize.draw_points`, but skip them if the scene is full.

    Returns:
        True if the points were drawn, False if they were skipped.
    """
    if sim.viewer is None or _free_geoms(sim) < len(points):
        return False
    visualize.draw_points(sim, points, **kwargs)
    return True


def gate_outline(pos: NDArray, quat: NDArray, half: float) -> NDArray:
    """Return the closed square of half width `half` in a gate's plane, shape (5, 3)."""
    corners = np.array(
        [[0, -half, -half], [0, half, -half], [0, half, half], [0, -half, half], [0, -half, -half]]
    )
    return pos + R.from_quat(quat).apply(corners)


def circle_outline(center_xy: NDArray, z: float, radius: float, n: int = 32) -> NDArray:
    """Return a closed horizontal circle around `center_xy` at height `z`, shape (n + 1, 3)."""
    angle = np.linspace(0, 2 * np.pi, n + 1)
    return np.stack(
        (
            center_xy[0] + radius * np.cos(angle),
            center_xy[1] + radius * np.sin(angle),
            np.full(n + 1, z),
        ),
        axis=-1,
    )


def speed_to_rgba(speed: NDArray, alpha: float = 1.0) -> NDArray:
    """Map speeds to colors on a blue (slow) to red (fast) ramp, normalized to the speed range."""
    span = np.ptp(speed)
    s = (speed - speed.min()) / span if span > 0 else np.zeros_like(speed)
    return np.stack((s, 1 - np.abs(2 * s - 1), 1 - s, np.full_like(s, alpha)), axis=-1)
