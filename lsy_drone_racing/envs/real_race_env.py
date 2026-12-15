"""Real-world drone racing environments.

This module contains the environments for controlling a single or multiple drones in a real-world
race track. It mirrors the [drone_race][lsy_drone_racing.envs.drone_race] module as closely as
possible, but uses data from real-world observations from motion capture systems and sends actions
to the real drones.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import jax
import numpy as np
import rclpy
from crazyflow.control import load_params as load_control_params
from crazyflow.dynamics import load_params as load_dynamics_params
from drone_estimators.ros import ROSConnector
from gymnasium import Env
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.brake_rl import BrakeRL
from lsy_drone_racing.envs.utils import gate_passed, load_gate_order, load_track
from lsy_drone_racing.utils.checks import check_drone_start_pos, check_race_track
from lsy_drone_racing.utils.crazyflie import Crazyflie

if TYPE_CHECKING:
    from crazyflow.dynamics import Dynamics
    from ml_collections import ConfigDict
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass
class EnvData:
    """Struct holding the data of all auxiliary variables for the environment."""

    n_gates_passed: NDArray
    gates_visited: NDArray
    obstacles_visited: NDArray
    last_drone_pos: NDArray[np.float32]
    taken_off: bool = False

    @classmethod
    def create(cls, n_drones: int, n_gates: int, n_obstacles: int) -> EnvData:
        """Create an instance of the EnvData class."""
        return EnvData(
            n_gates_passed=np.zeros(n_drones, dtype=int),
            gates_visited=np.zeros((n_drones, n_gates), dtype=bool),
            obstacles_visited=np.zeros((n_drones, n_obstacles), dtype=bool),
            last_drone_pos=np.zeros((n_drones, 3), dtype=np.float32),
        )

    def reset(self, last_drone_pos: NDArray[np.float32]):
        """Reset the environment data."""
        self.n_gates_passed[...] = 0
        self.gates_visited[...] = False
        self.obstacles_visited[...] = False
        self.last_drone_pos[...] = last_drone_pos
        self.taken_off = False


# region CoreEnv
class RealRaceCoreEnv:
    """Deployable version of the (multi-agent) drone racing environments.

    This class acts as a generic core implementation of the environment logic that can be reused for
    both single-agent and multi-agent deployments.
    """

    def __init__(
        self,
        drones: list[dict[str, int]],
        rank: int,
        freq: int,
        track: ConfigDict,
        randomizations: ConfigDict,
        dynamics: Dynamics,
        sensor_range: float = 0.5,
        control_mode: Literal["state", "attitude"] = "state",
        connection: Literal["radio", "udp"] = "radio",
    ):
        """Create a deployable version of the drone racing environment.

        Args:
            drones: List of all drones in the race, including their channel and id.
            rank: Rank of the drone that is controlled by this environment.
            freq: Environment step frequency.
            track: Track configuration (see `load_track`).
            randomizations: Randomization configuration.
            dynamics: Dynamics model used to load the drone's physical parameters.
            sensor_range: Sensor range. Determines at which distance the exact position of the
                gates and obstacles is reveiled.
            control_mode: Control mode of the drone.
            connection: Send commands to the drone via radio or via UDP.
        """
        assert rclpy.ok(), "ROS2 is not running. Please start ROS2 before creating a deploy env."
        # Static env data
        self.n_drones = len(drones)
        self.gates, self.obstacles, self.drones = load_track(track)
        self.randomize_track = track.randomize
        self.n_gates = len(self.gates.pos)
        self.gate_sequence, self.gate_sequence_direction = load_gate_order(track, self.n_gates)
        self.n_obstacles = len(self.obstacles.pos)
        self.pos_limit_low = np.array(track.safety_limits["pos_limit_low"])
        self.pos_limit_high = np.array(track.safety_limits["pos_limit_high"])
        self.sensor_range = sensor_range
        self.drone_names = [f"cf{drone['id']}" for drone in drones]
        self.drone_name = self.drone_names[rank]
        self.rank = rank
        self.freq = freq
        self.device = jax.devices("cpu")[0]
        assert control_mode in ["state", "attitude"], f"Invalid control mode {control_mode}"
        self.control_mode = control_mode
        self.randomizations = randomizations
        drone_config = drones[rank]
        self.drone_parameters = load_dynamics_params(dynamics, drone_config["drone"])
        # PWM limits are firmware control parameters, separate from the dynamics parameters.
        control_params = load_control_params("mellinger", drone_config["drone"])["core"]
        self.drone_parameters.update(pwm_min=control_params["pwm_min"])
        self.drone_parameters.update(pwm_max=control_params["pwm_max"])
        self.brake = BrakeRL(self.drone_parameters)
        assert connection in ["radio", "udp"], f"Invalid connection {connection}"
        if connection == "udp":
            self.drone = Crazyflie(f"udp://127.0.0.1:{19850 + rank}", self.drone_name)
        else:
            self.drone = Crazyflie.from_radio(
                radio_id=self.rank,
                radio_channel=drone_config["channel"],
                drone_id=drone_config["id"],
                drone_name=self.drone_name,
            )
        self._ros_connector = ROSConnector(estimator_names=self.drone_names, timeout=10.0)
        # Dynamic data
        self.data = EnvData.create(
            n_drones=self.n_drones, n_gates=self.n_gates, n_obstacles=self.n_obstacles
        )
        self._jit()

    def _reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Reset the environment and return the initial observation and info."""
        options = {} if options is None else options
        # Update the position of gates and obstacles with the real positions measured from Mocap. If
        # disabled, they are equal to the nominal positions defined in the track config.
        if options.get("real_track_objects", True):
            self._update_track_poses()
            if self.randomize_track:
                self._randomize_nominal_track(seed)
        elif self.randomize_track:
            raise ValueError(
                "Randomized tracks require measured track poses. Set deploy.real_track_objects to "
                "true or disable env.track.randomize."
            )
        if options.get("check_race_track", True):
            check_race_track(
                gates_pos=self.gates.pos,
                nominal_gates_pos=self.gates.nominal_pos,
                gates_quat=self.gates.quat,
                nominal_gates_quat=self.gates.nominal_quat,
                obstacles_pos=self.obstacles.pos,
                nominal_obstacles_pos=self.obstacles.nominal_pos,
                rng_config=self.randomizations,
            )
        if options.get("check_drone_start_pos", True):
            check_drone_start_pos(
                nominal_pos=self.drones.pos[self.rank],
                real_pos=self._ros_connector.est_pos[self.drone_name],
                rng_config=self.randomizations,
                drone_name=self.drone_name,
            )
        self.data.reset(np.stack([self._ros_connector.est_pos[n] for n in self.drone_names]))

        self.drone.connect(timeout=10.0)
        self.drone.reset(arm=True)

        return self.obs(), self.info()

    def _step(self, action: NDArray) -> tuple[dict, float, bool, bool, dict]:
        """Perform a step in the environment."""
        if self.control_mode == "attitude":
            self.drone.send_action_attitude(
                action[:3], action[3], self.drone_parameters, publish_to_ros=True
            )
        else:
            self.drone.send_action_state(
                action[:3], action[3:6], action[6:9], action[9:13], action[13:16]
            )

        drone_pos = np.stack([self._ros_connector.est_pos[drone] for drone in self.drone_names])
        assert drone_pos.dtype == np.float32, "Drone position must be of type float32"
        drone_quat = np.stack([self._ros_connector.est_quat[drone] for drone in self.drone_names])
        assert drone_quat.dtype == np.float32, "Drone quaternion must be of type float32"
        # Check if the drone is in the sensor range of the gates and obstacles
        dpos = drone_pos[:, None, :2] - self.gates.pos[None, :, :2]
        self.data.gates_visited |= np.linalg.norm(dpos, axis=-1) < self.sensor_range
        dpos = drone_pos[:, None, :2] - self.obstacles.pos[None, :, :2]
        self.data.obstacles_visited |= np.linalg.norm(dpos, axis=-1) < self.sensor_range

        gate_ids = self.gate_sequence[self.data.n_gates_passed]
        gate_reverse = self.gate_sequence_direction[self.data.n_gates_passed] < 0
        gate_pos = self.gates.pos[gate_ids]
        gate_quat = self.gates.quat[gate_ids]

        with jax.default_device(self.device):  # Ensure gate_passed runs on the CPU
            passed = gate_passed(
                drone_pos, self.data.last_drone_pos, gate_pos, gate_quat, gate_reverse, (0.45, 0.45)
            )
        self.data.n_gates_passed = self.data.n_gates_passed + np.asarray(passed)
        self.data.last_drone_pos[...] = drone_pos
        self.data.taken_off |= drone_pos[self.rank, 2] > 0.1
        return self.obs(), self.reward(), self.terminated(), self.truncated(), self.info()

    def obs(self) -> dict[str, NDArray]:
        """Return the observation of the environment."""
        # If gates/obstacles are in sensor range use the actual pose, otherwise use the nominal pose
        # The actual pose is measured at the beginning of the episode and is not updated during the
        # episode. If we want to use dynamic gates/obstacles, we need to update the poses here.
        mask = self.data.gates_visited[..., None]
        gates_pos = np.where(mask, self.gates.pos, self.gates.nominal_pos).astype(np.float32)
        gates_quat = np.where(mask, self.gates.quat, self.gates.nominal_quat).astype(np.float32)
        mask = self.data.obstacles_visited[..., None]
        obstacles_pos = np.where(mask, self.obstacles.pos, self.obstacles.nominal_pos).astype(
            np.float32
        )
        drone_pos = np.stack([self._ros_connector.est_pos[drone] for drone in self.drone_names])
        drone_quat = np.stack([self._ros_connector.est_quat[drone] for drone in self.drone_names])
        drone_vel = np.stack([self._ros_connector.est_vel[drone] for drone in self.drone_names])
        drone_ang_vel = np.stack(
            [self._ros_connector.est_ang_vel[drone] for drone in self.drone_names]
        )
        gate_sequence_shape = (self.n_drones, self.gate_sequence.shape[0])
        gate_sequence = np.broadcast_to(self.gate_sequence, gate_sequence_shape)
        gate_sequence_direction = np.broadcast_to(self.gate_sequence_direction, gate_sequence_shape)
        obs = {
            "pos": drone_pos,
            "quat": drone_quat,
            "vel": drone_vel,
            "ang_vel": drone_ang_vel,
            "n_gates_passed": self.data.n_gates_passed,
            "gate_sequence": gate_sequence,
            "gate_sequence_direction": gate_sequence_direction,
            "gates_pos": gates_pos,
            "gates_quat": gates_quat,
            "gates_visited": self.data.gates_visited,
            "obstacles_pos": obstacles_pos,
            "obstacles_visited": self.data.obstacles_visited,
        }
        return obs

    def reward(self) -> float:
        """Compute the reward for the current state.

        Note:
            The current sparse reward function will most likely not work directly for training an
            agent. If you want to use reinforcement learning, you will need to define your own
            reward function.

        Returns:
            Reward for the current state.
        """
        return -1.0 * (self.data.n_gates_passed >= self.gate_sequence.shape[0])

    def terminated(self) -> NDArray:
        """Check if the episode is terminated."""
        terminated = self.data.n_gates_passed >= self.gate_sequence.shape[0]
        terminated[self.rank] |= not self.drone.is_connected
        terminated |= np.any(
            (self.pos_limit_low > self.data.last_drone_pos)
            | (self.data.last_drone_pos > self.pos_limit_high)
        )

        return terminated

    def truncated(self) -> NDArray:
        """Check if the episode is truncated."""
        return np.zeros(self.n_drones, dtype=bool)

    def info(self) -> dict:
        """Return an info dictionary containing additional information about the environment."""
        return {}

    def _update_track_poses(self):
        """Update the track poses from the motion capture system."""
        tf_names = [f"gate{i}" for i in range(1, self.n_gates + 1)]
        tf_names += [f"obstacle{i}" for i in range(1, self.n_obstacles + 1)]
        ros_connector: ROSConnector | None = None
        try:
            ros_connector = ROSConnector(tf_names=tf_names, timeout=10.0)
            pos, quat = ros_connector.tf_pos, ros_connector.tf_quat
        finally:
            if ros_connector is not None:
                ros_connector.close()
        try:
            for i in range(self.n_gates):
                self.gates.pos[i, ...] = pos[f"gate{i + 1}"]
                self.gates.quat[i, ...] = quat[f"gate{i + 1}"]
            for i in range(self.n_obstacles):
                self.obstacles.pos[i, ...] = pos[f"obstacle{i + 1}"]
        except KeyError as e:
            raise KeyError(
                f"Could not find all track objects in the ROS TF tree: {e}. Have you enabled the "
                "track objects in Vicon and started the motion capture tracking node?"
            ) from e

    def _randomize_nominal_track(self, seed: int | None = None):
        """Replace the nominal track poses with a noisy prior around the measured poses."""
        if seed is None or seed == -1:
            seed = int(np.random.default_rng().integers(0, 2**32 - 1))
        rng = np.random.default_rng(seed)
        kwargs = self.randomizations.gate_pos.kwargs
        self.gates.nominal_pos[...] = self.gates.pos - rng.uniform(
            kwargs.minval, kwargs.maxval, self.gates.pos.shape
        )
        kwargs = self.randomizations.gate_rpy.kwargs
        gates_rpy = R.from_quat(self.gates.quat).as_euler("xyz")
        gates_rpy -= rng.uniform(kwargs.minval, kwargs.maxval, gates_rpy.shape)
        self.gates.nominal_quat[...] = R.from_euler("xyz", gates_rpy).as_quat()
        kwargs = self.randomizations.obstacle_pos.kwargs
        self.obstacles.nominal_pos[...] = self.obstacles.pos - rng.uniform(
            kwargs.minval, kwargs.maxval, self.obstacles.pos.shape
        )
        for i, name in enumerate(self.drone_names):
            self.drones.pos[i, ...] = self._ros_connector.est_pos[name]
        logger.info(
            f"Synthesized nominal track (seed: {seed})\n"
            f"Gate positions:\n{self.gates.nominal_pos}\n"
            f"Obstacle positions:\n{self.obstacles.nominal_pos}"
        )

    def _jit(self):
        """JIT compile jax functions.

        We compile all jit-compiled functions at startup to avoid the overhead of compiling them
        at the first call when the drone is already in the air.
        """
        drone_pos = np.zeros((self.n_drones, 3), dtype=np.float32)
        gate_pos = np.zeros((self.n_drones, 3), dtype=np.float32)
        gate_quat = np.zeros((self.n_drones, 4), dtype=np.float32)
        reverse = np.zeros(self.n_drones, dtype=bool)
        with jax.default_device(self.device):
            jax.block_until_ready(
                gate_passed(drone_pos, drone_pos, gate_pos, gate_quat, reverse, (0.45, 0.45))
            )

    def _brake_obs(self) -> dict[str, NDArray]:
        """Latest state estimate of this drone, as the RL brake policy expects it."""
        c, n = self._ros_connector, self.drone_name
        return {
            "pos": c.est_pos[n],
            "quat": c.est_quat[n],
            "vel": c.est_vel[n],
            "ang_vel": c.est_ang_vel[n],
        }

    def _brake(self, max_duration: float = 3.0, freq: float = 50.0) -> bool:
        """Bring the drone to hover with the RL brake policy, at most for `max_duration` seconds.

        Returns:
            True if the drone was stopped, False if the policy handed over early.
        """
        self.brake.reset(self._brake_obs())
        t_next = time.perf_counter()
        for _ in range(int(max_duration * freq)):
            if not rclpy.ok() or not self.drone.is_connected:
                return False
            obs = self._brake_obs()
            if self.brake.stopped(obs):
                logger.info("RL brake stopped the drone")
                return True
            if obs["pos"][2] < self.brake.MIN_HEIGHT - 0.05:
                logger.warning("RL brake fell below its height limit, handing over")
                return False
            rpy, thrust = self.brake.compute_control(obs)
            self.drone.send_action_attitude(rpy, thrust, self.drone_parameters)
            t_next = max(t_next + 1.0 / freq, time.perf_counter())
            time.sleep(max(0.0, t_next - time.perf_counter()))
        logger.warning("RL brake did not stop the drone in time, handing over")
        return False

    def close(self):
        """Close the environment.

        If the drone has taken off, the RL brake policy first stops it, then the drone tries to
        return to the start position.
        Irrespective of succeeding or not, the drone will be stopped immediately afterwards or in
        case of errors, and close the connections to the ROSConnector. If the environment is
        closed while a KeyboardInterrupt is propagating (e.g. Ctrl-C during deployment), the drone
        is emergency-stopped immediately instead of returning to the start position.
        """
        try:
            if self.data.taken_off and not isinstance(sys.exception(), KeyboardInterrupt):
                stopped = False
                try:
                    stopped = self._brake()
                except (KeyError, ValueError, RuntimeError):
                    logger.exception("RL brake failed, handing over to return_to_start")
                obs = self.obs()
                self.drone.return_to_start(
                    self.drones.pos[self.rank],
                    {k: v[self.rank] for k, v in obs.items()},
                    check_ok=rclpy.ok,
                    # 0.15m above the frame of the highest gate
                    return_height=self.gates.pos[:, 2].max() + 0.36 + 0.15,
                    # Already stopped by the RL brake: do not fly on along the residual velocity
                    breaking_distance=0.0 if stopped else 1.0,
                )
        finally:
            try:
                self.drone.close(emergency_stop=True)
            finally:
                # Close all ROS connections
                self._ros_connector.close()


# region Single Drone Env
class RealDroneRaceEnv(RealRaceCoreEnv, Env):
    """A Gymnasium environment for controlling a real Crazyflie drone in a physical race track.

    This environment provides a standardized interface for deploying drone racing algorithms on
    physical hardware. It handles communication with the drone through the cflib2 library and tracks
    the drone's position using a motion capture system via ROS2.

    The environment maintains the same observation and action space as its simulation counterpart,
    allowing for seamless transition from simulation to real-world deployment. It processes sensor
    data, handles gate passing detection, and manages the drone's state throughout the race.

    Features:
    - Interfaces with physical Crazyflie drones through radio communication
    - Tracks drone position and orientation using motion capture data via ROS2
    - Supports both state-based and attitude-based control modes
    - Provides sensor range simulation for gates and obstacles
    - Handles automatic return-to-home behavior when the race is completed

    Note:
        This environment is designed for single-drone racing. For multi-drone racing, use the
        [RealMultiDroneRaceEnv][lsy_drone_racing.envs.real_race_env.RealMultiDroneRaceEnv] class
        instead.
    """

    def __init__(
        self,
        drones: list[dict[str, int]],
        freq: int,
        track: ConfigDict,
        randomizations: ConfigDict,
        dynamics: Dynamics,
        sensor_range: float = 0.5,
        control_mode: Literal["state", "attitude"] = "state",
        connection: Literal["radio", "udp"] = "radio",
    ):
        """Initialize the multi-drone environment.

        Action space:
            The action space is a single action vector for the drone with the environment rank.
            See [RealRaceCoreEnv][lsy_drone_racing.envs.real_race_env.RealRaceCoreEnv] for more
            information. Depending on the control mode, it is either a 16D desired drone state
            setpoint, or a 4D desired attitude and collective thrust setpoint.

        Observation space:
            The observation space is a dictionary containing the state of all drones in the race.
            It mimics exactly the observation space of
            [lsy_drone_racing.envs.drone_race.DroneRaceEnv][].

        Note:
            rclpy must be initialized before creating this environment.

        Args:
            drones: List of all drones in the race, including their channel and id.
            freq: Environment step frequency.
            track: Track configuration (see `load_track`).
            randomizations: Randomization configuration.
            dynamics: Dynamics model used to load the drone's physical parameters.
            sensor_range: Sensor range. Determines at which distance the exact position of the
                gates and obstacles is reveiled.
            control_mode: Control mode of the drone.
            connection: Send commands to the drone via radio or via UDP.
        """
        super().__init__(
            drones=drones,
            rank=0,
            freq=freq,
            track=track,
            randomizations=randomizations,
            dynamics=dynamics,
            sensor_range=sensor_range,
            control_mode=control_mode,
            connection=connection,
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Reset the environment and return the initial observation and info."""
        obs, info = self._reset(seed=seed, options=options)
        return {k: v[0, ...] for k, v in obs.items()}, info

    def step(self, action: NDArray) -> tuple[dict, float, bool, bool, dict]:
        """Perform a step in the environment.

        Args:
            action: Action to be taken by the drone.

        Returns:
            Observation, reward, terminated, truncated, and info.
        """
        obs, reward, terminated, truncated, info = self._step(action)
        return {k: v[0, ...] for k, v in obs.items()}, reward[0], terminated[0], truncated[0], info


# region Multi Drone Env
class RealMultiDroneRaceEnv(RealRaceCoreEnv, Env):
    """A Gymnasium environment for controlling a specific drone in a multi-drone physical race.

    This environment extends the functionality of `RealRaceCoreEnv` to support multi-drone racing
    scenarios. Each instance of this environment controls a single drone identified by its rank, but
    maintains awareness of all drones in the race. This allows for coordinated multi-drone
    deployments where each drone runs in a separate process with its own controller.

    The environment handles communication with the specific drone through cflib2 and tracks all
    drones' positions using a motion capture system via ROS2. It provides observations that include
    the state of all drones, allowing controllers to implement collision avoidance or cooperative
    strategies.

    Features:
    - Controls a specific drone in a multi-drone race based on its rank
    - Tracks all drones' positions and states via ROS2
    - Supports both state-based and attitude-based control modes
    - Provides sensor range simulation for gates and obstacles
    - Handles automatic return-to-home behavior when the race is completed

    Action space:
        The action space is a **single** action vector for the drone with the environment rank.
        See [RealRaceCoreEnv][lsy_drone_racing.envs.real_race_env.RealRaceCoreEnv] for more
        information.

    Warning:
        The action space differs from the action space of the simulated counterpart. This deviation
        is necessary to run different controller types at different frequencies that asynchronously
        publish ther commands to the drone.

    Observation space:
        The observation space is a dictionary containing the state of all drones in the race.
        It mimics exactly the observation space of
        [lsy_drone_racing.envs.multi_drone_race.MultiDroneRaceEnv][].

    Note:
        Each instance of this environment controls only one drone (specified by rank), but provides
        observations for all drones in the race. This allows us to run controllers at different
        frequencies for different drones. Consequently the step method applies actions only to the
    """

    def __init__(
        self,
        drones: list[dict[str, int]],
        rank: int,
        freq: int,
        track: ConfigDict,
        randomizations: ConfigDict,
        dynamics: Dynamics,
        sensor_range: float = 0.5,
        control_mode: Literal["state", "attitude"] = "state",
        connection: Literal["radio", "udp"] = "radio",
    ):
        """Initialize the multi-drone environment.

        Args:
            drones: List of all drones in the race, including their channel and id.
            rank: Rank of the drone that is controlled by this environment.
            freq: Environment step frequency.
            track: Track configuration (see `load_track`).
            randomizations: Randomization configuration.
            dynamics: Dynamics model used to load the drone's physical parameters.
            sensor_range: Sensor range. Determines at which distance the exact position of the
                gates and obstacles is reveiled.
            control_mode: Control mode of the drone.
            connection: Send commands to the drone via radio or via UDP.
        """
        super().__init__(
            drones=drones,
            rank=rank,
            freq=freq,
            track=track,
            randomizations=randomizations,
            dynamics=dynamics,
            sensor_range=sensor_range,
            control_mode=control_mode,
            connection=connection,
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Reset the environment and return the initial observation and info."""
        return self._reset(seed=seed, options=options)

    def step(self, action: NDArray) -> tuple[dict, float, bool, bool, dict]:
        """Perform a step in the environment.

        Note:
            The action is applied only to the drone with the environment rank!

        Args:
            action: Action to be taken by the drone.

        Returns:
            Observation, reward, terminated, truncated, and info.
        """
        obs, reward, terminated, truncated, info = self._step(action)
        return obs, reward[self.rank], terminated[self.rank], truncated[self.rank], info
