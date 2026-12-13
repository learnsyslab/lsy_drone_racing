"""Launch script for the real race.

Usage:

python deploy.py <path/to/controller.py> <path/to/config.toml>

"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import gymnasium
import numpy as np
import rclpy

from lsy_drone_racing.envs.race_core import RaceCoreEnv
from lsy_drone_racing.utils import load_config, load_controller
from lsy_drone_racing.utils.deploy_viewer import DeployViewer

if TYPE_CHECKING:
    from lsy_drone_racing.envs.real_race_env import RealDroneRaceEnv

logger = logging.getLogger(__name__)


def main(config: str = "level2.toml", controller: str | None = None, render: bool = False):
    """Deployment script to run the controller on the real drone.

    Args:
        config: Path to the competition configuration. Assumes the file is in `config/`.
        controller: The name of the controller file in `lsy_drone_racing/control/` or None. If None,
         the controller specified in the config file is used.
        render: Show a live MuJoCo window that mirrors the real race from mocap data.
    """
    rclpy.init()
    config = load_config(Path(__file__).parents[1] / "config" / config)
    if controller is not None:
        config.controller.file = controller

    env: RealDroneRaceEnv = gymnasium.make(
        "RealDroneRacing-v0",
        drones=config.deploy.drones,
        freq=config.env.freq,
        track=config.env.track,
        randomizations=config.env.randomizations,
        dynamics=config.sim.dynamics,
        sensor_range=config.env.sensor_range,
        control_mode=config.env.control_mode,
        connection=config.deploy.connection,
    )
    viewer = None
    try:
        if render:
            viewer_sim_config = config.sim.copy_and_resolve_references()
            viewer_sim_config.drone = config.deploy.drones[0]["drone"]
            viewer_sim_config.camera = -1
            viewer_env = RaceCoreEnv(
                n_envs=1,
                n_drones=1,
                freq=config.env.freq,
                sim_config=viewer_sim_config,
                sensor_range=config.env.sensor_range,
                track=config.env.track,
                control_mode=config.env.control_mode,
                seed=config.env.seed,
                device="cpu",
            )
            viewer = DeployViewer(viewer_env)
            viewer.warm_up()

        obs, info = env.reset(seed=config.env.seed, options=config.deploy)
        next_obs = obs  # Set next_obs to avoid errors when the loop never enters

        if render:
            viewer.set_track(
                gates_pos=env.unwrapped.gates.pos,
                gates_quat=env.unwrapped.gates.quat,
                obstacles_pos=env.unwrapped.obstacles.pos,
            )
            viewer.update(obs["pos"], obs["quat"])

        control_path = Path(__file__).parents[1] / "lsy_drone_racing/control"
        controller_path = control_path / config.controller.file
        controller_cls = load_controller(controller_path)
        controller = controller_cls(obs, info, config)
        max_speed = 0.0
        start_time = time.perf_counter()
        while rclpy.ok():
            t_loop = time.perf_counter()
            obs, info = env.unwrapped.obs(), env.unwrapped.info()
            obs = {k: v[0] for k, v in obs.items()}
            action = controller.compute_control(obs, info)
            next_obs, reward, terminated, truncated, info = env.step(action)
            max_speed = max(max_speed, float(np.linalg.norm(next_obs["vel"])))
            if render:
                viewer.update(next_obs["pos"], next_obs["quat"])
            controller_finished = controller.step_callback(
                action, next_obs, reward, terminated, truncated, info
            )
            if terminated or truncated or controller_finished:
                break
            if (dt := (time.perf_counter() - t_loop)) < (1 / config.env.freq):
                time.sleep(1 / config.env.freq - dt)
            else:
                exc = dt - 1 / config.env.freq
                logger.warning(f"Controller execution time exceeded loop frequency by {exc:.3f}s.")
        ep_time = time.perf_counter() - start_time
        finished_track = next_obs["n_gates_passed"] == next_obs["gate_sequence"].shape[0]
        logger.info(f"Track time: {ep_time:.3f}s" if finished_track else "Task not completed")
        logger.info(f"Max speed: {max_speed:.2f} m/s")
    finally:
        env.close()
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("jax").setLevel(logging.ERROR)
    logger.setLevel(logging.INFO)
    logging.getLogger("lsy_drone_racing").setLevel(logging.INFO)
    fire.Fire(main)
