"""Deployment tests against a drone simulated by crazyflow_itl.

Each test runs the simulator, the estimator and scripts/deploy.py as separate processes, and checks
the true drone position that the simulator publishes on /tf. Run them with
``pixi run -e crazyflow-itl itl-tests``.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

pytest.importorskip("rclpy")
pytest.importorskip("crazyflow_itl")

import rclpy  # noqa: E402
from drone_estimators.ros import ROSConnector  # noqa: E402

from lsy_drone_racing.utils import load_config  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.integration

ENV = os.environ | {"PYTHONUNBUFFERED": "1", "JAX_PLATFORMS": "cpu"}


def write_config(path: Path, controller: str, control_mode: str) -> Path:
    """Write a copy of level2.toml that deploys the controller to the simulator."""
    text = (Path(__file__).parents[2] / "config/level2.toml").read_text()
    for key, value in [
        ("connection", '"udp"'),
        ("file", f'"{controller}"'),
        ("control_mode", f'"{control_mode}"'),
    ]:
        text, n = re.subn(rf"(?m)^{key}\s*=.*$", f"{key} = {value}", text)
        assert n == 1, f"Expected one {key} entry in level2.toml, found {n}"
    path.write_text(text)
    return path


@contextmanager
def running(cmd: list[str], log: Path, cwd: Path | None = None) -> Iterator[subprocess.Popen]:
    """Run a command in its own process group and kill the whole group on exit."""
    cwd = cwd or Path(__file__).parents[2]
    with open(log, "w") as f:
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=ENV, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            yield proc
        finally:
            with suppress(ProcessLookupError):  # Whole group already exited
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


@pytest.fixture
def connector(tmp_path: Path) -> Iterator[ROSConnector]:
    """Run the simulator and estimator, and yield a connector to the drone's true pose."""
    config = load_config(Path(__file__).parents[2] / "config/level2.toml")
    drone = f"cf{config.deploy.drones[0]['id']}"
    sim_config = write_config(tmp_path / "sim.toml", "state_controller.py", "state")
    sim_cmd = [sys.executable, "scripts/crazyflow_itl_sim.py", "--config", str(sim_config)]
    est_cmd = [
        sys.executable,
        "-m",
        "drone_estimators.ros.node",
        "--drone_name",
        drone,
        "--estimator_type",
        "ukf",
    ]
    rclpy.init()
    try:
        with (
            running(sim_cmd, tmp_path / "sim.log"),
            running(est_cmd, tmp_path / "estimator.log", cwd=tmp_path),
        ):
            # Returns once the sim publishes the drone on /tf and the estimator its state
            connector = ROSConnector(tf_names=[drone], estimator_names=[drone], timeout=30.0)
            try:
                yield connector
            finally:
                connector.close()
    finally:
        rclpy.shutdown()
        for log in sorted(tmp_path.glob("*.log")):
            print(f"===== {log.name} =====\n{log.read_text(errors='replace')[-3000:]}")


@pytest.mark.parametrize(
    ("controller", "mode", "t_max"),
    [  # t_max mirrors _t_total of the controllers
        ("state_controller.py", "state", 22.5),
        ("attitude_controller.py", "attitude", 22.5),
        ("attitude_mpc.py", "attitude", 18.75),
    ],
)
def test_track_completion(
    connector: ROSConnector, tmp_path: Path, controller: str, mode: str, t_max: float
):
    """The drone passes all gates within the trajectory time, then returns to its start."""
    track = load_config(Path(__file__).parents[2] / "config/level2.toml").env.track
    drone = connector.tf_names[0]
    config = write_config(tmp_path / "config.toml", controller, mode)

    # Act: record the true position until deploy.py exits
    pos = []
    cmd = [sys.executable, "scripts/deploy.py", "--config", str(config)]
    with running(cmd, tmp_path / "deploy.log") as deploy:
        deadline = time.monotonic() + 90.0
        while deploy.poll() is None and time.monotonic() < deadline:
            pos.append(connector.tf_pos[drone])
            time.sleep(0.01)
        exit_code = deploy.poll()
    pos = np.array(pos)

    # Assert
    assert exit_code == 0, f"deploy.py exited with {exit_code} (None: timeout), see deploy.log"
    match = re.search(r"Track time: ([0-9.]+)s", (tmp_path / "deploy.log").read_text())
    assert match, "Drone did not pass all gates"
    assert float(match[1]) < t_max, f"Last gate after {match[1]} s"
    return_height = max(g["pos"][2] for g in track.gates) + 0.36 + 0.15  # As in real_race_env
    assert pos[:, 2].max() == pytest.approx(return_height, abs=0.1), "Wrong return height"
    start = np.array(track.drones[0]["pos"])
    assert np.linalg.norm(pos[-1, :2] - start[:2]) < 0.2, "Did not land at the start"
    assert pos[-1, 2] < 0.15, "Did not land"


def test_keyboard_interrupt(connector: ROSConnector, tmp_path: Path):
    """Ctrl-C during the flight stops the motors at once."""
    drone = connector.tf_names[0]
    config = write_config(tmp_path / "config.toml", "state_controller.py", "state")
    cmd = [sys.executable, "scripts/deploy.py", "--config", str(config)]
    with running(cmd, tmp_path / "deploy.log") as deploy:
        # Arrange: wait until the drone is in flight
        deadline = time.monotonic() + 30.0
        while (
            connector.tf_pos[drone][2] < 0.5
            and deploy.poll() is None
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert connector.tf_pos[drone][2] >= 0.5, "Drone did not take off, see deploy.log"

        # Act: send Ctrl-C and wait up to 0.5 s for the drone to drop
        deploy.send_signal(signal.SIGINT)
        t0 = time.monotonic()
        while connector.tf_pos[drone][2] >= 0.1 and time.monotonic() - t0 < 0.5:
            time.sleep(0.01)
        z = connector.tf_pos[drone][2]
        exit_code = deploy.wait(timeout=10.0)

    # Assert
    assert z < 0.1, f"Drone still at {z:.2f} m 0.5 s after Ctrl-C"
    assert exit_code == -signal.SIGINT, f"deploy.py exited with {exit_code}"
    assert "KeyboardInterrupt" in (tmp_path / "deploy.log").read_text()
