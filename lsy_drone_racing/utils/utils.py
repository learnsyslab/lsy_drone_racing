"""Utility module."""

from __future__ import annotations

import importlib.util
import inspect
import logging
import sys
from typing import TYPE_CHECKING, Type

import toml
from ml_collections import ConfigDict
from pydantic import ValidationError

from lsy_drone_racing.control.controller import Controller
from lsy_drone_racing.utils.multi_schema import MultiRaceConfig
from lsy_drone_racing.utils.single_schema import RaceConfig

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

logger = logging.getLogger(__name__)


def load_controller(path: Path) -> Type[Controller]:
    """Load the controller module from the given path and return the Controller class.

    Args:
        path: Path to the controller module.
    """
    assert path.exists(), f"Controller file not found: {path}"
    assert path.is_file(), f"Controller path is not a file: {path}"
    spec = importlib.util.spec_from_file_location("controller", path)
    controller_module = importlib.util.module_from_spec(spec)
    sys.modules["controller"] = controller_module
    spec.loader.exec_module(controller_module)

    def filter(mod: Any) -> bool:
        """Filter function to identify valid controller classes.

        Args:
            mod: Any attribute of the controller module to be checked.
        """
        subcls = inspect.isclass(mod) and issubclass(mod, Controller)
        return subcls and mod.__module__ == controller_module.__name__

    controllers = inspect.getmembers(controller_module, filter)
    controllers = [c for _, c in controllers if issubclass(c, Controller)]
    assert len(controllers) > 0, f"No controller found in {path}. Have you subclassed Controller?"
    assert len(controllers) == 1, f"Multiple controllers found in {path}. Only one is allowed."
    controller_module.Controller = controllers[0]
    assert issubclass(controller_module.Controller, Controller)

    try:
        return controller_module.Controller
    except ImportError as e:
        raise e


def load_config(path: Path) -> ConfigDict:
    """Load and validate the race config file.

    Args:
        path: Path to the config file.

    Returns:
        The configuration with the defaults of ``single_schema`` or ``multi_schema`` filled in.
    """
    assert path.exists(), f"Configuration file not found: {path}"
    assert path.suffix == ".toml", f"Configuration file has to be a TOML file: {path}"

    with open(path, "r") as f:
        raw = toml.load(f)
    try:
        return ConfigDict(validate_config(raw))
    except ValidationError as e:
        raise ValueError(f"Invalid configuration file {path}:\n{e}") from e


def validate_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate a parsed race config and return it with all defaults filled in.

    Args:
        raw: The parsed TOML file.

    Returns:
        The expanded configuration. ``env.id`` selects the single- or multi-drone schema. Values
        of the wrong type are rejected instead of converted; integers are accepted for floats.
    """
    env = raw.get("env")
    multi = isinstance(env, dict) and env.get("id") == "MultiDroneRacing-v0"
    model = MultiRaceConfig if multi else RaceConfig
    return model.model_validate(raw, strict=True).model_dump(exclude_none=True)
