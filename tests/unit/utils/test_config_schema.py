from pathlib import Path
from types import ModuleType

import pytest
import toml
from pydantic import ValidationError

from lsy_drone_racing.utils import load_config, multi_schema, single_schema
from lsy_drone_racing.utils.multi_schema import Track as MultiTrack
from lsy_drone_racing.utils.single_schema import Track as SingleTrack
from lsy_drone_racing.utils.utils import validate_config

CONFIG_DIR = Path(__file__).parents[3] / "config"


def deploy(*ids: int) -> dict:
    return {
        "check_race_track": True,
        "check_drone_start_pos": True,
        "real_track_objects": True,
        "connection": "radio",
        "drones": [{"id": i, "channel": 100, "drone": "cf21B_500"} for i in ids],
    }


def minimal_config() -> dict:
    return {
        "controller": {"file": "state_controller.py"},
        "deploy": deploy(10),
        "env": {"id": "DroneRacing-v0", "control_mode": "state"},
    }


def minimal_multi_config() -> dict:
    return {
        "controller": [{"file": "a.py"}, {"file": "b.py"}],
        "deploy": deploy(10, 20),
        "env": {
            "id": "MultiDroneRacing-v0",
            "kwargs": [
                {"freq": 50, "control_mode": "attitude"},
                {"freq": 100, "control_mode": "attitude"},
            ],
        },
    }


@pytest.mark.unit
@pytest.mark.parametrize("config_file", sorted(p.name for p in CONFIG_DIR.glob("*.toml")))
def test_shipped_configs_validate(config_file: str):
    load_config(CONFIG_DIR / config_file)


@pytest.mark.unit
def test_single_defaults_are_filled():
    config = validate_config(minimal_config())
    assert config["sim"]["freq"] == 500
    assert config["env"]["freq"] == 50
    assert config["env"]["sensor_range"] == 0.7
    assert config["env"]["track"] == SingleTrack().model_dump()
    assert "disturbances" not in config["env"]
    assert "randomizations" not in config["env"]


@pytest.mark.unit
def test_multi_defaults_are_filled():
    config = validate_config(minimal_multi_config())
    assert config["env"]["track"] == MultiTrack().model_dump()
    assert config["env"]["kwargs"][0] == {
        "freq": 50,
        "sensor_range": 0.7,
        "control_mode": "attitude",
    }
    assert "disturbances" not in config["env"]


@pytest.mark.unit
@pytest.mark.parametrize("schema", [single_schema, multi_schema])
def test_switches_select_the_standard_specs(schema: ModuleType):
    config = minimal_config() if schema is single_schema else minimal_multi_config()
    config["env"]["disturbances"] = {"action": True, "dynamics": False}
    config["env"]["randomizations"] = {"gate_pos": True, "drone_mass": {"fn": "normal"}}
    env = validate_config(config)["env"]
    assert env["disturbances"] == {
        "action": schema.Env.STANDARD_DISTURBANCES["action"].model_dump(exclude_none=True)
    }
    assert env["randomizations"] == {
        "gate_pos": schema.Env.STANDARD_RANDOMIZATIONS["gate_pos"].model_dump(exclude_none=True),
        "drone_mass": {"fn": "normal"},
    }


@pytest.mark.unit
@pytest.mark.parametrize("config_file", sorted(p.name for p in CONFIG_DIR.glob("*.toml")))
def test_expanded_config_round_trips(config_file: str, tmp_path: Path):
    config = load_config(CONFIG_DIR / config_file).to_dict()
    path = tmp_path / config_file
    path.write_text(toml.dumps(config))
    assert load_config(path).to_dict() == config


@pytest.mark.unit
def test_level0_to_2_use_the_standard_track():
    standard = SingleTrack().model_dump()
    for level in ("level0.toml", "level1.toml", "level2.toml"):
        assert load_config(CONFIG_DIR / level).env.track.to_dict() == standard


@pytest.mark.unit
@pytest.mark.parametrize(
    "path",
    [
        ("sim", "frq"),
        ("env", "sensor_rnage"),
        ("env", "randomizations", "gate_poss"),
        ("env", "disturbances", "actoin"),
    ],
)
def test_unknown_field_is_rejected(path: tuple[str, ...]):
    config = minimal_config()
    node = config
    for key in path[:-1]:
        node = node.setdefault(key, {})
    node[path[-1]] = {"fn": "uniform"} if len(path) == 3 else 1
    with pytest.raises(ValidationError, match=path[-1]):
        validate_config(config)


@pytest.mark.unit
def test_controller_accepts_extra_keys():
    config = minimal_config()
    config["controller"]["checkpoint"] = "saves/policy"
    assert validate_config(config)["controller"]["checkpoint"] == "saves/policy"


@pytest.mark.unit
@pytest.mark.parametrize(
    "env_update",
    [
        {"control_mode": "position"},
        {"freq": 0},
        {"sensor_range": -1.0},
        {"track": {"gate_order": [1, 5]}},
        {"track": {"gate_order": [0]}},
        {"track": {"gate_order": [1, 2, 3]}},
        {"track": {"safety_limits": {"pos_limit_low": [3.0, -1.5, 0.0]}}},
        {"track": {"drones": [{"pos": [0.0, 0.0, 0.0]}, {"pos": [1.0, 0.0, 0.0]}]}},
    ],
)
def test_invalid_values_are_rejected(env_update: dict):
    config = minimal_config()
    config["env"].update(env_update)
    with pytest.raises(ValidationError):
        validate_config(config)


@pytest.mark.unit
@pytest.mark.parametrize(
    "section, key, value",
    [
        ("env", "freq", "50"),
        ("env", "freq", True),
        ("env", "seed", 1.0),
        ("sim", "render", "false"),
        ("randomizations", "gate_pos", 1),
    ],
)
def test_wrong_types_are_not_converted(section: str, key: str, value: object):
    config = minimal_config()
    if section == "randomizations":
        config["env"]["randomizations"] = {key: value}
    else:
        config.setdefault(section, {})[key] = value
    with pytest.raises(ValidationError):
        validate_config(config)


@pytest.mark.unit
def test_int_is_accepted_for_float():
    config = minimal_config()
    config["env"]["sensor_range"] = 1
    assert validate_config(config)["env"]["sensor_range"] == 1


@pytest.mark.unit
def test_multi_drone_counts_must_match():
    config = toml.load(CONFIG_DIR / "multi_level0.toml")
    config["env"]["kwargs"].pop()
    with pytest.raises(ValidationError, match="Drone counts must match"):
        validate_config(config)


@pytest.mark.unit
def test_deploy_section_is_required():
    config = minimal_config()
    del config["deploy"]["connection"]
    with pytest.raises(ValidationError, match="connection"):
        validate_config(config)
    del config["deploy"]
    with pytest.raises(ValidationError, match="deploy"):
        validate_config(config)


@pytest.mark.unit
def test_load_config_reports_the_file(tmp_path: Path):
    config = minimal_config()
    config["sim"] = {"frq": 500}
    path = tmp_path / "bad.toml"
    path.write_text(toml.dumps(config))
    with pytest.raises(ValueError, match="bad.toml"):
        load_config(path)
