"""Central point for loading information from configs/ files."""

import yaml

from pathlib import Path

# Load the config file
ROOT = Path(__file__).resolve().parents[2]
config = yaml.safe_load((ROOT / "configs" / "train.yml").read_text())


def get_path(key: str) -> Path:
    """Return the config defined path for the requested key."""

    directory = Path(config[key]).expanduser()
    directory.mkdir(parents=True, exist_ok=True)

    return directory


def get_classes_list():

    return config["classes_list"]
