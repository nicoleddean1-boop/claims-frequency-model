"""Load configs/config.yaml."""

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the YAML config and turn the `paths` entries into absolute Paths."""
    config = yaml.safe_load(Path(path).read_text())
    config["paths"] = {k: ROOT / v for k, v in config["paths"].items()}
    return config
