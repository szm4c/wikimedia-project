from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ProjectConfig:
    seed: int
    paths: dict[str, str]
    training: dict[str, Any]
    columns: dict[str, str]
    submission: dict[str, Any]
    baseline: dict[str, Any]
    validation: dict[str, Any]

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> "ProjectConfig":
        config_path = Path(config_path)
        with config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        return cls(
            seed=raw.get("seed", 42),
            paths=raw.get("paths", {}),
            training=raw.get("training", {}),
            columns=raw.get("columns", {}),
            submission=raw.get("submission", {}),
            baseline=raw.get("baseline", {}),
            validation=raw.get("validation", {}),
        )

    def resolve_path(self, key: str, default: str | Path | None = None) -> Path:
        if key in self.paths:
            return Path(self.paths[key])
        if default is not None:
            return Path(default)
        available = ", ".join(sorted(self.paths.keys()))
        raise ValueError(f"Missing path key '{key}' in config. Available keys: [{available}]")
