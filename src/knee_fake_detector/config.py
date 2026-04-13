from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


CONFIG_FILES = (
    "paths.yaml",
    "data.yaml",
    "preprocess.yaml",
    "train.yaml",
    "eval.yaml",
    "reader_study.yaml",
    "manuscript.yaml",
)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def save_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def load_configs(project_root: Path) -> dict[str, dict[str, Any]]:
    cfg_dir = project_root / "configs"
    out: dict[str, dict[str, Any]] = {}
    for name in CONFIG_FILES:
        key = name.replace(".yaml", "")
        path = cfg_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Missing config file: {path}")
        out[key] = load_yaml(path)
    return out


def resolve_path(path_value: str | Path, project_root: Path) -> Path:
    p = Path(path_value)
    if p.is_absolute():
        return p
    return (project_root / p).resolve()
