from __future__ import annotations

import json
import os
import random
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git_hash(project_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _package_version(name: str) -> str:
    try:
        import importlib

        m = importlib.import_module(name)
        return str(getattr(m, "__version__", "unknown"))
    except Exception as exc:
        return f"missing: {exc.__class__.__name__}"


def collect_environment_metadata(project_root: Path, seed: int) -> dict[str, Any]:
    return {
        "timestamp_utc": utc_now_iso(),
        "seed": seed,
        "git_commit": _git_hash(project_root),
        "package_versions": {
            "python": os.sys.version,
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "torch": _package_version("torch"),
            "torchvision": _package_version("torchvision"),
            "timm": _package_version("timm"),
            "sklearn": _package_version("sklearn"),
            "scipy": _package_version("scipy"),
            "statsmodels": _package_version("statsmodels"),
        },
    }


def write_run_metadata(project_root: Path, stage: str, seed: int) -> Path:
    out_dir = project_root / "outputs" / "run_metadata"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stage}_metadata.json"
    payload = collect_environment_metadata(project_root, seed)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _safe_scalar(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or (v is None):
        return v
    return json.dumps(v, ensure_ascii=False)


@dataclass
class ExperimentLogPaths:
    csv_path: Path
    jsonl_path: Path
    event_json_path: Path


def append_experiment_log(project_root: Path, payload: dict[str, Any]) -> ExperimentLogPaths:
    out_dir = project_root / "outputs" / "run_metadata"
    exp_dir = out_dir / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    event = dict(payload)
    event.setdefault("timestamp_utc", utc_now_iso())
    event.setdefault("host_project_root", str(project_root))

    # JSONL append.
    jsonl_path = out_dir / "experiment_registry.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")

    # Event JSON for easy per-experiment lookup.
    ts = str(event["timestamp_utc"]).replace(":", "").replace("-", "").replace(".", "")
    stage = str(event.get("stage", "unknown")).strip() or "unknown"
    run_tag = str(event.get("run_tag", "untagged")).strip() or "untagged"
    event_json_path = exp_dir / f"{ts}_{stage}_{run_tag}.json"
    event_json_path.write_text(json.dumps(event, indent=2, ensure_ascii=False), encoding="utf-8")

    # CSV registry append/update with normalized scalar fields.
    csv_path = out_dir / "experiment_registry.csv"
    row = {k: _safe_scalar(v) for k, v in event.items()}
    if csv_path.exists():
        prev = pd.read_csv(csv_path)
        cur = pd.DataFrame([row])
        merged = pd.concat([prev, cur], ignore_index=True)
    else:
        merged = pd.DataFrame([row])
    merged.to_csv(csv_path, index=False)

    return ExperimentLogPaths(csv_path=csv_path, jsonl_path=jsonl_path, event_json_path=event_json_path)
