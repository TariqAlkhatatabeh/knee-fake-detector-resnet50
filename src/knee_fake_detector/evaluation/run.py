from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import stats

from knee_fake_detector.evaluation.metrics import bootstrap_metrics, compute_binary_metrics, delong_auroc_ci
from knee_fake_detector.io_utils import ensure_dir, imread_color, imread_gray, read_csv, write_csv, write_text
from knee_fake_detector.models.resnet50 import build_resnet50
from knee_fake_detector.preprocess.run import _preprocess_primary, _save_processed
from knee_fake_detector.runtime import append_experiment_log
from knee_fake_detector.training.run import (
    _build_local_exploratory_split,
    build_local_exploratory_components,
    _prepare_roi_freq_paths,
    _prepare_roi_paths,
    _resolve_detector_preprocess_mode,
)


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def _resolve_run_tag() -> str:
    raw = str(os.environ.get("KFD_RUN_TAG", "")).strip()
    if not raw:
        return ""
    tag = re.sub(r"[^a-zA-Z0-9_\-]+", "_", raw)
    tag = tag.strip("._-")
    return tag


def _find_latest_local_run_tag(project_root: Path, local_prefix: str = "models_local") -> str:
    outputs_root = project_root / "outputs"
    if not outputs_root.exists():
        return ""
    cands: list[tuple[float, str]] = []
    for d in outputs_root.iterdir():
        if not d.is_dir():
            continue
        name = d.name
        if not name.startswith(local_prefix):
            continue
        has_ckpt = False
        for sd in d.glob("seed_*"):
            if (sd / "best.pt").exists():
                has_ckpt = True
                break
        if not has_ckpt:
            continue
        tag = name.replace("models_", "", 1)
        cands.append((d.stat().st_mtime, tag))
    if not cands:
        return ""
    cands.sort(key=lambda t: t[0], reverse=True)
    return cands[0][1]


def _resolve_eval_run_tag(project_root: Path, cfg: dict[str, dict[str, Any]]) -> str:
    env_tag = _resolve_run_tag()
    if env_tag:
        return env_tag
    run_sel = cfg.get("eval", {}).get("run_selection", {}) or {}
    mode = str(run_sel.get("default_local_run", "latest")).strip().lower()
    if mode == "latest":
        pref = str(run_sel.get("local_prefix", "models_local")).strip() or "models_local"
        return _find_latest_local_run_tag(project_root, local_prefix=pref)
    return ""


def _model_output_root(project_root: Path, run_tag: str) -> Path:
    if run_tag:
        return project_root / "outputs" / f"models_{run_tag}"
    return project_root / "outputs" / "models"


def _eval_output_root(project_root: Path, run_tag: str) -> Path:
    if run_tag:
        return project_root / "outputs" / f"evaluation_{run_tag}"
    return project_root / "outputs" / "evaluation"


def lock_threshold_real_specificity(real_probs: np.ndarray, specificity_target: float = 0.95) -> float:
    real_probs = np.asarray(real_probs, dtype=np.float32)
    if real_probs.size == 0:
        raise ValueError("real_probs is empty")
    q = float(np.clip(specificity_target, 0.0, 1.0))
    return float(np.quantile(real_probs, q))


def _to_tensor(path: str) -> torch.Tensor:
    img = imread_color(path)
    if img is None:
        img = np.zeros((299, 299, 3), dtype=np.uint8)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (299, 299), interpolation=cv2.INTER_LINEAR)
    x = img.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))
    return torch.from_numpy(x)


def _load_models(model_root: Path, seeds: list[int], device: torch.device) -> list[torch.nn.Module]:
    models = []
    for seed in seeds:
        ckpt = model_root / f"seed_{seed}" / "best.pt"
        if not ckpt.exists():
            continue
        model = build_resnet50(pretrained=False)
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["model"], strict=False)
        model.to(device).eval()
        models.append(model)
    return models


def _infer_probs(
    df: pd.DataFrame,
    models: list[torch.nn.Module],
    device: torch.device,
    batch_size: int = 64,
    path_col: str = "processed_primary_path",
) -> np.ndarray:
    if df.empty:
        return np.asarray([], dtype=np.float32)
    probs = []
    if path_col not in df.columns:
        path_col = "processed_primary_path"
    paths = df[path_col].astype(str).tolist()
    for i in range(0, len(paths), batch_size):
        batch_paths = paths[i : i + batch_size]
        x = torch.stack([_to_tensor(p) for p in batch_paths]).to(device)
        with torch.no_grad():
            seed_probs = []
            for model in models:
                logits = model(x).squeeze(1)
                seed_probs.append(torch.sigmoid(logits).detach().cpu().numpy())
            if not seed_probs:
                batch_prob = np.zeros((len(batch_paths),), dtype=np.float32)
            else:
                batch_prob = np.mean(np.stack(seed_probs, axis=0), axis=0)
        probs.extend(batch_prob.tolist())
    return np.asarray(probs, dtype=np.float32)


def _label_vector(df: pd.DataFrame) -> np.ndarray:
    return np.asarray([1 if str(v).lower() == "fake" else 0 for v in df["label_real_fake"].tolist()], dtype=np.int64)


def _report_set(
    name: str,
    y_true: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    boot_n: int,
    ece_bins: int,
) -> dict[str, Any]:
    m = compute_binary_metrics(y_true, prob, threshold=threshold, ece_bins=ece_bins)
    m["set_name"] = name
    if int(boot_n) > 0:
        m["ci95"] = bootstrap_metrics(y_true, prob, threshold=threshold, n_boot=boot_n, ece_bins=ece_bins)
    else:
        m["ci95"] = {}
    return m


def _with_required_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    required = [
        "image_id",
        "file_path",
        "source_dataset",
        "label_real_fake",
        "patient_id",
        "public_split_group",
        "local_split_group",
        "kl_grade",
        "processed_primary_path",
    ]
    for c in required:
        if c not in out.columns:
            out[c] = ""
    return out


def _infer_model_input_spec(
    project_root: Path,
    run_tag: str,
    cfg: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any], str]:
    # Default to current config.
    mode, mode_cfg, path_col = _resolve_detector_preprocess_mode(cfg)
    if not run_tag:
        return mode, mode_cfg, path_col

    rep = project_root / "reports" / "training" / f"resnet50_training_summary_{run_tag}.md"
    if not rep.exists():
        return mode, mode_cfg, path_col
    try:
        txt = rep.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return mode, mode_cfg, path_col

    mode_m = re.search(r"-\s*preprocessing_mode:\s*([^\r\n]+)", txt)
    col_m = re.search(r"-\s*model_input_path_col:\s*([^\r\n]+)", txt)
    report_mode = str(mode_m.group(1)).strip().lower() if mode_m else ""
    report_col = str(col_m.group(1)).strip() if col_m else ""
    if report_mode in {"roi_only", "roi", "knee_roi"}:
        mode = "roi_only"
        mode_cfg = (cfg.get("train", {}).get("detector_preprocess", {}).get("roi_only", {}) or {}).copy()
        path_col = report_col or str(mode_cfg.get("output_col", "processed_roi_path"))
    elif report_mode in {"roi_freq_harmonized", "roi_freq", "roi_harmonized", "knee_roi_freq"}:
        mode = "roi_freq_harmonized"
        mode_cfg = (cfg.get("train", {}).get("detector_preprocess", {}).get("roi_freq_harmonized", {}) or {}).copy()
        roi_cfg = (mode_cfg.get("roi_only", {}) or {}).copy()
        if not roi_cfg:
            roi_cfg = (cfg.get("train", {}).get("detector_preprocess", {}).get("roi_only", {}) or {}).copy()
        mode_cfg["roi_only"] = roi_cfg
        path_col = report_col or str(mode_cfg.get("output_col", "processed_roi_freq_path"))
    elif report_mode in {"primary", ""}:
        mode = "primary"
        mode_cfg = {}
        path_col = report_col or "processed_primary_path"
    return mode, mode_cfg, (path_col or "processed_primary_path")


def _prepare_rows_for_model_input(
    project_root: Path,
    rows: pd.DataFrame,
    cfg: dict[str, dict[str, Any]],
    input_mode: str,
    input_mode_cfg: dict[str, Any],
    path_col: str,
) -> pd.DataFrame:
    if rows.empty:
        return rows.copy()
    out = rows.copy()
    if path_col not in out.columns:
        out[path_col] = ""
    if input_mode == "primary":
        if "processed_primary_path" not in out.columns:
            out["processed_primary_path"] = ""
        out = _process_rows(project_root, out, cfg)
        out[path_col] = out["processed_primary_path"].astype(str)
        out = out[out[path_col].astype(str).str.strip() != ""].copy()
        return out
    if input_mode == "roi_only":
        out = _prepare_roi_paths(project_root, out, input_mode_cfg, path_col=path_col)
        out = out[out[path_col].astype(str).str.strip() != ""].copy()
        return out
    if input_mode == "roi_freq_harmonized":
        roi_col = str(input_mode_cfg.get("roi_input_col", "processed_roi_path")).strip() or "processed_roi_path"
        roi_cfg = (input_mode_cfg.get("roi_only", {}) or {}).copy()
        out = _prepare_roi_paths(project_root, out, roi_cfg, path_col=roi_col)
        out = _prepare_roi_freq_paths(project_root, out, input_mode_cfg, path_col=path_col)
        out = out[out[path_col].astype(str).str.strip() != ""].copy()
        return out
    # Unknown mode fallback.
    out = _process_rows(project_root, out, cfg)
    out[path_col] = out["processed_primary_path"].astype(str)
    out = out[out[path_col].astype(str).str.strip() != ""].copy()
    return out


def _process_rows(
    project_root: Path,
    rows: pd.DataFrame,
    cfg: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    if rows.empty:
        return rows.copy()
    out = rows.copy()
    if "processed_primary_path" not in out.columns:
        out["processed_primary_path"] = ""
    pre_cfg = cfg["preprocess"]["primary"]
    for i, row in out.iterrows():
        p = str(row.get("processed_primary_path", "")).strip()
        if p and Path(p).exists():
            continue
        src = imread_gray(str(row["file_path"]))
        if src is None:
            continue
        proc = _preprocess_primary(src, pre_cfg)
        split_tag = str(row.get("public_split_group", "") or row.get("local_split_group", "") or "unsplit")
        dst = (
            project_root
            / "data"
            / "processed"
            / "primary"
            / str(row.get("source_dataset", "unknown"))
            / split_tag
            / f"{row['image_id']}.png"
        )
        _save_processed(proc, dst)
        out.at[i, "processed_primary_path"] = str(dst.resolve())
    return out


def _append_manifest_rows(
    all_df: pd.DataFrame,
    add_df: pd.DataFrame,
) -> pd.DataFrame:
    if add_df.empty:
        return all_df
    base = all_df.copy()
    keys = set(zip(base["source_dataset"].astype(str), base["image_id"].astype(str)))
    missing = add_df[
        ~add_df.apply(lambda r: (str(r["source_dataset"]), str(r["image_id"])) in keys, axis=1)
    ].copy()
    if missing.empty:
        return base
    return pd.concat([base, missing], ignore_index=True)


def _build_processed_lookup(df: pd.DataFrame) -> dict[tuple[str, str], dict[str, Any]]:
    if df.empty:
        return {}
    req = ["source_dataset", "image_id", "processed_primary_path", "file_path", "local_split_group", "public_split_group"]
    for c in req:
        if c not in df.columns:
            df[c] = ""
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for _, r in df.iterrows():
        key = (str(r.get("source_dataset", "")), str(r.get("image_id", "")))
        if key not in lookup:
            lookup[key] = {
                "processed_primary_path": str(r.get("processed_primary_path", "")),
                "file_path": str(r.get("file_path", "")),
                "local_split_group": str(r.get("local_split_group", "")),
                "public_split_group": str(r.get("public_split_group", "")),
            }
    return lookup


def _load_single_benchmark_processed(
    project_root: Path,
    cfg: dict[str, dict[str, Any]],
    processed_lookup: dict[tuple[str, str], dict[str, Any]],
) -> pd.DataFrame:
    bench_path = project_root / "reports" / "review_app" / "single_benchmark_manifest.csv"
    if not bench_path.exists():
        return pd.DataFrame()
    bench = read_csv(bench_path)
    if bench.empty:
        return pd.DataFrame()

    dist_root = project_root / "reports" / "review_app" / "dist"
    rows = []
    for _, r in bench.iterrows():
        image_id = str(r.get("image_id", "")).strip()
        origin_source = str(r.get("source_dataset", "")).strip().lower()
        key = (origin_source, image_id)
        mapped = processed_lookup.get(key, {})
        mapped_proc = str(mapped.get("processed_primary_path", "")).strip()
        mapped_file = str(mapped.get("file_path", "")).strip()

        fp = str(r.get("file_path", "")).strip() or mapped_file
        if (not fp) or (not Path(fp).exists()):
            rel = str(r.get("asset_rel_path", "")).strip()
            if rel:
                p2 = dist_root / Path(rel)
                if p2.exists():
                    fp = str(p2.resolve())

        proc_path = ""
        proc_source = ""
        if mapped_proc and Path(mapped_proc).exists():
            proc_path = mapped_proc
            proc_source = "processed_pool_lookup"
        elif fp and Path(fp).exists():
            proc_source = "reprocessed_from_raw_or_asset"
        else:
            proc_source = "missing"

        rows.append(
            {
                "image_id": image_id,
                "case_id": str(r.get("case_id", "")),
                "case_index": r.get("case_index", ""),
                "set_id": str(r.get("set_id", "")),
                "batch_id": str(r.get("batch_id", "")),
                "file_path": fp,
                "source_dataset": "single_benchmark",
                "label_real_fake": str(r.get("label_real_fake", "")).lower(),
                "patient_id": "",
                "public_split_group": "",
                "local_split_group": str(r.get("set_id", "SINGLE-BENCHMARK-v1")),
                "kl_grade": r.get("kl_grade", ""),
                "processed_primary_path": proc_path,
                "benchmark_source_dataset": origin_source,
                "benchmark_manifest_file_path": str(r.get("file_path", "")),
                "processed_lookup_path": mapped_proc,
                "processed_lookup_local_split_group": str(mapped.get("local_split_group", "")),
                "processed_lookup_public_split_group": str(mapped.get("public_split_group", "")),
                "processed_path_source": proc_source,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = _process_rows(project_root, out, cfg)
    out["processed_primary_path"] = out["processed_primary_path"].astype(str).str.strip()
    missing = out[out["processed_primary_path"] == ""].copy()
    if not missing.empty:
        missing_path = project_root / "outputs" / "evaluation" / "single_benchmark_missing_processed_rows.csv"
        write_csv(missing_path, missing)
        raise RuntimeError(
            "Single benchmark contains rows without processed_primary_path after strict lookup/process. "
            f"Missing rows: {len(missing)}. See {missing_path}."
        )
    return out


def _load_extra_source_manifest(project_root: Path, source_dataset: str) -> pd.DataFrame:
    mapping = {
        "oai_fake": project_root / "data" / "manifests" / "oai_fake_manifest_split.csv",
        "local_fake": project_root / "data" / "manifests" / "local_fake_manifest_raw.csv",
        "pitt_fake": project_root / "data" / "manifests" / "pitt_manifest_split.csv",
        "prezja_fake": project_root / "data" / "manifests" / "prezja_manifest_split.csv",
    }
    p = mapping.get(source_dataset)
    if p is None or not p.exists():
        return pd.DataFrame()
    try:
        return _with_required_cols(read_csv(p))
    except Exception:
        return pd.DataFrame()


def _detector_sources(cfg: dict[str, dict[str, Any]]) -> tuple[str, str, str]:
    dev = (cfg.get("train", {}).get("development_data", {}) or {})
    real_source = str(dev.get("real_source", "oai_public"))
    fake_source = str(dev.get("fake_source", "oai_fake"))
    fallback_fake = str(dev.get("fallback_fake_source", "pitt_fake"))
    return real_source, fake_source, fallback_fake


def _has_both_classes(df: pd.DataFrame) -> bool:
    if df.empty or "label_real_fake" not in df.columns:
        return False
    y = df["label_real_fake"].astype(str).str.lower().unique().tolist()
    return ("real" in y) and ("fake" in y)


def _resolve_lock_source(cfg: dict[str, dict[str, Any]]) -> str:
    env = str(os.environ.get("KFD_EVAL_LOCK_SOURCE", "")).strip()
    if env:
        return env.lower()
    return str(cfg["eval"]["threshold"].get("lock_source", "public_val_real_oai")).strip().lower()


def _resolve_eval_seeds(cfg: dict[str, dict[str, Any]]) -> list[int]:
    env = str(os.environ.get("KFD_SEEDS", "")).strip()
    if env:
        raw = [t.strip() for t in env.replace(";", ",").split(",")]
        seeds: list[int] = []
        seen: set[int] = set()
        for tok in raw:
            if not tok:
                continue
            try:
                v = int(tok)
            except Exception as exc:
                raise RuntimeError(f"Invalid KFD_SEEDS token '{tok}'. Use comma-separated integers.") from exc
            if v not in seen:
                seeds.append(v)
                seen.add(v)
        if not seeds:
            raise RuntimeError("KFD_SEEDS was provided but no valid integer seeds were parsed.")
        return seeds
    return [int(s) for s in cfg["train"]["seeds"]]


def _get_threshold_lock_rows(
    df: pd.DataFrame,
    cfg: dict[str, dict[str, Any]],
    lock_source: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if lock_source in {"public_val_real_oai", "oai_val_real"}:
        rows = df[
            (df["source_dataset"].astype(str) == "oai_public")
            & (df["public_split_group"].astype(str) == "val")
            & (df["label_real_fake"].astype(str).str.lower() == "real")
        ].copy()
        return rows, {"lock_source": "public_val_real_oai"}

    if lock_source in {"local_exploratory_val_real", "local_val_real"}:
        _, val_df, meta = _build_local_exploratory_split(df, cfg)
        rows = val_df[val_df["label_real_fake"].astype(str).str.lower() == "real"].copy()
        return rows, {
            "lock_source": "local_exploratory_val_real",
            "split_meta": meta,
        }

    raise ValueError(f"Unsupported threshold lock source: {lock_source}")


def _build_balanced_mixed_set(
    real_df: pd.DataFrame,
    fake_df: pd.DataFrame,
    seed: int,
    fake_target_n: int,
    tag: str,
) -> pd.DataFrame:
    if real_df.empty or fake_df.empty:
        return pd.DataFrame()
    if len(fake_df) < int(fake_target_n):
        raise RuntimeError(
            f"{tag}: fake pool too small for balanced sampling without replacement "
            f"(need={fake_target_n}, have={len(fake_df)})."
        )
    fake_take = fake_df.sample(n=int(fake_target_n), random_state=seed).copy()
    mix = pd.concat([real_df.copy(), fake_take], ignore_index=True)
    return mix


def _score_distribution(prob: np.ndarray) -> dict[str, float]:
    x = np.asarray(prob, dtype=np.float32)
    if x.size == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "p5": float("nan"),
            "p25": float("nan"),
            "p50": float("nan"),
            "p75": float("nan"),
            "p95": float("nan"),
            "max": float("nan"),
        }
    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "p5": float(np.quantile(x, 0.05)),
        "p25": float(np.quantile(x, 0.25)),
        "p50": float(np.quantile(x, 0.50)),
        "p75": float(np.quantile(x, 0.75)),
        "p95": float(np.quantile(x, 0.95)),
        "max": float(np.max(x)),
    }


def _wilson_ci(successes: int, total: int, alpha: float = 0.95) -> dict[str, float]:
    n = int(total)
    k = int(successes)
    if n <= 0:
        return {"low": float("nan"), "high": float("nan"), "method": "wilson"}
    z = float(stats.norm.ppf(1.0 - (1.0 - float(alpha)) / 2.0))
    phat = float(k) / float(n)
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    margin = (z * np.sqrt((phat * (1.0 - phat) / n) + (z * z) / (4.0 * n * n))) / denom
    low = max(0.0, float(center - margin))
    high = min(1.0, float(center + margin))
    return {"low": low, "high": high, "method": "wilson"}


def _bootstrap_auroc_ci(
    y_true: np.ndarray,
    prob: np.ndarray,
    alpha: float = 0.95,
    n_boot: int = 2000,
    seed: int = 20260412,
) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob).astype(float)
    if y.size == 0 or len(np.unique(y)) < 2:
        return {"low": float("nan"), "high": float("nan"), "method": "bootstrap"}
    rng = np.random.default_rng(seed)
    aucs: list[float] = []
    n = int(len(y))
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        pp = p[idx]
        m = compute_binary_metrics(yy, pp, threshold=0.5, ece_bins=10)
        v = float(m.get("auroc", float("nan")))
        if np.isfinite(v):
            aucs.append(v)
    if not aucs:
        return {"low": float("nan"), "high": float("nan"), "method": "bootstrap"}
    low_q = (1.0 - float(alpha)) / 2.0
    high_q = 1.0 - low_q
    return {
        "low": float(np.quantile(aucs, low_q)),
        "high": float(np.quantile(aucs, high_q)),
        "method": "bootstrap",
    }


def _attach_external_ci(
    met: dict[str, Any],
    y_true: np.ndarray,
    prob: np.ndarray,
    alpha: float = 0.95,
) -> None:
    cm = met.get("confusion_matrix", {}) or {}
    tn = int(cm.get("tn", 0))
    fp = int(cm.get("fp", 0))
    fn = int(cm.get("fn", 0))
    tp = int(cm.get("tp", 0))
    ci95: dict[str, Any] = {}
    n_spec = tn + fp
    n_sens = tp + fn
    n_acc = tn + fp + fn + tp
    if n_spec > 0:
        ci95["specificity"] = _wilson_ci(tn, n_spec, alpha=alpha)
    if n_sens > 0:
        ci95["sensitivity"] = _wilson_ci(tp, n_sens, alpha=alpha)
    if n_acc > 0:
        ci95["accuracy"] = _wilson_ci(tp + tn, n_acc, alpha=alpha)
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob).astype(float)
    if len(np.unique(y)) >= 2 and np.isfinite(float(met.get("auroc", float("nan")))):
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        auroc = float(met["auroc"])
        lo, hi = delong_auroc_ci(auroc, n_pos=n_pos, n_neg=n_neg, alpha=alpha)
        if np.isfinite(lo) and np.isfinite(hi):
            ci95["auroc"] = {"low": float(lo), "high": float(hi), "method": "delong"}
        else:
            ci95["auroc"] = _bootstrap_auroc_ci(y, p, alpha=alpha)
    met["ci95_external"] = ci95
    # Merge into ci95 for a single downstream accessor without clobbering bootstrap intervals.
    if not isinstance(met.get("ci95"), dict):
        met["ci95"] = {}
    for k, v in ci95.items():
        if k not in met["ci95"] or not isinstance(met["ci95"].get(k), dict):
            met["ci95"][k] = v


def run_evaluation(project_root: Path, cfg: dict[str, dict[str, Any]]) -> None:
    manifest_path = project_root / "data" / "manifests" / "manifest_all_processed.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Missing manifest_all_processed.csv. Run preprocess first.")

    run_tag = _resolve_eval_run_tag(project_root, cfg)
    model_root = _model_output_root(project_root, run_tag=run_tag)
    eval_out_root = _eval_output_root(project_root, run_tag=run_tag)
    report_root = project_root / "reports" / "evaluation"
    ensure_dir(eval_out_root)
    ensure_dir(report_root)
    suffix = f"_{run_tag}" if run_tag else ""

    eval_manifest_cols = {
        "image_id",
        "file_path",
        "source_dataset",
        "label_real_fake",
        "patient_id",
        "public_split_group",
        "local_split_group",
        "kl_grade",
        "processed_primary_path",
        "processed_roi_path",
        "processed_roi_freq_path",
        "parent_source_id",
        "generator_family",
        "accepted_attempt",
        "generation_run_id",
        "network_pkl",
    }
    df = pd.read_csv(
        manifest_path,
        usecols=lambda c: c in eval_manifest_cols,
        low_memory=False,
    )
    df = _with_required_cols(df)
    real_source, fake_source_requested, fake_fallback = _detector_sources(cfg)
    input_mode, input_mode_cfg, input_path_col = _infer_model_input_spec(project_root, run_tag=run_tag, cfg=cfg)

    # Ensure required sources exist in processed manifest.
    for src in [fake_source_requested, fake_fallback, "local_fake", "oai_fake", "pitt_fake", "prezja_fake"]:
        extra = _load_extra_source_manifest(project_root, src)
        if extra.empty:
            continue
        if input_mode == "primary":
            extra = _process_rows(project_root, extra, cfg)
        df = _append_manifest_rows(df, extra)

    # Keep full rows for run-aware preprocessing branch preparation.
    write_csv(manifest_path, df)

    seeds = _resolve_eval_seeds(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = _load_models(model_root, seeds, device=device)
    if not models:
        raise FileNotFoundError(f"No trained checkpoints found in {model_root}")

    ece_bins = int(cfg["eval"]["metrics"].get("ece_bins", 10))
    boot_n = int(cfg["eval"]["metrics"].get("bootstrap_replicates", 2000))
    specificity_target = float(cfg["eval"]["threshold"].get("lock_specificity_target", 0.95))
    lock_source = _resolve_lock_source(cfg)

    # Threshold lock source can be OAI val real or local exploratory val real.
    lock_rows, lock_meta = _get_threshold_lock_rows(df, cfg, lock_source=lock_source)
    lock_rows = _prepare_rows_for_model_input(
        project_root,
        lock_rows,
        cfg,
        input_mode=input_mode,
        input_mode_cfg=input_mode_cfg,
        path_col=input_path_col,
    )
    p_val_real = _infer_probs(lock_rows, models, device=device, path_col=input_path_col)
    if len(p_val_real) == 0:
        raise RuntimeError(f"No samples available for threshold lock source: {lock_source}")
    threshold = lock_threshold_real_specificity(p_val_real, specificity_target=specificity_target)

    fake_source_used = "local_fake"

    threshold_payload = {
        "threshold": threshold,
        "lock_rule": "95% specificity on selected real validation lock source",
        "lock_source": lock_meta.get("lock_source", lock_source),
        "specificity_target": specificity_target,
        "n_lock_real": int(len(p_val_real)),
        "fake_source_requested": fake_source_requested,
        "fake_source_used": fake_source_used,
        "run_tag": run_tag if run_tag else "baseline",
        "model_root": str(model_root),
        "input_mode": input_mode,
        "input_path_col": input_path_col,
    }
    if "split_meta" in lock_meta:
        threshold_payload["lock_split_meta"] = lock_meta["split_meta"]
    (eval_out_root / "threshold_lock.json").write_text(
        json.dumps(threshold_payload, indent=2),
        encoding="utf-8",
    )
    threshold_md = "# Detector Threshold Lock\n\n"
    threshold_md += f"- lock_rule: {threshold_payload['lock_rule']}\n"
    threshold_md += f"- lock_source: {threshold_payload.get('lock_source', lock_source)}\n"
    threshold_md += f"- specificity_target: {specificity_target}\n"
    threshold_md += f"- locked_threshold: {threshold}\n"
    threshold_md += f"- n_lock_real: {len(p_val_real)}\n"
    threshold_md += f"- fake_source_requested: {fake_source_requested}\n"
    threshold_md += f"- fake_source_used: {fake_source_used}\n"
    threshold_md += f"- run_tag: {run_tag if run_tag else 'baseline'}\n"
    threshold_md += f"- model_root: `{model_root}`\n"
    threshold_md += f"- input_mode: {input_mode}\n"
    threshold_md += f"- input_path_col: {input_path_col}\n"
    if "split_meta" in lock_meta:
        threshold_md += f"- lock_split_meta: {lock_meta['split_meta']}\n"
    write_text(report_root / f"detector_threshold_lock{suffix}.md", threshold_md)

    # LOCAL-first held-out in-domain sets.
    local_test_real = df[
        (df["source_dataset"].astype(str) == "local_real")
        & (df["local_split_group"].astype(str) == "Local-Test")
        & (df["label_real_fake"].astype(str).str.lower() == "real")
    ].copy()
    split_parts = build_local_exploratory_components(df, cfg)
    local_fake_holdout = split_parts.get("benchmark_holdout_fake_df", pd.DataFrame()).copy()
    if local_fake_holdout.empty:
        local_fake_holdout = split_parts.get("holdout_fake_df", pd.DataFrame()).copy()
    local_fake_holdout = local_fake_holdout[
        local_fake_holdout["label_real_fake"].astype(str).str.lower() == "fake"
    ].copy()
    heldout_local_mixed = pd.concat([local_test_real.copy(), local_fake_holdout.copy()], ignore_index=True)

    split_accounting = {
        "real_local_test_n": int(len(local_test_real)),
        "fake_holdout_eval_n": int(len(local_fake_holdout)),
        "heldout_local_mixed_n": int(len(heldout_local_mixed)),
        "split_meta": split_parts.get("meta", {}),
        "note": (
            "Held-out in-domain mixed set uses Local-Test real + fake holdout pool "
            "(benchmark_holdout_fake_df when available), disjoint from fake train/val."
        ),
    }
    (eval_out_root / "local_split_accounting.json").write_text(
        json.dumps(split_accounting, indent=2),
        encoding="utf-8",
    )
    split_md = "# Local Split Accounting\n\n"
    split_md += f"- real_local_test_n: {split_accounting['real_local_test_n']}\n"
    split_md += f"- fake_holdout_eval_n: {split_accounting['fake_holdout_eval_n']}\n"
    split_md += f"- heldout_local_mixed_n: {split_accounting['heldout_local_mixed_n']}\n"
    split_md += f"- split_meta: {split_accounting['split_meta']}\n"
    split_md += f"- note: {split_accounting['note']}\n"
    write_text(report_root / f"local_split_accounting{suffix}.md", split_md)

    # External cross-source pools.
    oai_real_all = df[
        (df["source_dataset"].astype(str) == "oai_public")
        & (df["label_real_fake"].astype(str).str.lower() == "real")
    ].copy()
    pitt_fake_all = df[
        (df["source_dataset"].astype(str) == "pitt_fake")
        & (df["label_real_fake"].astype(str).str.lower() == "fake")
    ].copy()
    prezja_fake_all = df[
        (df["source_dataset"].astype(str) == "prezja_fake")
        & (df["label_real_fake"].astype(str).str.lower() == "fake")
    ].copy()

    sampling_cfg = cfg.get("eval", {}).get("sampling", {}) or {}
    mix_seed = int(sampling_cfg.get("mixed_balance_seed", 20260407))
    oai_n = int(len(oai_real_all))
    mixed_oai_pitt = _build_balanced_mixed_set(
        real_df=oai_real_all,
        fake_df=pitt_fake_all,
        seed=mix_seed + 1,
        fake_target_n=oai_n,
        tag="oai_real_vs_pitt_fake_balanced",
    )
    mixed_oai_prezja = _build_balanced_mixed_set(
        real_df=oai_real_all,
        fake_df=prezja_fake_all,
        seed=mix_seed + 2,
        fake_target_n=oai_n,
        tag="oai_real_vs_prezja_fake_balanced",
    )

    sets_cfg = cfg.get("eval", {}).get("sets", {}) or {}
    raw_set_map: dict[str, pd.DataFrame] = {}
    if bool(sets_cfg.get("heldout_local_real_only", True)):
        raw_set_map["heldout_local_real_only"] = local_test_real
    if bool(sets_cfg.get("heldout_local_mixed", True)):
        raw_set_map["heldout_local_mixed"] = heldout_local_mixed
    if bool(sets_cfg.get("external_oai_real_only", True)):
        raw_set_map["external_oai_real_only"] = oai_real_all
    if bool(sets_cfg.get("external_pitt_fake_only", True)):
        raw_set_map["external_pitt_fake_only"] = pitt_fake_all
    if bool(sets_cfg.get("external_prezja_fake_only", True)):
        raw_set_map["external_prezja_fake_only"] = prezja_fake_all
    if bool(sets_cfg.get("external_oai_real_vs_pitt_fake_balanced", True)):
        raw_set_map["external_oai_real_vs_pitt_fake_balanced"] = mixed_oai_pitt
    if bool(sets_cfg.get("external_oai_real_vs_prezja_fake_balanced", True)):
        raw_set_map["external_oai_real_vs_prezja_fake_balanced"] = mixed_oai_prezja

    set_map: dict[str, pd.DataFrame] = {}
    for name, sdf in raw_set_map.items():
        prepped = _prepare_rows_for_model_input(
            project_root,
            sdf,
            cfg,
            input_mode=input_mode,
            input_mode_cfg=input_mode_cfg,
            path_col=input_path_col,
        )
        if not prepped.empty:
            set_map[name] = prepped

    metrics_map: dict[str, dict[str, Any]] = {}
    score_dist_map: dict[str, dict[str, float]] = {}
    ci_policy = cfg.get("eval", {}).get("ci_policy", {}) or {}
    primary_only_ci = bool(ci_policy.get("bootstrap_2000_primary_only", True))
    primary_sets = set(str(x) for x in (ci_policy.get("primary_sets", []) or []))
    for name, sdf in set_map.items():
        if sdf.empty:
            continue
        prob = _infer_probs(sdf, models, device=device, path_col=input_path_col)
        y_true = _label_vector(sdf)
        use_ci = (not primary_only_ci) or (name in primary_sets)
        met = _report_set(
            name=name,
            y_true=y_true,
            prob=prob,
            threshold=threshold,
            boot_n=(boot_n if use_ci else 0),
            ece_bins=ece_bins,
        )
        # Add 95% CI coverage for external and mixed sets without changing in-domain bootstrap policy.
        if not use_ci:
            _attach_external_ci(met, y_true=y_true, prob=prob, alpha=0.95)
        met["ci_enabled"] = bool(use_ci)
        metrics_map[name] = met

        pred_df = sdf.copy()
        pred_df["prob_fake"] = prob
        pred_df["pred_label"] = np.where(pred_df["prob_fake"] >= threshold, "fake", "real")
        keep_cols = [
            c
            for c in [
                "image_id",
                "source_dataset",
                "label_real_fake",
                "local_split_group",
                "public_split_group",
                "kl_grade",
                input_path_col,
                "prob_fake",
                "pred_label",
            ]
            if c in pred_df.columns
        ]
        write_csv(eval_out_root / f"{name}_predictions.csv", pred_df[keep_cols])
        score_dist_map[name] = _score_distribution(prob)

    rows = []
    for name, met in metrics_map.items():
        rows.append(
            {
                "set_name": name,
                "n": met.get("n"),
                "auroc": met.get("auroc"),
                "auroc_ci_low": ((met.get("ci95") or {}).get("auroc") or {}).get("low"),
                "auroc_ci_high": ((met.get("ci95") or {}).get("auroc") or {}).get("high"),
                "auprc": met.get("auprc"),
                "accuracy": met.get("accuracy"),
                "accuracy_ci_low": ((met.get("ci95") or {}).get("accuracy") or {}).get("low"),
                "accuracy_ci_high": ((met.get("ci95") or {}).get("accuracy") or {}).get("high"),
                "balanced_accuracy": met.get("balanced_accuracy"),
                "sensitivity": met.get("sensitivity"),
                "sensitivity_ci_low": ((met.get("ci95") or {}).get("sensitivity") or {}).get("low"),
                "sensitivity_ci_high": ((met.get("ci95") or {}).get("sensitivity") or {}).get("high"),
                "specificity": met.get("specificity"),
                "specificity_ci_low": ((met.get("ci95") or {}).get("specificity") or {}).get("low"),
                "specificity_ci_high": ((met.get("ci95") or {}).get("specificity") or {}).get("high"),
                "ppv": met.get("ppv"),
                "npv": met.get("npv"),
                "f1": met.get("f1"),
                "brier": met.get("brier"),
                "ece": met.get("ece"),
                "ci_enabled": met.get("ci_enabled", False),
            }
        )
    summary_df = pd.DataFrame(rows)
    write_csv(eval_out_root / "metrics_summary.csv", summary_df)
    (eval_out_root / "metrics_summary.json").write_text(
        json.dumps(metrics_map, indent=2),
        encoding="utf-8",
    )
    (eval_out_root / "score_distributions.json").write_text(
        json.dumps(score_dist_map, indent=2),
        encoding="utf-8",
    )

    # Keep legacy internal report path but point to LOCAL in-domain summary.
    internal_md = "# Internal Detector Report\n\n"
    internal_md += f"- threshold_locked: {threshold}\n"
    internal_md += f"- run_tag: {run_tag if run_tag else 'baseline'}\n"
    internal_md += f"- input_mode: {input_mode}\n"
    internal_md += f"- input_path_col: {input_path_col}\n"
    internal_md += f"- heldout_fake_source: benchmark_holdout_fake_df (fallback holdout_fake_df)\n"
    if "heldout_local_mixed" in metrics_map:
        met = metrics_map["heldout_local_mixed"]
        internal_md += f"- n_heldout_local_mixed: {met.get('n')}\n"
        internal_md += f"- auroc: {met.get('auroc')}\n"
        internal_md += f"- specificity: {met.get('specificity')}\n"
        internal_md += f"- sensitivity: {met.get('sensitivity')}\n"
        internal_md += f"- accuracy: {met.get('accuracy')}\n"
    else:
        internal_md += "- status: skipped (missing heldout_local_mixed rows)\n"
    write_text(report_root / f"internal_detector_report{suffix}.md", internal_md)

    external_md = "# External Detector Report\n\n"
    external_md += "_This report is organized as held-out in-domain and external cross-source stress tests._\n\n"
    external_md += f"- threshold_locked: {threshold}\n"
    external_md += f"- run_tag: {run_tag if run_tag else 'baseline'}\n"
    external_md += f"- input_mode: {input_mode}\n"
    external_md += f"- input_path_col: {input_path_col}\n"
    external_md += "\n## Held-out In-domain\n\n"
    for set_name, title in [
        ("heldout_local_real_only", "Local-Test real-only"),
        ("heldout_local_mixed", "Local-Test real + Local-Fake"),
    ]:
        if set_name not in metrics_map:
            external_md += f"### {title}\n- status: skipped (missing rows)\n\n"
            continue
        met = metrics_map[set_name]
        external_md += f"### {title}\n"
        external_md += f"- n: {met.get('n')}\n"
        external_md += f"- auroc: {met.get('auroc')}\n"
        external_md += f"- specificity: {met.get('specificity')}\n"
        external_md += f"- sensitivity: {met.get('sensitivity')}\n"
        external_md += f"- accuracy: {met.get('accuracy')}\n"
        ci = met.get("ci95", {}) or {}
        external_md += f"- ci95_specificity: {ci.get('specificity')}\n"
        external_md += f"- ci95_sensitivity: {ci.get('sensitivity')}\n"
        external_md += f"- ci95_accuracy: {ci.get('accuracy')}\n"
        external_md += f"- ci_enabled: {met.get('ci_enabled')}\n\n"

    external_md += "## External Cross-source\n\n"
    for set_name, title in [
        ("external_oai_real_only", "OAI real-only (all real)"),
        ("external_pitt_fake_only", "Pitt fake-only"),
        ("external_prezja_fake_only", "Prezja fake-only"),
        ("external_oai_real_vs_pitt_fake_balanced", "OAI real + Pitt fake (balanced 1:1)"),
        ("external_oai_real_vs_prezja_fake_balanced", "OAI real + Prezja fake (balanced 1:1)"),
    ]:
        if set_name not in metrics_map:
            external_md += f"### {title}\n- status: skipped (missing rows)\n\n"
            continue
        met = metrics_map[set_name]
        external_md += f"### {title}\n"
        external_md += f"- n: {met.get('n')}\n"
        external_md += f"- auroc: {met.get('auroc')}\n"
        external_md += f"- specificity: {met.get('specificity')}\n"
        external_md += f"- sensitivity: {met.get('sensitivity')}\n"
        external_md += f"- accuracy: {met.get('accuracy')}\n"
        ci = met.get("ci95", {}) or {}
        external_md += f"- ci95_auroc: {ci.get('auroc')}\n"
        external_md += f"- ci95_specificity: {ci.get('specificity')}\n"
        external_md += f"- ci95_sensitivity: {ci.get('sensitivity')}\n"
        external_md += f"- ci95_accuracy: {ci.get('accuracy')}\n"
        external_md += f"- ci_enabled: {met.get('ci_enabled')}\n\n"

    external_md += "## Score Distribution Summary (prob_fake)\n\n"
    for set_name, title in [
        ("heldout_local_real_only", "Local-Test real"),
        ("external_oai_real_only", "OAI real"),
        ("external_pitt_fake_only", "Pitt fake"),
        ("external_prezja_fake_only", "Prezja fake"),
    ]:
        dist = score_dist_map.get(set_name)
        if not dist:
            external_md += f"### {title}\n- status: unavailable\n\n"
            continue
        external_md += f"### {title}\n"
        external_md += f"- n: {dist.get('n')}\n"
        external_md += f"- mean/std: {dist.get('mean')} / {dist.get('std')}\n"
        external_md += (
            f"- min,p5,p25,p50,p75,p95,max: {dist.get('min')}, {dist.get('p5')}, {dist.get('p25')}, "
            f"{dist.get('p50')}, {dist.get('p75')}, {dist.get('p95')}, {dist.get('max')}\n\n"
        )

    stress_rows = []
    for name in [
        "external_oai_real_only",
        "external_pitt_fake_only",
        "external_prezja_fake_only",
        "external_oai_real_vs_pitt_fake_balanced",
        "external_oai_real_vs_prezja_fake_balanced",
    ]:
        met = metrics_map.get(name, {})
        stress_rows.append(
            {
                "set_name": name,
                "n": met.get("n"),
                "auroc": met.get("auroc"),
                "sensitivity": met.get("sensitivity"),
                "specificity": met.get("specificity"),
                "accuracy": met.get("accuracy"),
            }
        )
    stress_df = pd.DataFrame(stress_rows)
    write_csv(eval_out_root / "external_cross_source_summary.csv", stress_df)
    if not stress_df.empty:
        external_md += "## Consolidated Cross-source Stress Summary\n\n"
        external_md += "```\n" + stress_df.to_string(index=False) + "\n```\n"

    write_text(report_root / f"external_detector_report{suffix}.md", external_md)

    append_experiment_log(
        project_root,
        {
            "stage": "evaluate",
            "run_tag": run_tag if run_tag else "baseline",
            "model_root": str(model_root),
            "evaluation_root": str(eval_out_root),
            "threshold_source": "local_validation_95spec"
            if str(threshold_payload.get("lock_source", "")).lower() in {"local_exploratory_val_real", "local_val_real"}
            else str(threshold_payload.get("lock_source", "unknown")),
            "lock_source": str(threshold_payload.get("lock_source", lock_source)),
            "locked_threshold": float(threshold),
            "specificity_target": float(specificity_target),
            "n_lock_real": int(len(p_val_real)),
            "input_mode": input_mode,
            "input_path_col": input_path_col,
            "metrics_summary_csv": str((eval_out_root / "metrics_summary.csv").resolve()),
            "metrics_summary_json": str((eval_out_root / "metrics_summary.json").resolve()),
            "threshold_lock_json": str((eval_out_root / "threshold_lock.json").resolve()),
            "internal_report_md": str((report_root / f"internal_detector_report{suffix}.md").resolve()),
            "external_report_md": str((report_root / f"external_detector_report{suffix}.md").resolve()),
            "metrics_by_set": {
                k: {
                    "n": v.get("n"),
                    "auroc": v.get("auroc"),
                    "accuracy": v.get("accuracy"),
                    "sensitivity": v.get("sensitivity"),
                    "specificity": v.get("specificity"),
                }
                for k, v in metrics_map.items()
            },
            "lock_split_meta": lock_meta.get("split_meta", {}),
            "local_split_accounting": split_accounting,
        },
    )
