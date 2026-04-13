from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from knee_fake_detector.data.schema import MANIFEST_COLUMNS, empty_record
from knee_fake_detector.io_utils import ensure_dir, imread_gray, imwrite_image, read_csv, write_csv, write_text


def _load_gray(path: str) -> np.ndarray | None:
    return imread_gray(path)


def _mask_borders(img: np.ndarray) -> np.ndarray:
    out = img.copy()
    h, w = out.shape
    border = max(1, int(min(h, w) * 0.03))
    fill = float(np.median(out))

    out[:border, :] = fill
    out[-border:, :] = fill
    out[:, :border] = fill
    out[:, -border:] = fill

    ch = max(1, int(h * 0.15))
    cw = max(1, int(w * 0.15))
    out[:ch, :cw] = fill
    out[:ch, -cw:] = fill
    return out


def _percentile_clip(img: np.ndarray, low: float, high: float) -> np.ndarray:
    lo, hi = np.percentile(img, [low, high])
    if hi <= lo:
        return img.astype(np.float32)
    return np.clip(img, lo, hi).astype(np.float32)


def _to_three_channel(img_norm: np.ndarray) -> np.ndarray:
    return np.stack([img_norm, img_norm, img_norm], axis=-1)


def _preprocess_primary(gray: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    x = gray.astype(np.float32)
    if cfg.get("border_mask", True):
        x = _mask_borders(x)
    x = _percentile_clip(x, float(cfg["percentile_clip_low"]), float(cfg["percentile_clip_high"]))
    x = (x - x.min()) / max(float(x.max() - x.min()), 1e-6)
    h, w = int(cfg["resize_h"]), int(cfg["resize_w"])
    x = cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
    return _to_three_channel(x)


def _preprocess_clahe(gray: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    x = gray.astype(np.uint8)
    clahe = cv2.createCLAHE(
        clipLimit=float(cfg.get("clahe_clip_limit", 2.0)),
        tileGridSize=(
            int(cfg.get("clahe_tile_grid_size", 8)),
            int(cfg.get("clahe_tile_grid_size", 8)),
        ),
    )
    x = clahe.apply(x).astype(np.float32)
    x = _percentile_clip(x, float(cfg["percentile_clip_low"]), float(cfg["percentile_clip_high"]))
    x = (x - x.min()) / max(float(x.max() - x.min()), 1e-6)
    h, w = int(cfg["resize_h"]), int(cfg["resize_w"])
    x = cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
    return _to_three_channel(x)


def _save_processed(x: np.ndarray, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    arr = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    imwrite_image(out_path, bgr)


def _with_manifest_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in MANIFEST_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    return out


def _load_optional_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    try:
        return _with_manifest_columns(read_csv(path))
    except Exception:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)


def _load_single_benchmark_rows(project_root: Path) -> pd.DataFrame:
    manifest_path = project_root / "reports" / "review_app" / "single_benchmark_manifest.csv"
    if not manifest_path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    try:
        src = read_csv(manifest_path)
    except Exception:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    if src.empty:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    dist_root = project_root / "reports" / "review_app" / "dist"
    rows: list[dict[str, Any]] = []
    for _, r in src.iterrows():
        file_path = str(r.get("file_path", "")).strip()
        case_id = str(r.get("case_id", "")).strip()
        asset_rel = str(r.get("asset_rel_path", "")).strip()
        if (not file_path) or (not Path(file_path).exists()):
            if asset_rel:
                fp = dist_root / Path(asset_rel)
                if fp.exists():
                    file_path = str(fp.resolve())
        if not file_path:
            continue

        rec = empty_record()
        rec.update(
            {
                "image_id": case_id if case_id else str(r.get("image_id", "")),
                "file_path": file_path,
                "source_dataset": "single_benchmark",
                "label_real_fake": str(r.get("label_real_fake", "")).lower(),
                "patient_id": "",
                "visit_id_or_timepoint": "",
                "knee_side": "unknown",
                "view_type": "APPA_assumed",
                "kl_grade": r.get("kl_grade", ""),
                "acquisition_date": "",
                "local_split_group": str(r.get("set_id", "SINGLE-BENCHMARK-v1")),
                "public_split_group": "",
                "generator_family": "",
                "parent_source_id": str(r.get("image_id", "")),
                "qc_status": "frozen_benchmark",
                "notes": "single_benchmark_frozen_case",
            }
        )
        rec["set_id"] = str(r.get("set_id", ""))
        rec["batch_id"] = str(r.get("batch_id", ""))
        rec["case_id"] = case_id
        rec["case_index"] = r.get("case_index", "")
        rec["benchmark_source_dataset"] = str(r.get("source_dataset", ""))
        rec["benchmark_image_id"] = str(r.get("image_id", ""))
        rec["asset_rel_path"] = asset_rel
        rows.append(rec)
    if not rows:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    return _with_manifest_columns(pd.DataFrame(rows))


def _process_mode(df: pd.DataFrame, out_root: Path, mode_name: str, mode_cfg: dict[str, Any]) -> pd.Series:
    out_paths: list[str] = []
    for _, row in df.iterrows():
        src = str(row["file_path"])
        img = _load_gray(src)
        if img is None:
            out_paths.append("")
            continue

        if mode_name == "primary":
            y = _preprocess_primary(img, mode_cfg)
        else:
            y = _preprocess_clahe(img, mode_cfg)

        split_tag = str(row.get("public_split_group", "")) or str(row.get("local_split_group", "")) or "unsplit"
        rel_dir = out_root / mode_name / str(row["source_dataset"]) / split_tag
        out_path = rel_dir / f"{row['image_id']}.png"
        _save_processed(y, out_path)
        out_paths.append(str(out_path.resolve()))
    return pd.Series(out_paths)


def _write_qc_panels(project_root: Path, df: pd.DataFrame, mode: str, n_per_source: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    qc_dir = project_root / "reports" / "qc"
    ensure_dir(qc_dir)
    for source, sub in df.groupby("source_dataset"):
        if sub.empty:
            continue
        k = min(len(sub), n_per_source)
        sampled = sub.sample(n=k, random_state=seed) if len(sub) > k else sub
        fig, axes = plt.subplots(k, 2, figsize=(8, 3 * k))
        if k == 1:
            axes = np.array([axes])
        for i, (_, row) in enumerate(sampled.iterrows()):
            raw = _load_gray(str(row["file_path"]))
            proc = _load_gray(str(row[f"processed_{mode}_path"]))
            if raw is None:
                raw = np.zeros((299, 299), dtype=np.uint8)
            if proc is None:
                proc = np.zeros((299, 299), dtype=np.uint8)
            axes[i, 0].imshow(raw, cmap="gray")
            axes[i, 0].set_title(f"Raw: {row['image_id']}")
            axes[i, 0].axis("off")
            axes[i, 1].imshow(proc, cmap="gray")
            axes[i, 1].set_title(f"{mode}: {row['image_id']}")
            axes[i, 1].axis("off")
        fig.tight_layout()
        fig.savefig(qc_dir / f"qc_{mode}_{source}.png", dpi=150)
        plt.close(fig)


def run_preprocess(project_root: Path, cfg: dict[str, dict[str, Any]]) -> None:
    manifest_path = project_root / "data" / "manifests" / "manifest_all_split.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Missing manifest_all_split.csv. Run build-manifest and split first.")

    base_df = _with_manifest_columns(read_csv(manifest_path))
    oai_fake_df = _load_optional_manifest(project_root / "data" / "manifests" / "oai_fake_manifest_split.csv")
    local_fake_df = _load_optional_manifest(project_root / "data" / "manifests" / "local_fake_manifest_raw.csv")
    benchmark_df = _load_single_benchmark_rows(project_root)

    df = pd.concat([base_df, oai_fake_df, local_fake_df, benchmark_df], ignore_index=True)
    if "image_id" not in df.columns:
        raise RuntimeError("Manifest rows are missing image_id.")
    df = df.drop_duplicates(subset=["source_dataset", "image_id", "file_path"], keep="first").reset_index(drop=True)
    out_root = project_root / "data" / "processed"
    ensure_dir(out_root)

    pre = cfg["preprocess"]
    df["processed_primary_path"] = _process_mode(df, out_root, "primary", pre["primary"])
    df["processed_sensitivity_path"] = _process_mode(df, out_root, "sensitivity", pre["sensitivity"])

    write_csv(project_root / "data" / "manifests" / "manifest_all_processed.csv", df)
    _write_qc_panels(
        project_root,
        df[df["processed_primary_path"].astype(str) != ""],
        mode="primary",
        n_per_source=int(pre.get("qc", {}).get("panels_per_dataset", 20)),
        seed=int(pre.get("qc", {}).get("random_seed", 20260330)),
    )
    _write_qc_panels(
        project_root,
        df[df["processed_sensitivity_path"].astype(str) != ""],
        mode="sensitivity",
        n_per_source=int(pre.get("qc", {}).get("panels_per_dataset", 20)),
        seed=int(pre.get("qc", {}).get("random_seed", 20260330)),
    )

    txt = "# Preprocessing QC Report\n\n"
    txt += f"- processed rows: {len(df)}\n"
    txt += f"- primary ready: {(df['processed_primary_path'].astype(str) != '').sum()}\n"
    txt += f"- sensitivity ready: {(df['processed_sensitivity_path'].astype(str) != '').sum()}\n"
    write_text(project_root / "reports" / "qc" / "preprocessing_report.md", txt)
