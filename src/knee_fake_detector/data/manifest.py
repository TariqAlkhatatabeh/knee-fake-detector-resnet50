from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from knee_fake_detector.config import resolve_path
from knee_fake_detector.data.schema import MANIFEST_COLUMNS, empty_record
from knee_fake_detector.io_utils import write_csv, write_text


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _safe_image_size(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as im:
            w, h = im.size
        return h, w
    except Exception:
        return -1, -1


def _iter_images(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]


def _row_hash(path: Path) -> str:
    return hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:10]


def _scan_oai(oai_root: Path, exclude_dirs: set[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    split_dirs = [d for d in oai_root.iterdir() if d.is_dir() and d.name not in exclude_dirs]
    pattern = re.compile(r"^([0-9]+)([LR])$")
    for split_dir in split_dirs:
        for grade_dir in [d for d in split_dir.iterdir() if d.is_dir()]:
            kl_grade = grade_dir.name if grade_dir.name.isdigit() else ""
            for img in _iter_images(grade_dir):
                m = pattern.match(img.stem)
                patient_id = m.group(1) if m else img.stem
                side = m.group(2) if m else "unknown"
                h, w = _safe_image_size(img)
                r = empty_record()
                r.update(
                    {
                        "image_id": f"oai_{img.stem}",
                        "file_path": str(img.resolve()),
                        "source_dataset": "oai_public",
                        "label_real_fake": "real",
                        "patient_id": patient_id,
                        "knee_side": side,
                        "view_type": "APPA_assumed",
                        "kl_grade": int(kl_grade) if str(kl_grade).isdigit() else "",
                        "image_height": h,
                        "image_width": w,
                        "notes": f"origin_folder={split_dir.name}; regenerated_split_required",
                    }
                )
                r["split_group_key"] = patient_id
                rows.append(r)
    return pd.DataFrame(rows)


def _scan_pitt(pitt_root: Path, include_dirs: list[str], chunk_size: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    kl_proxy_map = {"KL01": 1, "KL234": 3}
    for bucket in include_dirs:
        d = pitt_root / bucket
        if not d.exists():
            continue
        images = sorted(_iter_images(d))
        for idx, img in enumerate(images):
            chunk_id = f"{bucket}_{idx // max(1, chunk_size):06d}"
            h, w = _safe_image_size(img)
            r = empty_record()
            r.update(
                {
                    "image_id": f"pitt_{img.stem}_{_row_hash(img)}",
                    "file_path": str(img.resolve()),
                    "source_dataset": "pitt_fake",
                    "label_real_fake": "fake",
                    "patient_id": "",
                    "knee_side": "unknown",
                    "view_type": "APPA_assumed",
                    "kl_grade": kl_proxy_map.get(bucket, ""),
                    "generator_family": "pitt_synthetic",
                    "parent_source_id": chunk_id,
                    "image_height": h,
                    "image_width": w,
                    "notes": "no_true_parent_ids; exploratory_proxy_chunking_enabled",
                }
            )
            r["split_group_key"] = chunk_id
            rows.append(r)
    return pd.DataFrame(rows)


def _scan_prezja(prezja_root: Path, include_dirs: list[str], chunk_size: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    kl_proxy_map = {"KL01_160K": 1, "KL234_160K": 3}
    for bucket in include_dirs:
        d = prezja_root / bucket
        if not d.exists():
            continue
        images = sorted(_iter_images(d))
        for idx, img in enumerate(images):
            chunk_id = f"{bucket}_{idx // max(1, chunk_size):06d}"
            h, w = _safe_image_size(img)
            r = empty_record()
            r.update(
                {
                    "image_id": f"prezja_{img.stem}_{_row_hash(img)}",
                    "file_path": str(img.resolve()),
                    "source_dataset": "prezja_fake",
                    "label_real_fake": "fake",
                    "patient_id": "",
                    "knee_side": "unknown",
                    "view_type": "APPA_assumed",
                    "kl_grade": kl_proxy_map.get(bucket, ""),
                    "generator_family": "prezja_synthetic",
                    "parent_source_id": chunk_id,
                    "image_height": h,
                    "image_width": w,
                    "notes": "external_cross_source_fake_pool_prezja",
                }
            )
            r["split_group_key"] = chunk_id
            rows.append(r)
    return pd.DataFrame(rows)


def _scan_local(local_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for img in _iter_images(local_root):
        rel_parts = img.relative_to(local_root).parts
        if len(rel_parts) < 2:
            continue
        origin_split = rel_parts[0]
        grade_token = rel_parts[1]
        m_kl = re.match(r"KL([0-4])$", grade_token)
        kl_grade = int(m_kl.group(1)) if m_kl else ""

        stem = img.stem
        side = "unknown"
        if stem.endswith("_0"):
            side = "idx0"
            stem_core = stem[:-2]
        elif stem.endswith("_1"):
            side = "idx1"
            stem_core = stem[:-2]
        else:
            stem_core = stem

        parts = stem_core.split(".")
        penult = parts[-2] if len(parts) >= 2 else stem_core
        family_prefix = ".".join(parts[:5]) if len(parts) >= 5 else ".".join(parts)
        h, w = _safe_image_size(img)

        r = empty_record()
        r.update(
            {
                "image_id": f"local_{stem}_{_row_hash(img)}",
                "file_path": str(img.resolve()),
                "source_dataset": "local_real",
                "label_real_fake": "real",
                "patient_id": "",
                "knee_side": side,
                "view_type": "APPA_assumed",
                "kl_grade": kl_grade,
                "image_height": h,
                "image_width": w,
                "notes": f"origin_folder={origin_split}; _0/_1 treated as side index",
            }
        )
        r["split_group_key_penult"] = penult
        r["split_group_family_prefix"] = family_prefix
        rows.append(r)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    fam_counts = df.groupby("split_group_key_penult")["split_group_family_prefix"].nunique()
    collision_penults = set(fam_counts[fam_counts > 1].index.tolist())
    patient_ids = []
    for _, row in df.iterrows():
        penult = str(row["split_group_key_penult"])
        if penult in collision_penults:
            patient_ids.append(f"{row['split_group_family_prefix']}|{penult}")
        else:
            patient_ids.append(penult)
    df["patient_id"] = patient_ids
    df["split_group_key"] = df["patient_id"]
    return df


def _enforce_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in MANIFEST_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    ordered = MANIFEST_COLUMNS + [c for c in df.columns if c not in MANIFEST_COLUMNS]
    return df[ordered]


def _manifest_report(
    project_root: Path,
    oai: pd.DataFrame,
    pitt: pd.DataFrame,
    prezja: pd.DataFrame,
    local: pd.DataFrame,
) -> None:
    def describe(df: pd.DataFrame, name: str) -> str:
        if df.empty:
            return f"## {name}\n\nNo rows found.\n"
        by_kl = (
            df.groupby("kl_grade", dropna=False)["image_id"]
            .count()
            .reset_index(name="n")
            .sort_values("kl_grade")
        )
        return (
            f"## {name}\n\n"
            f"- rows: {len(df)}\n"
            f"- unique patients: {df['patient_id'].replace('', pd.NA).dropna().nunique()}\n\n"
            f"```\n{by_kl.to_string(index=False)}\n```\n"
        )

    txt = "# Manifest Report\n\n"
    txt += describe(oai, "OAI")
    txt += "\n"
    txt += describe(pitt, "Pitt")
    txt += "\n"
    txt += describe(prezja, "Prezja")
    txt += "\n"
    txt += describe(local, "Local Real")
    write_text(project_root / "reports" / "evaluation" / "manifest_report.md", txt)


def build_manifests(project_root: Path, cfg: dict[str, dict[str, Any]]) -> None:
    paths = cfg["paths"]
    data_cfg = cfg["data"]
    oai_root = resolve_path(paths["oai_root"], project_root)
    pitt_root = resolve_path(paths["pitt_fake_root"], project_root)
    prezja_root_raw = str(paths.get("prezja_fake_root", "")).strip()
    prezja_root = resolve_path(prezja_root_raw, project_root) if prezja_root_raw else None
    local_root = resolve_path(paths["local_real_root"], project_root)

    oai = _scan_oai(oai_root, set(paths.get("oai_exclude_dirs", [])))
    pitt = _scan_pitt(
        pitt_root,
        include_dirs=list(data_cfg.get("pitt", {}).get("include_dirs", ["KL01", "KL234"])),
        chunk_size=int(data_cfg.get("pitt", {}).get("group_chunk_size", 8)),
    )
    prezja = (
        _scan_prezja(
            prezja_root,
            include_dirs=list(data_cfg.get("prezja", {}).get("include_dirs", ["KL01_160K", "KL234_160K"])),
            chunk_size=int(data_cfg.get("prezja", {}).get("group_chunk_size", 8)),
        )
        if (prezja_root is not None and prezja_root.exists())
        else pd.DataFrame()
    )
    local = _scan_local(local_root)

    oai = _enforce_columns(oai)
    pitt = _enforce_columns(pitt)
    prezja = _enforce_columns(prezja)
    local = _enforce_columns(local)
    all_df = pd.concat([oai, pitt, prezja, local], ignore_index=True)

    out = project_root / "data" / "manifests"
    write_csv(out / "oai_manifest_raw.csv", oai)
    write_csv(out / "pitt_manifest_raw.csv", pitt)
    write_csv(out / "prezja_manifest_raw.csv", prezja)
    write_csv(out / "local_real_manifest_raw.csv", local)
    write_csv(out / "manifest_all_raw.csv", all_df)

    _manifest_report(project_root, oai, pitt, prezja, local)
