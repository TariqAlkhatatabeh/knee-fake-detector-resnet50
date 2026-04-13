from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from knee_fake_detector.io_utils import read_csv, write_csv, write_text


@dataclass
class SplitConfig:
    train: float
    val: float
    test: float
    seed: int


def _dominant_label(values: pd.Series) -> Any:
    modes = values.mode(dropna=True)
    if len(modes) > 0:
        return modes.iloc[0]
    return values.iloc[0] if len(values) else "unknown"


def _safe_split(
    ids: list[str],
    labels: list[Any],
    test_size: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    if len(ids) < 2:
        return ids, []
    strat = labels
    vc = pd.Series(labels).value_counts()
    if (vc < 2).any():
        strat = None
    try:
        a, b = train_test_split(ids, test_size=test_size, random_state=seed, stratify=strat)
        return list(a), list(b)
    except Exception:
        a, b = train_test_split(ids, test_size=test_size, random_state=seed, stratify=None)
        return list(a), list(b)


def _split_grouped_public(df: pd.DataFrame, cfg: SplitConfig, group_col: str, strat_col: str) -> pd.DataFrame:
    g = (
        df.groupby(group_col)
        .agg(
            n=("image_id", "count"),
            strat=(strat_col, _dominant_label),
        )
        .reset_index()
    )
    ids = g[group_col].astype(str).tolist()
    labels = g["strat"].astype(str).tolist()

    train_ids, holdout_ids = _safe_split(ids, labels, test_size=(cfg.val + cfg.test), seed=cfg.seed)
    holdout_g = g[g[group_col].astype(str).isin(holdout_ids)]
    holdout_labels = holdout_g["strat"].astype(str).tolist()
    if cfg.val + cfg.test == 0:
        val_ids, test_ids = [], []
    else:
        val_fraction_of_holdout = cfg.val / (cfg.val + cfg.test)
        val_ids, test_ids = _safe_split(holdout_ids, holdout_labels, test_size=(1.0 - val_fraction_of_holdout), seed=cfg.seed + 1)

    out = df.copy()
    out["public_split_group"] = ""
    out.loc[out[group_col].astype(str).isin(train_ids), "public_split_group"] = "train"
    out.loc[out[group_col].astype(str).isin(val_ids), "public_split_group"] = "val"
    out.loc[out[group_col].astype(str).isin(test_ids), "public_split_group"] = "test"
    return out


def _split_local_balanced(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    grouped = (
        df.groupby("split_group_key")
        .agg(
            n=("image_id", "count"),
            kl_mode=("kl_grade", _dominant_label),
            kl0=("kl_grade", lambda s: int((s == 0).sum())),
            kl1=("kl_grade", lambda s: int((s == 1).sum())),
            kl2=("kl_grade", lambda s: int((s == 2).sum())),
            kl3=("kl_grade", lambda s: int((s == 3).sum())),
            kl4=("kl_grade", lambda s: int((s == 4).sum())),
        )
        .reset_index()
    )
    grouped = grouped.sample(frac=1.0, random_state=seed).sort_values("n", ascending=False).reset_index(drop=True)

    total = int(grouped["n"].sum())
    target = total / 2.0
    total_kl = np.array([grouped[f"kl{i}"].sum() for i in range(5)], dtype=float)
    total_kl = np.where(total_kl == 0, 1.0, total_kl)

    gen_count = 0.0
    test_count = 0.0
    gen_kl = np.zeros(5, dtype=float)
    test_kl = np.zeros(5, dtype=float)
    gen_keys: list[str] = []
    test_keys: list[str] = []

    def _score(gc: float, tc: float, gk: np.ndarray, tk: np.ndarray) -> float:
        count_term = (abs(gc - target) + abs(tc - target)) / max(total, 1.0)
        frac_g = gk / max(gk.sum(), 1.0)
        frac_t = tk / max(tk.sum(), 1.0)
        total_frac = total_kl / total_kl.sum()
        kl_term = float(np.mean(np.abs(frac_g - total_frac)) + np.mean(np.abs(frac_t - total_frac)))
        return count_term + 0.7 * kl_term

    for _, row in grouped.iterrows():
        row_kl = np.array([row[f"kl{i}"] for i in range(5)], dtype=float)
        n = float(row["n"])

        gen_score = _score(gen_count + n, test_count, gen_kl + row_kl, test_kl)
        test_score = _score(gen_count, test_count + n, gen_kl, test_kl + row_kl)

        key = str(row["split_group_key"])
        if gen_score < test_score:
            gen_keys.append(key)
            gen_count += n
            gen_kl += row_kl
        elif test_score < gen_score:
            test_keys.append(key)
            test_count += n
            test_kl += row_kl
        else:
            # deterministic tie-break to keep both sides populated
            if gen_count <= test_count:
                gen_keys.append(key)
                gen_count += n
                gen_kl += row_kl
            else:
                test_keys.append(key)
                test_count += n
                test_kl += row_kl

    out = df.copy()
    out["local_split_group"] = ""
    out.loc[out["split_group_key"].astype(str).isin(gen_keys), "local_split_group"] = "Local-Gen"
    out.loc[out["split_group_key"].astype(str).isin(test_keys), "local_split_group"] = "Local-Test"
    return out


def _split_report(
    project_root: Path,
    oai: pd.DataFrame,
    pitt: pd.DataFrame,
    prezja: pd.DataFrame,
    local: pd.DataFrame,
) -> None:
    def _counts(df: pd.DataFrame, col: str) -> str:
        if df.empty:
            return "_none_"
        c = df.groupby(col)["image_id"].count().reset_index(name="n")
        return "```\n" + c.to_string(index=False) + "\n```"

    overlaps = {
        "oai_train_val_patient_overlap": len(
            set(oai.loc[oai["public_split_group"] == "train", "patient_id"].astype(str))
            & set(oai.loc[oai["public_split_group"] == "val", "patient_id"].astype(str))
        ),
        "oai_train_test_patient_overlap": len(
            set(oai.loc[oai["public_split_group"] == "train", "patient_id"].astype(str))
            & set(oai.loc[oai["public_split_group"] == "test", "patient_id"].astype(str))
        ),
        "oai_val_test_patient_overlap": len(
            set(oai.loc[oai["public_split_group"] == "val", "patient_id"].astype(str))
            & set(oai.loc[oai["public_split_group"] == "test", "patient_id"].astype(str))
        ),
        "local_gen_test_patient_overlap": len(
            set(local.loc[local["local_split_group"] == "Local-Gen", "patient_id"].astype(str))
            & set(local.loc[local["local_split_group"] == "Local-Test", "patient_id"].astype(str))
        ),
    }

    txt = "# Split Report\n\n"
    txt += "## OAI Public Split Counts\n\n"
    txt += _counts(oai, "public_split_group") + "\n\n"
    txt += "## Pitt Public Split Counts\n\n"
    txt += _counts(pitt, "public_split_group") + "\n\n"
    txt += "## Prezja Public Split Counts\n\n"
    txt += _counts(prezja, "public_split_group") + "\n\n"
    txt += "## Local Split Counts\n\n"
    txt += _counts(local, "local_split_group") + "\n\n"
    txt += "## Leakage Checks\n\n"
    for k, v in overlaps.items():
        txt += f"- {k}: {v}\n"
    write_text(project_root / "reports" / "evaluation" / "split_report.md", txt)


def build_splits(project_root: Path, cfg: dict[str, dict[str, Any]]) -> None:
    manifest_dir = project_root / "data" / "manifests"
    oai = read_csv(manifest_dir / "oai_manifest_raw.csv")
    pitt = read_csv(manifest_dir / "pitt_manifest_raw.csv")
    prezja_path = manifest_dir / "prezja_manifest_raw.csv"
    prezja = read_csv(prezja_path) if prezja_path.exists() else pd.DataFrame(columns=oai.columns)
    local = read_csv(manifest_dir / "local_real_manifest_raw.csv")

    split_cfg = SplitConfig(
        train=float(cfg["data"]["public_split"]["train"]),
        val=float(cfg["data"]["public_split"]["val"]),
        test=float(cfg["data"]["public_split"]["test"]),
        seed=int(cfg["data"]["seed"]),
    )

    oai_split = _split_grouped_public(oai, split_cfg, group_col="split_group_key", strat_col="kl_grade")
    pitt_split = _split_grouped_public(pitt, split_cfg, group_col="split_group_key", strat_col="kl_grade")
    prezja_split = (
        _split_grouped_public(prezja, split_cfg, group_col="split_group_key", strat_col="kl_grade")
        if not prezja.empty
        else prezja.copy()
    )
    local_split = _split_local_balanced(local, seed=int(cfg["data"]["seed"]))

    splits_dir = project_root / "data" / "splits"
    write_csv(
        splits_dir / "public_oai_split.csv",
        oai_split[["image_id", "patient_id", "public_split_group", "kl_grade"]],
    )
    write_csv(
        splits_dir / "public_pitt_split.csv",
        pitt_split[["image_id", "split_group_key", "public_split_group", "kl_grade"]],
    )
    if not prezja_split.empty:
        write_csv(
            splits_dir / "public_prezja_split.csv",
            prezja_split[["image_id", "split_group_key", "public_split_group", "kl_grade"]],
        )
    write_csv(
        splits_dir / "local_split.csv",
        local_split[["image_id", "patient_id", "local_split_group", "kl_grade"]],
    )

    write_csv(manifest_dir / "oai_manifest_split.csv", oai_split)
    write_csv(manifest_dir / "pitt_manifest_split.csv", pitt_split)
    if not prezja_split.empty:
        write_csv(manifest_dir / "prezja_manifest_split.csv", prezja_split)
    write_csv(manifest_dir / "local_real_manifest_split.csv", local_split)

    unified = pd.concat([oai_split, pitt_split, prezja_split, local_split], ignore_index=True)
    write_csv(manifest_dir / "manifest_all_split.csv", unified)

    _split_report(project_root, oai_split, pitt_split, prezja_split, local_split)
