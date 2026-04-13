from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from knee_fake_detector.data.schema import MANIFEST_COLUMNS, empty_record
from knee_fake_detector.generation.stylegan3_external import StyleGAN3ExternalGenerator
from knee_fake_detector.io_utils import ensure_dir, read_csv, write_csv, write_text


@dataclass
class OaiFakePoolStatus:
    existed: bool
    built: bool
    ok: bool
    message: str
    manifest_path: Path | None
    network_pkl: str
    train_ok: bool
    requested_total: int
    accepted_total: int
    counts_by_split: dict[str, int]


def _manifest_has_split_aware_oai_fake(manifest_path: Path) -> tuple[bool, dict[str, int]]:
    if not manifest_path.exists():
        return False, {}
    df = read_csv(manifest_path)
    if df.empty:
        return False, {}
    df = df[df["source_dataset"].astype(str) == "oai_fake"].copy()
    if df.empty:
        return False, {}
    counts = df["public_split_group"].astype(str).value_counts().to_dict()
    ok = all(int(counts.get(k, 0)) > 0 for k in ("train", "val", "test"))
    return ok, {str(k): int(v) for k, v in counts.items()}


def _make_oai_generation_cfg(cfg: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    c = copy.deepcopy(cfg)
    train_cfg = c.get("train", {})
    gen_cfg = (train_cfg.get("oai_fake_generation", {}) or {}).copy()

    base = c["reader_study"]["generation"]
    base["max_attempts_per_source"] = int(gen_cfg.get("max_attempts_per_source", 1))
    base["generator_family"] = str(gen_cfg.get("generator_family", "stylegan3-t-conditional-oai-train"))

    export = base.get("export", {}) or {}
    export["resolution"] = int(gen_cfg.get("export_resolution", 256))
    export["dataset_tag"] = str(gen_cfg.get("dataset_tag", "oai_train"))
    base["export"] = export

    training = base.get("training", {}) or {}
    training["dry_run_first"] = bool(gen_cfg.get("dry_run_first", True))
    training["dry_run_only"] = bool(gen_cfg.get("dry_run_only", False))
    training["cfg"] = str(gen_cfg.get("cfg", "stylegan3-t"))
    training["cond"] = int(gen_cfg.get("cond", 1))
    training["aug"] = str(gen_cfg.get("aug", "ada"))
    training["mirror"] = int(gen_cfg.get("mirror", 0))
    training["seed"] = int(gen_cfg.get("seed", 13))
    training["snap"] = int(gen_cfg.get("snap", 10))
    training["metrics"] = str(gen_cfg.get("metrics", "none"))
    training["gpus"] = int(gen_cfg.get("gpus", 1))
    training["batch"] = int(gen_cfg.get("batch", 16))
    training["batch_gpu"] = int(gen_cfg.get("batch_gpu", 8))
    training["gamma"] = float(gen_cfg.get("gamma", 8.0))
    training["kimg"] = int(gen_cfg.get("kimg", 100))
    training["workers"] = int(gen_cfg.get("workers", 1))
    training["outdir"] = str(
        gen_cfg.get(
            "outdir",
            str(Path(c["paths"]["outputs_root"]) / "generation" / "stylegan3_training_oai"),
        )
    )
    base["training"] = training

    generate = base.get("generate", {}) or {}
    generate["use_class_label"] = bool(gen_cfg.get("use_class_label", training["cond"] == 1))
    generate["seed_start"] = int(gen_cfg.get("seed_start", 0))
    generate["trunc"] = float(gen_cfg.get("trunc", 1.0))
    generate["output_dir"] = str(
        gen_cfg.get(
            "output_dir",
            str(Path(c["paths"]["local_fake_root"]).parent / "oai_fake" / "generated"),
        )
    )
    if str(gen_cfg.get("network_pkl", "")).strip():
        generate["network_pkl"] = str(gen_cfg["network_pkl"])
    base["generate"] = generate

    verifier = base.get("kl_verifier", {}) or {}
    verifier["enabled"] = bool(gen_cfg.get("verifier_enabled", False))
    base["kl_verifier"] = verifier

    post = base.get("postprocess", {}) or {}
    post["enabled"] = bool(gen_cfg.get("postprocess_enabled", False))
    base["postprocess"] = post
    return c


def _build_oai_fake_manifest(
    oai_real_all: pd.DataFrame,
    accepted_df: pd.DataFrame,
    run_id: str,
    network_pkl: str,
    generator_family: str,
) -> pd.DataFrame:
    if accepted_df.empty:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    src = oai_real_all.copy()
    src["source_image_id"] = src["image_id"].astype(str)
    src = src.set_index("source_image_id", drop=False)

    rows: list[dict[str, Any]] = []
    for _, a in accepted_df.iterrows():
        sid = str(a.get("source_image_id", ""))
        if sid not in src.index:
            continue
        srow = src.loc[sid]
        fake_path = Path(str(a["accepted_fake_path"]))
        try:
            with Image.open(fake_path) as im:
                w, h = im.size
        except Exception:
            h, w = -1, -1

        rec = empty_record()
        rec.update(
            {
                "image_id": f"oai_fake_{sid}",
                "file_path": str(fake_path.resolve()),
                "source_dataset": "oai_fake",
                "label_real_fake": "fake",
                "patient_id": str(srow.get("patient_id", "")),
                "visit_id_or_timepoint": str(srow.get("visit_id_or_timepoint", "")),
                "knee_side": str(srow.get("knee_side", "unknown")),
                "view_type": str(srow.get("view_type", "APPA_assumed")),
                "kl_grade": srow.get("kl_grade", ""),
                "acquisition_date": str(srow.get("acquisition_date", "")),
                "public_split_group": str(srow.get("public_split_group", "")),
                "local_split_group": "",
                "generator_family": generator_family,
                "parent_source_id": sid,
                "image_height": h,
                "image_width": w,
                "qc_status": "accepted",
                "notes": "split_aware_oai_fake_generated_from_oai_train_stylegan3",
                "generation_run_id": run_id,
                "network_pkl": network_pkl,
                "accepted_attempt": a.get("accepted_attempt", ""),
            }
        )
        rows.append(rec)
    out = pd.DataFrame(rows)
    for c in MANIFEST_COLUMNS:
        if c not in out.columns:
            out[c] = ""
    return out[MANIFEST_COLUMNS + [c for c in out.columns if c not in MANIFEST_COLUMNS]]


def ensure_oai_fake_pools(
    project_root: Path,
    cfg: dict[str, dict[str, Any]],
    force_rebuild: bool = False,
) -> OaiFakePoolStatus:
    manifest_path = project_root / "data" / "manifests" / "oai_fake_manifest_split.csv"
    ok_existing, split_counts = _manifest_has_split_aware_oai_fake(manifest_path)
    if ok_existing and not force_rebuild:
        return OaiFakePoolStatus(
            existed=True,
            built=False,
            ok=True,
            message="Existing split-aware OAI fake pools found.",
            manifest_path=manifest_path,
            network_pkl="",
            train_ok=True,
            requested_total=sum(split_counts.values()),
            accepted_total=sum(split_counts.values()),
            counts_by_split=split_counts,
        )

    oai_manifest = project_root / "data" / "manifests" / "oai_manifest_split.csv"
    if not oai_manifest.exists():
        return OaiFakePoolStatus(
            existed=False,
            built=False,
            ok=False,
            message="Missing oai_manifest_split.csv. Run build-manifest and split first.",
            manifest_path=None,
            network_pkl="",
            train_ok=False,
            requested_total=0,
            accepted_total=0,
            counts_by_split={},
        )
    oai = read_csv(oai_manifest)
    oai = oai[(oai["source_dataset"].astype(str) == "oai_public") & (oai["label_real_fake"].astype(str).str.lower() == "real")].copy()
    if oai.empty:
        return OaiFakePoolStatus(
            existed=False,
            built=False,
            ok=False,
            message="No OAI real rows found in oai_manifest_split.csv.",
            manifest_path=None,
            network_pkl="",
            train_ok=False,
            requested_total=0,
            accepted_total=0,
            counts_by_split={},
        )

    oai["kl_grade"] = pd.to_numeric(oai.get("kl_grade", ""), errors="coerce").fillna(0).astype(int)
    oai["source_image_id"] = oai["image_id"].astype(str)
    oai_train = oai[oai["public_split_group"].astype(str) == "train"].copy()
    if oai_train.empty:
        return OaiFakePoolStatus(
            existed=False,
            built=False,
            ok=False,
            message="No OAI train rows available for OAI-fake generator training.",
            manifest_path=None,
            network_pkl="",
            train_ok=False,
            requested_total=0,
            accepted_total=0,
            counts_by_split={},
        )

    # Reuse existing StyleGAN wrapper by presenting OAI-train as Local-Gen for export checks.
    oai_train["local_split_group"] = "Local-Gen"
    cfg_oai = _make_oai_generation_cfg(cfg)
    gen = StyleGAN3ExternalGenerator(project_root, cfg_oai)
    prepared = gen.prepare_training_data(oai_train)
    train_ok, train_msg = gen.train_generator(prepared, oai_train)
    train_info = gen.last_training or {}

    latest_snapshot = str(train_info.get("latest_snapshot", "")).strip()
    if not latest_snapshot:
        latest_snapshot = str(gen.generate_cfg.get("network_pkl", "")).strip()
    network_pkl = Path(latest_snapshot) if latest_snapshot else None
    if network_pkl is None or not network_pkl.exists():
        msg = f"StyleGAN training completed={train_ok}, but no network snapshot found. message={train_msg}"
        return OaiFakePoolStatus(
            existed=False,
            built=False,
            ok=False,
            message=msg,
            manifest_path=None,
            network_pkl=str(network_pkl) if network_pkl else "",
            train_ok=bool(train_ok),
            requested_total=int(len(oai)),
            accepted_total=0,
            counts_by_split={},
        )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_root = Path(str(gen.generate_cfg.get("output_dir", project_root / "data" / "raw" / "oai_fake" / "generated")))
    candidate_dir = output_root / f"oai_splitaware_{run_id}"
    seed_start = int(gen.generate_cfg.get("seed_start", 0))
    trunc = float(gen.generate_cfg.get("trunc", 1.0))
    max_attempts = int(cfg_oai["reader_study"]["generation"].get("max_attempts_per_source", 1))

    targets = oai[["image_id", "source_image_id", "patient_id", "file_path", "kl_grade", "public_split_group"]].copy()
    gen_state = gen.generate_candidates_for_targets(
        targets_df=targets,
        network_pkl=network_pkl,
        output_root=candidate_dir,
        max_attempts=max_attempts,
        seed_start=seed_start,
        trunc=trunc,
    )
    if not bool(gen_state.get("ok", False)):
        msg = f"OAI fake generation failed: {gen_state.get('message', 'unknown')}"
        return OaiFakePoolStatus(
            existed=False,
            built=False,
            ok=False,
            message=msg,
            manifest_path=None,
            network_pkl=str(network_pkl),
            train_ok=bool(train_ok),
            requested_total=int(len(targets)),
            accepted_total=0,
            counts_by_split={},
        )

    accepted = gen.qc_and_accept(targets, candidate_dir)
    generator_family = str(cfg_oai["reader_study"]["generation"].get("generator_family", "stylegan3-t-conditional-oai-train"))
    out_df = _build_oai_fake_manifest(
        oai_real_all=oai,
        accepted_df=accepted,
        run_id=run_id,
        network_pkl=str(network_pkl),
        generator_family=generator_family,
    )
    if out_df.empty:
        return OaiFakePoolStatus(
            existed=False,
            built=False,
            ok=False,
            message="No accepted OAI fake rows after QC.",
            manifest_path=None,
            network_pkl=str(network_pkl),
            train_ok=bool(train_ok),
            requested_total=int(len(targets)),
            accepted_total=0,
            counts_by_split={},
        )

    ensure_dir(manifest_path.parent)
    write_csv(manifest_path, out_df)
    write_csv(project_root / "data" / "manifests" / "oai_fake_manifest_raw.csv", out_df)

    split_counts = out_df["public_split_group"].astype(str).value_counts().to_dict()
    report = "# OAI Fake Pool Build Report\n\n"
    report += f"- built_at_utc: {datetime.now(timezone.utc).isoformat()}\n"
    report += f"- requested_total: {len(targets)}\n"
    report += f"- accepted_total: {len(out_df)}\n"
    report += f"- counts_by_split: {split_counts}\n"
    report += f"- train_ok: {train_ok}\n"
    report += f"- train_message: {train_msg}\n"
    report += f"- network_pkl: `{network_pkl}`\n"
    report += f"- generation_candidate_dir: `{candidate_dir}`\n"
    report += f"- output_manifest: `{manifest_path}`\n"
    write_text(project_root / "reports" / "training" / "oai_fake_pool_report.md", report)

    ok_split_aware = all(int(split_counts.get(k, 0)) > 0 for k in ("train", "val", "test"))
    message = "OAI fake pools built." if ok_split_aware else "OAI fake pools built but one or more split buckets are empty."
    return OaiFakePoolStatus(
        existed=False,
        built=True,
        ok=ok_split_aware,
        message=message,
        manifest_path=manifest_path,
        network_pkl=str(network_pkl),
        train_ok=bool(train_ok),
        requested_total=int(len(targets)),
        accepted_total=int(len(out_df)),
        counts_by_split={str(k): int(v) for k, v in split_counts.items()},
    )

