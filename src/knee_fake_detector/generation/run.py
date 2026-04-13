from __future__ import annotations

import hashlib
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from knee_fake_detector.generation.base import GenerationStatus
from knee_fake_detector.generation.stylegan3_external import StyleGAN3ExternalGenerator
from knee_fake_detector.io_utils import read_csv, write_csv, write_text


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _dhash(path: Path, hash_size: int = 8) -> int:
    with Image.open(path) as im:
        x = np.asarray(im.convert("L").resize((hash_size + 1, hash_size)), dtype=np.float32)
    diff = x[:, 1:] > x[:, :-1]
    out = 0
    for bit in diff.flatten():
        out = (out << 1) | int(bool(bit))
    return out


def _hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def _optional_int(v: Any) -> int | None:
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.lower() in {"none", "null"}:
        return None
    return int(s)


def _select_training_targets(local_real: pd.DataFrame, profile: str, gen_cfg: dict[str, Any]) -> pd.DataFrame:
    local_gen = local_real[local_real["local_split_group"] == "Local-Gen"].copy()
    local_gen["source_image_id"] = local_gen["image_id"].astype(str)
    local_gen["kl_grade"] = pd.to_numeric(local_gen["kl_grade"], errors="coerce").fillna(0).astype(int)

    if profile == "real_smoke":
        smoke = gen_cfg.get("real_smoke", {}) or {}
        out = local_gen.copy()
        train_use_full = bool(smoke.get("train_use_full_local_gen", False))
        if not train_use_full:
            kl = _optional_int(smoke.get("train_kl_grade", smoke.get("kl_grade", 0)))
            if kl is not None:
                out = out[out["kl_grade"] == kl].copy()
            n = _optional_int(smoke.get("train_max_sources", smoke.get("max_sources", 64)))
            if n is not None and n > 0:
                out = out.sort_values("image_id").head(n).copy()
        return out.sort_values("image_id").reset_index(drop=True)

    # full run
    full_cfg = gen_cfg.get("full_run", {}) or {}
    labels = full_cfg.get("class_labels", None)
    out = local_gen.copy()
    if labels is not None and len(labels) > 0:
        labels = [int(v) for v in labels]
        out = out[out["kl_grade"].isin(labels)].copy()
    return out.sort_values(["kl_grade", "image_id"]).reset_index(drop=True)


def _select_generation_targets(training_targets: pd.DataFrame, profile: str, gen_cfg: dict[str, Any]) -> pd.DataFrame:
    out = training_targets.copy().reset_index(drop=True)
    if out.empty:
        return out
    if "source_image_id" not in out.columns:
        out["source_image_id"] = out["image_id"].astype(str)
    out["kl_grade"] = pd.to_numeric(out["kl_grade"], errors="coerce").fillna(0).astype(int)

    if profile == "real_smoke":
        smoke = gen_cfg.get("real_smoke", {}) or {}
        kl = _optional_int(smoke.get("generate_kl_grade", None))
        if kl is not None:
            out = out[out["kl_grade"] == kl].copy()
        n = _optional_int(smoke.get("generate_max_sources", None))
        if n is not None and n > 0:
            out = out.sort_values("image_id").head(n).copy()
        return out.sort_values("image_id").reset_index(drop=True)

    full_cfg = gen_cfg.get("full_run", {}) or {}
    labels = full_cfg.get("class_labels", None)
    if labels is not None and len(labels) > 0:
        labels = [int(v) for v in labels]
        out = out[out["kl_grade"].isin(labels)].copy()
    n = _optional_int(full_cfg.get("generate_max_sources", None))
    if n is not None and n > 0:
        out = out.sort_values("image_id").head(n).copy()
    return out.sort_values(["kl_grade", "image_id"]).reset_index(drop=True)


def _write_qc_duplicate_report(
    project_root: Path,
    local_gen: pd.DataFrame,
    accepted: pd.DataFrame,
    candidate_dir: Path,
    report_prefix: str,
    suspicious_threshold: float,
    qc_summary: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    report_md = project_root / "reports" / "reader_study" / f"{report_prefix}_qc_duplicate_report.md"
    details_csv = project_root / "reports" / "reader_study" / f"{report_prefix}_qc_duplicate_details.csv"
    report_md.parent.mkdir(parents=True, exist_ok=True)

    total_candidates = len([p for p in candidate_dir.rglob("*") if p.is_file()])
    if accepted.empty:
        rejection_counts = (qc_summary or {}).get("rejection_counts", {}) if qc_summary else {}
        qc_reason_counts = (qc_summary or {}).get("qc_reason_counts", {}) if qc_summary else {}
        verifier_summary = (qc_summary or {}).get("verifier", {}) if qc_summary else {}
        txt = f"# {report_prefix} QC / Duplicate Report\n\n"
        txt += f"- requested_sources: {len(local_gen)}\n"
        txt += f"- candidates_generated: {total_candidates}\n"
        txt += "- accepted_fakes: 0\n"
        txt += "- accepted_attempts_histogram: {}\n"
        txt += "- exact_duplicates_to_source: 0\n"
        txt += "- exact_duplicates_within_fakes: 0\n"
        txt += "- near_duplicates_to_source: 0\n"
        txt += f"- rejection_summary: {rejection_counts}\n"
        if qc_reason_counts:
            txt += f"- qc_reason_summary: {qc_reason_counts}\n"
        if verifier_summary:
            txt += f"- kl_verifier_summary: {verifier_summary}\n"
        txt += f"- details_csv: `{details_csv}`\n\n"
        txt += "No accepted Local-Fake rows.\n"
        write_text(report_md, txt)
        pd.DataFrame().to_csv(details_csv, index=False)
        return report_md, details_csv

    source_map = {str(r["source_image_id"]): Path(str(r["file_path"])) for _, r in local_gen.iterrows()}
    rows = []
    for _, r in accepted.iterrows():
        sid = str(r["source_image_id"])
        src = source_map.get(sid)
        fake = Path(str(r["accepted_fake_path"]))
        src_hash = _sha256(src) if src and src.exists() else ""
        fake_hash = _sha256(fake) if fake.exists() else ""
        src_dh = _dhash(src) if src and src.exists() else -1
        fake_dh = _dhash(fake) if fake.exists() else -1
        ham = _hamming(src_dh, fake_dh) if src_dh >= 0 and fake_dh >= 0 else 64
        sim = 1.0 - (ham / 64.0)
        rows.append(
            {
                "source_image_id": sid,
                "source_path": str(src) if src else "",
                "fake_path": str(fake),
                "accepted_attempt": int(r.get("accepted_attempt", -1)),
                "exact_duplicate_to_source": int(src_hash != "" and src_hash == fake_hash),
                "near_duplicate_to_source": int(src_dh >= 0 and fake_dh >= 0 and ham <= 3),
                "source_sha256": src_hash,
                "fake_sha256": fake_hash,
                "source_dhash": src_dh,
                "fake_dhash": fake_dh,
                "hamming_to_source": ham,
                "similarity_to_source": sim,
            }
        )
    ddf = pd.DataFrame(rows)

    # nearest fake-fake neighbors
    fake_dhashes = ddf["fake_dhash"].tolist()
    nn_idx = []
    nn_sim = []
    for i, a in enumerate(fake_dhashes):
        best_j = -1
        best_sim = -1.0
        for j, b in enumerate(fake_dhashes):
            if i == j or a < 0 or b < 0:
                continue
            sim = 1.0 - (_hamming(int(a), int(b)) / 64.0)
            if sim > best_sim:
                best_sim = sim
                best_j = j
        nn_idx.append(best_j)
        nn_sim.append(best_sim)
    ddf["nearest_fake_idx"] = nn_idx
    ddf["nearest_fake_similarity"] = nn_sim
    ddf["nearest_fake_path"] = ddf["nearest_fake_idx"].map(lambda i: ddf.iloc[i]["fake_path"] if i >= 0 else "")

    write_csv(details_csv, ddf)

    fake_dup_groups = ddf.groupby("fake_sha256").size().reset_index(name="n")
    fake_dup_groups = fake_dup_groups[(fake_dup_groups["fake_sha256"] != "") & (fake_dup_groups["n"] > 1)]
    fake_dup_extra = int((fake_dup_groups["n"] - 1).sum()) if not fake_dup_groups.empty else 0
    attempt_hist = ddf["accepted_attempt"].value_counts(dropna=False).sort_index().to_dict()
    near_dup_count = int(ddf["near_duplicate_to_source"].sum())
    near_dup_ratio = near_dup_count / max(len(ddf), 1)
    exact_src_dup = int(ddf["exact_duplicate_to_source"].sum())
    top_suspicious = ddf.sort_values("similarity_to_source", ascending=False).head(10)

    txt = f"# {report_prefix} QC / Duplicate Report\n\n"
    txt += f"- requested_sources: {len(local_gen)}\n"
    txt += f"- candidates_generated: {total_candidates}\n"
    txt += f"- accepted_fakes: {len(ddf)}\n"
    txt += f"- accepted_attempts_histogram: {attempt_hist}\n"
    txt += f"- exact_duplicates_to_source: {exact_src_dup}\n"
    txt += f"- exact_duplicates_within_fakes: {fake_dup_extra}\n"
    txt += f"- duplicate_groups_within_fakes: {len(fake_dup_groups)}\n"
    txt += f"- near_duplicates_to_source: {near_dup_count}\n"
    txt += f"- near_duplicate_ratio: {near_dup_ratio:.4f}\n"
    if qc_summary and isinstance(qc_summary, dict):
        txt += f"- rejection_summary: {qc_summary.get('rejection_counts', {})}\n"
        if qc_summary.get("qc_reason_counts", {}):
            txt += f"- qc_reason_summary: {qc_summary.get('qc_reason_counts', {})}\n"
        if qc_summary.get("verifier", {}):
            txt += f"- kl_verifier_summary: {qc_summary.get('verifier', {})}\n"
    txt += f"- details_csv: `{details_csv}`\n\n"

    if near_dup_ratio >= suspicious_threshold:
        txt += "## PROMINENT WARNING\n\n"
        txt += (
            f"Near-duplicate ratio ({near_dup_ratio:.4f}) exceeds threshold "
            f"({suspicious_threshold:.4f}). This smoke run is suspicious and should not be scaled without review.\n\n"
        )

    txt += "## Top Suspicious Neighbors (to source)\n\n"
    for _, r in top_suspicious.iterrows():
        txt += (
            f"- source: `{r['source_path']}` | fake: `{r['fake_path']}` | "
            f"similarity={r['similarity_to_source']:.4f} | hamming={int(r['hamming_to_source'])}\n"
        )
    write_text(report_md, txt)
    return report_md, details_csv


def _write_empty_smoke_qc_report(project_root: Path, reason: str) -> tuple[Path, Path]:
    report_md = project_root / "reports" / "reader_study" / "real_smoke_qc_duplicate_report.md"
    details_csv = project_root / "reports" / "reader_study" / "real_smoke_qc_duplicate_details.csv"
    report_md.parent.mkdir(parents=True, exist_ok=True)

    txt = "# real_smoke QC / Duplicate Report\n\n"
    txt += "- requested_sources: 0\n"
    txt += "- candidates_generated: 0\n"
    txt += "- accepted_fakes: 0\n"
    txt += "- accepted_attempts_histogram: {}\n"
    txt += "- exact_duplicates_to_source: 0\n"
    txt += "- exact_duplicates_within_fakes: 0\n"
    txt += "- near_duplicates_to_source: 0\n\n"
    txt += f"Run did not reach smoke QC/duplicate analysis. Reason: {reason}\n"
    write_text(report_md, txt)
    pd.DataFrame(
        columns=[
            "source_image_id",
            "source_path",
            "fake_path",
            "accepted_attempt",
            "exact_duplicate_to_source",
            "near_duplicate_to_source",
            "source_sha256",
            "fake_sha256",
            "source_dhash",
            "fake_dhash",
            "hamming_to_source",
            "similarity_to_source",
            "nearest_fake_idx",
            "nearest_fake_similarity",
            "nearest_fake_path",
        ]
    ).to_csv(details_csv, index=False)
    return report_md, details_csv


def _print_generation_terminal_summary(
    profile: str,
    train_info: dict[str, Any],
    generation_ok: bool,
    full_ready: bool,
    network_snapshot: str,
    commands: list[str],
) -> None:
    print("LOCAL_FAKE_GENERATION_SUMMARY")
    print(f"run_profile: {profile}")
    print(f"dry_run_passed: {bool(train_info.get('dry_run_passed', False))}")
    print(f"real_smoke_training_started: {bool(train_info.get('real_started', False))}")
    print(f"real_smoke_training_completed: {bool(train_info.get('real_completed', False))}")
    print(f"latest_network_snapshot: {network_snapshot}")
    print(f"generation_ok: {generation_ok}")
    print(f"repo_ready_for_full_local_fake_generation: {full_ready}")
    print("exact_commands_expected:")
    for cmd in commands:
        print(cmd)


def _build_generate_preview_commands(
    generator: StyleGAN3ExternalGenerator,
    targets: pd.DataFrame,
    candidate_dir: Path,
    network_pkl: Path | None,
    seed_start: int,
    trunc: float,
) -> list[str]:
    if targets.empty:
        return []
    template = str(generator.generate_cfg.get("command_template", "")).strip()
    if not template:
        template = (
            "\"{python}\" \"{generate_script}\" --network=\"{network}\" "
            "--outdir=\"{outdir}\" --seeds={seed_start}-{seed_end} --trunc={trunc} {class_flag}"
        )
    cls_df = targets.copy()
    cls_df["kl_grade"] = pd.to_numeric(cls_df["kl_grade"], errors="coerce").fillna(0).astype(int)
    py = str(generator.paths.get("stylegan3_python_path", "")).strip() or "<SET_STYLEGAN3_PYTHON_PATH>"
    repo = str(generator.paths.get("stylegan3_repo_path", "")).strip() or "<SET_STYLEGAN3_REPO_PATH>"
    generate_script = str(generator._generate_script_path() or "<SET_STYLEGAN3_REPO_PATH>/gen_images.py")
    net = str(network_pkl) if network_pkl and network_pkl.exists() else "<LATEST_NETWORK_SNAPSHOT.pkl>"
    use_class_label = bool(generator.generate_cfg.get("use_class_label", int(generator.train_cfg.get("cond", 1)) == 1))

    preview: list[str] = []
    cursor = int(seed_start)
    for kl, sub in cls_df.groupby("kl_grade"):
        n = len(sub)
        if n <= 0:
            continue
        s0 = cursor
        s1 = cursor + n - 1
        cursor = s1 + 1
        ctx = {
            "python": py,
            "repo": repo,
            "generate_script": generate_script,
            "network": net,
            "outdir": str(candidate_dir / f"raw_attempt1_kl{int(kl)}"),
            "seed_start": int(s0),
            "seed_end": int(s1),
            "trunc": float(trunc),
            "class_label": int(kl),
            "class_flag": f"--class={int(kl)}" if use_class_label else "",
        }
        preview.append(template.format_map(_SafeFormatDict(ctx)))
    return preview


def _apply_profile_overrides(generator: StyleGAN3ExternalGenerator, profile: str) -> None:
    if profile == "real_smoke":
        profile_cfg = generator.smoke_cfg or {}
    else:
        profile_cfg = generator.full_cfg or {}
    train_overrides = profile_cfg.get("training_overrides", {}) or {}
    generate_overrides = profile_cfg.get("generate_overrides", {}) or {}
    if isinstance(train_overrides, dict) and len(train_overrides) > 0:
        generator.train_cfg.update(train_overrides)
    if isinstance(generate_overrides, dict) and len(generate_overrides) > 0:
        generator.generate_cfg.update(generate_overrides)


def run_local_fake_generation(
    project_root: Path,
    cfg: dict[str, dict[str, Any]],
    forced_profile: str | None = None,
) -> GenerationStatus:
    report_path = project_root / "reports" / "reader_study" / "local_fake_generation_report.md"
    manifest_path = project_root / "data" / "manifests" / "local_real_manifest_split.csv"
    if not manifest_path.exists():
        msg = "Missing local_real_manifest_split.csv. Run build-manifest and split first."
        write_text(report_path, msg)
        return GenerationStatus(ok=False, message=msg, accepted_manifest_path=None)

    local_real = read_csv(manifest_path)
    gen_cfg = cfg["reader_study"]["generation"]
    profile = forced_profile or str(gen_cfg.get("run_profile", "full"))
    if profile not in {"real_smoke", "full"}:
        profile = "full"

    training_targets = _select_training_targets(local_real, profile=profile, gen_cfg=gen_cfg)
    if training_targets.empty:
        msg = "No Local-Gen training targets available for selected generation profile."
        write_text(report_path, msg)
        return GenerationStatus(ok=False, message=msg, accepted_manifest_path=None)
    generation_targets = _select_generation_targets(training_targets, profile=profile, gen_cfg=gen_cfg)
    if generation_targets.empty:
        msg = "No generation target slots available for selected generation profile."
        write_text(report_path, msg)
        return GenerationStatus(ok=False, message=msg, accepted_manifest_path=None)

    generator = StyleGAN3ExternalGenerator(project_root, cfg)
    _apply_profile_overrides(generator, profile)
    prepared = generator.prepare_training_data(training_targets)
    setup_path = generator.write_backend_instructions(prepared)

    # Safety check: ensure no Local-Test leakage into export.
    export_manifest = Path(str(generator.export_artifacts.get("manifest_csv", "")))
    if export_manifest.exists():
        em = pd.read_csv(export_manifest)
        if "local_split_group" in em.columns and (em["local_split_group"].astype(str) != "Local-Gen").any():
            raise RuntimeError("Local-Test leakage detected in stylegan export manifest.")

    train_ok, train_msg = generator.train_generator(prepared, training_targets)
    train_info = generator.last_training or {}

    latest_snapshot = Path(str(train_info.get("latest_snapshot", ""))) if str(train_info.get("latest_snapshot", "")) else None
    configured_network = Path(str(gen_cfg.get("generate", {}).get("network_pkl", ""))) if str(gen_cfg.get("generate", {}).get("network_pkl", "")) else None
    network_pkl = latest_snapshot if latest_snapshot and latest_snapshot.exists() else configured_network

    # Determine candidate generation run config
    generate_cfg = gen_cfg.get("generate", {}) or {}
    max_attempts = int(gen_cfg.get("max_attempts_per_source", 3))
    seed_start = int(generate_cfg.get("seed_start", 1000))
    trunc = float(generate_cfg.get("trunc", 1.0))
    candidate_root = Path(str(generate_cfg.get("output_dir", project_root / "data" / "raw" / "local_fake" / "generated")))
    run_id = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    candidate_dir = candidate_root / f"{profile}_{run_id}"

    generation_ok = False
    generation_msg = ""
    gen_state: dict[str, Any] = {"commands": [], "logs": [], "attempts": []}
    class_probe: dict[str, Any] = {}
    class_probe_warning = ""
    if network_pkl is not None and network_pkl.exists():
        gen_state = generator.generate_candidates_for_targets(
            targets_df=generation_targets,
            network_pkl=network_pkl,
            output_root=candidate_dir,
            max_attempts=max_attempts,
            seed_start=seed_start,
            trunc=trunc,
        )
        generation_ok = bool(gen_state.get("ok", False))
        generation_msg = str(gen_state.get("message", ""))
        probe_cfg = gen_cfg.get("class_probe", {}) or {}
        if bool(probe_cfg.get("enabled", False)):
            probe_classes = probe_cfg.get("classes", None)
            if isinstance(probe_classes, list):
                probe_classes = [int(v) for v in probe_classes]
            else:
                probe_classes = None
            probe_seed = int(probe_cfg.get("seed", 999))
            probe_trunc = float(probe_cfg.get("trunc", trunc))
            probe_dir = candidate_dir / "_class_probe"
            class_probe = generator.run_class_probe(
                network_pkl=network_pkl,
                output_root=probe_dir,
                classes=probe_classes,
                seed=probe_seed,
                trunc=probe_trunc,
            )
            sim_thr = float(probe_cfg.get("suspicious_max_similarity_threshold", 0.92))
            pms = class_probe.get("pairwise_max_similarity", None)
            suspicious = pms is not None and float(pms) >= sim_thr
            class_probe["suspicious"] = bool(suspicious)
            if suspicious:
                class_probe_warning = (
                    f"Class probe suspicious: max pairwise similarity across class probes is {float(pms):.4f} "
                    f"(threshold {sim_thr:.4f})."
                )
                if bool(probe_cfg.get("fail_if_suspicious", False)):
                    generation_ok = False
                    generation_msg = (
                        generation_msg + " | " + class_probe_warning
                        if generation_msg
                        else class_probe_warning
                    )
    else:
        generation_ok = False
        generation_msg = "No available network snapshot (.pkl) for generation."
        gen_state["commands"] = _build_generate_preview_commands(
            generator=generator,
            targets=generation_targets,
            candidate_dir=candidate_dir,
            network_pkl=network_pkl,
            seed_start=seed_start,
            trunc=trunc,
        )

    accepted = pd.DataFrame()
    fake_manifest: Path | None = None
    qc_report_path: Path | None = None
    qc_details_path: Path | None = None
    if generation_ok:
        accepted = generator.qc_and_accept(generation_targets, candidate_dir)
        cfg_name = str(generator.train_cfg.get("cfg", "stylegan3"))
        cond = int(generator.train_cfg.get("cond", 1))
        default_family = f"{cfg_name}-{'conditional' if cond == 1 else 'unconditional'}"
        generator_family = str(gen_cfg.get("generator_family", default_family))
        fake_manifest = generator.build_fake_manifest(
            accepted_df=accepted,
            generation_run_id=run_id,
            network_pkl=str(network_pkl) if network_pkl else "",
            generator_family=generator_family,
            output_name="local_fake_manifest_raw.csv",
        )
        if profile == "real_smoke":
            shutil.copyfile(fake_manifest, project_root / "data" / "manifests" / "local_fake_manifest_smoke.csv")
            qc_report_path, qc_details_path = _write_qc_duplicate_report(
                project_root=project_root,
                local_gen=generation_targets,
                accepted=accepted,
                candidate_dir=candidate_dir,
                report_prefix="real_smoke",
                suspicious_threshold=float(gen_cfg.get("suspicious_near_duplicate_ratio_threshold", 0.40)),
                qc_summary=generator.last_qc,
            )
    elif profile == "real_smoke":
        qc_report_path, qc_details_path = _write_empty_smoke_qc_report(project_root, reason=generation_msg)

    # Final consolidated report
    txt = "# Local Fake Generation Report\n\n"
    txt += f"- run_profile: {profile}\n"
    txt += f"- training_sources: {len(training_targets)}\n"
    txt += f"- generation_target_slots: {len(generation_targets)}\n"
    txt += f"- export_zip: `{generator.export_artifacts.get('zip_path', '')}`\n"
    txt += f"- export_manifest: `{generator.export_artifacts.get('manifest_csv', '')}`\n"
    txt += f"- stylegan_setup_instructions: `{setup_path}`\n\n"

    txt += "## Training Stage\n\n"
    txt += f"- dry_run_passed: {train_info.get('dry_run_passed', False)}\n"
    txt += f"- real_training_started: {train_info.get('real_started', False)}\n"
    txt += f"- real_training_completed: {train_info.get('real_completed', False)}\n"
    txt += f"- latest_network_snapshot: `{train_info.get('latest_snapshot', '')}`\n"
    txt += f"- training_message: {train_msg}\n"
    txt += f"- training_logs: {train_info.get('logs', [])}\n\n"

    txt += "## Generation Stage\n\n"
    txt += f"- generation_ok: {generation_ok}\n"
    txt += f"- generation_message: {generation_msg}\n"
    txt += f"- candidate_dir: `{candidate_dir}`\n"
    txt += f"- successful_generation_commands: {gen_state.get('successful_commands', 0)}\n"
    txt += f"- candidate_file_count: {gen_state.get('candidate_file_count', 0)}\n"
    if gen_state.get("attempts", []):
        txt += f"- attempt_stats: {gen_state.get('attempts', [])}\n"
    if gen_state.get("command_results", []):
        txt += f"- command_results: {gen_state.get('command_results', [])}\n"
    if class_probe:
        txt += f"- class_probe: {class_probe}\n"
    if class_probe_warning:
        txt += f"- class_probe_warning: {class_probe_warning}\n"
    txt += f"- accepted_fakes: {len(accepted)}\n"
    if generator.last_qc:
        txt += f"- qc_rejection_summary: {generator.last_qc.get('rejection_counts', {})}\n"
        if generator.last_qc.get("qc_reason_counts", {}):
            txt += f"- qc_reason_summary: {generator.last_qc.get('qc_reason_counts', {})}\n"
        if generator.last_qc.get("verifier", {}):
            txt += f"- kl_verifier_summary: {generator.last_qc.get('verifier', {})}\n"
    txt += f"- fake_manifest: `{fake_manifest if fake_manifest else ''}`\n"
    if qc_report_path:
        txt += f"- qc_duplicate_report: `{qc_report_path}`\n"
    if qc_details_path:
        txt += f"- qc_duplicate_details: `{qc_details_path}`\n"

    txt += "\n## Exact Commands\n\n"
    for c in train_info.get("commands", []):
        txt += f"- `{c}`\n"
    for c in gen_state.get("commands", []):
        txt += f"- `{c}`\n"

    # readiness flag
    has_snapshot = bool(network_pkl is not None and Path(network_pkl).exists())
    full_ready = bool((train_info.get("real_completed", False) or has_snapshot) and generation_ok and len(accepted) > 0)
    txt += "\n## Full-Run Readiness\n\n"
    txt += f"- repo_ready_for_full_local_fake_generation: {full_ready}\n"
    write_text(report_path, txt)
    _print_generation_terminal_summary(
        profile=profile,
        train_info=train_info,
        generation_ok=generation_ok,
        full_ready=full_ready,
        network_snapshot=str(train_info.get("latest_snapshot", "")),
        commands=[str(c) for c in (train_info.get("commands", []) + gen_state.get("commands", []))],
    )

    if not train_ok:
        return GenerationStatus(ok=False, message=train_msg, accepted_manifest_path=fake_manifest)
    if not generation_ok:
        return GenerationStatus(ok=False, message=generation_msg, accepted_manifest_path=fake_manifest)
    if accepted.empty:
        return GenerationStatus(ok=False, message="No accepted fakes after QC.", accepted_manifest_path=fake_manifest)
    return GenerationStatus(ok=True, message="Local fake generation completed.", accepted_manifest_path=fake_manifest)
