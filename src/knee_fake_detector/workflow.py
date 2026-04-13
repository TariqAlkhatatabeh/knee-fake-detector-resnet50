from __future__ import annotations

from pathlib import Path

from knee_fake_detector.audits.run import run_audits
from knee_fake_detector.config import load_configs, save_yaml
from knee_fake_detector.data.manifest import build_manifests
from knee_fake_detector.data.split import build_splits
from knee_fake_detector.evaluation.run import run_evaluation
from knee_fake_detector.generation.run import run_local_fake_generation
from knee_fake_detector.io_utils import ensure_dir, write_text
from knee_fake_detector.manuscript.run import run_manuscript_scaffold
from knee_fake_detector.preprocess.run import run_preprocess
from knee_fake_detector.reader_study.run import run_reader_packets
from knee_fake_detector.review_app.run import build_review_app, package_review_app
from knee_fake_detector.runtime import set_deterministic, write_run_metadata
from knee_fake_detector.training.run import run_training
from knee_fake_detector.validation.run import run_analyze_review_results, run_validate_local_fakes


TARGETS = (
    "setup",
    "build-manifest",
    "split",
    "preprocess",
    "generate-local-fakes",
    "audit",
    "train",
    "evaluate",
    "validate-local-fakes",
    "reader-packets",
    "build-review-app",
    "package-review-app",
    "analyze-review-results",
    "manuscript",
)


def run_setup(project_root: Path) -> None:
    required_dirs = [
        "data/raw",
        "data/interim",
        "data/processed",
        "data/manifests",
        "data/splits",
        "outputs",
        "reports/qc",
        "reports/audits",
        "reports/training",
        "reports/evaluation",
        "reports/reader_study",
        "reports/validation",
        "reports/review_app/dist/assets/images",
        "reports/review_app/admin/example_returned_results",
        "reports/manuscript",
        "manuscript/figures",
        "manuscript/tables",
        "manuscript/supplements",
        "data/raw/reader_responses",
    ]
    for rel in required_dirs:
        ensure_dir(project_root / rel)
    cfg = load_configs(project_root)
    save_yaml(project_root / "data" / "manifests" / "dataset_paths_snapshot.yaml", cfg["paths"])
    write_text(
        project_root / "reports" / "setup_report.md",
        "# Setup Report\n\nDirectory scaffold verified.\n\nSaved dataset path snapshot to `data/manifests/dataset_paths_snapshot.yaml`.\n",
    )


def run_target(target: str, project_root: Path) -> None:
    cfg = load_configs(project_root)
    seed = int(cfg["data"].get("seed", 20260330))
    set_deterministic(seed)
    write_run_metadata(project_root, target.replace("-", "_"), seed)

    if target == "setup":
        run_setup(project_root)
    elif target == "build-manifest":
        build_manifests(project_root, cfg)
    elif target == "split":
        build_splits(project_root, cfg)
    elif target == "preprocess":
        run_preprocess(project_root, cfg)
    elif target == "generate-local-fakes":
        run_local_fake_generation(project_root, cfg)
    elif target == "real-smoke-local-fakes":
        run_local_fake_generation(project_root, cfg, forced_profile="real_smoke")
    elif target == "audit":
        run_audits(project_root, cfg)
    elif target == "train":
        run_training(project_root, cfg)
    elif target == "evaluate":
        run_evaluation(project_root, cfg)
    elif target == "validate-local-fakes":
        run_validate_local_fakes(project_root, cfg)
    elif target == "reader-packets":
        run_reader_packets(project_root, cfg)
    elif target == "build-review-app":
        build_review_app(project_root, cfg)
    elif target == "package-review-app":
        package_review_app(project_root, cfg)
    elif target == "analyze-review-results":
        run_analyze_review_results(project_root, cfg)
    elif target == "manuscript":
        run_manuscript_scaffold(project_root, cfg)
    elif target == "all":
        for step in TARGETS:
            run_target(step, project_root)
    else:
        raise ValueError(f"Unknown target: {target}")
