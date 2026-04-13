from __future__ import annotations

import argparse
from pathlib import Path

from knee_fake_detector.workflow import run_target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="knee_fake_detector",
        description="Reproducible knee fake detector study pipeline",
    )
    parser.add_argument(
        "target",
        choices=[
            "setup",
            "build-manifest",
            "preprocess",
            "split",
            "generate-local-fakes",
            "real-smoke-local-fakes",
            "audit",
            "train",
            "evaluate",
            "validate-local-fakes",
            "reader-packets",
            "build-review-app",
            "package-review-app",
            "analyze-review-results",
            "manuscript",
            "all",
        ],
        help="Pipeline target to execute",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Project root containing configs/, data/, src/, etc.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_target(args.target, args.project_root.resolve())


if __name__ == "__main__":
    main()
