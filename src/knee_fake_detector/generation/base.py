from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class GenerationStatus:
    ok: bool
    message: str
    accepted_manifest_path: Path | None = None


class LocalFakeGenerator(ABC):
    def __init__(self, project_root: Path, cfg: dict[str, dict[str, Any]]) -> None:
        self.project_root = project_root
        self.cfg = cfg

    @abstractmethod
    def prepare_training_data(self, local_gen_df: pd.DataFrame) -> Path:
        raise NotImplementedError

    @abstractmethod
    def train_generator(self, prepared_data_path: Path, local_gen_df: pd.DataFrame) -> tuple[bool, str]:
        raise NotImplementedError

    @abstractmethod
    def generate_for_manifest(self, local_gen_df: pd.DataFrame) -> Path:
        raise NotImplementedError

    @abstractmethod
    def qc_and_accept(self, local_gen_df: pd.DataFrame, generated_candidates_dir: Path) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def build_fake_manifest(self, accepted_df: pd.DataFrame) -> Path:
        raise NotImplementedError
