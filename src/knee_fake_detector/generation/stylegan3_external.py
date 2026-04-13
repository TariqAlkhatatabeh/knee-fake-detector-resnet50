from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from knee_fake_detector.data.schema import MANIFEST_COLUMNS, empty_record
from knee_fake_detector.generation.base import LocalFakeGenerator
from knee_fake_detector.io_utils import ensure_dir, imread_gray, imwrite_image, write_csv, write_text


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

DEFAULT_TRAIN_TEMPLATE = (
    "\"{python}\" \"{train_script}\" "
    "--outdir=\"{outdir}\" "
    "--cfg={cfg} "
    "--data=\"{data_dir}\" "
    "--gpus={gpus} "
    "--batch={batch} "
    "{batch_gpu_flag} "
    "--gamma={gamma} "
    "--kimg={kimg} "
    "--cond={cond} "
    "--mirror={mirror} "
    "--aug={aug} "
    "--snap={snap} "
    "--seed={seed} "
    "--metrics={metrics} "
    "{workers_flag} "
    "{dry_run_flag}"
)

DEFAULT_GENERATE_TEMPLATE = (
    "\"{python}\" \"{generate_script}\" "
    "--network=\"{network}\" "
    "--outdir=\"{outdir}\" "
    "--seeds={seed_start}-{seed_end} "
    "--trunc={trunc} "
    "{class_flag}"
)


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _image_ok(path: Path, min_h: int, min_w: int, min_std: float) -> bool:
    try:
        with Image.open(path) as im:
            x = np.asarray(im.convert("L"), dtype=np.float32)
        if x.shape[0] < min_h or x.shape[1] < min_w:
            return False
        if float(x.std()) < min_std:
            return False
        return True
    except Exception:
        return False


def _center_crop_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    side = min(h, w)
    y0 = max((h - side) // 2, 0)
    x0 = max((w - side) // 2, 0)
    return img[y0 : y0 + side, x0 : x0 + side]


def _safe_percentile_clip_u8(img: np.ndarray, low: float, high: float) -> np.ndarray:
    x = img.astype(np.float32)
    lo = float(np.percentile(x, low))
    hi = float(np.percentile(x, high))
    if hi <= lo:
        return img
    x = np.clip(x, lo, hi)
    x = ((x - lo) / (hi - lo)) * 255.0
    return np.clip(x, 0, 255).astype(np.uint8)


def _trim_edge_bands(
    img: np.ndarray,
    max_trim_fraction: float,
    edge_std_threshold: float,
    edge_mean_ratio_threshold: float,
) -> np.ndarray:
    h, w = img.shape[:2]
    if h < 32 or w < 32:
        return img

    max_trim_h = int(max(1, round(h * max_trim_fraction)))
    max_trim_w = int(max(1, round(w * max_trim_fraction)))
    center = img[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    center_mean = float(center.mean()) if center.size else float(img.mean())
    mean_floor = max(1.0, center_mean * edge_mean_ratio_threshold)

    top = 0
    for y in range(max_trim_h):
        row = img[y, :]
        if float(row.std()) < edge_std_threshold and float(row.mean()) <= mean_floor:
            top = y + 1
        else:
            break

    bottom = h
    for y in range(h - 1, h - max_trim_h - 1, -1):
        row = img[y, :]
        if float(row.std()) < edge_std_threshold and float(row.mean()) <= mean_floor:
            bottom = y
        else:
            break

    left = 0
    for x in range(max_trim_w):
        col = img[:, x]
        if float(col.std()) < edge_std_threshold and float(col.mean()) <= mean_floor:
            left = x + 1
        else:
            break

    right = w
    for x in range(w - 1, w - max_trim_w - 1, -1):
        col = img[:, x]
        if float(col.std()) < edge_std_threshold and float(col.mean()) <= mean_floor:
            right = x
        else:
            break

    if top >= bottom or left >= right:
        return img
    return img[top:bottom, left:right]


def _fft_peak_ratio(img: np.ndarray, radius_low: float = 0.20, radius_high: float = 0.50) -> float:
    if img.ndim != 2:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x = img.astype(np.float32)
    h, w = x.shape[:2]
    if h < 32 or w < 32:
        return 0.0

    x = (x - x.mean()) / (x.std() + 1e-6)
    win_y = np.hanning(h).astype(np.float32)
    win_x = np.hanning(w).astype(np.float32)
    x = x * np.outer(win_y, win_x)

    spec = np.fft.fftshift(np.fft.fft2(x))
    mag = np.log1p(np.abs(spec)).astype(np.float32)
    yy, xx = np.indices((h, w), dtype=np.float32)
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rr = rr / (rr.max() + 1e-6)
    band = (rr >= float(radius_low)) & (rr <= float(radius_high))
    vals = mag[band]
    if vals.size < 32:
        return 0.0
    peak = float(np.percentile(vals, 99.9))
    med = float(np.median(vals)) + 1e-6
    return peak / med


def _edge_washout_flag(
    img: np.ndarray,
    edge_band_fraction: float = 0.10,
    edge_std_ratio_min: float = 0.22,
    edge_mean_delta_min: float = 20.0,
) -> bool:
    if img.ndim != 2:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x = img.astype(np.float32)
    h, w = x.shape[:2]
    if h < 32 or w < 32:
        return False

    band_h = max(4, int(round(h * float(edge_band_fraction))))
    band_w = max(4, int(round(w * float(edge_band_fraction))))
    center = x[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    if center.size == 0:
        return False
    c_mean = float(center.mean())
    c_std = float(center.std()) + 1e-6

    edges = [
        x[:band_h, :],  # top
        x[-band_h:, :],  # bottom
        x[:, :band_w],  # left
        x[:, -band_w:],  # right
    ]
    for e in edges:
        if e.size == 0:
            continue
        e_mean = float(e.mean())
        e_std = float(e.std())
        mean_delta = abs(e_mean - c_mean)
        std_ratio = e_std / c_std
        if std_ratio < float(edge_std_ratio_min) and mean_delta >= float(edge_mean_delta_min):
            return True
    return False


def _recenter_foreground(
    img: np.ndarray,
    margin_fraction: float = 0.18,
    min_component_area_fraction: float = 0.02,
) -> np.ndarray:
    if img.ndim != 2:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]
    if h < 32 or w < 32:
        return img

    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    if n <= 1:
        return img

    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x = int(stats[i, cv2.CC_STAT_LEFT])
    y = int(stats[i, cv2.CC_STAT_TOP])
    bw = int(stats[i, cv2.CC_STAT_WIDTH])
    bh = int(stats[i, cv2.CC_STAT_HEIGHT])
    area = int(stats[i, cv2.CC_STAT_AREA])
    if area < int(max(1.0, float(h * w) * float(min_component_area_fraction))):
        return img

    cx = x + bw / 2.0
    cy = y + bh / 2.0
    side = max(bw, bh) * (1.0 + 2.0 * float(margin_fraction))
    side = max(32.0, min(float(max(h, w)), side))

    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x1 = int(round(cx + side / 2.0))
    y1 = int(round(cy + side / 2.0))

    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)
    if pad_l > 0 or pad_t > 0 or pad_r > 0 or pad_b > 0:
        work = cv2.copyMakeBorder(img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
        x0 += pad_l
        x1 += pad_l
        y0 += pad_t
        y1 += pad_t
    else:
        work = img

    crop = work[y0:y1, x0:x1]
    if crop.size == 0:
        return img
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)


class StyleGAN3ExternalGenerator(LocalFakeGenerator):
    def __init__(self, project_root: Path, cfg: dict[str, dict[str, Any]]) -> None:
        super().__init__(project_root, cfg)
        self.paths = cfg["paths"]
        self.gen_cfg = cfg["reader_study"]["generation"]
        self.export_cfg = self.gen_cfg.get("export", {}) or {}
        self.train_cfg = self.gen_cfg.get("training", {}) or {}
        self.generate_cfg = self.gen_cfg.get("generate", {}) or {}
        self.qc_cfg = self.gen_cfg.get("qc", {}) or {}
        self.verifier_cfg = self.gen_cfg.get("kl_verifier", {}) or {}
        self.smoke_cfg = self.gen_cfg.get("real_smoke", {}) or {}
        self.full_cfg = self.gen_cfg.get("full_run", {}) or {}
        self.local_fake_root = Path(self.paths["local_fake_root"])
        self.export_artifacts: dict[str, Any] = {}
        self.last_training: dict[str, Any] = {}
        self.last_generation: dict[str, Any] = {}
        self.last_qc: dict[str, Any] = {}
        self._verifier_ref_features: np.ndarray | None = None
        self._verifier_ref_labels: np.ndarray | None = None

    @staticmethod
    def _class_count_dict(df: pd.DataFrame, col: str = "kl_grade") -> dict[int, int]:
        if df.empty or col not in df.columns:
            return {}
        x = pd.to_numeric(df[col], errors="coerce").dropna().astype(int)
        vc = x.value_counts().sort_index()
        return {int(k): int(v) for k, v in vc.items()}

    def _train_script_path(self) -> Path | None:
        repo = str(self.paths.get("stylegan3_repo_path", "")).strip()
        if not repo:
            return None
        entry = str(self.train_cfg.get("train_entrypoint", "train.py")).strip() or "train.py"
        return Path(repo) / entry

    def _generate_script_path(self) -> Path | None:
        repo = str(self.paths.get("stylegan3_repo_path", "")).strip()
        if not repo:
            return None
        entry = str(self.generate_cfg.get("generate_entrypoint", "gen_images.py")).strip() or "gen_images.py"
        return Path(repo) / entry

    def _backend_ready(self) -> tuple[bool, list[str]]:
        missing: list[str] = []
        repo = str(self.paths.get("stylegan3_repo_path", "")).strip()
        py = str(self.paths.get("stylegan3_python_path", "")).strip()
        if not repo:
            missing.append("stylegan3_repo_path is empty")
        elif not Path(repo).exists():
            missing.append(f"stylegan3_repo_path not found: {repo}")
        if not py:
            missing.append("stylegan3_python_path is empty")
        elif not Path(py).exists():
            missing.append(f"stylegan3_python_path not found: {py}")

        train_script = self._train_script_path()
        gen_script = self._generate_script_path()
        if train_script is not None and not train_script.exists():
            missing.append(f"train entrypoint missing: {train_script}")
        if gen_script is not None and not gen_script.exists():
            missing.append(f"generate entrypoint missing: {gen_script}")
        return (len(missing) == 0, missing)

    def _format(self, template: str, context: dict[str, Any]) -> str:
        return template.format_map(_SafeFormatDict(context)).strip()

    def _auto_batch(self, fallback: int = 8) -> int:
        try:
            import torch

            if not torch.cuda.is_available():
                return fallback
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            # WDDM desktop GPUs can become unstable near full VRAM.
            # Keep headroom on 16GB-class cards to avoid paging slowdowns.
            if total_gb >= 23:
                return 16
            if total_gb >= 15.5:
                return 8
            if total_gb >= 12:
                return 10
            if total_gb >= 8:
                return 8
            return max(4, fallback)
        except Exception:
            return fallback

    def _run_command(self, cmd: str, log_prefix: str) -> tuple[bool, Path]:
        log_dir = self.project_root / "outputs" / "generation" / "logs"
        runtime_tmp = self.project_root / "outputs" / "generation" / "tmp"
        # Reuse the training extension cache for generation so CUDA plugins
        # are not repeatedly rebuilt/locked in per-attempt folders.
        ext_subdir = "stylegan_train_real" if log_prefix.startswith("stylegan_generate_") else log_prefix
        ext_dir = self.project_root / "outputs" / "generation" / "torch_extensions" / ext_subdir
        ensure_dir(log_dir)
        ensure_dir(runtime_tmp)
        ensure_dir(ext_dir)
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        log_path = log_dir / f"{log_prefix}_{ts}.log"
        env = os.environ.copy()
        # Keep system temp paths by default on Windows.
        # Forcing TMP/TEMP into workspace folders can trigger WinError 5 on
        # multiprocessing pipes under some ACL setups.
        if bool(self.gen_cfg.get("force_workspace_tmp_env", False)):
            env["TMP"] = str(runtime_tmp)
            env["TEMP"] = str(runtime_tmp)
            env["TMPDIR"] = str(runtime_tmp)
        env["TORCH_EXTENSIONS_DIR"] = str(ext_dir)
        py = str(self.paths.get("stylegan3_python_path", "")).strip()
        if py:
            py_dir = str(Path(py).parent)
            env["PATH"] = py_dir + os.pathsep + env.get("PATH", "")
        proc = subprocess.run(cmd, shell=True, text=True, capture_output=True, env=env)
        txt = f"$ {cmd}\n\n[returncode={proc.returncode}]\n\nSTDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}\n"
        log_path.write_text(txt, encoding="utf-8")
        return (proc.returncode == 0), log_path

    def _balance_local_gen_for_export(self, local_gen_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        cfg = self.export_cfg.get("balance_by_kl", {}) or {}
        enabled = bool(cfg.get("enabled", False))
        base = local_gen_df.copy().reset_index(drop=True)
        if base.empty:
            return base, {"enabled": enabled, "strategy": "none", "before": {}, "after": {}, "target_per_class": 0}

        base["kl_grade"] = pd.to_numeric(base["kl_grade"], errors="coerce").fillna(0).astype(int)
        before = self._class_count_dict(base)
        if not enabled:
            return (
                base.sort_values(["kl_grade", "image_id"]).reset_index(drop=True),
                {"enabled": False, "strategy": "none", "before": before, "after": before, "target_per_class": 0},
            )

        strategy = str(cfg.get("strategy", "undersample")).strip().lower()
        seed = int(cfg.get("seed", 13))
        allowed = cfg.get("allowed_classes", [0, 1, 2, 3, 4])
        allowed_set = {int(v) for v in allowed} if isinstance(allowed, list) and len(allowed) > 0 else set(before.keys())
        work = base[base["kl_grade"].isin(allowed_set)].copy()
        if work.empty:
            return base, {"enabled": True, "strategy": strategy, "before": before, "after": before, "target_per_class": 0}

        counts = self._class_count_dict(work)
        nonzero_counts = [v for v in counts.values() if v > 0]
        if len(nonzero_counts) == 0:
            return base, {"enabled": True, "strategy": strategy, "before": before, "after": before, "target_per_class": 0}

        requested_target = int(cfg.get("target_per_class", 0))
        if requested_target > 0:
            target = requested_target
        else:
            target = min(nonzero_counts)

        if bool(cfg.get("enforce_no_oversample", True)):
            target = min(target, min(nonzero_counts))
        min_keep = int(cfg.get("min_per_class", 1))
        target = max(min_keep, target)

        sampled_parts: list[pd.DataFrame] = []
        for kl, sub in work.groupby("kl_grade"):
            n = min(len(sub), target)
            if n <= 0:
                continue
            if n == len(sub):
                sampled = sub.copy()
            else:
                sampled = sub.sample(n=n, random_state=seed)
            sampled_parts.append(sampled)
        if len(sampled_parts) == 0:
            balanced = work
        else:
            balanced = pd.concat(sampled_parts, ignore_index=True)

        # Keep non-target classes unchanged if configured.
        if bool(cfg.get("keep_non_target_classes", False)):
            other = base[~base["kl_grade"].isin(allowed_set)].copy()
            balanced = pd.concat([balanced, other], ignore_index=True)

        balanced = balanced.sort_values(["kl_grade", "image_id"]).reset_index(drop=True)
        after = self._class_count_dict(balanced)
        return (
            balanced,
            {
                "enabled": True,
                "strategy": strategy,
                "before": before,
                "after": after,
                "target_per_class": int(target),
                "n_before": int(len(base)),
                "n_after": int(len(balanced)),
            },
        )

    def _preprocess_export_image(self, img: np.ndarray, resolution: int) -> np.ndarray:
        cleanup_cfg = self.export_cfg.get("cleanup", {}) or {}
        out = img.copy()

        if bool(cleanup_cfg.get("trim_edge_bands", True)):
            out = _trim_edge_bands(
                out,
                max_trim_fraction=float(cleanup_cfg.get("max_trim_fraction", 0.12)),
                edge_std_threshold=float(cleanup_cfg.get("edge_std_threshold", 2.5)),
                edge_mean_ratio_threshold=float(cleanup_cfg.get("edge_mean_ratio_threshold", 0.25)),
            )

        if bool(cleanup_cfg.get("center_crop_square", True)):
            out = _center_crop_square(out)

        if bool(cleanup_cfg.get("percentile_clip", False)):
            out = _safe_percentile_clip_u8(
                out,
                low=float(cleanup_cfg.get("percentile_clip_low", 0.5)),
                high=float(cleanup_cfg.get("percentile_clip_high", 99.5)),
            )

        interp = cv2.INTER_AREA if out.shape[0] > resolution or out.shape[1] > resolution else cv2.INTER_LINEAR
        out = cv2.resize(out, (resolution, resolution), interpolation=interp)
        return out

    def _apply_candidate_postprocess(self, image_path: Path, target_kl: int) -> None:
        pp = self.gen_cfg.get("postprocess", {}) or {}
        if not bool(pp.get("enabled", False)):
            return
        classes = pp.get("apply_kl_classes", [])
        if isinstance(classes, list) and len(classes) > 0:
            allow = {int(v) for v in classes}
            if int(target_kl) not in allow:
                return

        mode = str(pp.get("mode", "recenter_foreground")).strip().lower()
        img = imread_gray(image_path)
        if img is None:
            return

        out = img.copy()
        if mode == "recenter_foreground":
            out = _recenter_foreground(
                out,
                margin_fraction=float(pp.get("margin_fraction", 0.18)),
                min_component_area_fraction=float(pp.get("min_component_area_fraction", 0.02)),
            )
        if out.shape != img.shape:
            out = cv2.resize(out, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
        imwrite_image(image_path, out)

    def _extract_verifier_feature(self, img_or_path: np.ndarray | Path | str) -> np.ndarray | None:
        if isinstance(img_or_path, np.ndarray):
            img = img_or_path
        else:
            img = imread_gray(img_or_path)
        if img is None:
            return None
        try:
            x = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
            x = x / 255.0
            # KL-sensitive proxy features: global histogram + pooled joint-region map.
            hist, _ = np.histogram(x, bins=32, range=(0.0, 1.0), density=True)
            joint = x[24:84, 8:88]
            pooled = cv2.resize(joint, (8, 6), interpolation=cv2.INTER_AREA).reshape(-1)
            feat = np.concatenate([hist.astype(np.float32), pooled.astype(np.float32)], axis=0)
            norm = float(np.linalg.norm(feat)) + 1e-8
            return feat / norm
        except Exception:
            return None

    def _ensure_verifier_reference_bank(self, local_gen_df: pd.DataFrame) -> None:
        if self._verifier_ref_features is not None and self._verifier_ref_labels is not None:
            return
        if local_gen_df.empty:
            self._verifier_ref_features = np.zeros((0, 80), dtype=np.float32)
            self._verifier_ref_labels = np.zeros((0,), dtype=np.int32)
            return

        max_refs = int(self.verifier_cfg.get("max_reference_images", 0))
        ref = local_gen_df.copy()
        if max_refs > 0 and len(ref) > max_refs:
            ref = ref.sample(n=max_refs, random_state=int(self.verifier_cfg.get("seed", 13)))

        feats: list[np.ndarray] = []
        labels: list[int] = []
        for _, row in ref.iterrows():
            fp = row.get("file_path", "")
            feat = self._extract_verifier_feature(Path(str(fp)))
            if feat is None:
                continue
            kl_val = pd.to_numeric(row.get("kl_grade", 0), errors="coerce")
            kl = int(0 if pd.isna(kl_val) else kl_val)
            feats.append(feat)
            labels.append(kl)
        if len(feats) == 0:
            self._verifier_ref_features = np.zeros((0, 80), dtype=np.float32)
            self._verifier_ref_labels = np.zeros((0,), dtype=np.int32)
            return
        self._verifier_ref_features = np.stack(feats, axis=0).astype(np.float32)
        self._verifier_ref_labels = np.asarray(labels, dtype=np.int32)

    def _predict_kl_with_verifier(self, candidate_path: Path, local_gen_df: pd.DataFrame) -> dict[str, Any]:
        if not bool(self.verifier_cfg.get("enabled", False)):
            return {"enabled": False, "ok": True, "pred_kl": None, "confidence": None, "reason": "disabled"}

        backend = str(self.verifier_cfg.get("backend", "knn_intensity")).strip().lower()
        if backend != "knn_intensity":
            strict = bool(self.verifier_cfg.get("strict_mode", False))
            return {
                "enabled": True,
                "ok": not strict,
                "pred_kl": None,
                "confidence": None,
                "reason": f"unsupported_backend:{backend}",
            }

        self._ensure_verifier_reference_bank(local_gen_df)
        feat = self._extract_verifier_feature(candidate_path)
        if feat is None or self._verifier_ref_features is None or self._verifier_ref_features.shape[0] == 0:
            strict = bool(self.verifier_cfg.get("strict_mode", False))
            return {
                "enabled": True,
                "ok": not strict,
                "pred_kl": None,
                "confidence": None,
                "reason": "no_features",
            }

        sims = self._verifier_ref_features @ feat.astype(np.float32)
        k = int(self.verifier_cfg.get("k", 25))
        k = max(3, min(k, sims.shape[0]))
        idx = np.argpartition(sims, -k)[-k:]
        idx = idx[np.argsort(sims[idx])[::-1]]
        nn_labels = self._verifier_ref_labels[idx]
        nn_weights = np.maximum(sims[idx], 0.0) + 1e-6

        uniq = np.unique(nn_labels)
        score_by_kl: dict[int, float] = {}
        for kl in uniq:
            score_by_kl[int(kl)] = float(nn_weights[nn_labels == kl].sum())
        pred_kl = int(max(score_by_kl.items(), key=lambda kv: kv[1])[0])
        total = float(sum(score_by_kl.values())) + 1e-8
        conf = float(score_by_kl[pred_kl] / total)
        return {"enabled": True, "ok": True, "pred_kl": pred_kl, "confidence": conf, "reason": "ok"}

    def _export_dataset_256(self, local_gen_df: pd.DataFrame, resolution: int) -> dict[str, Any]:
        if "local_split_group" in local_gen_df.columns:
            if not (local_gen_df["local_split_group"].astype(str) == "Local-Gen").all():
                raise RuntimeError("Leakage detected: non-Local-Gen rows passed to generator export.")

        interim_dir = self.project_root / "data" / "interim"
        dataset_tag = str(self.export_cfg.get("dataset_tag", "localgen")).strip().lower()
        dataset_tag = re.sub(r"[^a-z0-9_\\-]+", "_", dataset_tag)
        if not dataset_tag:
            dataset_tag = "localgen"
        res_tag = int(resolution)
        export_dir = interim_dir / f"stylegan3_{dataset_tag}_{res_tag}_dataset"
        if export_dir.exists():
            shutil.rmtree(export_dir)
        images_dir = export_dir / "images"
        ensure_dir(images_dir)

        mapping_rows = []
        labels = []
        rows = local_gen_df.sort_values("image_id").reset_index(drop=True)
        for i, row in rows.iterrows():
            src = Path(str(row["file_path"]))
            img = imread_gray(src)
            if img is None:
                continue
            img = self._preprocess_export_image(img, resolution=resolution)
            rgb = np.stack([img, img, img], axis=-1)
            rel = f"images/{i:07d}.png"
            dst = export_dir / rel
            imwrite_image(dst, rgb)

            kl = int(row["kl_grade"]) if str(row.get("kl_grade", "")) != "" else 0
            labels.append([rel, kl])
            mapping_rows.append(
                {
                    "exported_rel_path": rel,
                    "exported_abs_path": str(dst.resolve()),
                    "source_image_id": str(row["image_id"]),
                    "parent_source_id": str(row.get("parent_source_id", row["image_id"])),
                    "kl_grade": kl,
                    "source_file_path": str(src),
                    "local_split_group": str(row.get("local_split_group", "")),
                    "export_resolution": int(resolution),
                }
            )

        dataset_json = export_dir / "dataset.json"
        dataset_json.write_text(json.dumps({"labels": labels}, indent=2), encoding="utf-8")

        manifest_csv = interim_dir / f"stylegan3_{dataset_tag}_{res_tag}_manifest.csv"
        manifest_df = pd.DataFrame(mapping_rows)
        write_csv(manifest_csv, manifest_df)

        zip_path = interim_dir / f"stylegan3_{dataset_tag}_{res_tag}.zip"
        if zip_path.exists():
            try:
                zip_path.unlink()
            except PermissionError:
                ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
                zip_path = interim_dir / f"stylegan3_{dataset_tag}_{res_tag}_{ts}.zip"
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
            for p in sorted(export_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(export_dir)).replace("\\", "/"))

        return {
            "export_dir": export_dir,
            "dataset_json": dataset_json,
            "manifest_csv": manifest_csv,
            "zip_path": zip_path,
            "n_exported": len(mapping_rows),
            "resolution": resolution,
        }

    def validate_export_dataset(self, artifacts: dict[str, Any]) -> None:
        dataset_json = Path(str(artifacts["dataset_json"]))
        manifest_csv = Path(str(artifacts["manifest_csv"]))
        if not dataset_json.exists():
            raise RuntimeError("dataset.json missing in exported StyleGAN dataset.")
        if not manifest_csv.exists():
            raise RuntimeError("stylegan export manifest CSV missing.")

        payload = json.loads(dataset_json.read_text(encoding="utf-8"))
        labels = payload.get("labels")
        if not isinstance(labels, list):
            raise RuntimeError("dataset.json malformed: `labels` must be a list.")
        if len(labels) == 0:
            raise RuntimeError("dataset.json malformed: labels are empty.")

        for entry in labels:
            if not isinstance(entry, list) or len(entry) != 2:
                raise RuntimeError("dataset.json malformed: each label must be [path, class_int].")
            if not isinstance(entry[0], str):
                raise RuntimeError("dataset.json malformed: label path must be str.")
            if not isinstance(entry[1], int):
                raise RuntimeError("dataset.json malformed: class label must be int.")

        mdf = pd.read_csv(manifest_csv)
        if len(mdf) != len(labels):
            raise RuntimeError("dataset.json labels count does not match export manifest row count.")
        if "local_split_group" in mdf.columns and (mdf["local_split_group"].astype(str) != "Local-Gen").any():
            raise RuntimeError("Leakage detected: Local-Test rows found in stylegan export manifest.")

    def prepare_training_data(self, local_gen_df: pd.DataFrame) -> Path:
        interim_dir = self.project_root / "data" / "interim"
        ensure_dir(interim_dir)

        dataset_tag = str(self.export_cfg.get("dataset_tag", "localgen")).strip().lower()
        dataset_tag = re.sub(r"[^a-z0-9_\\-]+", "_", dataset_tag)
        if not dataset_tag:
            dataset_tag = "localgen"
        by_kl = interim_dir / f"stylegan3_{dataset_tag}_by_kl.csv"
        local_gen_df[["image_id", "file_path", "kl_grade", "patient_id"]].to_csv(by_kl, index=False)

        export_df, balance_summary = self._balance_local_gen_for_export(local_gen_df)
        resolution = int(self.export_cfg.get("resolution", 256))
        artifacts = self._export_dataset_256(export_df, resolution=resolution)
        self.validate_export_dataset(artifacts)
        artifacts["balance_summary"] = balance_summary
        artifacts["n_input_local_gen"] = int(len(local_gen_df))
        artifacts["n_export_local_gen"] = int(len(export_df))
        self.export_artifacts = artifacts
        return interim_dir

    def train_generator(self, prepared_data_path: Path, local_gen_df: pd.DataFrame) -> tuple[bool, str]:
        if not self.export_artifacts:
            self.prepare_training_data(local_gen_df)
        self.validate_export_dataset(self.export_artifacts)

        outdir = Path(str(self.train_cfg.get("outdir", self.project_root / "outputs" / "generation" / "stylegan3_training")))
        ensure_dir(outdir)
        data_zip = Path(str(self.export_artifacts["zip_path"]))

        batch_cfg = self.train_cfg.get("batch", "auto")
        if str(batch_cfg).lower() == "auto":
            batch = self._auto_batch(fallback=8)
        else:
            batch = int(batch_cfg)

        context = {
            "python": str(self.paths.get("stylegan3_python_path", "")).strip() or "<SET_STYLEGAN3_PYTHON_PATH>",
            "repo": str(self.paths.get("stylegan3_repo_path", "")).strip() or "<SET_STYLEGAN3_REPO_PATH>",
            "train_script": str(self._train_script_path() or "<SET_STYLEGAN3_REPO_PATH>/train.py"),
            "outdir": str(outdir),
            "data_dir": str(data_zip),
            "cfg": str(self.train_cfg.get("cfg", "stylegan3-t")),
            "gpus": int(self.train_cfg.get("gpus", 1)),
            "batch": batch,
            "batch_gpu_flag": "",
            "gamma": float(self.train_cfg.get("gamma", 4.0)),
            "kimg": int(self.train_cfg.get("kimg", 2000)),
            "cond": int(self.train_cfg.get("cond", 1)),
            "mirror": int(self.train_cfg.get("mirror", 0)),
            "aug": str(self.train_cfg.get("aug", "ada")),
            "snap": int(self.train_cfg.get("snap", 10)),
            "seed": int(self.train_cfg.get("seed", 13)),
            "metrics": str(self.train_cfg.get("metrics", "fid50k_full")),
            "workers_flag": "",
            "dry_run_flag": "",
        }
        workers = self.train_cfg.get("workers", None)
        workers_effective: int | None = None
        if workers is not None and str(workers) != "":
            workers_effective = max(1, int(workers))
            context["workers_flag"] = f"--workers={workers_effective}"

        batch_gpu = self.train_cfg.get("batch_gpu", None)
        batch_gpu_effective: int | None = None
        if batch_gpu is not None and str(batch_gpu) != "":
            batch_gpu_effective = max(1, int(batch_gpu))
            # Keep batch_gpu valid relative to global batch on single/multi GPU.
            batch_gpu_effective = min(batch_gpu_effective, max(1, batch))
            context["batch_gpu_flag"] = f"--batch-gpu={batch_gpu_effective}"

        template = str(self.train_cfg.get("command_template", DEFAULT_TRAIN_TEMPLATE)).strip()
        commands: list[str] = []
        logs: list[str] = []

        dry_run_passed = False
        real_started = False
        real_completed = False
        message = ""

        dry_preview_ctx = dict(context)
        dry_preview_ctx["dry_run_flag"] = str(self.train_cfg.get("dry_run_flag", "--dry-run"))
        if bool(self.train_cfg.get("dry_run_first", True)):
            commands.append(self._format(template, dry_preview_ctx))
        real_preview_ctx = dict(context)
        real_preview_ctx["dry_run_flag"] = ""
        if not bool(self.train_cfg.get("dry_run_only", False)):
            commands.append(self._format(template, real_preview_ctx))

        ready, missing = self._backend_ready()
        if not ready:
            message = (
                "StyleGAN3 backend not ready. "
                "Update configs/paths.yaml and ensure train/gen entrypoints exist. "
                f"Issues: {', '.join(missing)}"
            )
            self.last_training = {
                "dry_run_passed": False,
                "real_started": False,
                "real_completed": False,
                "latest_snapshot": "",
                "message": message,
                "commands": commands,
                "logs": logs,
                "resolved_batch": batch,
                "resolved_workers": workers_effective,
                "resolved_batch_gpu": batch_gpu_effective,
                "outdir": str(outdir),
                "dataset_zip": str(data_zip),
            }
            return False, message

        if bool(self.train_cfg.get("dry_run_first", True)):
            context["dry_run_flag"] = str(self.train_cfg.get("dry_run_flag", "--dry-run"))
            dry_cmd = self._format(template, context)
            ok, log_path = self._run_command(dry_cmd, "stylegan_train_dryrun")
            logs.append(str(log_path))
            dry_run_passed = ok
            if not ok:
                message = f"StyleGAN3 dry-run failed. See log: {log_path}"
                self.last_training = {
                    "dry_run_passed": dry_run_passed,
                    "real_started": real_started,
                    "real_completed": real_completed,
                    "latest_snapshot": "",
                    "message": message,
                    "commands": commands,
                    "logs": logs,
                }
                return False, message

        if bool(self.train_cfg.get("dry_run_only", False)):
            message = "Dry-run passed; real training skipped due dry_run_only=true."
            self.last_training = {
                "dry_run_passed": dry_run_passed,
                "real_started": False,
                "real_completed": False,
                "latest_snapshot": "",
                "message": message,
                "commands": commands,
                "logs": logs,
                "resolved_workers": workers_effective,
                "resolved_batch_gpu": batch_gpu_effective,
            }
            return True, message

        context["dry_run_flag"] = ""
        train_cmd = self._format(template, context)
        real_started = True
        ok, log_path = self._run_command(train_cmd, "stylegan_train_real")
        logs.append(str(log_path))
        real_completed = ok
        latest_snapshot = str(self.find_latest_snapshot(outdir) or "") if ok else ""
        message = f"Real training {'completed' if ok else 'failed'}. Log: {log_path}"

        self.last_training = {
            "dry_run_passed": dry_run_passed,
            "real_started": real_started,
            "real_completed": real_completed,
            "latest_snapshot": latest_snapshot,
            "message": message,
            "commands": commands,
            "logs": logs,
            "resolved_batch": batch,
            "resolved_workers": workers_effective,
            "resolved_batch_gpu": batch_gpu_effective,
            "outdir": str(outdir),
            "dataset_zip": str(data_zip),
        }
        return ok, message

    def find_latest_snapshot(self, outdir_root: Path) -> Path | None:
        cands = sorted(outdir_root.rglob("network-snapshot-*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
        return cands[0] if cands else None

    def image_passes_qc(self, path: Path) -> bool:
        ok, _, _ = self.evaluate_image_qc(path)
        return ok

    def evaluate_image_qc(self, path: Path) -> tuple[bool, str, dict[str, float]]:
        min_h = int(self.qc_cfg.get("min_height", 128))
        min_w = int(self.qc_cfg.get("min_width", 128))
        min_std = float(self.qc_cfg.get("min_nonzero_std", 0.01))
        if not _image_ok(path, min_h=min_h, min_w=min_w, min_std=min_std):
            return False, "basic", {}

        img = imread_gray(path)
        if img is None:
            return False, "read", {}

        metrics: dict[str, float] = {}
        if bool(self.qc_cfg.get("reject_fft_artifacts", True)):
            ratio = _fft_peak_ratio(
                img,
                radius_low=float(self.qc_cfg.get("fft_radius_low", 0.20)),
                radius_high=float(self.qc_cfg.get("fft_radius_high", 0.50)),
            )
            metrics["fft_peak_ratio"] = float(ratio)
            if ratio > float(self.qc_cfg.get("fft_peak_ratio_threshold", 11.0)):
                return False, "fft_artifact", metrics

        if bool(self.qc_cfg.get("reject_edge_washout", True)):
            flagged = _edge_washout_flag(
                img,
                edge_band_fraction=float(self.qc_cfg.get("edge_band_fraction", 0.10)),
                edge_std_ratio_min=float(self.qc_cfg.get("edge_std_ratio_min", 0.22)),
                edge_mean_delta_min=float(self.qc_cfg.get("edge_mean_delta_min", 20.0)),
            )
            if flagged:
                return False, "edge_washout", metrics

        return True, "ok", metrics

    def generate_candidates_for_targets(
        self,
        targets_df: pd.DataFrame,
        network_pkl: Path,
        output_root: Path,
        max_attempts: int,
        seed_start: int,
        trunc: float,
    ) -> dict[str, Any]:
        ready, missing = self._backend_ready()
        if not ready:
            return {"ok": False, "message": f"Missing backend fields: {', '.join(missing)}", "commands": [], "logs": [], "attempts": []}
        if not network_pkl.exists():
            return {"ok": False, "message": f"Network snapshot missing: {network_pkl}", "commands": [], "logs": [], "attempts": []}

        template = str(self.generate_cfg.get("command_template", DEFAULT_GENERATE_TEMPLATE)).strip()
        ensure_dir(output_root)
        for stale in output_root.glob("*"):
            if stale.is_file():
                stale.unlink()

        pending = targets_df.copy().reset_index(drop=True)
        if "source_image_id" not in pending.columns:
            pending["source_image_id"] = pending["image_id"].astype(str)
        pending["kl_grade"] = pd.to_numeric(pending["kl_grade"], errors="coerce").fillna(0).astype(int)
        use_class_label = bool(self.generate_cfg.get("use_class_label", int(self.train_cfg.get("cond", 1)) == 1))

        commands: list[str] = []
        logs: list[str] = []
        attempt_stats: list[dict[str, Any]] = []
        command_results: list[dict[str, Any]] = []
        seed_cursor = int(seed_start)
        successful_commands = 0

        for attempt in range(1, max_attempts + 1):
            if pending.empty:
                break
            kept_pending = []
            attempt_generated = 0
            for kl, sub in pending.groupby("kl_grade"):
                n = len(sub)
                if n == 0:
                    continue
                raw_out = output_root / f"raw_attempt{attempt}_kl{int(kl)}"
                ensure_dir(raw_out)
                s0 = seed_cursor
                s1 = seed_cursor + n - 1
                seed_cursor = s1 + 1

                context = {
                    "python": str(self.paths.get("stylegan3_python_path", "")).strip() or "<SET_STYLEGAN3_PYTHON_PATH>",
                    "repo": str(self.paths.get("stylegan3_repo_path", "")).strip() or "<SET_STYLEGAN3_REPO_PATH>",
                    "generate_script": str(self._generate_script_path() or "<SET_STYLEGAN3_REPO_PATH>/gen_images.py"),
                    "network": str(network_pkl),
                    "outdir": str(raw_out),
                    "seed_start": int(s0),
                    "seed_end": int(s1),
                    "trunc": float(trunc),
                    "class_label": int(kl),
                    "class_flag": f"--class={int(kl)}" if use_class_label else "",
                }
                cmd = self._format(template, context)
                commands.append(cmd)
                ok, log_path = self._run_command(cmd, f"stylegan_generate_attempt{attempt}_kl{int(kl)}")
                logs.append(str(log_path))
                generated = sorted([p for p in raw_out.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
                command_results.append(
                    {
                        "attempt": attempt,
                        "kl_grade": int(kl),
                        "n_requested": n,
                        "n_generated_raw": len(generated),
                        "command_ok": bool(ok),
                        "log_path": str(log_path),
                    }
                )
                if not ok or len(generated) == 0:
                    kept_pending.append(sub)
                    continue
                successful_commands += 1
                for i, (_, row) in enumerate(sub.reset_index(drop=True).iterrows()):
                    source_id = str(row["source_image_id"])
                    if i >= len(generated):
                        kept_pending.append(pd.DataFrame([row]))
                        continue
                    src_img = generated[i]
                    self._apply_candidate_postprocess(src_img, int(row.get("kl_grade", kl)))
                    dst = output_root / f"{source_id}__attempt{attempt}.png"
                    shutil.copyfile(src_img, dst)
                    attempt_generated += 1
                    if not self.image_passes_qc(dst):
                        kept_pending.append(pd.DataFrame([row]))

            if kept_pending:
                pending = pd.concat(kept_pending, ignore_index=True)
            else:
                pending = pending.iloc[0:0].copy()
            attempt_stats.append({"attempt": attempt, "generated": attempt_generated, "pending_after_attempt": int(len(pending))})

        candidate_files = [p for p in output_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        ok = successful_commands > 0 and len(candidate_files) > 0
        message = (
            "Generation commands executed."
            if ok
            else "Generation failed: no successful candidate outputs (check generation logs and command_results)."
        )
        self.last_generation = {
            "ok": ok,
            "message": message,
            "commands": commands,
            "logs": logs,
            "attempts": attempt_stats,
            "command_results": command_results,
            "pending_after_max_attempts": int(len(pending)),
            "candidate_dir": str(output_root),
            "successful_commands": successful_commands,
            "candidate_file_count": len(candidate_files),
        }
        return self.last_generation

    def run_class_probe(
        self,
        network_pkl: Path,
        output_root: Path,
        classes: list[int] | None = None,
        seed: int = 999,
        trunc: float = 0.7,
    ) -> dict[str, Any]:
        ready, missing = self._backend_ready()
        if not ready:
            return {"ok": False, "message": f"Missing backend fields: {', '.join(missing)}", "results": []}
        if not network_pkl.exists():
            return {"ok": False, "message": f"Network snapshot missing: {network_pkl}", "results": []}

        use_class_label = bool(self.generate_cfg.get("use_class_label", int(self.train_cfg.get("cond", 1)) == 1))
        if not use_class_label:
            return {"ok": False, "message": "Class probe skipped: use_class_label is false.", "results": []}

        if classes is None or len(classes) == 0:
            if "balance_summary" in self.export_artifacts and isinstance(self.export_artifacts["balance_summary"], dict):
                after = self.export_artifacts["balance_summary"].get("after", {}) or {}
                classes = sorted([int(k) for k in after.keys()])
            if not classes:
                classes = [0, 1, 2, 3, 4]

        ensure_dir(output_root)
        template = str(self.generate_cfg.get("command_template", DEFAULT_GENERATE_TEMPLATE)).strip()
        out_rows: list[dict[str, Any]] = []
        pngs: list[Path] = []
        for kl in classes:
            outdir = output_root / f"kl{int(kl)}"
            ensure_dir(outdir)
            ctx = {
                "python": str(self.paths.get("stylegan3_python_path", "")).strip() or "<SET_STYLEGAN3_PYTHON_PATH>",
                "repo": str(self.paths.get("stylegan3_repo_path", "")).strip() or "<SET_STYLEGAN3_REPO_PATH>",
                "generate_script": str(self._generate_script_path() or "<SET_STYLEGAN3_REPO_PATH>/gen_images.py"),
                "network": str(network_pkl),
                "outdir": str(outdir),
                "seed_start": int(seed),
                "seed_end": int(seed),
                "trunc": float(trunc),
                "class_label": int(kl),
                "class_flag": f"--class={int(kl)}",
            }
            cmd = self._format(template, ctx)
            ok, log_path = self._run_command(cmd, f"stylegan_class_probe_kl{int(kl)}")
            files = sorted([p for p in outdir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
            probe_png = files[0] if files else None
            if probe_png is not None:
                pngs.append(probe_png)
            out_rows.append(
                {
                    "kl_grade": int(kl),
                    "command_ok": bool(ok),
                    "log_path": str(log_path),
                    "n_files": int(len(files)),
                    "probe_path": str(probe_png) if probe_png else "",
                }
            )

        pairwise_max_sim = None
        if len(pngs) >= 2:
            hs = [_dhash(p) for p in pngs]
            sims: list[float] = []
            for i in range(len(hs)):
                for j in range(i + 1, len(hs)):
                    sims.append(1.0 - (_hamming(hs[i], hs[j]) / 64.0))
            if sims:
                pairwise_max_sim = float(max(sims))
        return {
            "ok": bool(all(r["command_ok"] and r["n_files"] > 0 for r in out_rows)),
            "message": "class probe completed",
            "results": out_rows,
            "pairwise_max_similarity": pairwise_max_sim,
        }

    def generate_for_manifest(self, local_gen_df: pd.DataFrame) -> Path:
        # Keep compatibility with existing workflow; orchestration occurs in generation.run
        output_dir = Path(str(self.generate_cfg.get("output_dir", self.local_fake_root)))
        ensure_dir(output_dir)
        return output_dir

    def qc_and_accept(self, local_gen_df: pd.DataFrame, generated_candidates_dir: Path) -> pd.DataFrame:
        all_candidates = [p for p in generated_candidates_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        max_attempts = int(self.gen_cfg.get("max_attempts_per_source", 3))
        verifier_enabled = bool(self.verifier_cfg.get("enabled", False))
        min_verifier_conf = float(self.verifier_cfg.get("min_confidence", 0.45))
        require_kl_match = bool(self.verifier_cfg.get("require_match", True))

        by_source: dict[str, list[tuple[int, Path]]] = {}
        pattern = re.compile(r"^(?P<source>.+)__attempt(?P<k>[0-9]+)$")
        unmatched: list[Path] = []
        for c in all_candidates:
            m = pattern.match(c.stem)
            if m:
                src = m.group("source")
                k = int(m.group("k"))
                by_source.setdefault(src, []).append((k, c))
            else:
                unmatched.append(c)

        accepted_rows: list[dict[str, Any]] = []
        unmatched_cursor = 0
        rejection_counts = {
            "no_candidate": 0,
            "failed_qc": 0,
            "failed_verifier": 0,
            "accepted": 0,
            "accepted_from_unmatched_pool": 0,
        }
        qc_reason_counts: dict[str, int] = {}
        verifier_events = {"enabled": verifier_enabled, "evaluated": 0, "matched": 0, "rejected": 0}
        for _, src_row in local_gen_df.iterrows():
            source_id = str(src_row.get("source_image_id", src_row["image_id"]))
            target_kl = int(pd.to_numeric(src_row.get("kl_grade", 0), errors="coerce"))
            candidates = sorted(by_source.get(source_id, []), key=lambda x: x[0])
            selected: Path | None = None
            selected_attempt = -1
            selected_pred_kl: int | None = None
            selected_pred_conf: float | None = None
            has_candidate = False
            has_qc_pass_candidate = False
            has_verifier_reject = False

            for k, p in candidates:
                if k > max_attempts:
                    continue
                has_candidate = True
                qc_ok, qc_reason, _ = self.evaluate_image_qc(p)
                if not qc_ok:
                    qc_reason_counts[qc_reason] = qc_reason_counts.get(qc_reason, 0) + 1
                    continue
                has_qc_pass_candidate = True
                vr = self._predict_kl_with_verifier(p, local_gen_df)
                if bool(vr.get("enabled", False)):
                    verifier_events["evaluated"] += 1
                pred_kl = vr.get("pred_kl", None)
                pred_conf = vr.get("confidence", None)
                selected_pred_kl = int(pred_kl) if pred_kl is not None else None
                selected_pred_conf = float(pred_conf) if pred_conf is not None else None
                if bool(vr.get("enabled", False)) and bool(vr.get("ok", False)):
                    kl_match = selected_pred_kl is not None and selected_pred_kl == target_kl
                    conf_ok = selected_pred_conf is None or selected_pred_conf >= min_verifier_conf
                    if require_kl_match and not kl_match:
                        verifier_events["rejected"] += 1
                        has_verifier_reject = True
                        continue
                    if not conf_ok:
                        verifier_events["rejected"] += 1
                        has_verifier_reject = True
                        continue
                    verifier_events["matched"] += 1
                elif bool(vr.get("enabled", False)) and not bool(vr.get("ok", False)):
                    verifier_events["rejected"] += 1
                    has_verifier_reject = True
                    continue
                selected = p
                selected_attempt = k
                break

            if selected is None and unmatched_cursor < len(unmatched):
                for k in range(unmatched_cursor, min(unmatched_cursor + max_attempts, len(unmatched))):
                    p = unmatched[k]
                    qc_ok, qc_reason, _ = self.evaluate_image_qc(p)
                    if not qc_ok:
                        qc_reason_counts[qc_reason] = qc_reason_counts.get(qc_reason, 0) + 1
                        continue
                    has_candidate = True
                    has_qc_pass_candidate = True
                    vr = self._predict_kl_with_verifier(p, local_gen_df)
                    if bool(vr.get("enabled", False)):
                        verifier_events["evaluated"] += 1
                    pred_kl = vr.get("pred_kl", None)
                    pred_conf = vr.get("confidence", None)
                    selected_pred_kl = int(pred_kl) if pred_kl is not None else None
                    selected_pred_conf = float(pred_conf) if pred_conf is not None else None
                    if bool(vr.get("enabled", False)) and bool(vr.get("ok", False)):
                        kl_match = selected_pred_kl is not None and selected_pred_kl == target_kl
                        conf_ok = selected_pred_conf is None or selected_pred_conf >= min_verifier_conf
                        if require_kl_match and not kl_match:
                            verifier_events["rejected"] += 1
                            has_verifier_reject = True
                            continue
                        if not conf_ok:
                            verifier_events["rejected"] += 1
                            has_verifier_reject = True
                            continue
                        verifier_events["matched"] += 1
                    elif bool(vr.get("enabled", False)) and not bool(vr.get("ok", False)):
                        verifier_events["rejected"] += 1
                        has_verifier_reject = True
                        continue
                    selected = p
                    selected_attempt = 1
                    unmatched_cursor = k + 1
                    rejection_counts["accepted_from_unmatched_pool"] += 1
                    break

            if selected is None:
                if has_qc_pass_candidate and has_verifier_reject:
                    rejection_counts["failed_verifier"] += 1
                elif has_candidate:
                    rejection_counts["failed_qc"] += 1
                else:
                    rejection_counts["no_candidate"] += 1
                continue

            accepted_rows.append(
                {
                    "source_image_id": source_id,
                    "source_patient_id": src_row.get("patient_id", ""),
                    "source_kl_grade": src_row.get("kl_grade", ""),
                    "accepted_fake_path": str(selected.resolve()),
                    "accepted_attempt": selected_attempt,
                    "verifier_pred_kl": selected_pred_kl if selected_pred_kl is not None else "",
                    "verifier_confidence": selected_pred_conf if selected_pred_conf is not None else "",
                }
            )
            rejection_counts["accepted"] += 1
        self.last_qc = {
            "requested_sources": int(len(local_gen_df)),
            "total_candidates_found": int(len(all_candidates)),
            "rejection_counts": rejection_counts,
            "qc_reason_counts": qc_reason_counts,
            "verifier": verifier_events,
        }
        return pd.DataFrame(accepted_rows)

    def build_fake_manifest(
        self,
        accepted_df: pd.DataFrame,
        generation_run_id: str = "",
        network_pkl: str = "",
        generator_family: str = "stylegan3-t-conditional",
        output_name: str = "local_fake_manifest_raw.csv",
    ) -> Path:
        out_path = self.project_root / "data" / "manifests" / output_name
        rows: list[dict[str, Any]] = []
        for _, row in accepted_df.iterrows():
            path = Path(str(row["accepted_fake_path"]))
            try:
                with Image.open(path) as im:
                    w, h = im.size
            except Exception:
                h, w = -1, -1

            rec = empty_record()
            rec.update(
                {
                    "image_id": f"local_fake_{row['source_image_id']}",
                    "file_path": str(path),
                    "source_dataset": "local_fake",
                    "label_real_fake": "fake",
                    "patient_id": str(row.get("source_patient_id", "")),
                    "knee_side": "unknown",
                    "view_type": "APPA_assumed",
                    "kl_grade": row.get("source_kl_grade", ""),
                    "local_split_group": "Local-Fake",
                    "generator_family": generator_family,
                    "parent_source_id": str(row["source_image_id"]),
                    "image_height": h,
                    "image_width": w,
                    "qc_status": "accepted",
                    "notes": "stylegan3_localgen",
                }
            )
            rec["generation_run_id"] = generation_run_id
            rec["network_pkl"] = network_pkl
            rec["accepted_attempt"] = row.get("accepted_attempt", "")
            rec["verifier_pred_kl"] = row.get("verifier_pred_kl", "")
            rec["verifier_confidence"] = row.get("verifier_confidence", "")
            rows.append(rec)

        df = pd.DataFrame(rows)
        for c in MANIFEST_COLUMNS:
            if c not in df.columns:
                df[c] = ""
        ordered = MANIFEST_COLUMNS + ["verifier_pred_kl", "verifier_confidence"]
        ordered = [c for c in ordered if c in df.columns] + [c for c in df.columns if c not in ordered]
        write_csv(out_path, df[ordered])
        return out_path

    def write_backend_instructions(self, prepared_data_path: Path) -> Path:
        report = self.project_root / "reports" / "reader_study" / "local_fake_generation_setup.md"
        ready, missing = self._backend_ready()
        txt = "# Local Fake Generation Backend Status\n\n"
        txt += f"- backend_ready: {ready}\n"
        if missing:
            txt += f"- missing config fields: {', '.join(missing)}\n"
        txt += f"- prepared_data_dir: `{prepared_data_path}`\n\n"
        txt += "## Expected command templates\n\n"
        txt += "- `generation.training.command_template`\n"
        txt += "- `generation.generate.command_template`\n\n"
        txt += "- Optional entrypoints for forks: `generation.training.train_entrypoint`, `generation.generate.generate_entrypoint`\n\n"
        txt += "Default train template (NVlabs stylegan3):\n"
        txt += f"`{DEFAULT_TRAIN_TEMPLATE}`\n\n"
        txt += "Default generate template (NVlabs stylegan3):\n"
        txt += f"`{DEFAULT_GENERATE_TEMPLATE}`\n"
        write_text(report, txt)
        return report
