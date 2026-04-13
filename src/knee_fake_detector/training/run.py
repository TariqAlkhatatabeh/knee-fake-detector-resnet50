from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

from knee_fake_detector.data.schema import MANIFEST_COLUMNS
from knee_fake_detector.generation.oai_fake_pools import OaiFakePoolStatus, ensure_oai_fake_pools
from knee_fake_detector.io_utils import ensure_dir, imread_color, imread_gray, read_csv, write_csv, write_text
from knee_fake_detector.models.resnet50 import build_resnet50, try_load_safetensors_weights
from knee_fake_detector.preprocess.run import _preprocess_primary, _save_processed
from knee_fake_detector.runtime import append_experiment_log, set_deterministic


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _resolve_run_tag() -> str:
    raw = str(os.environ.get("KFD_RUN_TAG", "")).strip()
    if not raw:
        return ""
    tag = re.sub(r"[^a-zA-Z0-9_\-]+", "_", raw)
    tag = tag.strip("._-")
    return tag


def _model_output_root(project_root: Path, run_tag: str) -> Path:
    if run_tag:
        return project_root / "outputs" / f"models_{run_tag}"
    return project_root / "outputs" / "models"


def _safe_float(v: Any, default: float) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _safe_int(v: Any, default: int) -> int:
    try:
        return int(v)
    except Exception:
        return int(default)


def _resolve_detector_preprocess_mode(cfg: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    pre = (cfg.get("train", {}).get("detector_preprocess", {}) or {}).copy()
    mode = str(pre.get("mode", "primary")).strip().lower() or "primary"
    if mode in {"roi", "roi_only", "knee_roi"}:
        roi = (pre.get("roi_only", {}) or {}).copy()
        path_col = str(roi.get("output_col", "processed_roi_path")).strip() or "processed_roi_path"
        return "roi_only", roi, path_col
    if mode in {"roi_freq_harmonized", "roi_freq", "roi_harmonized", "knee_roi_freq"}:
        harm = (pre.get("roi_freq_harmonized", {}) or {}).copy()
        roi = (harm.get("roi_only", {}) or {}).copy()
        if not roi:
            roi = (pre.get("roi_only", {}) or {}).copy()
        harm["roi_only"] = roi
        harm["roi_input_col"] = str(harm.get("roi_input_col", "processed_roi_path")).strip() or "processed_roi_path"
        path_col = str(harm.get("output_col", "processed_roi_freq_path")).strip() or "processed_roi_freq_path"
        return "roi_freq_harmonized", harm, path_col
    return "primary", {}, "processed_primary_path"


def _largest_connected_bbox(mask_u8: np.ndarray, min_area: int) -> tuple[int, int, int, int] | None:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    best = None
    best_area = -1
    for i in range(1, num):
        x, y, w, h, area = stats[i].tolist()
        if int(area) < int(min_area):
            continue
        if int(area) > best_area:
            best_area = int(area)
            best = (int(x), int(y), int(w), int(h))
    return best


def _roi_preprocess_primary(gray: np.ndarray, roi_cfg: dict[str, Any], out_size: int = 299) -> np.ndarray:
    x = gray.astype(np.float32)
    h0, w0 = x.shape
    if h0 < 8 or w0 < 8:
        y = cv2.resize(x, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
        y = (y - y.min()) / max(float(y.max() - y.min()), 1e-6)
        return np.stack([y, y, y], axis=-1)

    trim_frac = np.clip(_safe_float(roi_cfg.get("border_trim_frac", 0.08), 0.08), 0.0, 0.20)
    th_pct = np.clip(_safe_float(roi_cfg.get("threshold_percentile", 60.0), 60.0), 35.0, 90.0)
    th_off = np.clip(_safe_float(roi_cfg.get("threshold_offset", 0.0), 0.0), -0.2, 0.2)
    min_area_frac = np.clip(_safe_float(roi_cfg.get("min_component_area_frac", 0.01), 0.01), 0.001, 0.20)
    margin_frac = np.clip(_safe_float(roi_cfg.get("bbox_margin_frac", 0.10), 0.10), 0.0, 0.25)
    center_crop_frac = np.clip(_safe_float(roi_cfg.get("fallback_center_crop_frac", 0.78), 0.78), 0.50, 0.95)
    smooth_ksize = max(3, _safe_int(roi_cfg.get("smooth_kernel", 5), 5))
    if smooth_ksize % 2 == 0:
        smooth_ksize += 1

    ty = int(round(h0 * trim_frac))
    tx = int(round(w0 * trim_frac))
    y0 = ty
    y1 = h0 - ty
    x0 = tx
    x1 = w0 - tx
    if (y1 - y0) < max(8, int(h0 * 0.5)) or (x1 - x0) < max(8, int(w0 * 0.5)):
        y0, y1, x0, x1 = 0, h0, 0, w0
    work = x[y0:y1, x0:x1]

    lo, hi = np.percentile(work, [0.5, 99.5])
    if hi <= lo:
        norm = np.zeros_like(work, dtype=np.float32)
    else:
        norm = np.clip((work - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0).astype(np.float32)
    blur = cv2.GaussianBlur(norm, (smooth_ksize, smooth_ksize), 0)
    t = float(np.percentile(blur, th_pct) + th_off)
    t = float(np.clip(t, 0.05, 0.95))
    mask = (blur >= t).astype(np.uint8)
    k = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    min_area = int(max(32, round(mask.size * min_area_frac)))
    bbox = _largest_connected_bbox(mask, min_area=min_area)
    if bbox is None:
        ch = int(round(work.shape[0] * center_crop_frac))
        cw = int(round(work.shape[1] * center_crop_frac))
        cy = work.shape[0] // 2
        cx = work.shape[1] // 2
        by0 = max(0, cy - ch // 2)
        by1 = min(work.shape[0], by0 + ch)
        bx0 = max(0, cx - cw // 2)
        bx1 = min(work.shape[1], bx0 + cw)
        crop = work[by0:by1, bx0:bx1]
    else:
        bx, by, bw, bh = bbox
        pad_x = int(round(bw * margin_frac))
        pad_y = int(round(bh * margin_frac))
        bx0 = max(0, bx - pad_x)
        by0 = max(0, by - pad_y)
        bx1 = min(work.shape[1], bx + bw + pad_x)
        by1 = min(work.shape[0], by + bh + pad_y)
        crop = work[by0:by1, bx0:bx1]

    if crop.size == 0:
        crop = work
    ch, cw = crop.shape
    side = int(max(ch, cw))
    pad_top = (side - ch) // 2
    pad_bottom = side - ch - pad_top
    pad_left = (side - cw) // 2
    pad_right = side - cw - pad_left
    crop_sq = cv2.copyMakeBorder(
        crop,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_REPLICATE,
    )
    z = cv2.resize(crop_sq, (out_size, out_size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    lo2, hi2 = np.percentile(z, [0.5, 99.5])
    if hi2 <= lo2:
        z = np.zeros_like(z, dtype=np.float32)
    else:
        z = np.clip((z - lo2) / max(float(hi2 - lo2), 1e-6), 0.0, 1.0).astype(np.float32)
    return np.stack([z, z, z], axis=-1)


def _prepare_roi_paths(
    project_root: Path,
    rows: pd.DataFrame,
    roi_cfg: dict[str, Any],
    path_col: str,
) -> pd.DataFrame:
    if rows.empty:
        return rows.copy()
    out = rows.copy()
    if path_col not in out.columns:
        out[path_col] = ""
    for i, row in out.iterrows():
        p = str(row.get(path_col, "")).strip()
        if p and Path(p).exists():
            continue
        src = imread_gray(str(row.get("file_path", "")))
        if src is None:
            src_p = str(row.get("processed_primary_path", ""))
            src = imread_gray(src_p) if src_p else None
        if src is None:
            continue
        roi = _roi_preprocess_primary(src, roi_cfg, out_size=299)
        split_tag = str(row.get("public_split_group", "") or row.get("local_split_group", "") or "unsplit")
        dst = (
            project_root
            / "data"
            / "processed"
            / "roi_only"
            / str(row.get("source_dataset", "unknown"))
            / split_tag
            / f"{row['image_id']}.png"
        )
        _save_processed(roi, dst)
        out.at[i, path_col] = str(dst.resolve())
    return out


def _cv2_interp(name: str, default: int) -> int:
    lut = {
        "area": cv2.INTER_AREA,
        "linear": cv2.INTER_LINEAR,
        "nearest": cv2.INTER_NEAREST,
        "cubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    return int(lut.get(str(name).strip().lower(), default))


def _harmonize_roi_frequency(roi_img: np.ndarray, harm_cfg: dict[str, Any], out_size: int = 299) -> np.ndarray:
    if roi_img is None or roi_img.size == 0:
        z = np.zeros((out_size, out_size), dtype=np.float32)
        return np.stack([z, z, z], axis=-1)

    if roi_img.ndim == 3:
        g = roi_img[..., 0].astype(np.float32)
    else:
        g = roi_img.astype(np.float32)
    if g.max() > 1.5:
        g = g / 255.0
    g = np.clip(g, 0.0, 1.0).astype(np.float32)

    blur_sigma = float(np.clip(_safe_float(harm_cfg.get("gaussian_sigma", 0.8), 0.8), 0.0, 3.0))
    blur_ksize = max(3, _safe_int(harm_cfg.get("gaussian_kernel", 5), 5))
    if blur_ksize % 2 == 0:
        blur_ksize += 1
    if blur_sigma > 0.0:
        g = cv2.GaussianBlur(g, (blur_ksize, blur_ksize), blur_sigma)

    ratio = float(np.clip(_safe_float(harm_cfg.get("downsample_ratio", 0.75), 0.75), 0.25, 1.0))
    ds_h = max(32, int(round(out_size * ratio)))
    ds_w = max(32, int(round(out_size * ratio)))
    down_interp = _cv2_interp(str(harm_cfg.get("downsample_interp", "area")), cv2.INTER_AREA)
    up_interp = _cv2_interp(str(harm_cfg.get("upsample_interp", "linear")), cv2.INTER_LINEAR)
    g_ds = cv2.resize(g, (ds_w, ds_h), interpolation=down_interp).astype(np.float32)
    g_up = cv2.resize(g_ds, (out_size, out_size), interpolation=up_interp).astype(np.float32)

    jpeg_q = int(np.clip(_safe_int(harm_cfg.get("jpeg_quality", 85), 85), 40, 100))
    arr_u8 = np.clip(np.round(g_up * 255.0), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", arr_u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_q)])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
        if dec is not None and dec.size > 0:
            g_up = dec.astype(np.float32) / 255.0

    g_up = np.clip(g_up, 0.0, 1.0).astype(np.float32)
    return np.stack([g_up, g_up, g_up], axis=-1)


def _prepare_roi_freq_paths(
    project_root: Path,
    rows: pd.DataFrame,
    harm_cfg: dict[str, Any],
    path_col: str,
) -> pd.DataFrame:
    if rows.empty:
        return rows.copy()
    out = rows.copy()
    roi_cfg = (harm_cfg.get("roi_only", {}) or {}).copy()
    roi_col = str(harm_cfg.get("roi_input_col", "processed_roi_path")).strip() or "processed_roi_path"
    force_rebuild = bool(harm_cfg.get("force_rebuild", False))
    if roi_col not in out.columns:
        out[roi_col] = ""
    if path_col not in out.columns:
        out[path_col] = ""

    for i, row in out.iterrows():
        p = str(row.get(path_col, "")).strip()
        if (not force_rebuild) and p and Path(p).exists():
            continue

        roi_path = str(row.get(roi_col, "")).strip()
        roi_gray = imread_gray(roi_path) if roi_path else None
        if roi_gray is None:
            src = imread_gray(str(row.get("file_path", "")))
            if src is None:
                src_p = str(row.get("processed_primary_path", ""))
                src = imread_gray(src_p) if src_p else None
            if src is None:
                continue
            roi = _roi_preprocess_primary(src, roi_cfg, out_size=299)
        else:
            z = np.clip(roi_gray.astype(np.float32) / 255.0, 0.0, 1.0)
            roi = np.stack([z, z, z], axis=-1)

        y = _harmonize_roi_frequency(roi, harm_cfg, out_size=299)
        split_tag = str(row.get("public_split_group", "") or row.get("local_split_group", "") or "unsplit")
        dst = (
            project_root
            / "data"
            / "processed"
            / "roi_freq_harmonized"
            / str(row.get("source_dataset", "unknown"))
            / split_tag
            / f"{row['image_id']}.png"
        )
        _save_processed(y, dst)
        out.at[i, path_col] = str(dst.resolve())
    return out


def _audit_feat_from_path(path: str, mode: str) -> np.ndarray:
    img = imread_gray(path)
    if img is None:
        return np.zeros((64 * 64,), dtype=np.float32)
    x = cv2.resize(img, (299, 299), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    if mode == "corner_only":
        c = 64
        return np.concatenate([x[:c, :c].ravel(), x[:c, -c:].ravel(), x[-c:, :c].ravel(), x[-c:, -c:].ravel()]).astype(
            np.float32
        )
    if mode == "masked_center":
        y = x.copy()
        h, w = y.shape
        y[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)] = 0.0
        y = cv2.resize(y, (64, 64), interpolation=cv2.INTER_AREA)
        return y.ravel().astype(np.float32)
    if mode == "fft_only":
        z = cv2.resize(x, (64, 64), interpolation=cv2.INTER_AREA)
        f = np.fft.fft2(z)
        mag = np.log1p(np.abs(np.fft.fftshift(f)))
        return mag.ravel().astype(np.float32)
    if mode == "lowres64":
        z = cv2.resize(x, (64, 64), interpolation=cv2.INTER_AREA)
        return z.ravel().astype(np.float32)
    if mode == "border_only":
        y = np.zeros_like(x, dtype=np.float32)
        b = max(1, int(min(y.shape) * 0.10))
        y[:b, :] = x[:b, :]
        y[-b:, :] = x[-b:, :]
        y[:, :b] = x[:, :b]
        y[:, -b:] = x[:, -b:]
        y = cv2.resize(y, (64, 64), interpolation=cv2.INTER_AREA)
        return y.ravel().astype(np.float32)
    z = cv2.resize(x, (64, 64), interpolation=cv2.INTER_AREA)
    return z.ravel().astype(np.float32)


def _build_xy_for_trivial(df: pd.DataFrame, path_col: str, mode: str) -> tuple[np.ndarray, np.ndarray]:
    x_list = []
    y_list = []
    for _, row in df.iterrows():
        p = str(row.get(path_col, "")).strip()
        if not p:
            p = str(row.get("processed_primary_path", "")).strip() or str(row.get("file_path", ""))
        x_list.append(_audit_feat_from_path(p, mode))
        y_list.append(1 if str(row["label_real_fake"]).lower() == "fake" else 0)
    return np.asarray(x_list, dtype=np.float32), np.asarray(y_list, dtype=np.int64)


def _fit_eval_trivial_local(train_df: pd.DataFrame, val_df: pd.DataFrame, path_col: str, mode: str) -> float:
    if train_df.empty or val_df.empty:
        return float("nan")
    x_train, y_train = _build_xy_for_trivial(train_df, path_col=path_col, mode=mode)
    x_val, y_val = _build_xy_for_trivial(val_df, path_col=path_col, mode=mode)
    if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
        return float("nan")
    clf = LogisticRegression(max_iter=200, n_jobs=1)
    clf.fit(x_train, y_train)
    prob = clf.predict_proba(x_val)[:, 1]
    return float(roc_auc_score(y_val, prob))


class AddGaussianNoise:
    def __init__(self, p: float, std: float = 0.01) -> None:
        self.p = p
        self.std = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < self.p:
            x = x + torch.randn_like(x) * self.std
        return torch.clamp(x, 0.0, 1.0)


class HighFreqPhaseScramble:
    """Phase scramble only high-frequency components, preserving low-frequency anatomy."""

    def __init__(self, p: float = 0.5, low_freq_keep_radius: float = 0.12) -> None:
        self.p = float(np.clip(p, 0.0, 1.0))
        self.low_freq_keep_radius = float(np.clip(low_freq_keep_radius, 0.01, 0.45))

    def apply_once(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            return x
        c, h, w = x.shape
        if h < 16 or w < 16:
            return x
        fx = torch.fft.fftfreq(w, d=1.0, device=x.device)[None, :].repeat(h, 1)
        fy = torch.fft.fftfreq(h, d=1.0, device=x.device)[:, None].repeat(1, w)
        rr = torch.sqrt(fx * fx + fy * fy)
        high_mask = (rr > self.low_freq_keep_radius).to(dtype=x.dtype, device=x.device).unsqueeze(0)
        f = torch.fft.fft2(x, dim=(-2, -1))
        mag = torch.abs(f)
        phase = torch.angle(f)
        rand_phase = (torch.rand((c, h, w), device=x.device, dtype=x.dtype) * (2.0 * np.pi)) - np.pi
        new_phase = phase * (1.0 - high_mask) + rand_phase * high_mask
        f_new = mag * torch.exp(1j * new_phase)
        x_new = torch.fft.ifft2(f_new, dim=(-2, -1)).real
        return torch.clamp(x_new, 0.0, 1.0)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0 or torch.rand(1).item() >= self.p:
            return x
        return self.apply_once(x)


class RandomSquareCutout:
    def __init__(
        self,
        p_main: float = 0.5,
        main_frac_min: float = 0.08,
        main_frac_max: float = 0.18,
        p_second: float = 0.2,
        second_frac_min: float = 0.04,
        second_frac_max: float = 0.08,
        fill_mode: str = "mean",
    ) -> None:
        self.p_main = float(np.clip(p_main, 0.0, 1.0))
        self.main_frac_min = float(np.clip(main_frac_min, 0.01, 0.50))
        self.main_frac_max = float(np.clip(main_frac_max, self.main_frac_min, 0.60))
        self.p_second = float(np.clip(p_second, 0.0, 1.0))
        self.second_frac_min = float(np.clip(second_frac_min, 0.01, 0.30))
        self.second_frac_max = float(np.clip(second_frac_max, self.second_frac_min, 0.40))
        self.fill_mode = str(fill_mode).strip().lower() or "mean"

    def _fill_value(self, x: torch.Tensor) -> torch.Tensor:
        if self.fill_mode == "zero":
            return torch.zeros((x.shape[0], 1, 1), dtype=x.dtype, device=x.device)
        return x.mean(dim=(1, 2), keepdim=True)

    def _apply_one(self, x: torch.Tensor, frac_min: float, frac_max: float) -> torch.Tensor:
        _, h, w = x.shape
        side = int(round(float(torch.empty(1).uniform_(frac_min, frac_max).item()) * float(w)))
        side = int(np.clip(side, 1, min(h, w)))
        y0 = int(torch.randint(0, max(1, h - side + 1), (1,)).item())
        x0 = int(torch.randint(0, max(1, w - side + 1), (1,)).item())
        fill = self._fill_value(x)
        x[:, y0 : y0 + side, x0 : x0 + side] = fill
        return x

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            return x
        if torch.rand(1).item() >= self.p_main:
            return x
        x = self._apply_one(x, self.main_frac_min, self.main_frac_max)
        if torch.rand(1).item() < self.p_second:
            x = self._apply_one(x, self.second_frac_min, self.second_frac_max)
        return torch.clamp(x, 0.0, 1.0)


class OneOfDegradation:
    def __init__(
        self,
        p: float = 0.4,
        blur_sigma_min: float = 0.2,
        blur_sigma_max: float = 1.0,
        jpeg_q_min: int = 50,
        jpeg_q_max: int = 100,
        downsample_min: float = 0.65,
        downsample_max: float = 0.95,
        noise_std_min: float = 0.003,
        noise_std_max: float = 0.01,
    ) -> None:
        self.p = float(np.clip(p, 0.0, 1.0))
        self.blur_sigma_min = float(blur_sigma_min)
        self.blur_sigma_max = float(max(blur_sigma_max, blur_sigma_min))
        self.jpeg_q_min = int(np.clip(jpeg_q_min, 10, 100))
        self.jpeg_q_max = int(np.clip(max(jpeg_q_max, jpeg_q_min), 10, 100))
        self.downsample_min = float(np.clip(downsample_min, 0.10, 1.0))
        self.downsample_max = float(np.clip(max(downsample_max, downsample_min), 0.10, 1.0))
        self.noise_std_min = float(np.clip(noise_std_min, 1e-5, 0.2))
        self.noise_std_max = float(np.clip(max(noise_std_max, noise_std_min), 1e-5, 0.2))

    def _to_arr(self, img: Image.Image) -> np.ndarray:
        x = np.asarray(img).astype(np.float32) / 255.0
        if x.ndim == 2:
            x = np.stack([x, x, x], axis=-1)
        return np.clip(x, 0.0, 1.0)

    def _to_pil(self, arr: np.ndarray) -> Image.Image:
        y = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(y)

    def _gaussian_blur(self, arr: np.ndarray) -> np.ndarray:
        sigma = float(torch.empty(1).uniform_(self.blur_sigma_min, self.blur_sigma_max).item())
        k = int(2 * round(3.0 * sigma) + 1)
        k = max(3, k if (k % 2 == 1) else k + 1)
        out = cv2.GaussianBlur(arr, (k, k), sigmaX=sigma, sigmaY=sigma)
        return np.clip(out.astype(np.float32), 0.0, 1.0)

    def _jpeg(self, arr: np.ndarray) -> np.ndarray:
        q = int(torch.randint(self.jpeg_q_min, self.jpeg_q_max + 1, (1,)).item())
        bgr = cv2.cvtColor(np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return arr
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if dec is None:
            return arr
        out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.clip(out, 0.0, 1.0)

    def _downup(self, arr: np.ndarray) -> np.ndarray:
        h, w = arr.shape[:2]
        scale = float(torch.empty(1).uniform_(self.downsample_min, self.downsample_max).item())
        nh = max(8, int(round(h * scale)))
        nw = max(8, int(round(w * scale)))
        z = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(out.astype(np.float32), 0.0, 1.0)

    def _noise(self, arr: np.ndarray) -> np.ndarray:
        std = float(torch.empty(1).uniform_(self.noise_std_min, self.noise_std_max).item())
        n = torch.randn(arr.shape, dtype=torch.float32).numpy() * std
        out = arr + n
        return np.clip(out.astype(np.float32), 0.0, 1.0)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.p <= 0.0 or torch.rand(1).item() >= self.p:
            return img
        arr = self._to_arr(img)
        op = int(torch.randint(0, 4, (1,)).item())
        if op == 0:
            arr = self._gaussian_blur(arr)
        elif op == 1:
            arr = self._jpeg(arr)
        elif op == 2:
            arr = self._downup(arr)
        else:
            arr = self._noise(arr)
        return self._to_pil(arr)


class HighFreqCoefficientMask:
    def __init__(
        self,
        p: float = 0.3,
        low_freq_keep_radius: float = 0.12,
        suppress_frac_min: float = 0.10,
        suppress_frac_max: float = 0.20,
    ) -> None:
        self.p = float(np.clip(p, 0.0, 1.0))
        self.low_freq_keep_radius = float(np.clip(low_freq_keep_radius, 0.01, 0.45))
        self.suppress_frac_min = float(np.clip(suppress_frac_min, 0.01, 0.90))
        self.suppress_frac_max = float(np.clip(max(suppress_frac_max, suppress_frac_min), 0.01, 0.90))

    def apply_once(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            return x
        c, h, w = x.shape
        if h < 16 or w < 16:
            return x
        fy = torch.fft.fftfreq(h, d=1.0, device=x.device)[:, None].repeat(1, w)
        fx = torch.fft.fftfreq(w, d=1.0, device=x.device)[None, :].repeat(h, 1)
        rr = torch.sqrt(fx * fx + fy * fy)
        high_mask = rr > self.low_freq_keep_radius
        idx = torch.nonzero(high_mask, as_tuple=False)
        if idx.shape[0] < 2:
            return x
        suppress_frac = float(torch.empty(1).uniform_(self.suppress_frac_min, self.suppress_frac_max).item())
        k = int(max(1, round(float(idx.shape[0]) * suppress_frac * 0.5)))
        perm = torch.randperm(idx.shape[0], device=x.device)[:k]
        sel = idx[perm]
        yi = sel[:, 0]
        xi = sel[:, 1]
        yi_m = (h - yi) % h
        xi_m = (w - xi) % w
        mask = torch.ones((h, w), dtype=x.dtype, device=x.device)
        mask[yi, xi] = 0.0
        mask[yi_m, xi_m] = 0.0
        out_channels: list[torch.Tensor] = []
        for ch in range(c):
            f = torch.fft.fft2(x[ch], dim=(-2, -1))
            f = f * mask
            ch_out = torch.fft.ifft2(f, dim=(-2, -1)).real
            out_channels.append(ch_out)
        out = torch.stack(out_channels, dim=0)
        return torch.clamp(out, 0.0, 1.0)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0 or torch.rand(1).item() >= self.p:
            return x
        return self.apply_once(x)


class HybridFrequencyRegularizer:
    """Epoch-aware hybrid frequency regularization used by ablation run 3."""

    def __init__(
        self,
        phase_aug: HighFreqPhaseScramble,
        mask_aug: HighFreqCoefficientMask,
        warmup_no_aug_epochs: int = 5,
        ramp_end_epoch: int = 15,
        p_none_target: float = 0.40,
        p_phase_target: float = 0.30,
        p_mask_target: float = 0.30,
    ) -> None:
        self.phase_aug = phase_aug
        self.mask_aug = mask_aug
        self.warmup_no_aug_epochs = int(max(0, warmup_no_aug_epochs))
        self.ramp_end_epoch = int(max(self.warmup_no_aug_epochs + 1, ramp_end_epoch))
        self.p_none_target = float(np.clip(p_none_target, 0.0, 1.0))
        self.p_phase_target = float(np.clip(p_phase_target, 0.0, 1.0))
        self.p_mask_target = float(np.clip(p_mask_target, 0.0, 1.0))
        s = self.p_none_target + self.p_phase_target + self.p_mask_target
        if s <= 0:
            self.p_none_target, self.p_phase_target, self.p_mask_target = 1.0, 0.0, 0.0
        elif abs(s - 1.0) > 1e-8:
            self.p_none_target /= s
            self.p_phase_target /= s
            self.p_mask_target /= s
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(max(1, epoch))

    def _probs(self) -> tuple[float, float, float]:
        e = int(self.epoch)
        if e <= self.warmup_no_aug_epochs:
            return 1.0, 0.0, 0.0
        if e <= self.ramp_end_epoch:
            r = float(e - self.warmup_no_aug_epochs) / float(self.ramp_end_epoch - self.warmup_no_aug_epochs)
            p_phase = self.p_phase_target * r
            p_mask = self.p_mask_target * r
            p_none = max(0.0, 1.0 - p_phase - p_mask)
            return p_none, p_phase, p_mask
        return self.p_none_target, self.p_phase_target, self.p_mask_target

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        _, p_phase, p_mask = self._probs()
        u = float(torch.rand(1).item())
        if u < p_phase:
            return self.phase_aug.apply_once(x)
        if u < (p_phase + p_mask):
            return self.mask_aug.apply_once(x)
        return x


def _synthesize_pseudo_fake_from_real(
    rgb_u8: np.ndarray,
    patch_area_min: float = 0.08,
    patch_area_max: float = 0.20,
    alpha_min: float = 0.60,
    alpha_max: float = 0.90,
    sharpen_prob: float = 0.50,
) -> np.ndarray:
    if rgb_u8 is None or rgb_u8.size == 0:
        return np.zeros((299, 299, 3), dtype=np.uint8)
    img = rgb_u8.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    if h < 24 or w < 24:
        return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    area_frac = float(torch.empty(1).uniform_(patch_area_min, patch_area_max).item())
    aspect = float(torch.empty(1).uniform_(0.75, 1.33).item())
    patch_area = max(16, int(round(float(h * w) * area_frac)))
    ph = int(max(12, min(h, round(np.sqrt(patch_area / max(aspect, 1e-6))))))
    pw = int(max(12, min(w, round(ph * aspect))))
    y0 = int(torch.randint(0, max(1, h - ph + 1), (1,)).item())
    x0 = int(torch.randint(0, max(1, w - pw + 1), (1,)).item())
    patch = img[y0 : y0 + ph, x0 : x0 + pw].copy()
    factor = 2 if float(torch.rand(1).item()) < 0.5 else 4
    dh = max(4, ph // factor)
    dw = max(4, pw // factor)
    patch_small = cv2.resize(patch, (dw, dh), interpolation=cv2.INTER_AREA)
    patch_up = cv2.resize(patch_small, (pw, ph), interpolation=cv2.INTER_CUBIC)
    if float(torch.rand(1).item()) < float(np.clip(sharpen_prob, 0.0, 1.0)):
        kernel = np.asarray([[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]], dtype=np.float32)
        patch_up = cv2.filter2D(patch_up, -1, kernel)
    patch_up = np.clip(patch_up, 0.0, 1.0)
    m = np.zeros((ph, pw), dtype=np.float32)
    if float(torch.rand(1).item()) < 0.5:
        cy, cx = ph // 2, pw // 2
        ay = max(2, int(round(ph * float(torch.empty(1).uniform_(0.30, 0.48).item()))))
        ax = max(2, int(round(pw * float(torch.empty(1).uniform_(0.30, 0.48).item()))))
        cv2.ellipse(m, (cx, cy), (ax, ay), 0.0, 0.0, 360.0, 1.0, thickness=-1)
    else:
        margin = int(round(min(ph, pw) * float(torch.empty(1).uniform_(0.06, 0.18).item())))
        y1 = max(margin + 1, ph - margin)
        x1 = max(margin + 1, pw - margin)
        m[margin:y1, margin:x1] = 1.0
    sigma = max(1.0, min(ph, pw) * 0.08)
    k = int(2 * round(3.0 * sigma) + 1)
    k = max(3, k if (k % 2 == 1) else k + 1)
    m = cv2.GaussianBlur(m, (k, k), sigmaX=sigma, sigmaY=sigma)
    alpha = float(torch.empty(1).uniform_(alpha_min, alpha_max).item())
    m = np.clip(m * alpha, 0.0, 1.0)[..., None]
    out = img.copy()
    out[y0 : y0 + ph, x0 : x0 + pw] = (1.0 - m) * out[y0 : y0 + ph, x0 : x0 + pw] + m * patch_up
    out = np.clip(out, 0.0, 1.0)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


class TrainAugmentPipeline:
    def __init__(self, train_cfg: dict[str, Any]) -> None:
        aug = train_cfg.get("augment", {}) or {}
        self.to_pil = transforms.ToPILImage()
        self.to_tensor = transforms.ToTensor()
        self.affine = transforms.RandomAffine(
            degrees=float(aug["rotation_deg"]),
            translate=(float(aug["translate_pct"]), float(aug["translate_pct"])),
            scale=(float(aug["scale_min"]), float(aug["scale_max"])),
        )
        self.color = transforms.ColorJitter(
            brightness=float(aug["brightness_contrast_pct"]),
            contrast=float(aug["brightness_contrast_pct"]),
        )
        self.normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.noise = AddGaussianNoise(p=float(aug["gaussian_noise_prob"]), std=0.01)

        crop_cfg = aug.get("cutout_crop", {}) or {}
        self.crop_enabled = bool(crop_cfg.get("enabled", False))
        crop_scale = crop_cfg.get("crop_scale", [0.90, 1.00]) or [0.90, 1.00]
        crop_ratio = crop_cfg.get("crop_ratio", [0.97, 1.03]) or [0.97, 1.03]
        self.crop_p = float(np.clip(crop_cfg.get("crop_prob", 0.50), 0.0, 1.0))
        self.crop = transforms.RandomResizedCrop(
            size=(299, 299),
            scale=(float(crop_scale[0]), float(crop_scale[1])),
            ratio=(float(crop_ratio[0]), float(crop_ratio[1])),
            antialias=True,
        )
        self.cutout = RandomSquareCutout(
            p_main=float(crop_cfg.get("cutout_prob", 0.50)),
            main_frac_min=float(crop_cfg.get("cutout_main_frac_min", 0.08)),
            main_frac_max=float(crop_cfg.get("cutout_main_frac_max", 0.18)),
            p_second=float(crop_cfg.get("cutout_second_prob", 0.20)),
            second_frac_min=float(crop_cfg.get("cutout_second_frac_min", 0.04)),
            second_frac_max=float(crop_cfg.get("cutout_second_frac_max", 0.08)),
            fill_mode=str(crop_cfg.get("cutout_fill_mode", "mean")),
        )
        self.cutout_enabled = bool(crop_cfg.get("enabled", False))

        deg_cfg = aug.get("degradation_oneof", {}) or {}
        self.deg_enabled = bool(deg_cfg.get("enabled", False))
        self.degradation = OneOfDegradation(
            p=float(deg_cfg.get("p", 0.40)),
            blur_sigma_min=float(deg_cfg.get("blur_sigma_min", 0.2)),
            blur_sigma_max=float(deg_cfg.get("blur_sigma_max", 1.0)),
            jpeg_q_min=int(deg_cfg.get("jpeg_q_min", 50)),
            jpeg_q_max=int(deg_cfg.get("jpeg_q_max", 100)),
            downsample_min=float(deg_cfg.get("downsample_min", 0.65)),
            downsample_max=float(deg_cfg.get("downsample_max", 0.95)),
            noise_std_min=float(deg_cfg.get("noise_std_min", 0.003)),
            noise_std_max=float(deg_cfg.get("noise_std_max", 0.01)),
        )

        phase_cfg = aug.get("phase_scramble", {}) or {}
        self.phase = HighFreqPhaseScramble(
            p=float(phase_cfg.get("p", 0.0)),
            low_freq_keep_radius=float(phase_cfg.get("low_freq_keep_radius", 0.12)),
        )
        self.phase_enabled = bool(phase_cfg.get("enabled", False))

        freq_h_cfg = aug.get("frequency_hybrid", {}) or {}
        self.freq_h_enabled = bool(freq_h_cfg.get("enabled", False))
        self.hybrid = HybridFrequencyRegularizer(
            phase_aug=HighFreqPhaseScramble(
                p=float(freq_h_cfg.get("p_phase_target", 0.30)),
                low_freq_keep_radius=float(freq_h_cfg.get("low_freq_keep_radius", 0.12)),
            ),
            mask_aug=HighFreqCoefficientMask(
                p=float(freq_h_cfg.get("p_mask_target", 0.30)),
                low_freq_keep_radius=float(freq_h_cfg.get("low_freq_keep_radius", 0.12)),
                suppress_frac_min=float(freq_h_cfg.get("mask_suppress_frac_min", 0.10)),
                suppress_frac_max=float(freq_h_cfg.get("mask_suppress_frac_max", 0.20)),
            ),
            warmup_no_aug_epochs=int(freq_h_cfg.get("warmup_no_aug_epochs", 5)),
            ramp_end_epoch=int(freq_h_cfg.get("ramp_end_epoch", 15)),
            p_none_target=float(freq_h_cfg.get("p_none_target", 0.40)),
            p_phase_target=float(freq_h_cfg.get("p_phase_target", 0.30)),
            p_mask_target=float(freq_h_cfg.get("p_mask_target", 0.30)),
        )

    def set_epoch(self, epoch: int) -> None:
        self.hybrid.set_epoch(epoch)

    def __call__(self, img: np.ndarray | Image.Image) -> torch.Tensor:
        pil = self.to_pil(img) if not isinstance(img, Image.Image) else img
        if self.crop_enabled and (torch.rand(1).item() < self.crop_p):
            pil = self.crop(pil)
        if self.deg_enabled:
            pil = self.degradation(pil)
        pil = self.affine(pil)
        pil = self.color(pil)
        x = self.to_tensor(pil)
        if self.freq_h_enabled:
            x = self.hybrid(x)
        elif self.phase_enabled:
            x = self.phase(x)
        if self.cutout_enabled:
            x = self.cutout(x)
        x = self.noise(x)
        x = self.normalize(x)
        return x


class ManifestImageDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        transform: Any,
        path_col: str = "processed_primary_path",
        is_train: bool = False,
        pseudo_fake_cfg: dict[str, Any] | None = None,
        real_pool_paths: list[str] | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.transform = transform
        self.path_col = str(path_col)
        self.is_train = bool(is_train)
        self.pseudo_fake_cfg = (pseudo_fake_cfg or {}).copy()
        self.pseudo_enabled = bool(self.pseudo_fake_cfg.get("enabled", False)) and self.is_train
        self.pseudo_prob = float(np.clip(self.pseudo_fake_cfg.get("replace_prob_on_fake", 0.25), 0.0, 1.0))
        self.real_pool_paths = [str(p) for p in (real_pool_paths or []) if str(p).strip()]
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(max(1, epoch))
        if hasattr(self.transform, "set_epoch"):
            self.transform.set_epoch(self.epoch)

    def __len__(self) -> int:
        return len(self.df)

    def _read_rgb(self, path: str) -> np.ndarray:
        img = imread_color(path)
        if img is None:
            return np.zeros((299, 299, 3), dtype=np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _resolve_row_path(self, row: pd.Series) -> str:
        path = str(row.get(self.path_col, ""))
        if not path:
            path = str(row.get("processed_primary_path", ""))
        return path

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        label = str(row["label_real_fake"]).lower()
        y = 1.0 if label == "fake" else 0.0

        use_pseudo = (
            self.pseudo_enabled
            and (label == "fake")
            and (len(self.real_pool_paths) > 0)
            and (torch.rand(1).item() < self.pseudo_prob)
        )
        if use_pseudo:
            ridx = int(torch.randint(0, len(self.real_pool_paths), (1,)).item())
            real_path = self.real_pool_paths[ridx]
            real_img = self._read_rgb(real_path)
            img = _synthesize_pseudo_fake_from_real(
                real_img,
                patch_area_min=float(self.pseudo_fake_cfg.get("patch_area_min", 0.08)),
                patch_area_max=float(self.pseudo_fake_cfg.get("patch_area_max", 0.20)),
                alpha_min=float(self.pseudo_fake_cfg.get("alpha_min", 0.60)),
                alpha_max=float(self.pseudo_fake_cfg.get("alpha_max", 0.90)),
                sharpen_prob=float(self.pseudo_fake_cfg.get("sharpen_prob", 0.50)),
            )
            y = 1.0
        else:
            path = self._resolve_row_path(row)
            img = self._read_rgb(path)

        x = self.transform(img)
        return x, torch.tensor([y], dtype=torch.float32)


def _build_transforms(train_cfg: dict[str, Any], is_train: bool) -> Any:
    if is_train:
        return TrainAugmentPipeline(train_cfg)
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _build_loader(df: pd.DataFrame, cfg: dict[str, Any], train: bool, path_col: str = "processed_primary_path") -> DataLoader:
    aug = cfg.get("augment", {}) or {}
    pseudo_cfg = (aug.get("pseudo_fake", {}) or {}) if train else {}
    real_pool_paths: list[str] = []
    if train and bool(pseudo_cfg.get("enabled", False)):
        real_df = df[df["label_real_fake"].astype(str).str.lower() == "real"].copy()
        for _, r in real_df.iterrows():
            p = str(r.get(path_col, "")).strip() or str(r.get("processed_primary_path", "")).strip()
            if p:
                real_pool_paths.append(p)
    ds = ManifestImageDataset(
        df,
        _build_transforms(cfg, is_train=train),
        path_col=path_col,
        is_train=train,
        pseudo_fake_cfg=pseudo_cfg,
        real_pool_paths=real_pool_paths,
    )
    batch_size = int(cfg["train"]["batch_size"])
    num_workers = int(cfg["train"].get("num_workers", 4))
    if train and bool(cfg["train"].get("balanced_sampling", True)):
        y = np.array([1 if str(v).lower() == "fake" else 0 for v in df["label_real_fake"].tolist()], dtype=np.int64)
        class_counts = np.bincount(y, minlength=2)
        class_counts = np.where(class_counts == 0, 1, class_counts)
        weights = np.array([1.0 / class_counts[v] for v in y], dtype=np.float32)
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=num_workers, pin_memory=True)


def _auc_safe(y_true: np.ndarray, prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, prob))
    except Exception:
        return float("nan")


@dataclass
class TrainResult:
    seed: int
    best_val_auc: float
    best_epoch: int
    checkpoint: Path
    curve_path: Path
    history: pd.DataFrame


def _predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs: list[float] = []
    labels: list[int] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x).squeeze(1)
            p = torch.sigmoid(logits).detach().cpu().numpy()
            probs.extend(p.tolist())
            labels.extend(y.squeeze(1).cpu().numpy().astype(int).tolist())
    return np.asarray(labels), np.asarray(probs, dtype=np.float32)


def _predict_probs_and_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    desc: str = "val",
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probs: list[float] = []
    labels: list[int] = []
    losses: list[float] = []
    with torch.no_grad():
        pbar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).squeeze(1)
            logits = model(x).squeeze(1)
            loss = criterion(logits, y)
            p = torch.sigmoid(logits).detach().cpu().numpy()
            probs.extend(p.tolist())
            labels.extend(y.detach().cpu().numpy().astype(int).tolist())
            losses.append(float(loss.detach().cpu().item()))
            if losses:
                pbar.set_postfix({"loss": f"{losses[-1]:.4f}"})
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    return np.asarray(labels, dtype=np.int64), np.asarray(probs, dtype=np.float32), mean_loss


def _per_class_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(prob, dtype=np.float32)
    pred = (p >= float(threshold)).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    n = int(len(y))
    acc = float((tp + tn) / max(n, 1))
    fake_recall = float(tp / max(tp + fn, 1))  # sensitivity
    real_recall = float(tn / max(tn + fp, 1))  # specificity
    fake_precision = float(tp / max(tp + fp, 1))
    real_precision = float(tn / max(tn + fn, 1))
    fake_f1 = float(2 * fake_precision * fake_recall / max(fake_precision + fake_recall, 1e-12))
    real_f1 = float(2 * real_precision * real_recall / max(real_precision + real_recall, 1e-12))
    return {
        "val_accuracy": acc,
        "val_real_recall_specificity": real_recall,
        "val_fake_recall_sensitivity": fake_recall,
        "val_real_precision": real_precision,
        "val_fake_precision": fake_precision,
        "val_real_f1": real_f1,
        "val_fake_f1": fake_f1,
        "val_tn": tn,
        "val_fp": fp,
        "val_fn": fn,
        "val_tp": tp,
        "val_n_real": int(np.sum(y == 0)),
        "val_n_fake": int(np.sum(y == 1)),
    }


def _write_training_curves(history: pd.DataFrame, out_path: Path) -> None:
    if history.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    x = history["epoch"].to_numpy()
    axes[0].plot(x, history["train_loss"], label="train_loss", linewidth=1.8)
    if "val_loss" in history.columns:
        axes[0].plot(x, history["val_loss"], label="val_loss", linewidth=1.8)
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curves")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")

    if "val_auc" in history.columns:
        axes[1].plot(x, history["val_auc"], label="val_auc", linewidth=1.8)
    if "val_real_recall_specificity" in history.columns:
        axes[1].plot(x, history["val_real_recall_specificity"], label="val_real_specificity", linewidth=1.5)
    if "val_fake_recall_sensitivity" in history.columns:
        axes[1].plot(x, history["val_fake_recall_sensitivity"], label="val_fake_sensitivity", linewidth=1.5)
    axes[1].set_ylabel("Metric")
    axes[1].set_xlabel("Epoch")
    axes[1].set_title("Validation Metrics")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best")

    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _train_one_seed(
    project_root: Path,
    model_root: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: dict[str, Any],
    train_schedule: dict[str, Any],
    seed: int,
    path_col: str = "processed_primary_path",
) -> TrainResult:
    set_deterministic(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = Path(cfg["paths"]["resnet50_weights_path"])
    prefer_pretrained = bool(cfg["train"]["model"].get("pretrained", True))
    use_timm_pretrained = bool(prefer_pretrained and (not weights_path.exists()))
    model = build_resnet50(pretrained=use_timm_pretrained)
    loaded_local = try_load_safetensors_weights(model, weights_path)

    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["train"]["lr"]),
        weight_decay=float(cfg["train"]["train"]["weight_decay"]),
    )
    scheduler_name = str(cfg["train"]["train"]["scheduler"]).lower()
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(cfg["train"]["train"]["max_epochs"]))
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=4)

    train_loader = _build_loader(train_df, cfg["train"], train=True, path_col=path_col)
    val_loader = _build_loader(val_df, cfg["train"], train=False, path_col=path_col)

    amp = bool(cfg["train"]["train"].get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    max_epochs = int(train_schedule["max_epochs"])
    patience = int(train_schedule["early_stopping_patience"])
    best_auc = -np.inf
    best_val_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history_rows = []
    jsonl_lines: list[str] = []

    out_dir = model_root / f"seed_{seed}"
    ensure_dir(out_dir)
    ckpt = out_dir / "best.pt"
    txt_log_path = out_dir / "training_log.txt"
    curve_path = out_dir / "training_curves.png"

    for epoch in range(1, max_epochs + 1):
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)
        model.train()
        epoch_losses = []
        train_pbar = tqdm(
            train_loader,
            desc=f"seed={seed} epoch={epoch}/{max_epochs} train",
            leave=True,
            dynamic_ncols=True,
            unit="batch",
        )
        for x, y in train_pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).squeeze(1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x).squeeze(1)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_val = float(loss.detach().cpu().item())
            epoch_losses.append(loss_val)
            train_pbar.set_postfix({"loss": f"{loss_val:.4f}"})

        y_val, p_val, val_loss = _predict_probs_and_loss(
            model,
            val_loader,
            device,
            criterion=criterion,
            desc=f"seed={seed} epoch={epoch}/{max_epochs} val",
        )
        val_auc = _auc_safe(y_val, p_val)
        train_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        class_metrics = _per_class_metrics(y_val, p_val, threshold=0.5)

        if scheduler_name == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_auc if np.isfinite(val_auc) else 0.0)

        row = {
            "seed": seed,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auc": val_auc,
            "lr": float(opt.param_groups[0]["lr"]),
            "loaded_local_safetensors": loaded_local,
            **class_metrics,
        }
        history_rows.append(row)
        jsonl_lines.append(json.dumps(row, ensure_ascii=False))

        tqdm.write(
            f"[seed={seed}] epoch={epoch}/{max_epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_auc={val_auc:.4f} "
            f"val_real_spec={class_metrics['val_real_recall_specificity']:.4f} "
            f"val_fake_sens={class_metrics['val_fake_recall_sensitivity']:.4f} "
            f"val_acc={class_metrics['val_accuracy']:.4f} lr={row['lr']:.6g}"
        )

        auc_eps = 1e-12
        loss_eps = 1e-12
        improved_auc = np.isfinite(val_auc) and (val_auc > (best_auc + auc_eps))
        tied_auc_better_loss = (
            np.isfinite(val_auc)
            and np.isfinite(best_auc)
            and (abs(float(val_auc - best_auc)) <= auc_eps)
            and np.isfinite(val_loss)
            and (val_loss < (best_val_loss - loss_eps))
        )
        if improved_auc or tied_auc_better_loss:
            best_auc = val_auc
            if np.isfinite(val_loss):
                best_val_loss = float(val_loss)
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "seed": seed,
                    "val_auc": val_auc,
                    "val_loss": float(val_loss),
                },
                ckpt,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                tqdm.write(
                    f"[seed={seed}] early stopping at epoch={epoch} "
                    f"(best_epoch={best_epoch}, best_val_auc={best_auc:.4f}, best_val_loss={best_val_loss:.6g})"
                )
                break

    hist = pd.DataFrame(history_rows)
    write_csv(out_dir / "history.csv", hist)
    (out_dir / "history.jsonl").write_text("\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""), encoding="utf-8")

    log_lines = []
    log_lines.append(f"seed: {seed}")
    log_lines.append(f"device: {device.type}")
    log_lines.append(f"use_timm_pretrained: {use_timm_pretrained}")
    log_lines.append(f"local_weights_path: {weights_path}")
    log_lines.append(f"loaded_local_safetensors: {loaded_local}")
    log_lines.append(f"best_epoch: {best_epoch}")
    log_lines.append(f"best_val_auc: {best_auc}")
    log_lines.append(f"best_val_loss: {best_val_loss}")
    log_lines.append("")
    for r in history_rows:
        log_lines.append(
            "epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f} val_auc={val_auc:.6f} "
            "val_real_spec={val_real_recall_specificity:.6f} val_fake_sens={val_fake_recall_sensitivity:.6f} "
            "val_real_prec={val_real_precision:.6f} val_fake_prec={val_fake_precision:.6f} lr={lr:.8f}".format(**r)
        )
    txt_log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    _write_training_curves(hist, curve_path)
    return TrainResult(
        seed=seed,
        best_val_auc=float(best_auc),
        best_epoch=int(best_epoch),
        checkpoint=ckpt,
        curve_path=curve_path,
        history=hist,
    )


def _with_manifest_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in MANIFEST_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    return out


def _process_rows_for_detector(
    project_root: Path,
    rows: pd.DataFrame,
    cfg: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    if rows.empty:
        return rows.copy()
    out = rows.copy()
    if "processed_primary_path" not in out.columns:
        out["processed_primary_path"] = ""
    if "processed_sensitivity_path" not in out.columns:
        out["processed_sensitivity_path"] = ""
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


def _ensure_source_rows_in_processed_manifest(
    project_root: Path,
    cfg: dict[str, dict[str, Any]],
    all_processed: pd.DataFrame,
    source_manifest_path: Path,
    source_dataset: str,
) -> tuple[pd.DataFrame, int]:
    if not source_manifest_path.exists():
        return all_processed, 0
    src = read_csv(source_manifest_path)
    src = _with_manifest_columns(src)
    src = src[src["source_dataset"].astype(str) == source_dataset].copy()
    if src.empty:
        return all_processed, 0

    cur = all_processed.copy()
    if "processed_primary_path" not in cur.columns:
        cur["processed_primary_path"] = ""
    key_cols = ["source_dataset", "image_id"]
    cur_keys = set(zip(cur["source_dataset"].astype(str), cur["image_id"].astype(str)))
    missing = src[
        ~src.apply(lambda r: (str(r["source_dataset"]), str(r["image_id"])) in cur_keys, axis=1)
    ].copy()
    if missing.empty:
        # Also fix missing processed path rows if present but unprocessed.
        fix = cur[
            (cur["source_dataset"].astype(str) == source_dataset)
            & (cur["processed_primary_path"].astype(str).str.strip() == "")
        ].copy()
        if fix.empty:
            return cur, 0
        fixed = _process_rows_for_detector(project_root, fix, cfg)
        cur = cur.merge(
            fixed[["source_dataset", "image_id", "processed_primary_path"]],
            on=["source_dataset", "image_id"],
            how="left",
            suffixes=("", "_new"),
        )
        cur["processed_primary_path"] = np.where(
            cur["processed_primary_path"].astype(str).str.strip() == "",
            cur["processed_primary_path_new"].astype(str),
            cur["processed_primary_path"],
        )
        cur = cur.drop(columns=["processed_primary_path_new"])
        return cur, 0

    missing = _process_rows_for_detector(project_root, missing, cfg)
    merged = pd.concat([cur, missing], ignore_index=True)
    return merged, int(len(missing))


def _load_detector_dev_sources(cfg: dict[str, dict[str, Any]]) -> tuple[str, str, str]:
    dev = (cfg.get("train", {}).get("development_data", {}) or {})
    real_source = str(dev.get("real_source", "oai_public"))
    fake_source = str(dev.get("fake_source", "oai_fake"))
    fallback_fake = str(dev.get("fallback_fake_source", fake_source))
    return real_source, fake_source, fallback_fake


def _resolve_training_schedule(cfg: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tr_root = cfg.get("train", {})
    tr_cfg = (tr_root.get("train", {}) or {}).copy()
    schedules = tr_root.get("schedules", {}) or {}
    active = str(tr_root.get("active_schedule", "")).strip()

    env_schedule = str(os.environ.get("KFD_TRAIN_SCHEDULE", "")).strip()
    if env_schedule:
        active = env_schedule

    if active and active in schedules:
        sch = schedules.get(active, {}) or {}
        if "max_epochs" in sch:
            tr_cfg["max_epochs"] = int(sch["max_epochs"])
        if "early_stopping_patience" in sch:
            tr_cfg["early_stopping_patience"] = int(sch["early_stopping_patience"])

    env_max_epochs = os.environ.get("KFD_MAX_EPOCHS", "").strip()
    env_patience = os.environ.get("KFD_EARLY_STOP_PATIENCE", "").strip()
    if env_max_epochs:
        tr_cfg["max_epochs"] = int(env_max_epochs)
    if env_patience:
        tr_cfg["early_stopping_patience"] = int(env_patience)

    return {
        "active_schedule": active if active else "",
        "max_epochs": int(tr_cfg["max_epochs"]),
        "early_stopping_patience": int(tr_cfg["early_stopping_patience"]),
    }


def _resolve_training_seeds(cfg: dict[str, dict[str, Any]]) -> list[int]:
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


def _safe_group_split(
    group_ids: list[str],
    labels: list[int],
    val_fraction: float,
    seed: int,
) -> tuple[set[str], set[str]]:
    ids = [str(x) for x in group_ids]
    if len(ids) < 2:
        return set(ids), set()
    frac = float(np.clip(val_fraction, 0.0, 0.49))
    if frac <= 0.0:
        return set(ids), set()
    strat = labels
    vc = pd.Series(labels).value_counts()
    if (vc < 2).any():
        strat = None
    try:
        tr, va = train_test_split(ids, test_size=frac, random_state=seed, stratify=strat)
    except Exception:
        tr, va = train_test_split(ids, test_size=frac, random_state=seed, stratify=None)
    return set(tr), set(va)


def _select_holdout_groups_by_target_count(groups: pd.DataFrame, target_n: int, seed: int) -> set[str]:
    if target_n <= 0 or groups.empty:
        return set()
    need = int(max(0, target_n))
    selected: set[str] = set()
    selected_n = 0

    work = groups.copy()
    for col in ["group_id", "n", "kl_mode"]:
        if col not in work.columns:
            if col == "group_id":
                work[col] = ""
            elif col == "n":
                work[col] = 1
            else:
                work[col] = 0
    work["group_id"] = work["group_id"].astype(str)
    work["n"] = pd.to_numeric(work["n"], errors="coerce").fillna(1).astype(int)
    work["kl_mode"] = pd.to_numeric(work["kl_mode"], errors="coerce").fillna(0).astype(int)
    work = work[work["group_id"].astype(str) != ""].copy()
    if work.empty:
        return set()

    base = need // 5
    rem = need % 5
    for idx, kl in enumerate([0, 1, 2, 3, 4]):
        quota = base + (1 if idx < rem else 0)
        if quota <= 0:
            continue
        sub = work[(work["kl_mode"] == kl) & (~work["group_id"].isin(selected))].copy()
        if sub.empty:
            continue
        sub = sub.sample(frac=1.0, random_state=seed + kl).sort_values("n", kind="mergesort")
        got = 0
        for _, r in sub.iterrows():
            gid = str(r["group_id"])
            if gid in selected:
                continue
            selected.add(gid)
            n = int(r["n"])
            got += n
            selected_n += n
            if got >= quota:
                break

    if selected_n < need:
        rem_df = work[~work["group_id"].isin(selected)].copy()
        if not rem_df.empty:
            rem_df = rem_df.sample(frac=1.0, random_state=seed + 97).sort_values("n", kind="mergesort")
            for _, r in rem_df.iterrows():
                gid = str(r["group_id"])
                if gid in selected:
                    continue
                selected.add(gid)
                selected_n += int(r["n"])
                if selected_n >= need:
                    break
    return selected


def _split_local_exploratory_components(df: pd.DataFrame, cfg: dict[str, dict[str, Any]]) -> dict[str, Any]:
    dev_cfg = cfg["train"].get("development_data", {}) or {}
    local_cfg = dev_cfg.get("local_exploratory", {}) or {}
    real_source = str(local_cfg.get("real_source", "local_real"))
    fake_source = str(local_cfg.get("fake_source", "local_fake"))
    train_group = str(local_cfg.get("train_group", "Local-Gen"))
    val_fraction = float(local_cfg.get("val_fraction_within_train_group", 0.10))
    split_seed = int(local_cfg.get("split_seed", cfg["data"].get("seed", 20260330)))
    parent_col = str(local_cfg.get("fake_parent_col", "parent_source_id"))
    holdout_target = int(local_cfg.get("benchmark_fake_holdout_n", 0))
    holdout_seed = int(local_cfg.get("benchmark_fake_holdout_seed", split_seed + 707))
    val_fake_mode = str(local_cfg.get("val_fake_mode", "mapped_val")).strip().lower()
    val_fake_target_n = int(local_cfg.get("val_fake_target_n", 0))

    work = df.copy()
    work["label_real_fake"] = work["label_real_fake"].astype(str).str.lower()

    real = work[
        (work["source_dataset"].astype(str) == real_source)
        & (work["label_real_fake"] == "real")
        & (work["local_split_group"].astype(str) == train_group)
    ].copy()
    if real.empty:
        raise RuntimeError(
            f"Local exploratory mode has no real rows for source={real_source}, local_split_group={train_group}."
        )

    real["group_id"] = real["patient_id"].astype(str).str.strip()
    missing_gid = real["group_id"] == ""
    if missing_gid.any():
        real.loc[missing_gid, "group_id"] = real.loc[missing_gid, "image_id"].astype(str)

    grp = (
        real.groupby("group_id")
        .agg(
            n=("image_id", "count"),
            kl_mode=("kl_grade", lambda s: int(pd.to_numeric(s, errors="coerce").fillna(0).mode().iloc[0])),
        )
        .reset_index()
    )
    train_ids, val_ids = _safe_group_split(
        group_ids=grp["group_id"].astype(str).tolist(),
        labels=grp["kl_mode"].astype(int).tolist(),
        val_fraction=val_fraction,
        seed=split_seed,
    )
    if not val_ids:
        raise RuntimeError("Local exploratory split produced empty val set. Increase Local-Gen size or val fraction.")

    train_real = real[real["group_id"].isin(train_ids)].copy()
    val_real = real[real["group_id"].isin(val_ids)].copy()

    fake = work[
        (work["source_dataset"].astype(str) == fake_source)
        & (work["label_real_fake"] == "fake")
    ].copy()
    if fake.empty:
        raise RuntimeError(f"Local exploratory mode has no fake rows for source={fake_source}.")

    if parent_col not in fake.columns:
        fake[parent_col] = ""
    fake[parent_col] = fake[parent_col].astype(str).str.strip()
    fake["fake_group_id"] = fake[parent_col]
    missing_fake_gid = fake["fake_group_id"] == ""
    if missing_fake_gid.any():
        fake.loc[missing_fake_gid, "fake_group_id"] = fake.loc[missing_fake_gid, "image_id"].astype(str)
    fake["parent_group_id"] = fake["fake_group_id"]

    mapped = fake.copy()
    holdout_groups: set[str] = set()
    holdout_fake = mapped.iloc[0:0].copy()
    if (holdout_target > 0) and (not mapped.empty):
        mapped_groups = (
            mapped.groupby("fake_group_id")
            .agg(
                n=("image_id", "count"),
                kl_mode=("kl_grade", lambda s: int(pd.to_numeric(s, errors="coerce").fillna(0).mode().iloc[0])),
            )
            .reset_index()
            .rename(columns={"fake_group_id": "group_id"})
        )
        holdout_groups = _select_holdout_groups_by_target_count(
            groups=mapped_groups,
            target_n=holdout_target,
            seed=holdout_seed,
        )
        if holdout_groups:
            holdout_fake = mapped[mapped["fake_group_id"].isin(holdout_groups)].copy()
            mapped = mapped[~mapped["fake_group_id"].isin(holdout_groups)].copy()

    fake_grp = (
        mapped.groupby("fake_group_id")
        .agg(
            n=("image_id", "count"),
            kl_mode=("kl_grade", lambda s: int(pd.to_numeric(s, errors="coerce").fillna(0).mode().iloc[0])),
        )
        .reset_index()
    )
    fake_train_ids, fake_val_ids = _safe_group_split(
        group_ids=fake_grp["fake_group_id"].astype(str).tolist(),
        labels=fake_grp["kl_mode"].astype(int).tolist(),
        val_fraction=val_fraction,
        seed=split_seed + 17,
    )
    if not fake_val_ids:
        raise RuntimeError("Local exploratory fake split produced empty val fake groups.")
    train_fake = mapped[mapped["fake_group_id"].isin(fake_train_ids)].copy()
    val_fake_split = mapped[mapped["fake_group_id"].isin(fake_val_ids)].copy()

    if val_fake_mode in {"holdout", "benchmark_holdout"}:
        if holdout_fake.empty:
            raise RuntimeError(
                "val_fake_mode=holdout requested but no holdout_fake pool is available. "
                "Increase benchmark_fake_holdout_n."
            )
        target = int(val_fake_target_n) if val_fake_target_n > 0 else int(len(val_real))
        target = max(1, target)
        n_take = min(target, len(holdout_fake))
        val_fake = holdout_fake.sample(n=n_take, random_state=split_seed + 313).copy()
        benchmark_holdout_fake = holdout_fake[
            ~holdout_fake["image_id"].astype(str).isin(val_fake["image_id"].astype(str))
        ].copy()
    else:
        val_fake = val_fake_split.copy()
        benchmark_holdout_fake = holdout_fake.copy()

    train_df = pd.concat([train_real, train_fake], ignore_index=True)
    val_df = pd.concat([val_real, val_fake], ignore_index=True)
    if len(train_df["label_real_fake"].astype(str).str.lower().unique()) < 2:
        raise RuntimeError("Local exploratory train split does not contain both real and fake labels.")
    if len(val_df["label_real_fake"].astype(str).str.lower().unique()) < 2:
        raise RuntimeError("Local exploratory val split does not contain both real and fake labels.")

    meta = {
        "mode": "local_exploratory",
        "real_source": real_source,
        "fake_source": fake_source,
        "train_group": train_group,
        "val_fraction_within_train_group": val_fraction,
        "split_seed": split_seed,
        "n_train_real": int(len(train_real)),
        "n_train_fake": int(len(train_fake)),
        "n_val_real": int(len(val_real)),
        "n_val_fake": int(len(val_fake)),
        "val_fake_mode": val_fake_mode,
        "val_fake_target_n": int(val_fake_target_n),
        "benchmark_fake_holdout_n_target": int(holdout_target),
        "n_fake_holdout": int(len(holdout_fake)),
        "n_fake_holdout_for_benchmark": int(len(benchmark_holdout_fake)),
        "n_fake_holdout_groups": int(len(holdout_groups)),
        "benchmark_fake_holdout_seed": int(holdout_seed),
        "n_fake_unmapped_parent": int((fake[parent_col].astype(str) == "").sum()),
        "n_fake_train_groups": int(len(fake_train_ids)),
        "n_fake_val_groups": int(len(fake_val_ids)),
    }
    return {
        "train_df": train_df,
        "val_df": val_df,
        "holdout_fake_df": holdout_fake,
        "train_real_df": train_real,
        "val_real_df": val_real,
        "train_fake_df": train_fake,
        "val_fake_df": val_fake,
        "benchmark_holdout_fake_df": benchmark_holdout_fake,
        "meta": meta,
    }


def build_local_exploratory_components(df: pd.DataFrame, cfg: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return _split_local_exploratory_components(df, cfg)


def _build_local_exploratory_split(df: pd.DataFrame, cfg: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    parts = _split_local_exploratory_components(df, cfg)
    return parts["train_df"], parts["val_df"], parts["meta"]


def run_training(project_root: Path, cfg: dict[str, dict[str, Any]]) -> None:
    manifest_path = project_root / "data" / "manifests" / "manifest_all_processed.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Missing manifest_all_processed.csv. Run preprocess first.")

    run_tag = _resolve_run_tag()
    model_root = _model_output_root(project_root, run_tag=run_tag)
    ensure_dir(model_root)

    real_source, fake_source, fallback_fake = _load_detector_dev_sources(cfg)
    dev_cfg = cfg["train"].get("development_data", {}) or {}
    dev_mode = str(os.environ.get("KFD_DEV_MODE", dev_cfg.get("mode", "public"))).strip().lower() or "public"
    local_only_lock = bool(dev_cfg.get("lock_local_only", False))
    if local_only_lock and dev_mode != "local_exploratory":
        raise RuntimeError(
            f"Local-only lock is enabled; dev_mode='{dev_mode}' is blocked. "
            "Use local_exploratory mode for detector training."
        )
    if dev_mode not in {"public", "local_exploratory"}:
        raise RuntimeError(f"Unsupported detector dev_mode: {dev_mode}")

    oai_gen_cfg = cfg["train"].get("oai_fake_generation", {}) or {}
    oai_gen_enabled = bool(oai_gen_cfg.get("enabled", False))
    ensure_oai = (
        bool(dev_cfg.get("ensure_oai_fake_pools", True))
        and fake_source == "oai_fake"
        and oai_gen_enabled
        and (not local_only_lock)
    )
    require_oai = (
        bool(dev_cfg.get("require_split_aware_oai_fake", True))
        and fake_source == "oai_fake"
        and oai_gen_enabled
        and (not local_only_lock)
    )
    force_rebuild = (
        bool(dev_cfg.get("force_rebuild_oai_fake", False))
        and fake_source == "oai_fake"
        and oai_gen_enabled
        and (not local_only_lock)
    )

    oai_status: OaiFakePoolStatus | None = None
    if ensure_oai and dev_mode == "public":
        oai_status = ensure_oai_fake_pools(project_root, cfg, force_rebuild=force_rebuild)
        if require_oai and not oai_status.ok:
            raise RuntimeError(f"Required split-aware OAI fake pools are not ready: {oai_status.message}")

    df = _with_manifest_columns(read_csv(manifest_path))

    # Ensure development fake source rows are present in processed manifest (especially freshly-built OAI fake pools).
    source_manifest_map = {
        "oai_fake": project_root / "data" / "manifests" / "oai_fake_manifest_split.csv",
        "pitt_fake": project_root / "data" / "manifests" / "pitt_manifest_split.csv",
        "local_fake": project_root / "data" / "manifests" / "local_fake_manifest_raw.csv",
    }
    if fake_source in source_manifest_map and dev_mode in {"public", "local_exploratory"}:
        df, _ = _ensure_source_rows_in_processed_manifest(
            project_root=project_root,
            cfg=cfg,
            all_processed=df,
            source_manifest_path=source_manifest_map[fake_source],
            source_dataset=fake_source,
        )

    if "processed_primary_path" not in df.columns:
        df["processed_primary_path"] = ""
    df = df[df["processed_primary_path"].astype(str).str.strip() != ""].copy()

    input_mode, input_mode_cfg, input_path_col = _resolve_detector_preprocess_mode(cfg)
    used_fake_source = fake_source
    mode_meta: dict[str, Any] = {"mode": dev_mode}
    overlap_stats: dict[str, Any] = {}
    if dev_mode == "local_exploratory":
        split_parts = build_local_exploratory_components(df, cfg)
        train_df = split_parts["train_df"].copy()
        val_df = split_parts["val_df"].copy()
        mode_meta = split_parts["meta"]
        dev_sources = [str(mode_meta.get("real_source", "local_real")), str(mode_meta.get("fake_source", "local_fake"))]
        dev_counts_df = pd.DataFrame(
            [
                {"source_dataset": dev_sources[0], "detector_split": "train", "n": int(mode_meta["n_train_real"]), "label_real_fake": "real"},
                {"source_dataset": dev_sources[1], "detector_split": "train", "n": int(mode_meta["n_train_fake"]), "label_real_fake": "fake"},
                {"source_dataset": dev_sources[0], "detector_split": "val", "n": int(mode_meta["n_val_real"]), "label_real_fake": "real"},
                {"source_dataset": dev_sources[1], "detector_split": "val", "n": int(mode_meta["n_val_fake"]), "label_real_fake": "fake"},
            ]
        )
        real_train_pat = set(split_parts["train_real_df"]["patient_id"].astype(str).str.strip().replace("", np.nan).dropna())
        real_val_pat = set(split_parts["val_real_df"]["patient_id"].astype(str).str.strip().replace("", np.nan).dropna())
        parent_col = str((cfg["train"].get("development_data", {}).get("local_exploratory", {}) or {}).get("fake_parent_col", "parent_source_id"))
        tf = split_parts["train_fake_df"].copy()
        vf = split_parts["val_fake_df"].copy()
        if parent_col not in tf.columns:
            tf[parent_col] = ""
        if parent_col not in vf.columns:
            vf[parent_col] = ""
        train_fake_par = set(tf[parent_col].astype(str).str.strip().replace("", np.nan).dropna())
        val_fake_par = set(vf[parent_col].astype(str).str.strip().replace("", np.nan).dropna())
        overlap_stats = {
            "real_train_val_patient_overlap": int(len(real_train_pat & real_val_pat)),
            "fake_train_val_parent_overlap": int(len(train_fake_par & val_fake_par)),
            "real_train_patient_n": int(len(real_train_pat)),
            "real_val_patient_n": int(len(real_val_pat)),
            "fake_train_parent_n": int(len(train_fake_par)),
            "fake_val_parent_n": int(len(val_fake_par)),
        }
        used_fake_source = dev_sources[1]
    else:
        dev_sources = [real_source, fake_source]
        public = df[df["source_dataset"].isin(dev_sources)].copy()
        if public.empty or (public["source_dataset"].astype(str) == fake_source).sum() == 0:
            if fallback_fake != fake_source:
                used_fake_source = fallback_fake
                dev_sources = [real_source, used_fake_source]
                public = df[df["source_dataset"].isin(dev_sources)].copy()
        if public.empty:
            raise RuntimeError(
                f"No detector development rows found for sources {dev_sources}. "
                "Run preprocess after manifests are prepared."
            )

        train_df = public[public["public_split_group"].astype(str) == "train"].copy()
        val_df = public[public["public_split_group"].astype(str) == "val"].copy()
        if train_df.empty or val_df.empty:
            raise RuntimeError("Detector train/val splits are empty. Check split and preprocess outputs.")

        if len(train_df["label_real_fake"].astype(str).str.lower().unique()) < 2:
            raise RuntimeError("Detector train split does not contain both real and fake labels.")
        if len(val_df["label_real_fake"].astype(str).str.lower().unique()) < 2:
            raise RuntimeError("Detector val split does not contain both real and fake labels.")
        dev_counts_df = (
            public.groupby(["source_dataset", "public_split_group", "label_real_fake"])["image_id"]
            .count()
            .reset_index(name="n")
            .rename(columns={"public_split_group": "detector_split"})
            .sort_values(["source_dataset", "detector_split", "label_real_fake"])
        )

    if input_mode == "roi_only":
        train_df = _prepare_roi_paths(project_root, train_df, input_mode_cfg, path_col=input_path_col)
        val_df = _prepare_roi_paths(project_root, val_df, input_mode_cfg, path_col=input_path_col)
        train_df = train_df[train_df[input_path_col].astype(str).str.strip() != ""].copy()
        val_df = val_df[val_df[input_path_col].astype(str).str.strip() != ""].copy()
        if train_df.empty or val_df.empty:
            raise RuntimeError("ROI-only preprocessing produced empty train/val inputs.")
    elif input_mode == "roi_freq_harmonized":
        roi_col = str(input_mode_cfg.get("roi_input_col", "processed_roi_path")).strip() or "processed_roi_path"
        roi_cfg = (input_mode_cfg.get("roi_only", {}) or {}).copy()
        train_df = _prepare_roi_paths(project_root, train_df, roi_cfg, path_col=roi_col)
        val_df = _prepare_roi_paths(project_root, val_df, roi_cfg, path_col=roi_col)
        train_df = _prepare_roi_freq_paths(project_root, train_df, input_mode_cfg, path_col=input_path_col)
        val_df = _prepare_roi_freq_paths(project_root, val_df, input_mode_cfg, path_col=input_path_col)
        train_df = train_df[train_df[input_path_col].astype(str).str.strip() != ""].copy()
        val_df = val_df[val_df[input_path_col].astype(str).str.strip() != ""].copy()
        if train_df.empty or val_df.empty:
            raise RuntimeError("ROI frequency-harmonized preprocessing produced empty train/val inputs.")
    else:
        train_df[input_path_col] = train_df["processed_primary_path"].astype(str)
        val_df[input_path_col] = val_df["processed_primary_path"].astype(str)

    write_csv(manifest_path, df)

    train_schedule = _resolve_training_schedule(cfg)
    seeds = _resolve_training_seeds(cfg)
    results = []
    for seed in seeds:
        results.append(
            _train_one_seed(
                project_root,
                model_root,
                train_df,
                val_df,
                cfg,
                train_schedule,
                seed,
                path_col=input_path_col,
            )
        )

    summary = pd.DataFrame(
        [
            {
                "seed": r.seed,
                "best_epoch": r.best_epoch,
                "best_val_auc": r.best_val_auc,
                "checkpoint": str(r.checkpoint),
                "curve_path": str(r.curve_path),
                "history_csv": str((model_root / f"seed_{r.seed}" / "history.csv").resolve()),
                "history_jsonl": str((model_root / f"seed_{r.seed}" / "history.jsonl").resolve()),
                "training_log_txt": str((model_root / f"seed_{r.seed}" / "training_log.txt").resolve()),
            }
            for r in results
        ]
    )
    write_csv(model_root / "training_summary.csv", summary)

    shortcut_modes = ["corner_only", "masked_center", "fft_only", "lowres64", "border_only"]
    shortcut_rows: list[dict[str, Any]] = []
    for mode in shortcut_modes:
        auc = _fit_eval_trivial_local(train_df, val_df, path_col=input_path_col, mode=mode)
        shortcut_rows.append({"mode": mode, "val_auroc": auc})
    shortcut_df = pd.DataFrame(shortcut_rows)
    write_csv(model_root / "trivial_cue_audits.csv", shortcut_df)

    fail_gate = float((cfg.get("train", {}) or {}).get("shortcut_fail_gate_auc", 0.75))
    high_shortcuts = shortcut_df[
        shortcut_df["val_auroc"].apply(lambda x: np.isfinite(float(x)) and float(x) > fail_gate)
    ].copy()
    shortcut_status = "PASS" if high_shortcuts.empty else "FAIL"
    likely_shortcut = ""
    if not high_shortcuts.empty:
        top = high_shortcuts.sort_values("val_auroc", ascending=False).iloc[0]
        likely_shortcut = str(top["mode"])

    try:
        main_best_val_auc = float(np.nanmax(summary["best_val_auc"].astype(float).to_numpy()))
    except Exception:
        main_best_val_auc = float("nan")

    shortcut_report = "# Local Shortcut Audit\n\n"
    shortcut_report += f"- run_tag: {run_tag if run_tag else 'baseline'}\n"
    shortcut_report += f"- preprocessing_mode: {input_mode}\n"
    shortcut_report += f"- model_input_path_col: {input_path_col}\n"
    shortcut_report += f"- fail_gate_auc: {fail_gate}\n"
    shortcut_report += f"- main_model_best_val_auc: {main_best_val_auc}\n"
    shortcut_report += f"- status: {shortcut_status}\n"
    if likely_shortcut:
        shortcut_report += f"- likely_remaining_shortcut: {likely_shortcut}\n"
    if overlap_stats:
        for k, v in overlap_stats.items():
            shortcut_report += f"- {k}: {v}\n"
    shortcut_report += "\n## Trivial-Cue AUROC on Validation\n\n"
    shortcut_report += "```\n" + shortcut_df.to_string(index=False) + "\n```\n"
    if (shortcut_status == "FAIL") and np.isfinite(main_best_val_auc) and (main_best_val_auc >= 0.99):
        shortcut_report += "\nMain model remains near-perfect while trivial cues exceed fail gate. Shortcut leakage is still present.\n"
    write_text(project_root / "reports" / "training" / f"local_shortcut_audit_{run_tag if run_tag else 'baseline'}.md", shortcut_report)

    report_real_source = str(mode_meta.get("real_source", real_source))
    report_fake_requested = str(mode_meta.get("fake_source", fake_source)) if dev_mode == "local_exploratory" else fake_source

    txt = "# ResNet50 Training Summary\n\n"
    txt += f"- run_tag: {run_tag if run_tag else 'baseline'}\n"
    txt += f"- model_root: `{model_root}`\n"
    txt += f"- development_mode: {dev_mode}\n"
    txt += f"- local_only_lock: {local_only_lock}\n"
    txt += f"- oai_fake_generation_enabled: {oai_gen_enabled}\n"
    txt += f"- detector_real_source: {report_real_source}\n"
    txt += f"- detector_fake_source_requested: {report_fake_requested}\n"
    txt += f"- detector_fake_source_used: {used_fake_source}\n"
    txt += f"- preprocessing_mode: {input_mode}\n"
    txt += f"- model_input_path_col: {input_path_col}\n"
    txt += f"- n_train: {len(train_df)}\n"
    txt += f"- n_val: {len(val_df)}\n"
    txt += f"- seeds: {seeds}\n"
    txt += f"- training_schedule: {train_schedule['active_schedule'] or 'custom'}\n"
    txt += f"- max_epochs: {train_schedule['max_epochs']}\n"
    txt += f"- early_stopping_patience: {train_schedule['early_stopping_patience']}\n"
    if overlap_stats:
        txt += f"- real_train_val_patient_overlap: {overlap_stats.get('real_train_val_patient_overlap', 'NA')}\n"
        txt += f"- fake_train_val_parent_overlap: {overlap_stats.get('fake_train_val_parent_overlap', 'NA')}\n"
    txt += f"- shortcut_fail_gate_auc: {fail_gate}\n"
    txt += f"- shortcut_status: {shortcut_status}\n"
    if likely_shortcut:
        txt += f"- likely_remaining_shortcut: {likely_shortcut}\n"
    if oai_status is not None:
        txt += f"- oai_fake_pools_existed: {oai_status.existed}\n"
        txt += f"- oai_fake_pools_built: {oai_status.built}\n"
        txt += f"- oai_fake_pool_ok: {oai_status.ok}\n"
        txt += f"- oai_fake_pool_counts_by_split: {oai_status.counts_by_split}\n"
        txt += f"- oai_fake_pool_message: {oai_status.message}\n"
    if mode_meta:
        txt += f"- mode_meta: {mode_meta}\n"
    txt += "\n## Development Split Counts\n\n"
    txt += "```\n" + dev_counts_df.to_string(index=False) + "\n```\n"
    txt += "\n## Seed Results\n\n"
    txt += "```\n" + summary.to_string(index=False) + "\n```\n"
    txt += "\n## Trivial-Cue AUROC (Validation)\n\n"
    txt += "```\n" + shortcut_df.to_string(index=False) + "\n```\n"
    txt += "\n## Saved Training Artifacts\n\n"
    for r in results:
        txt += f"- seed_{r.seed} history csv: `{model_root.name}/seed_{r.seed}/history.csv`\n"
        txt += f"- seed_{r.seed} history jsonl: `{model_root.name}/seed_{r.seed}/history.jsonl`\n"
        txt += f"- seed_{r.seed} training log: `{model_root.name}/seed_{r.seed}/training_log.txt`\n"
        txt += f"- seed_{r.seed} curves: `{model_root.name}/seed_{r.seed}/training_curves.png`\n"
    txt += f"- trivial cue csv: `{model_root.name}/trivial_cue_audits.csv`\n"

    suffix = f"_{run_tag}" if run_tag else ""
    write_text(project_root / "reports" / "training" / f"resnet50_training_summary{suffix}.md", txt)
    write_text(project_root / "reports" / "training" / f"training_report{suffix}.md", txt)

    summary_rows = []
    for _, r in summary.iterrows():
        summary_rows.append(
            {
                "seed": int(r["seed"]),
                "best_epoch": int(r["best_epoch"]),
                "best_val_auc": float(r["best_val_auc"]),
                "checkpoint": str(r["checkpoint"]),
            }
        )
    append_experiment_log(
        project_root,
        {
            "stage": "train",
            "run_tag": run_tag if run_tag else "baseline",
            "model_root": str(model_root),
            "development_mode": dev_mode,
            "detector_real_source": report_real_source,
            "detector_fake_source_requested": report_fake_requested,
            "detector_fake_source_used": used_fake_source,
            "preprocessing_mode": input_mode,
            "model_input_path_col": input_path_col,
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "seeds": [int(s) for s in seeds],
            "schedule": {
                "active_schedule": train_schedule["active_schedule"] or "custom",
                "max_epochs": int(train_schedule["max_epochs"]),
                "early_stopping_patience": int(train_schedule["early_stopping_patience"]),
            },
            "split_meta": mode_meta,
            "overlap_stats": overlap_stats,
            "shortcut_fail_gate_auc": float(fail_gate),
            "shortcut_status": shortcut_status,
            "likely_remaining_shortcut": likely_shortcut,
            "seed_results": summary_rows,
            "training_summary_csv": str((model_root / "training_summary.csv").resolve()),
            "trivial_cue_audits_csv": str((model_root / "trivial_cue_audits.csv").resolve()),
            "report_training_summary_md": str((project_root / "reports" / "training" / f"resnet50_training_summary{suffix}.md").resolve()),
        },
    )
