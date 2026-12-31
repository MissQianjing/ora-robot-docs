from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .camera_shake import apply_camera_shake_metrics

from .models import VideoMetrics


def _entropy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    total = hist.sum()
    if total <= 0:
        return 0.0
    p = hist[hist > 0] / total
    return float(-(p * np.log2(p)).sum())


def _robust_outlier_mask(values: np.ndarray, z_threshold: float) -> np.ndarray:
    if values.size < 5:
        return np.zeros(values.shape, dtype=bool)
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    if mad < 1e-9:
        return np.abs(values - median) > 1e-6
    robust_z = np.abs(values - median) / (1.4826 * mad)
    return robust_z > z_threshold


def _global_motion(prev: np.ndarray, curr: np.ndarray) -> tuple[float, float]:
    points = cv2.goodFeaturesToTrack(
        prev, maxCorners=160, qualityLevel=0.01, minDistance=8, blockSize=7
    )
    if points is None or len(points) < 8:
        return 0.0, 0.0
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, curr, points, None)
    if nxt is None or status is None:
        return 0.0, 0.0
    keep = status.reshape(-1).astype(bool)
    src = points.reshape(-1, 2)[keep]
    dst = nxt.reshape(-1, 2)[keep]
    if len(src) < 8:
        return 0.0, 0.0
    matrix, _ = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    if matrix is None:
        delta = np.median(dst - src, axis=0)
        return float(np.linalg.norm(delta)), 0.0
    translation = float(np.linalg.norm(matrix[:, 2]))
    rotation = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    return translation, rotation


def analyze_video(path: str | Path, config: dict[str, Any]) -> VideoMetrics:
    path = Path(path)
    metrics = VideoMetrics(available=path.is_file())
    if not metrics.available:
        return metrics

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return metrics
    metrics.open_ok = True

    metrics.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    metrics.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    metrics.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    metrics.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if metrics.fps > 0 and metrics.frame_count > 0:
        metrics.duration_seconds = metrics.frame_count / metrics.fps

    max_samples = int(config.get("max_samples", 128))
    if metrics.frame_count > 0:
        sample_count = min(max_samples, metrics.frame_count)
        indices = np.linspace(0, metrics.frame_count - 1, sample_count, dtype=int)
    else:
        indices = np.arange(max_samples, dtype=int)

    blur_flags: list[bool] = []
    dark_flags: list[bool] = []
    bright_flags: list[bool] = []
    info_flags: list[bool] = []
    duplicate_flags: list[bool] = []
    static_flags: list[bool] = []
    
    brightness_scores: list[float] = []
    blur_scores: list[float] = []
    translations: list[float] = []
    rotations: list[float] = []
    timeline_indices: list[int] = []
    timeline_blur: list[bool] = []
    timeline_dark: list[bool] = []
    timeline_bright: list[bool] = []
    timeline_duplicate: list[bool] = []
    timeline_static: list[bool] = []
    timeline_shake: list[bool] = []
    decode_errors = 0
    prev_small: np.ndarray | None = None

    blur_threshold = float(config.get("blur_laplacian_threshold", 80.0))
    metrics.blur_threshold_used = blur_threshold
    dark_value = float(config.get("dark_pixel_threshold", 20.0))
    dark_fraction = float(config.get("dark_pixel_fraction", 0.80))
    bright_value = float(config.get("bright_pixel_threshold", 245.0))
    bright_fraction = float(config.get("bright_pixel_fraction", 0.80))
    min_entropy = float(config.get("min_entropy", 2.5))
    duplicate_diff = float(config.get("duplicate_mean_diff", 1.25))
    static_diff = float(config.get("static_mean_diff", 3.0))
    motion_width = int(config.get("motion_width", 320))

    for index in indices:
        if metrics.frame_count > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok or frame is None:
            decode_errors += 1
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())
        entropy = _entropy(gray)

        blur_scores.append(blur)
        brightness_scores.append(brightness)
       # blur_flags.append(blur < blur_threshold)
       # dark_flags.append(float(np.mean(gray < dark_value)) >= dark_fraction)
       # bright_flags.append(float(np.mean(gray > bright_value)) >= bright_fraction)
        blur_flag = blur < blur_threshold
        dark_flag = float(np.mean(gray < dark_value)) >= dark_fraction
        bright_flag = float(np.mean(gray > bright_value)) >= bright_fraction

        blur_flags.append(blur_flag)
        dark_flags.append(dark_flag)
        bright_flags.append(bright_flag)

        timeline_indices.append(int(index))
        timeline_blur.append(bool(blur_flag))
        timeline_dark.append(bool(dark_flag))
        timeline_bright.append(bool(bright_flag))
        timeline_duplicate.append(False)
        timeline_static.append(False)
        timeline_shake.append(False)
        
        info_flags.append(entropy < min_entropy)

        scale = min(1.0, motion_width / max(1, gray.shape[1]))
        small = cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        if prev_small is not None:
            if small.shape != prev_small.shape:
                small = cv2.resize(small, (prev_small.shape[1], prev_small.shape[0]))
            diff = float(cv2.absdiff(prev_small, small).mean())
            #duplicate_flags.append(diff < duplicate_diff)
            #static_flags.append(diff < static_diff)
            duplicate_flag = diff < duplicate_diff
            static_flag = diff < static_diff

            duplicate_flags.append(duplicate_flag)
            static_flags.append(static_flag)

            timeline_duplicate[-1] = bool(duplicate_flag)
            timeline_static[-1] = bool(static_flag)
            translation, rotation = _global_motion(prev_small, small)
            translations.append(translation)
            rotations.append(rotation)
        prev_small = small

    cap.release()
    metrics.sampled_frames = len(blur_scores)
    requested = max(1, len(indices))
    metrics.sample_decode_error_ratio = decode_errors / requested
    if not blur_scores:
        return metrics

    relative_blur_factor = config.get("blur_relative_median_factor")

    if relative_blur_factor is not None:
        blur_array = np.asarray(blur_scores, dtype=np.float64)
        median_blur = float(np.median(blur_array))

        adaptive_blur_threshold = max(
            blur_threshold,
            median_blur * float(relative_blur_factor),
        )
        metrics.blur_threshold_used = adaptive_blur_threshold

        blur_flags = (
            blur_array < adaptive_blur_threshold
        ).tolist()

    metrics.blur_ratio = float(np.mean(blur_flags))
    metrics.dark_ratio = float(np.mean(dark_flags))
    metrics.overexposed_ratio = float(np.mean(bright_flags))
    metrics.low_information_ratio = float(np.mean(info_flags))
    metrics.duplicate_ratio = float(np.mean(duplicate_flags)) if duplicate_flags else 0.0
    metrics.static_ratio = float(np.mean(static_flags)) if static_flags else 0.0
    metrics.mean_brightness = float(np.mean(brightness_scores))
    metrics.mean_blur_score = float(np.mean(blur_scores))

    if len(translations) >= 5:
        trans = np.asarray(translations)
        rot = np.asarray(rotations)
        trans_acc = np.diff(trans)
        rot_acc = np.diff(rot)
        z = float(config.get("shake_robust_z", 5.0))
        outlier = (
            _robust_outlier_mask(trans_acc, z)
            | _robust_outlier_mask(rot_acc, z)
        )
        metrics.shake_ratio = (
            float(np.mean(outlier))
            if outlier.size
            else 0.0
        )

        # 第0个运动变化异常对应时间线中的第2个采样帧。
        for outlier_position, is_outlier in enumerate(outlier):
            timeline_position = outlier_position + 2
            if timeline_position < len(timeline_shake):
                timeline_shake[timeline_position] = bool(is_outlier)
    
    metrics.sample_indices = timeline_indices
    metrics.sample_times_seconds = [
        float(index / metrics.fps) if metrics.fps > 0 else float(position)
        for position, index in enumerate(timeline_indices)
    ]
    metrics.flag_timeline = {
        "blur": timeline_blur,
        "dark": timeline_dark,
        "overexposed": timeline_bright,
        "duplicate": timeline_duplicate,
        "static": timeline_static,
        "shake": timeline_shake,
    }   
    # v2 replaces the legacy sparse-frame Robust-Z result above. Dense short
    # bursts preserve walking/panning as a low-frequency trend and score only
    # persistent, high-frequency residual motion as severe camera shake.
    apply_camera_shake_metrics(metrics, path, config)
        
    return metrics
