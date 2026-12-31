from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class ShakeAnalysis:
    ratio: float
    evaluated_bursts: int
    unstable_bursts: int
    reliable_pair_ratio: float
    unstable_centers: tuple[int, ...]


def _signed_global_motion(prev: np.ndarray, curr: np.ndarray) -> tuple[np.ndarray, float] | None:
    points = cv2.goodFeaturesToTrack(prev, maxCorners=240, qualityLevel=0.01, minDistance=8, blockSize=7)
    if points is None or len(points) < 12:
        return None
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, curr, points, None)
    if nxt is None or status is None:
        return None
    keep = status.reshape(-1).astype(bool)
    src = points.reshape(-1, 2)[keep]
    dst = nxt.reshape(-1, 2)[keep]
    if len(src) < 12:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if matrix is None or inliers is None:
        return None
    motion = np.asarray([matrix[0, 2], matrix[1, 2], np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))], dtype=np.float64)
    return motion, float(np.mean(inliers.reshape(-1).astype(bool)))


def _smooth_trend(values: np.ndarray, window: int) -> np.ndarray:
    """Estimate intentional low-frequency motion with a Gaussian-weighted mean."""
    radius = max(1, int(window) // 2)
    sigma = max(1.0, radius / 1.5)
    trend = []
    for i in range(len(values)):
        start, stop = max(0, i - radius), min(len(values), i + radius + 1)
        offsets = np.arange(start, stop, dtype=np.float64) - i
        weights = np.exp(-0.5 * (offsets / sigma) ** 2)
        trend.append(np.average(values[start:stop], axis=0, weights=weights))
    return np.stack(trend)


def classify_motion_burst(motion: np.ndarray, reliable: np.ndarray, config: dict[str, Any]) -> tuple[bool, float]:
    """Remove low-frequency motion and detect persistent, strong residual shake."""
    motion = np.asarray(motion, dtype=np.float64)
    reliable = np.asarray(reliable, dtype=bool)
    min_pairs = int(config.get("shake_min_reliable_pairs", 5))
    if motion.ndim != 2 or motion.shape[1] != 3 or reliable.shape != (len(motion),):
        raise ValueError("motion must be (N,3) and reliable must be (N,)")
    if int(reliable.sum()) < min_pairs:
        return False, 0.0
    residual = motion - _smooth_trend(motion, int(config.get("shake_trend_window", 5)))
    translation = np.linalg.norm(residual[:, :2], axis=1)
    rotation = np.abs(residual[:, 2])
    severe = reliable & (
        (translation >= float(config.get("shake_translation_residual_ratio", 0.0045)))
        | (rotation >= float(config.get("shake_rotation_residual_degrees", 0.6)))
    )
    severe_ratio = float(severe[reliable].mean())
    longest = current = 0
    for flag in severe:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    unstable = severe_ratio >= float(config.get("shake_burst_severe_ratio", 0.25)) and longest >= int(config.get("shake_min_consecutive_frames", 2))
    return unstable, severe_ratio


def analyze_camera_shake(path: str | Path, config: dict[str, Any]) -> ShakeAnalysis:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return ShakeAnalysis(0.0, 0, 0, 0.0, ())
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or frame_count < 3:
        cap.release()
        return ShakeAnalysis(0.0, 0, 0, 0.0, ())
    sample_hz = min(fps, float(config.get("shake_sample_hz", 12.0)))
    step = max(1, int(round(fps / max(sample_hz, 1e-6))))
    pairs_per_burst = max(int(config.get("shake_min_reliable_pairs", 5)), int(round(float(config.get("shake_burst_seconds", 0.8)) * sample_hz)))
    span = pairs_per_burst * step
    count = max(1, int(config.get("shake_burst_count", 8)))
    last_start = max(0, frame_count - span - 1)
    starts = np.unique(np.linspace(0, last_start, min(count, last_start + 1), dtype=int))
    motion_width = int(config.get("motion_width", 160))
    min_inlier = float(config.get("shake_min_ransac_inlier_ratio", 0.35))
    evaluated = unstable_count = total_pairs = reliable_pairs = 0
    unstable_centers: list[int] = []
    for start in starts:
        frames: list[np.ndarray] = []
        for index in range(int(start), min(frame_count, int(start) + span + 1), step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            scale = min(1.0, motion_width / max(1, gray.shape[1]))
            frames.append(cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        if len(frames) < 3:
            continue
        diagonal = float(np.hypot(frames[0].shape[0], frames[0].shape[1]))
        motions: list[np.ndarray] = []
        reliable: list[bool] = []
        for prev, curr in zip(frames, frames[1:]):
            estimated = _signed_global_motion(prev, curr)
            if estimated is None:
                motions.append(np.zeros(3, dtype=np.float64)); reliable.append(False)
            else:
                value, inlier_ratio = estimated
                value[:2] /= max(diagonal, 1.0)
                motions.append(value); reliable.append(inlier_ratio >= min_inlier)
        motion_array = np.asarray(motions, dtype=np.float64)
        reliable_array = np.asarray(reliable, dtype=bool)
        total_pairs += len(reliable_array)
        reliable_pairs += int(reliable_array.sum())
        if reliable_array.sum() < int(config.get("shake_min_reliable_pairs", 5)):
            continue
        evaluated += 1
        unstable, _ = classify_motion_burst(motion_array, reliable_array, config)
        if unstable:
            unstable_count += 1
            unstable_centers.append(int(start + span // 2))
    cap.release()
    return ShakeAnalysis(
        float(unstable_count / evaluated) if evaluated else 0.0,
        evaluated,
        unstable_count,
        float(reliable_pairs / total_pairs) if total_pairs else 0.0,
        tuple(unstable_centers),
    )


def apply_camera_shake_metrics(metrics: Any, path: str | Path, config: dict[str, Any]) -> None:
    result = analyze_camera_shake(path, config)
    metrics.shake_ratio = result.ratio
    metrics.shake_method = "dense_burst_high_frequency_residual_v2.1"
    metrics.shake_evaluated_bursts = result.evaluated_bursts
    metrics.shake_unstable_bursts = result.unstable_bursts
    metrics.shake_motion_reliability = result.reliable_pair_ratio
    if metrics.sample_indices and metrics.flag_timeline.get("shake") is not None:
        flags = [False] * len(metrics.sample_indices)
        samples = np.asarray(metrics.sample_indices)
        for center in result.unstable_centers:
            flags[int(np.argmin(np.abs(samples - center)))] = True
        metrics.flag_timeline["shake"] = flags
