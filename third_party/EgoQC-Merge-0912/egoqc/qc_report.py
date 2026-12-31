from __future__ import annotations

from copy import deepcopy
from typing import Any

from .models import QCResult


CATALOG: dict[str, tuple[str, str]] = {
    "content_risk": ("qc_risk", "purge"),
    "file": ("qc_packet", "retain"),
    "channel": ("qc_packet", "retain"),
    "fps": ("qc_packet", "retain"),
    "frame_drop": ("qc_packet", "retain"),
    "motion_semantic": ("qc_packet", "retain"),
    "temporal": ("qc_packet", "retain"),
    "occlusion": ("qc_capture", "retain"),
    "hand_out_of_frame": ("qc_capture", "retain"),
    "task_duration": ("qc_capture", "retain"),
    "silence": ("qc_capture", "retain"),
    "hands_out_of_stereo": ("qc_capture", "retain"),
    "blur": ("qc_capture", "retain"),
    "dark": ("qc_capture", "retain"),
    "overexpose": ("qc_capture", "retain"),
    "duplicate": ("qc_capture", "retain"),
    "static": ("qc_capture", "retain"),
    "shake": ("qc_capture", "retain"),
    "sop_compliance": ("qc_task", "retain"),
    "palm_facing_camera": ("qc_task", "retain"),
    "other_hands": ("qc_task", "retain"),
    "task_complete": ("qc_task", "retain"),
    "contact_visible": ("qc_task", "retain"),
    "video_action_consistency": ("qc_task", "retain"),
    "task_segment_format": ("qc_biz", "retain"),
}

DEFAULT_IMPLEMENTED = {
    "file", "channel", "fps", "frame_drop", "temporal", "hand_out_of_frame",
    "task_duration", "silence", "blur", "dark", "overexpose", "duplicate",
    "static", "shake", "other_hands", "task_complete",
    "video_action_consistency",
}


def _item(key: str, status: str, reason: str, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    stage, on_fail = CATALOG[key]
    value: dict[str, Any] = {
        "key": key, "stage": stage, "on_fail": on_fail,
        "status": status, "reason": reason,
    }
    if metrics:
        value["metrics"] = metrics
    return value


def _enabled(config: dict[str, Any], key: str) -> bool:
    report = config.get("qc_report", {})
    checks = report.get("checks", {})
    if key in checks:
        value = checks[key]
        return bool(value.get("enabled")) if isinstance(value, dict) else bool(value)
    return bool(report.get("enabled", True) and key in DEFAULT_IMPLEMENTED)


def _ratio_check(result: QCResult, config: dict[str, Any], key: str) -> dict[str, Any]:
    video = result.video
    names = {
        "blur": ("blur_ratio", "reject_blur_ratio"),
        "dark": ("dark_ratio", "reject_dark_ratio"),
        "overexpose": ("overexposed_ratio", "reject_overexposed_ratio"),
        "duplicate": ("duplicate_ratio", "reject_duplicate_ratio"),
        "static": ("static_ratio", "reject_static_ratio"),
        "shake": ("shake_ratio", "reject_shake_ratio"),
    }
    metric_name, threshold_name = names[key]
    if not video.available or not video.open_ok or video.sampled_frames <= 0:
        return _item(key, "UNKNOWN", "sampled_frames_unavailable")
    threshold = config.get("video", {}).get(threshold_name)
    if threshold is None:
        return _item(key, "SKIP", "fail_threshold_not_configured")
    value = float(getattr(video, metric_name))
    maximum = float(threshold)
    ok = value < maximum
    return _item(
        key, "PASS" if ok else "FAIL",
        "within_threshold" if ok else "ratio_exceeds_threshold",
        {metric_name: value, f"max_{metric_name}": maximum, "sampled_frames": video.sampled_frames},
    )


def build_qc_report(result: QCResult, config: dict[str, Any]) -> dict[str, Any]:
    video = result.video
    structure = result.structure
    semantic = result.semantic
    video_cfg = config.get("video", {})
    checks: list[dict[str, Any]] = []

    for key in CATALOG:
        if not _enabled(config, key):
            checks.append(_item(key, "SKIP", "not_enabled_or_not_implemented"))
        elif key == "file":
            if not video.available:
                checks.append(_item(key, "FAIL", "video_missing"))
            elif not video.open_ok:
                checks.append(_item(key, "FAIL", "video_cannot_open"))
            elif video.sample_decode_error_ratio > float(video_cfg.get("max_decode_error_ratio", 0.01)):
                checks.append(_item(key, "FAIL", "decode_error_ratio_high", {"decode_error_ratio": video.sample_decode_error_ratio}))
            else:
                checks.append(_item(key, "PASS", "video_readable"))
        elif key == "channel":
            if not structure.available:
                checks.append(_item(key, "UNKNOWN", "structure_evidence_unavailable"))
            elif not structure.parse_ok or structure.missing_required:
                checks.append(_item(key, "FAIL", "required_channel_missing_or_invalid", {"missing_required": list(structure.missing_required)}))
            else:
                checks.append(_item(key, "PASS", "required_channels_present"))
        elif key == "fps":
            minimum = float(video_cfg.get("min_fps", 5.0))
            if video.fps <= 0:
                checks.append(_item(key, "UNKNOWN", "fps_unavailable"))
            else:
                ok = video.fps >= minimum
                checks.append(_item(key, "PASS" if ok else "FAIL", "within_range" if ok else "fps_too_low", {"fps": video.fps, "min_fps": minimum}))
        elif key in {"frame_drop", "temporal"}:
            tracks = [track for track in (result.hand, result.camera) if track.available]
            if not tracks:
                checks.append(_item(key, "UNKNOWN", "timestamp_evidence_unavailable"))
            elif key == "temporal":
                ok = all(track.timestamp_monotonic for track in tracks)
                checks.append(_item(key, "PASS" if ok else "FAIL", "timestamps_monotonic" if ok else "timestamp_rollback"))
            else:
                maximum = float(config.get("trajectory", {}).get("max_timestamp_gap_ratio", 0.05))
                value = max(float(track.timestamp_gap_ratio) for track in tracks)
                ok = value <= maximum
                checks.append(_item(key, "PASS" if ok else "FAIL", "within_threshold" if ok else "frame_drop_ratio_high", {"timestamp_gap_ratio": value, "max_timestamp_gap_ratio": maximum}))
        elif key == "task_duration":
            minimum = float(video_cfg.get("min_duration_seconds", 1.0))
            maximum = video_cfg.get("max_duration_seconds")
            if video.duration_seconds <= 0:
                checks.append(_item(key, "UNKNOWN", "duration_unavailable"))
            else:
                ok = video.duration_seconds >= minimum and (maximum is None or video.duration_seconds <= float(maximum))
                checks.append(_item(key, "PASS" if ok else "FAIL", "within_range" if ok else "duration_out_of_range", {"duration_seconds": video.duration_seconds, "min_duration_seconds": minimum, "max_duration_seconds": maximum}))
        elif key in {"blur", "dark", "overexpose", "duplicate", "static", "shake"}:
            checks.append(_ratio_check(result, config, key))
        elif key == "hand_out_of_frame":
            value = semantic.get("has_operator_hands")
            checks.append(_item(key, "UNKNOWN" if value is None else ("PASS" if value else "FAIL"), "vlm_unavailable_or_uncertain" if value is None else ("operator_hands_visible" if value else "operator_hands_not_visible"), {"confidence": semantic.get("confidence")}))
        elif key == "silence":
            value = semantic.get("long_idle_period_present")
            checks.append(_item(key, "UNKNOWN" if value is None else ("FAIL" if value else "PASS"), "vlm_unavailable_or_uncertain" if value is None else ("long_idle_period_present" if value else "no_long_idle_period"), {"confidence": semantic.get("confidence")}))
        elif key == "other_hands":
            value = semantic.get("prominent_non_operator_hands")
            checks.append(_item(key, "UNKNOWN" if value is None else ("FAIL" if value else "PASS"), "vlm_unavailable_or_uncertain" if value is None else ("non_operator_hands_present" if value else "no_prominent_non_operator_hands"), {"evidence": semantic.get("non_operator_hands_evidence", []), "confidence": semantic.get("confidence")}))
        elif key == "task_complete":
            value = semantic.get("action_complete")
            checks.append(_item(key, "UNKNOWN" if value is None else ("PASS" if value else "FAIL"), "vlm_unavailable_or_uncertain" if value is None else ("action_complete" if value else "action_incomplete"), {"confidence": semantic.get("confidence")}))
        elif key == "video_action_consistency":
            cross = result.cross_modal
            if not cross.applicable:
                checks.append(_item(key, "SKIP", "not_applicable"))
            elif cross.status == "CONSISTENT":
                checks.append(_item(key, "PASS", "motion_consistent"))
            elif cross.status == "MISMATCH":
                checks.append(_item(key, "FAIL", "motion_mismatch"))
            else:
                checks.append(_item(key, "UNKNOWN", f"motion_{str(cross.status).lower()}"))

    return {
        "schema_version": "1.0",
        "spec_version": result.metadata.get("quality_standard_version", "default_v1"),
        "config_fingerprint": result.metadata.get("config_fingerprint"),
        "criteria_snapshot": deepcopy(config.get("qc_report", {})),
        "checks": checks,
    }
