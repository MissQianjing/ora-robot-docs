from __future__ import annotations

from typing import Any

from .models import QCResult, TrackMetrics, VideoMetrics


def _is_egostandard_sample(result: QCResult) -> bool:
    """Identify the standalone EgoStandard release, not EgoProStandard."""
    normalized_parts = {
        part.casefold()
        for part in str(result.video_path).replace("\\", "/").split("/")
        if part
    }
    return "egostandard" in normalized_parts


def _video_score(metrics: VideoMetrics) -> float:
    penalties = (
        0.25 * metrics.blur_ratio
        + 0.15 * metrics.dark_ratio
        + 0.15 * metrics.overexposed_ratio
        + 0.10 * metrics.low_information_ratio
        + 0.10 * metrics.duplicate_ratio
        + 0.10 * metrics.static_ratio
        + 0.15 * metrics.shake_ratio
    )
    return max(0.0, min(1.0, 1.0 - penalties))


def _track_score(metrics: TrackMetrics) -> float:
    if not metrics.available:
        return 0.0
    anomaly = max(
        metrics.discontinuity_ratio,
        metrics.velocity_outlier_ratio,
        metrics.acceleration_outlier_ratio,
        metrics.jerk_outlier_ratio,
        metrics.rotation_outlier_ratio,
    )
    return max(0.0, min(1.0, 0.65 * metrics.valid_ratio + 0.35 * (1.0 - anomaly)))


def _semantic_score(semantic: dict[str, Any]) -> float:
    if not semantic:
        return 0.0
    booleans = (
        semantic.get("is_egocentric"),
        semantic.get("has_operator_hands"),
        semantic.get("has_hand_object_interaction"),
        semantic.get("has_manipulable_object"),
        semantic.get("instruction_consistent"),
    )
    positives = [float(value) for value in booleans if isinstance(value, bool)]
    if not positives:
        return float(semantic.get("confidence", 0.5))
    return sum(positives) / len(positives)
def _trajectory_anomaly_ratio(track: Any) -> float:
    """返回轨迹各类异常比例中的最大值。"""
    return max(
        float(getattr(track, "discontinuity_ratio", 0.0)),
        float(getattr(track, "velocity_outlier_ratio", 0.0)),
        float(getattr(track, "acceleration_outlier_ratio", 0.0)),
        float(getattr(track, "jerk_outlier_ratio", 0.0)),
        float(getattr(track, "rotation_outlier_ratio", 0.0)),
        float(getattr(track, "biomechanical_outlier_ratio", 0.0)),
    )


def _trajectory_passes_review(
    track: Any,
    min_valid_ratio: float,
    max_anomaly_ratio: float,
    max_timestamp_gap_ratio: float,
    max_missing_run: int,
    max_missing_duration_seconds: float | None = None,
) -> bool:
    """
    判断一条轨迹是否足以清除基础视频 REVIEW。

    这里只判断轨迹质量，不修改轨迹本身的判定结果。
    """
    if not bool(getattr(track, "available", False)):
        return False

    if float(getattr(track, "valid_ratio", 0.0)) < min_valid_ratio:
        return False

    if not bool(getattr(track, "timestamp_monotonic", False)):
        return False

    if (
        float(getattr(track, "timestamp_gap_ratio", 0.0))
        >= max_timestamp_gap_ratio
    ):
        return False

    if max_missing_duration_seconds is not None:
        if (
            float(getattr(track, "max_missing_duration_seconds", 0.0))
            > max_missing_duration_seconds
        ):
            return False
    elif int(getattr(track, "max_missing_run", 0)) > max_missing_run:
        return False

    if _trajectory_anomaly_ratio(track) >= max_anomaly_ratio:
        return False

    return True


def _longest_flag_run_seconds(
    video: Any,
    flag_name: str,
) -> float | None:
    """
    计算 flag_timeline 中某一种问题最长的连续持续时间。

    返回 None 表示当前结果没有足够的时间线数据，不能安全清除 REVIEW。
    """
    timeline = getattr(video, "flag_timeline", None)
    sample_times = getattr(video, "sample_times_seconds", None)

    if not isinstance(timeline, dict):
        return None

    flags = timeline.get(flag_name)
    if not isinstance(flags, list) or not flags:
        return None

    if not isinstance(sample_times, list) or len(sample_times) < 2:
        return None

    longest = 0.0
    current = 0.0

    for position, flag in enumerate(flags):
        if position + 1 < len(sample_times):
            interval = max(
                0.0,
                float(sample_times[position + 1])
                - float(sample_times[position]),
            )
        else:
            fps = float(getattr(video, "fps", 0.0))
            interval = 1.0 / fps if fps > 0 else 0.0

        if bool(flag):
            current += interval
            longest = max(longest, current)
        else:
            current = 0.0

    return longest


def _camera_is_native(result: QCResult) -> bool:
    """确认相机轨迹来自数据集原生标注，而不是临时重建。"""
    module = (
        result.metadata
        .get("full_modules", {})
        .get("camera", {})
    )

    return (
        module.get("status") == "SKIPPED_NATIVE"
        and module.get("backend") == "dataset_native"
    )


def _resolve_review_candidates(
    result: QCResult,
    config: dict[str, Any],
) -> None:
    """
    在 VLM、A、G、C 全部检查完成后，复核三种基础视频 REVIEW。

    原始候选问题和清除结果都写入 metadata，便于追溯。
    """
    cfg = config.get("review_resolution", {})

    if not bool(cfg.get("enabled", True)):
        return

    candidates = {
        reason
        for reason in result.review_reasons
        if reason in {
            "mostly_static",
            "high_duplicate_ratio",
            "camera_motion_borderline",
            "unstable_camera_motion",
            "too_many_blurry_frames",
            "too_many_dark_frames",
            "too_many_overexposed_frames",
        }
    }

    result.metadata["review_candidates"] = sorted(candidates)
    resolutions: dict[str, str] = {}

    if not candidates:
        result.metadata["review_resolutions"] = resolutions
        return

    semantic = result.semantic or {}
    confidence = float(semantic.get("confidence", 0.0))
    min_vlm_confidence = float(
        cfg.get("min_vlm_confidence", 0.85)
    )

    vlm_confirms_interaction = (
        confidence >= min_vlm_confidence
        and semantic.get("has_hand_object_interaction") is True
        and semantic.get("has_manipulable_object") is True
    )

    vlm_confirms_complete_action = (
        vlm_confirms_interaction
        and semantic.get("action_complete") is True
    )

    # VLM只有达到最低置信度时，才允许参与候选问题复核。
    vlm_reliable = confidence >= min_vlm_confidence

    # 相机运动必须使用专用字段，不能用“存在手物交互”替代。
    vlm_camera_stable = (
        vlm_reliable
        and semantic.get("visually_unstable_camera_motion") is False
    )
    vlm_camera_unstable = (
        vlm_reliable
        and semantic.get("visually_unstable_camera_motion") is True
    )
    # A Zarr-only episode has no native camera trajectory.  In that case a
    # generic `false` is not enough to clear an alert: require the dedicated
    # short-burst camera-motion adjudication as well.
    camera_motion_verdict = semantic.get("camera_motion_conflict_verdict")
    try:
        camera_motion_confidence = float(
            semantic.get("camera_motion_conflict_confidence", 0.0)
        )
    except (TypeError, ValueError):
        camera_motion_confidence = 0.0
    vlm_camera_review_supports_normal = (
        camera_motion_verdict == "supports_g"
        and camera_motion_confidence >= float(
            cfg.get("min_vlm_camera_motion_confidence", min_vlm_confidence)
        )
    )

    # 模糊、光照和长时间空闲分别使用自己的专用字段。
    vlm_blur_acceptable = (
        vlm_reliable
        and semantic.get("blur_affects_observation") is False
    )
    vlm_blur_problem = (
        vlm_reliable
        and semantic.get("blur_affects_observation") is True
    )

    vlm_lighting_acceptable = (
        vlm_reliable
        and semantic.get("lighting_affects_observation") is False
    )
    vlm_lighting_problem = (
        vlm_reliable
        and semantic.get("lighting_affects_observation") is True
    )

    vlm_no_long_idle = (
        vlm_reliable
        and semantic.get("long_idle_period_present") is False
    )
    vlm_long_idle = (
        vlm_reliable
        and semantic.get("long_idle_period_present") is True
    )

    # V/G相机运动冲突的专用裁决结果。
    camera_conflict_verdict = semantic.get(
        "camera_motion_conflict_verdict"
    )
    try:
        camera_conflict_confidence = float(
            semantic.get("camera_motion_conflict_confidence", 0.0)
        )
    except (TypeError, ValueError):
        camera_conflict_confidence = 0.0

    # 兼容模型返回百分制置信度，例如90表示0.90。
    if 1.0 < camera_conflict_confidence <= 100.0:
        camera_conflict_confidence /= 100.0
    elif not 0.0 <= camera_conflict_confidence <= 1.0:
        camera_conflict_confidence = 0.0

    camera_conflict_reliable = (
        camera_conflict_confidence >= min_vlm_confidence
    )
    vlm_supports_v_camera = (
        camera_conflict_reliable
        and camera_conflict_verdict == "supports_v"
    )
    vlm_supports_g_camera = (
        camera_conflict_reliable
        and camera_conflict_verdict == "supports_g"
    )

    gate_reasons = (
        result.metadata
        .get("vlm_gate", {})
        .get("reasons", [])
    )
    has_v_g_camera_conflict = (
        "V_G_CAMERA_MOTION_CONFLICT" in gate_reasons
    )

    max_anomaly_ratio = float(
        cfg.get("max_trajectory_anomaly_ratio", 0.10)
    )
    max_timestamp_gap_ratio = float(
        cfg.get("max_timestamp_gap_ratio", 0.05)
    )
    max_missing_run = int(cfg.get("max_missing_run", 30))
    max_missing_duration = cfg.get("max_missing_duration_seconds")
    max_missing_duration = (
        float(max_missing_duration) if max_missing_duration is not None else None
    )

    hand_passes = _trajectory_passes_review(
        result.hand,
        min_valid_ratio=float(
            cfg.get("min_hand_valid_ratio", 0.35)
        ),
        max_anomaly_ratio=max_anomaly_ratio,
        max_timestamp_gap_ratio=max_timestamp_gap_ratio,
        max_missing_run=max_missing_run,
        max_missing_duration_seconds=max_missing_duration,
    )
    
    
    static_hand_passes = _trajectory_passes_review(
        result.hand,
        min_valid_ratio=float(
            cfg.get("min_hand_valid_ratio", 0.35)
        ),
        max_anomaly_ratio=float(
            cfg.get("max_static_clear_trajectory_anomaly_ratio", 0.25)
        ),
        max_timestamp_gap_ratio=max_timestamp_gap_ratio,
        max_missing_run=max_missing_run,
        max_missing_duration_seconds=max_missing_duration,
    )

    camera_passes = _trajectory_passes_review(
        result.camera,
        min_valid_ratio=float(
            cfg.get("min_camera_valid_ratio", 0.35)
        ),
        max_anomaly_ratio=max_anomaly_ratio,
        max_timestamp_gap_ratio=max_timestamp_gap_ratio,
        max_missing_run=max_missing_run,
        max_missing_duration_seconds=max_missing_duration,
    )

    # 1. mostly_static
    if "mostly_static" in candidates:
        if vlm_confirms_interaction:
            result.review_reasons.remove("mostly_static")
            resolutions["mostly_static"] = (
                "CLEARED_BY_VLM_HAND_OBJECT_INTERACTION"
            )
        #elif hand_passes:
        elif static_hand_passes:
            result.review_reasons.remove("mostly_static")
            resolutions["mostly_static"] = (
                "CLEARED_BY_VALID_HAND_TRAJECTORY"
            )
        else:
            resolutions["mostly_static"] = (
                "KEPT_NO_RELIABLE_OPERATION_EVIDENCE"
            )

    # 2. high_duplicate_ratio
    if "high_duplicate_ratio" in candidates:
        longest_duplicate_run = _longest_flag_run_seconds(
            result.video,
            "duplicate",
        )
        max_duplicate_run = float(
            cfg.get("max_duplicate_run_seconds", 2.0)
        )

        if (
            vlm_confirms_complete_action
            and longest_duplicate_run is not None
            and longest_duplicate_run <= max_duplicate_run
        ):
            result.review_reasons.remove("high_duplicate_ratio")
            resolutions["high_duplicate_ratio"] = (
                "CLEARED_BY_COMPLETE_ACTION_AND_NO_LONG_DUPLICATE_RUN"
            )
        elif longest_duplicate_run is None:
            resolutions["high_duplicate_ratio"] = (
                "KEPT_DUPLICATE_TIMELINE_UNAVAILABLE"
            )
        elif longest_duplicate_run > max_duplicate_run:
            resolutions["high_duplicate_ratio"] = (
                "KEPT_LONG_CONTIGUOUS_DUPLICATE_RUN"
            )
        else:
            resolutions["high_duplicate_ratio"] = (
                "KEPT_COMPLETE_ACTION_NOT_CONFIRMED"
            )

        result.metadata["longest_duplicate_run_seconds"] = (
            longest_duplicate_run
        )

    # 3. camera_motion_borderline
    # 临界抖动由VLM直接检查画面是否真的影响操作观察。
    if "camera_motion_borderline" in candidates:
        if vlm_camera_stable:
            result.review_reasons.remove("camera_motion_borderline")
            resolutions["camera_motion_borderline"] = (
                "CLEARED_BY_VLM_VISUAL_CAMERA_STABILITY"
            )
        elif vlm_camera_unstable:
            resolutions["camera_motion_borderline"] = (
                "KEPT_VISUAL_CAMERA_INSTABILITY_CONFIRMED_BY_VLM"
            )
        else:
            resolutions["camera_motion_borderline"] = (
                "KEPT_VISUAL_CAMERA_STABILITY_NOT_CONFIRMED"
            )

    # 4. unstable_camera_motion
    if "unstable_camera_motion" in candidates:
        require_native = bool(
            cfg.get("require_native_camera_for_shake_clear", True)
        )
        native_ok = _camera_is_native(result)

        if has_v_g_camera_conflict:
            # 存在V/G冲突时，必须使用专用三选一裁决。
            if (
                vlm_supports_g_camera
                and camera_passes
                and (native_ok or not require_native)
            ):
                result.review_reasons.remove("unstable_camera_motion")
                resolutions["unstable_camera_motion"] = (
                    "CLEARED_BY_VLM_CONFLICT_VERDICT_SUPPORTS_G"
                )
            elif vlm_supports_v_camera:
                resolutions["unstable_camera_motion"] = (
                    "KEPT_BY_VLM_CONFLICT_VERDICT_SUPPORTS_V"
                )
            elif camera_conflict_verdict == "uncertain":
                resolutions["unstable_camera_motion"] = (
                    "KEPT_VLM_CONFLICT_VERDICT_UNCERTAIN"
                )
            elif not camera_conflict_reliable:
                resolutions["unstable_camera_motion"] = (
                    "KEPT_VLM_CONFLICT_CONFIDENCE_INSUFFICIENT"
                )
            else:
                resolutions["unstable_camera_motion"] = (
                    "KEPT_VLM_CONFLICT_VERDICT_INVALID"
                )
        else:
            # 没有V/G冲突时，继续使用普通视觉稳定性字段。
            require_camera_verdict = bool(
                cfg.get("require_vlm_camera_motion_verdict", False)
            )
            if (
                vlm_camera_stable
                # Datasets such as EgoVerse provide visual evidence but no
                # native camera trajectory.  Their dataset profile can opt
                # into VLM-only clearance; legacy datasets remain protected
                # by the default require_native_camera_for_shake_clear=true.
                and (camera_passes or not require_native)
                and (native_ok or not require_native)
                and (
                    not require_camera_verdict
                    or vlm_camera_review_supports_normal
                )
            ):
                result.review_reasons.remove("unstable_camera_motion")
                resolutions["unstable_camera_motion"] = (
                    "CLEARED_BY_VLM_AND_STABLE_NATIVE_CAMERA_TRAJECTORY"
                    if native_ok
                    else "CLEARED_BY_VLM_AND_STABLE_CAMERA_TRAJECTORY"
                )
            elif vlm_camera_unstable:
                resolutions["unstable_camera_motion"] = (
                    "KEPT_VISUAL_CAMERA_INSTABILITY_CONFIRMED_BY_VLM"
                )
            elif require_camera_verdict and camera_motion_verdict == "supports_v":
                resolutions["unstable_camera_motion"] = (
                    "KEPT_VLM_SHORT_BURST_CONFIRMS_SHAKE"
                )
            elif require_camera_verdict and camera_motion_verdict == "uncertain":
                resolutions["unstable_camera_motion"] = (
                    "KEPT_VLM_SHORT_BURST_UNCERTAIN"
                )
            elif require_camera_verdict:
                resolutions["unstable_camera_motion"] = (
                    "KEPT_VLM_SHORT_BURST_NOT_CONFIRMED"
                )
            else:
                resolutions["unstable_camera_motion"] = (
                    "KEPT_VLM_CAMERA_STABILITY_NOT_CONFIRMED"
                )

    # 5. too_many_blurry_frames
    if "too_many_blurry_frames" in candidates:
        # EgoStandard: VLM may clear moderate blur (75%-85%), but six uniform
        # frames are too sparse to overrule a high-blur (85%-95%) alert.
        if _is_egostandard_sample(result) and result.video.blur_ratio >= 0.85:
            resolutions["too_many_blurry_frames"] = (
                "KEPT_EGOSTANDARD_HIGH_BLUR_UNIFORM_VLM_INSUFFICIENT"
            )
        elif vlm_blur_acceptable:
            result.review_reasons.remove("too_many_blurry_frames")
            resolutions["too_many_blurry_frames"] = (
                "CLEARED_BY_VLM_BLUR_NOT_AFFECTING_OBSERVATION"
            )
        elif vlm_blur_problem:
            resolutions["too_many_blurry_frames"] = (
                "KEPT_BLUR_AFFECTS_OBSERVATION"
            )
        else:
            resolutions["too_many_blurry_frames"] = (
                "KEPT_BLUR_IMPACT_NOT_CONFIRMED"
            )

    # 6. too_many_dark_frames / too_many_overexposed_frames
    for lighting_reason in (
        "too_many_dark_frames",
        "too_many_overexposed_frames",
    ):
        if lighting_reason not in candidates:
            continue

        if vlm_lighting_acceptable:
            result.review_reasons.remove(lighting_reason)
            resolutions[lighting_reason] = (
                "CLEARED_BY_VLM_LIGHTING_NOT_AFFECTING_OBSERVATION"
            )
        elif vlm_lighting_problem:
            resolutions[lighting_reason] = (
                "KEPT_LIGHTING_AFFECTS_OBSERVATION"
            )
        else:
            resolutions[lighting_reason] = (
                "KEPT_LIGHTING_IMPACT_NOT_CONFIRMED"
            )

    result.metadata["review_resolutions"] = resolutions


def decide(result: QCResult, config: dict[str, Any]) -> QCResult:
    video_cfg = config.get("video", {})
    trajectory_cfg = config.get("trajectory", {})
    semantic_cfg = config.get("semantic", {})
    cross_cfg = config.get("cross_modal", {})
    robot_cfg = config.get("robot", {})
    decision_cfg = config.get("decision", {})
    vagc_cfg = config.get("vagc", {})
    a_cfg = vagc_cfg.get("a", {})
    g_cfg = vagc_cfg.get("g", {})
    c_cfg = vagc_cfg.get("c", {})
    g_enabled = bool(g_cfg.get("enabled", False))
    c_enabled = bool(c_cfg.get("enabled", False))
    full_modules = result.metadata.get("full_modules", {})
    for module_name, module in full_modules.items():
        if module.get("status") == "FAILED":
            result.review_reasons.append(f"full_{module_name}_failed")

    v = result.video
    if not v.available:
        result.reject_reasons.append("video_missing")
    elif not v.open_ok:
        result.reject_reasons.append("video_cannot_open")
    else:
        if v.width < int(video_cfg.get("min_width", 320)):
            result.reject_reasons.append("resolution_too_low")
        if v.height < int(video_cfg.get("min_height", 240)):
            result.reject_reasons.append("resolution_too_low")
        if v.fps < float(video_cfg.get("min_fps", 5.0)):
            result.reject_reasons.append("fps_too_low")
        if v.duration_seconds < float(video_cfg.get("min_duration_seconds", 1.0)):
            result.reject_reasons.append("duration_too_short")
        if v.sample_decode_error_ratio > float(
            video_cfg.get("max_decode_error_ratio", 0.01)
        ):
            result.reject_reasons.append("decode_error_ratio_high")
        for metric_name, reason in (
            ("blur_ratio", "too_many_blurry_frames"),
            ("dark_ratio", "too_many_dark_frames"),
            ("overexposed_ratio", "too_many_overexposed_frames"),
        ):
            reject_threshold = float(
                video_cfg.get(f"reject_{metric_name}", 0.80)
            )
            review_threshold = float(
                video_cfg.get(f"review_{metric_name}", 0.30)
            )
            value = float(getattr(v, metric_name))
            if value >= reject_threshold:
                result.reject_reasons.append(reason)
            elif value >= review_threshold:
                result.review_reasons.append(reason)
        reject_duplicate = video_cfg.get("reject_duplicate_ratio")
        if reject_duplicate is not None and v.duplicate_ratio >= float(
            reject_duplicate
        ):
            result.reject_reasons.append("high_duplicate_ratio")
        elif v.duplicate_ratio >= float(
            video_cfg.get("review_duplicate_ratio", 0.70)
        ):
            result.review_reasons.append("high_duplicate_ratio")
        reject_static = video_cfg.get("reject_static_ratio")
        if reject_static is not None and v.static_ratio >= float(reject_static):
            result.reject_reasons.append("mostly_static")
        elif v.static_ratio >= float(video_cfg.get("review_static_ratio", 0.90)):
            result.review_reasons.append("mostly_static")
        #borderline_shake = float(
            #video_cfg.get("borderline_shake_ratio", 0.15)
        #)
        review_shake = float(
            video_cfg.get("review_shake_ratio", 0.20)
        )

        reject_shake = video_cfg.get("reject_shake_ratio")
        if reject_shake is not None and v.shake_ratio >= float(reject_shake):
            result.reject_reasons.append("unstable_camera_motion")
        elif v.shake_ratio >= review_shake:
            result.review_reasons.append("unstable_camera_motion")
        #elif v.shake_ratio >= borderline_shake:
            #result.review_reasons.append("camera_motion_borderline")

    for name, track in (("hand", result.hand), ("camera", result.camera)):
        if not g_enabled:
            continue
        if not track.available:
            if trajectory_cfg.get(f"require_{name}", False):
                result.reject_reasons.append(f"{name}_trajectory_missing")
            continue
        min_valid = float(trajectory_cfg.get(f"min_{name}_valid_ratio", 0.20))
        review_valid = float(
            trajectory_cfg.get(f"review_{name}_valid_ratio", 0.35)
        )
        if track.valid_ratio < min_valid:
            result.reject_reasons.append(f"{name}_valid_ratio_too_low")
        elif track.valid_ratio < review_valid:
            result.review_reasons.append(f"{name}_valid_ratio_low")
        #anomaly = max(
            #track.discontinuity_ratio,
            #track.velocity_outlier_ratio,
            #track.acceleration_outlier_ratio,
            #track.jerk_outlier_ratio,
            #track.rotation_outlier_ratio,
            #track.biomechanical_outlier_ratio,
        #)
        #if anomaly >= float(trajectory_cfg.get("reject_anomaly_ratio", 0.25)):
            #result.reject_reasons.append(f"{name}_trajectory_unstable")
        #elif anomaly >= float(
            #trajectory_cfg.get("review_anomaly_ratio", 0.10)
        #):
            #result.review_reasons.append(f"{name}_trajectory_suspicious")
        # 可作为硬质量问题的证据：
        # 真正短时回跳、旋转突跳、手部几何结构异常。
        hard_anomaly = max(
            track.discontinuity_ratio,
            track.rotation_outlier_ratio,
            track.biomechanical_outlier_ratio,
        )
        
        if hard_anomaly >= float(
            trajectory_cfg.get("reject_anomaly_ratio", 0.25)
        ):
            result.reject_reasons.append(f"{name}_trajectory_unstable")
        elif hard_anomaly >= float(
            trajectory_cfg.get("review_anomaly_ratio", 0.10)
        ):
            result.review_reasons.append(f"{name}_trajectory_suspicious")
        
        # 加速度 / jerk 高可能来自正常操作。
        # 只允许提示 REVIEW，不能单独 REJECT。
        motion_anomaly = max(
            track.acceleration_outlier_ratio,
            track.jerk_outlier_ratio,
        )
        
        if motion_anomaly >= float(
            trajectory_cfg.get("review_motion_anomaly_ratio", 0.25)
        ):
            result.review_reasons.append(f"{name}_motion_profile_unusual")
        if not track.timestamp_monotonic:
            result.reject_reasons.append(f"{name}_timestamps_not_monotonic")
        if track.timestamp_gap_ratio >= float(
            trajectory_cfg.get("review_timestamp_gap_ratio", 0.05)
        ):
            result.review_reasons.append(f"{name}_timestamp_gaps")
        max_missing_duration = trajectory_cfg.get(
            "review_max_missing_duration_seconds"
        )
        if max_missing_duration is not None:
            has_long_missing_segment = (
                track.max_missing_duration_seconds > float(max_missing_duration)
            )
        else:
            max_missing = int(trajectory_cfg.get("review_max_missing_run", 30))
            has_long_missing_segment = track.max_missing_run > max_missing
        if has_long_missing_segment:
            result.review_reasons.append(f"{name}_long_missing_segment")

    if result.structure.available:
        if not result.structure.parse_ok:
            result.reject_reasons.append("structure_invalid")
        if result.structure.missing_required:
            result.reject_reasons.append("required_modality_missing")
        result.review_reasons.extend(result.structure.warnings)

    annotation = result.annotation
    if a_cfg.get("enabled", False):
        missing_policy = str(a_cfg.get("missing_policy", "na"))
        if not annotation.available:
            if missing_policy == "reject":
                result.reject_reasons.append("annotation_missing")
            elif missing_policy == "review":
                result.review_reasons.append("annotation_missing")
        elif not annotation.parse_ok:
            result.review_reasons.append("annotation_invalid")
        result.review_reasons.extend(annotation.warnings)

    semantic = result.semantic
    if semantic:
        confidence = float(semantic.get("confidence", 0.0))
        hard_conf = float(semantic_cfg.get("hard_confidence", 0.85))
        robot_aware = bool(semantic_cfg.get("robot_aware", False))
        negative_checks = (
            (
                "is_egocentric",
                "not_human_or_robot_egocentric" if robot_aware else "not_egocentric",
            ),
            (
                "has_hand_object_interaction",
                "no_human_or_robot_end_effector_object_interaction"
                if robot_aware else "no_hand_object_interaction",
            ),
            ("has_manipulable_object", "no_manipulable_object"),
            ("instruction_consistent", "instruction_video_mismatch"),
        )
        if bool(semantic_cfg.get("allow_external_camera", False)):
            negative_checks = tuple(
                item for item in negative_checks if item[0] != "is_egocentric"
            )
        if robot_aware and bool(semantic_cfg.get("require_operator_hands", False)):
            negative_checks = (
                (
                    "has_operator_hands",
                    "no_human_or_robot_end_effector_visible",
                ),
            ) + negative_checks
        for key, reason in negative_checks:
            if key == "instruction_consistent" and not a_cfg.get("enabled", False):
                continue
            # InternVL can correctly identify a robot grasp in its explanation
            # and interaction field while conservatively marking the small or
            # occluded gripper as not visible.  An affirmed robot/human-object
            # interaction is stronger evidence than this visibility field.
            if (
                robot_aware
                and key == "has_operator_hands"
                and semantic.get("has_hand_object_interaction") is True
            ):
                continue
            if semantic.get(key) is False:
                target = (
                    result.reject_reasons
                    if confidence >= hard_conf
                    else result.review_reasons
                )
                target.append(reason)
        if semantic.get("only_walking") is True:
            target = (
                result.reject_reasons
                if confidence >= hard_conf
                else result.review_reasons
            )
            target.append("walking_only")
        if semantic.get("prominent_non_operator_hands") is True:
            result.review_reasons.append("non_operator_hands_present")
    elif semantic_cfg.get("required", False):
        result.review_reasons.append("semantic_result_missing")

    cross = result.cross_modal
    if cross.available:
        if g_enabled and not cross.temporal_alignment_ok:
            target = (
                result.reject_reasons
                if cross_cfg.get("require_temporal_alignment", False)
                else result.review_reasons
            )
            target.append("cross_modal_timing_mismatch")
        if a_cfg.get("enabled", False) and cross.instruction_consistent is False:
            result.reject_reasons.append("instruction_video_mismatch")
        if c_enabled and cross.state_motion_consistent is False:
            if str(result.dataset).lower() == "bridgedatav2":
                result.review_reasons.append("state_video_motion_mismatch")
            else:
                result.reject_reasons.append("state_video_motion_mismatch")
        if (
            cross.reprojection_available
            and cross.reprojection_in_frame_ratio
            < float(cross_cfg.get("min_reprojection_in_frame_ratio", 0.70))
        ):
            result.review_reasons.append("hand_reprojection_suspicious")
        non_decision_warnings = {
            "egodemo_motion_proxy_not_calibrated_reprojection",
        }
        result.review_reasons.extend(
            warning for warning in cross.warnings
            if warning not in non_decision_warnings
        )

    # Video-Action is its own cross-modal check, not part of legacy C.
    # Keep first-version failures conservative: they trigger REVIEW, never a
    # hard REJECT and never a VLM request (VLM cannot inspect the action data).
    if cross.applicable:
        if cross.status == "MISMATCH":
            # EgoVerse V-C is a new, calibration-stage alignment check.  Keep
            # its first runs review-only; the mature EgoDex Video-Action rule
            # keeps its existing reject behaviour.
            is_egoverse_vc = str(cross.motion_source or "").startswith("EgoVerse")
            is_bridge_vc = str(result.dataset).lower() == "bridgedatav2"
            is_egostandard_vc = _is_egostandard_sample(result)
            is_abc130k_vc = (
                str(result.dataset).lower().replace("-", "").replace("_", "")
                == "abc130k"
            )
            vc_policy = str(cross_cfg.get("video_control_mismatch_policy", "review"))
            if (
                is_egoverse_vc
                or is_bridge_vc
                or is_egostandard_vc
                or is_abc130k_vc
            ) and vc_policy != "reject":
                result.review_reasons.append(
                    "video_action_motion_mismatch"
                    if is_egostandard_vc
                    else "video_control_motion_mismatch"
                )
            else:
                result.reject_reasons.append("video_action_motion_mismatch")
        elif cross.status == "INCONCLUSIVE":
            result.review_reasons.append("video_action_inconclusive")
        elif cross.status == "ERROR":
            result.review_reasons.append("video_action_check_failed")

    robot = result.robot
    if c_enabled and robot.available:
        if robot.valid_ratio < float(robot_cfg.get("min_valid_ratio", 0.95)):
            result.reject_reasons.append("robot_state_valid_ratio_too_low")
        if not robot.timestamp_monotonic:
            result.reject_reasons.append("robot_timestamps_not_monotonic")
        robot_anomaly = max(
            robot.velocity_outlier_ratio,
            robot.acceleration_outlier_ratio,
            robot.jerk_outlier_ratio,
        )
        if robot_anomaly >= float(robot_cfg.get("reject_anomaly_ratio", 0.25)):
            result.reject_reasons.append("robot_state_unstable")
        elif robot_anomaly >= float(robot_cfg.get("review_anomaly_ratio", 0.10)):
            result.review_reasons.append("robot_state_suspicious")
    elif c_enabled and robot_cfg.get("required", False):
        result.reject_reasons.append("robot_state_missing")
    
    # VLM、A、G、C 全部完成后，复核基础视频产生的候选 REVIEW
    _resolve_review_candidates(result, config)
    
    components: list[tuple[float, float]] = []
    weights = decision_cfg.get("weights", {})
    if v.available and v.open_ok:
        components.append((_video_score(v), float(weights.get("video", 0.35))))
    if g_enabled and result.hand.available:
        components.append(
            (_track_score(result.hand), float(weights.get("hand", 0.25)))
        )
    if g_enabled and result.camera.available:
        components.append(
            (_track_score(result.camera), float(weights.get("camera", 0.15)))
        )
    if semantic:
        components.append(
            (_semantic_score(semantic), float(weights.get("semantic", 0.25)))
        )
    denominator = sum(weight for _, weight in components)
    result.quality_score = (
        sum(score * weight for score, weight in components) / denominator
        if denominator > 0
        else 0.0
    )

    result.reject_reasons = sorted(set(result.reject_reasons))
    result.review_reasons = sorted(set(result.review_reasons))
    result.hard_fail = bool(result.reject_reasons)
    if result.hard_fail:
        result.decision = "REJECT"
    elif result.review_reasons:
        result.decision = "REVIEW"
    elif result.quality_score >= float(decision_cfg.get("pass_score", 0.75)):
        result.decision = "PASS"
    elif result.quality_score >= float(decision_cfg.get("review_score", 0.50)):
        result.decision = "REVIEW"
        result.review_reasons.append("quality_score_borderline")
    else:
        result.decision = "REJECT"
        result.reject_reasons.append("quality_score_too_low")
        result.hard_fail = True
    from .qc_report import build_qc_report
    result.qc_report = build_qc_report(result, config)
    return result
