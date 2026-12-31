from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class VideoMetrics:
    available: bool = False
    open_ok: bool = False
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frame_count: int = 0
    duration_seconds: float = 0.0
    sampled_frames: int = 0
    sample_decode_error_ratio: float = 0.0
    blur_ratio: float = 0.0
    dark_ratio: float = 0.0
    overexposed_ratio: float = 0.0
    low_information_ratio: float = 0.0
    duplicate_ratio: float = 0.0
    static_ratio: float = 0.0
    shake_ratio: float = 0.0
    shake_method: str = "dense_burst_high_frequency_residual_v2.1"
    shake_evaluated_bursts: int = 0
    shake_unstable_bursts: int = 0
    shake_motion_reliability: float = 0.0
    mean_brightness: float = 0.0
    mean_blur_score: float = 0.0
    blur_threshold_used: float = 0.0
    # 用于定位局部异常发生时间
    sample_indices: list[int] = field(default_factory=list)
    sample_times_seconds: list[float] = field(default_factory=list)
    flag_timeline: dict[str, list[bool]] = field(default_factory=dict)
    # Video-Action motion recorded during the existing V pass: native hand
    # projection enables hand-ROI motion without a second video decode.
    motion_scores: list[float] = field(default_factory=list)
    # For native hand projection datasets, the Video-Action reference is kept
    # in the same 2D image coordinate system as optical flow.
    motion_reference_scores: list[float] = field(default_factory=list)
    motion_times_seconds: list[float] = field(default_factory=list)
    motion_valid: list[bool] = field(default_factory=list)
    motion_scope: str = "full_frame"
    motion_method: str = "frame_difference"
    # Optional second motion signal used by EgoStandard consensus checks.
    # It is collected during the same decode and never emits a warning by
    # itself; only agreement between both methods affects the decision.
    motion_alternate_scores: list[float] = field(default_factory=list)
    motion_alternate_reference_scores: list[float] = field(default_factory=list)
    motion_alternate_valid: list[bool] = field(default_factory=list)
    motion_alternate_method: str | None = None


@dataclass
class TrackMetrics:
    available: bool = False
    source_key: str | None = None
    frames: int = 0
    valid_ratio: float = 0.0
    max_missing_run: int = 0
    # Duration of the longest consecutive invalid interval, calculated from
    # native timestamps. This avoids assuming a fixed sampling period.
    max_missing_duration_seconds: float = 0.0
    discontinuity_ratio: float = 0.0
    velocity_outlier_ratio: float = 0.0
    acceleration_outlier_ratio: float = 0.0
    jerk_outlier_ratio: float = 0.0
    nonfinite_ratio: float = 0.0
    duration_seconds: float = 0.0
    timestamp_monotonic: bool = True
    timestamp_gap_ratio: float = 0.0
    rotation_outlier_ratio: float = 0.0
    confidence_mean: float = 0.0
    biomechanical_outlier_ratio: float = 0.0


@dataclass
class AnnotationMetrics:
    """Availability and basic validity of existing dataset annotations (A)."""

    available: bool = False
    parse_ok: bool = True
    source_path: str | None = None
    text_available: bool = False
    action_available: bool = False
    temporal_available: bool = False
    fields: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class CrossModalMetrics:
    available: bool = False
    # Video-Action is independent from the legacy C (robot state) module.
    # It applies whenever a continuous action/state/hand trajectory is present.
    applicable: bool = False
    status: str = "N/A"
    parse_ok: bool = True
    motion_source: str | None = None
    motion_source_path: str | None = None
    motion_samples: int = 0
    video_motion_samples: int = 0
    motion_correlation: float | None = None
    aligned_motion_correlation: float | None = None
    motion_agreement: float | None = None
    false_motion_ratio: float | None = None
    missing_motion_ratio: float | None = None
    time_lag_seconds: float | None = None
    time_lag_ms: float | None = None
    video_action_consistent: bool | None = None
    consensus_methods: list[str] = field(default_factory=list)
    alternate_motion_status: str | None = None
    alternate_motion_correlation: float | None = None
    alternate_motion_agreement: float | None = None
    # EgoVerse V-C alignment diagnostics.  These remain empty for legacy
    # datasets, whose existing Video-Action implementation is unchanged.
    motion_sample_hz: float = 0.0
    control_motion_segments: list[dict[str, Any]] = field(default_factory=list)
    video_hand_length_ratio: float = 0.0
    video_camera_length_ratio: float = 0.0
    hand_camera_length_ratio: float = 0.0
    duration_mismatch_ratio: float = 0.0
    temporal_alignment_ok: bool = True
    instruction_available: bool = False
    instruction_consistent: bool | None = None
    state_available: bool = False
    state_motion_consistent: bool | None = None
    reprojection_available: bool = False
    reprojection_in_frame_ratio: float = 0.0
    warnings: list[str] = field(default_factory=list)


@dataclass
class RobotMetrics:
    available: bool = False
    source_key: str | None = None
    frames: int = 0
    valid_ratio: float = 0.0
    static_ratio: float = 0.0
    velocity_outlier_ratio: float = 0.0
    acceleration_outlier_ratio: float = 0.0
    jerk_outlier_ratio: float = 0.0
    timestamp_monotonic: bool = True


@dataclass
class StructureMetrics:
    available: bool = False
    parse_ok: bool = True
    missing_required: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class QCResult:
    sample_id: str
    dataset: str
    video_path: str
    decision: str = "REVIEW"
    quality_score: float = 0.0
    hard_fail: bool = False
    reject_reasons: list[str] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    video: VideoMetrics = field(default_factory=VideoMetrics)
    hand: TrackMetrics = field(default_factory=TrackMetrics)
    camera: TrackMetrics = field(default_factory=TrackMetrics)
    annotation: AnnotationMetrics = field(default_factory=AnnotationMetrics)
    structure: StructureMetrics = field(default_factory=StructureMetrics)
    cross_modal: CrossModalMetrics = field(default_factory=CrossModalMetrics)
    robot: RobotMetrics = field(default_factory=RobotMetrics)
    semantic: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Stable per-check report for offline consumers.  It coexists with the
    # legacy PASS/REVIEW/REJECT decision during migration.
    qc_report: dict[str, Any] = field(default_factory=dict)
        # 只记录建议切分方案，不修改原视频
    segment_plan: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QCResult":
        """Rebuild a result stored in a JSONL checkpoint."""
        scalar = {
            key: data[key]
            for key in (
                "sample_id", "dataset", "video_path", "decision",
                "quality_score", "hard_fail", "reject_reasons",
                "review_reasons", "semantic", "metadata", "segment_plan",
                "qc_report",
            )
            if key in data
        }
        result = cls(**scalar)
        nested = {
            "video": VideoMetrics,
            "hand": TrackMetrics,
            "camera": TrackMetrics,
            "annotation": AnnotationMetrics,
            "structure": StructureMetrics,
            "cross_modal": CrossModalMetrics,
            "robot": RobotMetrics,
        }
        for key, model in nested.items():
            value = data.get(key)
            if isinstance(value, dict):
                setattr(result, key, model(**value))
        return result

    def to_flat_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "sample_id": self.sample_id,
            "dataset": self.dataset,
            "video_path": self.video_path,
            "decision": self.decision,
            "quality_score": round(self.quality_score, 6),
            "hard_fail": self.hard_fail,
            "reject_reasons": "|".join(self.reject_reasons),
            "review_reasons": "|".join(self.review_reasons),
        }
        for prefix, values in (
            ("video", asdict(self.video)),
            ("hand", asdict(self.hand)),
            ("camera", asdict(self.camera)),
            ("annotation", asdict(self.annotation)),
            ("structure", asdict(self.structure)),
            ("cross_modal", asdict(self.cross_modal)),
            ("robot", asdict(self.robot)),
        ):
            for key, value in values.items():
                if isinstance(value, list):
                    value = "|".join(str(item) for item in value)
                row[f"{prefix}.{key}"] = value
        for key, value in self.semantic.items():
            row[f"semantic.{key}"] = value
        return row
