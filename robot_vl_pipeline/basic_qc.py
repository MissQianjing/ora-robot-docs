"""Run the original EgoQC V checks on decoded camera sequences without re-encoding."""
from types import FunctionType
import cv2
from ._ego0912 import BASE, camera_shake
from ._ego0912.config import load_config
from ._ego0912.video import analyze_video
from ._ego0912.decision import decide
from ._ego0912.models import QCResult


class FrameCapture:
    """The subset of VideoCapture used by EgoQC 0912."""
    def __init__(self, root, frames):
        self.root, self.frames = root, frames
        self.index = 0
        _, first = self.read()
        self.ok = first is not None
        n = len(frames)
        if n < 2:
            raise ValueError("EgoQC requires at least two frames per camera")
        duration = frames[-1]["timestamp_s"] - frames[0]["timestamp_s"]
        self.props = {
            cv2.CAP_PROP_FRAME_COUNT: n,
            cv2.CAP_PROP_FRAME_HEIGHT: first.shape[0] if self.ok else 0,
            cv2.CAP_PROP_FRAME_WIDTH: first.shape[1] if self.ok else 0,
            cv2.CAP_PROP_FPS: (n-1)/duration if duration else 0,
        }

    def get(self, key):
        return self.props[key]

    def isOpened(self):
        return self.ok

    def set(self, key, index):
        if key != cv2.CAP_PROP_POS_FRAMES:
            raise ValueError("only frame seek supported")
        self.index = index
        return True

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        image = cv2.imread(str(self.root / self.frames[self.index]["path"]))
        self.index += 1
        return image is not None, image

    def release(self):
        pass


class FrameBackend:
    def __init__(self, root, frames):
        self.root, self.frames = root, frames

    def VideoCapture(self, path):
        return FrameCapture(self.root, self.frames)

    def __getattr__(self, name):
        return getattr(cv2, name)


def inspect_episode(row, root):
    config = load_config(BASE / "configs/default.yaml", None, "ora")
    results = {}
    for camera, frames in row["cameras"].items():
        # Bind just this call's video reader. Never patch process-wide OpenCV.
        backend = FrameBackend(root, frames)
        # 0912 opens a second capture for dense motion bursts.
        shake_globals = dict(vars(camera_shake), cv2=backend)
        shake_globals["analyze_camera_shake"] = FunctionType(
            camera_shake.analyze_camera_shake.__code__, shake_globals)
        apply_shake = FunctionType(camera_shake.apply_camera_shake_metrics.__code__, shake_globals)
        analyze = FunctionType(analyze_video.__code__, dict(
            analyze_video.__globals__, cv2=backend, apply_camera_shake_metrics=apply_shake))
        path = root / frames[0]["path"]
        metrics = analyze(path, config["video"])
        result = decide(QCResult(row["episode_id"], "ora", str(path), video=metrics), config)
        results[camera] = dict(decision=result.decision, score=result.quality_score,
                               reject=result.reject_reasons, review=result.review_reasons,
                               metrics=vars(metrics))
    worst = max((v["decision"] for v in results.values()), key=["PASS","REVIEW","REJECT"].index)
    return dict(engine=BASE.name, decision=worst, cameras=results)


def require_pass(report, episode):
    """Only a completed report for this episode and all its cameras can be reused."""
    qc = report["qc"]
    cameras = qc.get("cameras", {})
    if (report.get("complete") is not True
            or report.get("episode_id") != episode["episode_id"]
            or episode.get("qc_checked") is not True
            or qc.get("engine") != BASE.name or qc.get("decision") != "PASS"
            or not cameras or set(cameras) != set(episode["cameras"])
            or any(v.get("decision") != "PASS" for v in cameras.values())):
        raise ValueError("EgoQC 0912 PASS report required for every camera")
    return qc


def check_video_files(episode_id, paths, dest):
    """Gate standalone TempSeg calls on the original camera files."""
    import json
    from pathlib import Path
    config = load_config(BASE / "configs/default.yaml", None, "ora")
    cameras = {}
    for name, path in paths.items():
        if path is None:
            continue
        metrics = analyze_video(Path(path), config["video"])
        result = decide(QCResult(episode_id, "ora", str(path), video=metrics), config)
        cameras[name] = dict(decision=result.decision, score=result.quality_score,
                             reject=result.reject_reasons, review=result.review_reasons,
                             metrics=vars(metrics))
    worst = max((v["decision"] for v in cameras.values()), key=["PASS","REVIEW","REJECT"].index)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(dict(engine=BASE.name, episode_id=episode_id, decision=worst,
                                    cameras=cameras), ensure_ascii=False, allow_nan=False))
    if worst != "PASS":
        raise ValueError(f"EgoQC 0912 {worst}: {dest}")
