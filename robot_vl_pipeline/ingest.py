"""Decode a robot's video manifest without imposing AgiBot naming or timing."""
import math
from pathlib import Path
import cv2
from .preprocess import read, save


def decode(path, dest):
    path = Path(path).resolve()
    dest = Path(dest).resolve()
    row = read(path)
    videos = row.pop("videos")
    if not videos or "cameras" in row or not row.get("episode_id") or not row.get("task"):
        raise ValueError("provide episode_id, task and a non-empty videos mapping")
    base = (path.parent / row.get("source_root", ".")).resolve()
    root = dest / "frames"
    root.mkdir(parents=True, exist_ok=False)
    row.update(schema_version="1.0", source_root="frames", cameras={})
    for idx, (name, spec) in enumerate(videos.items()):
        source = (base / spec["path"]).resolve()
        stamps = spec.get("timestamps_s")
        # Only trust a constant frame rate when explicitly declared by the operator.
        if stamps is None:
            fps = float(spec["fps"])
            start = float(spec["start_s"])
            if not math.isfinite(start) or not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"{name}: invalid clock")
        cap = cv2.VideoCapture(str(source))
        frames = []
        try:
            if not cap.isOpened():
                raise ValueError(f"cannot open {source}")
            expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if stamps is None and not math.isclose(cap.get(cv2.CAP_PROP_FPS), fps, rel_tol=.001):
                raise ValueError(f"{name}: declared fps differs from video")
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                i = len(frames)
                if stamps is not None and i >= len(stamps):
                    raise ValueError(f"{name}: missing timestamp")
                t = float(stamps[i]) if stamps is not None else start + i / fps
                if not math.isfinite(t) or (frames and frames[-1]["timestamp_s"] >= t):
                    raise ValueError(f"{name}: invalid time at frame {i}")
                fid = f"cam{idx}_{i:07d}"
                image = root / (fid + ".png")
                if not cv2.imwrite(str(image), im):
                    raise OSError(str(image))
                frames.append(dict(frame_id=fid, timestamp_s=t, path=image.name))
        finally:
            cap.release()
        if (not frames or (expected > 0 and expected != len(frames))
                or (stamps is not None and len(stamps) != len(frames))):
            raise ValueError(f"{name}: video length mismatch")
        row["cameras"][name] = frames
    save(dest / "episode.json", row)
    return dest / "episode.json"
