"""Input contract and path checks. All timestamps use seconds."""
from pathlib import Path
import json,math

def resolve_image(root, value):
    path=(root/value).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"image missing or outside source root: {value}")
    return path

def load_episode(path):
    path=Path(path).resolve()
    row=json.loads(path.read_text(encoding="utf-8"))
    root=(path.parent/row.get("source_root",".")).resolve()
    if row.get("schema_version")!="1.0" or not row.get("episode_id"):
        raise ValueError("schema_version=1.0 and episode_id are required")
    if not row.get("task") or not row.get("cameras"):
        raise ValueError("task and cameras are required")
    seen=set()
    for name,frames in row["cameras"].items():
        if not frames:raise ValueError(f"empty camera: {name}")
        times=[]
        for f in frames:
            t=f.get("timestamp_s")
            if not isinstance(t,(int,float)) or not math.isfinite(t):raise ValueError("invalid timestamp")
            if not f.get("frame_id") or f["frame_id"] in seen:raise ValueError("frame_id must be globally unique")
            seen.add(f["frame_id"]);times.append(t);resolve_image(root,f["path"])
        if any(b<=a for a,b in zip(times,times[1:])):raise ValueError("camera timestamps must increase")
    states=row.get("states",[])
    if any(not math.isfinite(x["timestamp_s"]) for x in states):raise ValueError("invalid state timestamp")
    if any(b["timestamp_s"]<=a["timestamp_s"] for a,b in zip(states,states[1:])):raise ValueError("state timestamps must increase")
    return row,root
