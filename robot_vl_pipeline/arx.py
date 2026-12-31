"""Read the local EgoWhale-ARX build.py layout. Retargeted data, not physical robot logs."""
import argparse
import hashlib
import json
from pathlib import Path
from .preprocess import save


def convert(manifest, index, output):
    import av
    import numpy as np
    with Path(manifest).open() as file:
        row=next((v for v in map(json.loads,file) if v["episode_index"]==index and v["source"]=="EgoWhale-ARX"),None)
    if not row or row["supervision_format"]!="native_absolute_eef80_v1" or row["video_frame_starts"][0]!=0:
        raise ValueError("unsupported ARX layout")
    path=Path(row["supervision_path"])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row["supervision_sha256"]:
        raise ValueError("ARX supervision hash mismatch")
    n=row["length"]
    streams={}
    with np.load(path,allow_pickle=False) as data:
        if not np.array_equal(data["frame_index"],np.arange(n)):
            raise ValueError("unexpected frame index")
        for key in ("state","action"):
            values=data[key]
            if values.shape!=(n,80) or not np.isfinite(values).all():
                raise ValueError("invalid EEF80")
            if not data[key+"_mask"][:,[0,1,2,9,34,35,36,43]].all():
                raise ValueError("masked TCP or gripper")
            streams[key+"s"]=[dict(timestamp_s=i/row["fps"],left_ee_position=v[:3].tolist(),
                right_ee_position=v[34:37].tolist(),left_gripper=float(v[9]),right_gripper=float(v[43]))
                for i,v in enumerate(values) if key=="state" or i<n-1]
    dest=Path(output)
    dest.mkdir(parents=True,exist_ok=False)
    raw=dest/"frames"
    raw.mkdir()
    frames=[]
    with av.open(row["videos"][0]) as video:
        for i,frame in enumerate(video.decode(video=0)):
            if i==0:
                origin=frame.time
            t=frame.time-origin
            if abs(t-i/row["fps"])>.5/row["fps"]:
                raise ValueError("video PTS inconsistent with state")
            name=f"{i:06d}.jpg"
            frame.to_image().save(raw/name,quality=95)
            frames.append(dict(frame_id=f"composite_{i}",timestamp_s=t,path=name))
    if len(frames)!=n:
        raise ValueError("video frame count mismatch")
    save(dest/"episode.json",dict(schema_version="1.0",episode_id=f"arx_{index}",source_root="frames",
         source_type="EgoWhale-ARX retargeted",synthetic=True,task=row["prompt"],cameras={"composite":frames},
         action_target=row["action_target"],**streams))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("index",type=int)
    p.add_argument("output")
    a=p.parse_args()
    convert(a.manifest,a.index,a.output)
