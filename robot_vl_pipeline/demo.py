"""Make synthetic demo frames and explicit QA, never real robot evidence."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw

def create(folder):
    folder=Path(folder);raw=folder/"raw";raw.mkdir(parents=True,exist_ok=False)
    cameras={}
    for cam,offset in [("front",0),("wrist",.01)]:
        frames=[]
        for i in range(31):
            name=f"{cam}_{i}.png"
            im=Image.fromarray(np.random.default_rng(i).integers(48,208,(240,320),dtype=np.uint8)).convert("RGB")
            d=ImageDraw.Draw(im);d.rectangle((30+i*4,80,80+i*4,130),fill="red")
            im.save(raw/name)
            frames.append(dict(frame_id=f"{cam}_{i}",timestamp_s=i/10+offset,path=name))
        cameras[cam]=frames
    row=dict(schema_version="1.0",episode_id="synthetic_demo",synthetic=True,source_root="raw",
        task="Observe a red square moving right",cameras=cameras,
        states=[dict(timestamp_s=i/10,gripper=.5,ee_position=[i*.01,0,0]) for i in range(31)],
        segments=[dict(segment_id="move",start_s=0,end_s=3.01,label="square_moves_right")],
        qa=[
            dict(segment_id="move",type="vqa",question="What color is the square?",answer="Red.",
                evidence_frame_ids=["front_0"],review_status="human_approved"),
            dict(segment_id="move",type="video_qa",question="In which direction does the square move?",
                answer="To the right.",evidence_frame_ids=["front_0","front_30"],review_status="human_approved"),
            dict(segment_id="move",type="vqa",question="Is the robot holding an object?",answer="Yes.",
                evidence_frame_ids=["front_0"],review_status="pending")
        ])
    manifest=folder/"episode.json";manifest.write_text(json.dumps(row,indent=2),encoding="utf-8")
    return manifest
