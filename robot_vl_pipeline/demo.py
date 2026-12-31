"""Make synthetic demo frames and explicit QA, never real robot evidence."""
from pathlib import Path
import json
from PIL import Image,ImageDraw

def create(folder):
    folder=Path(folder);raw=folder/"raw";raw.mkdir(parents=True,exist_ok=False)
    cameras={}
    for cam,offset in [("front",0),("wrist",.01)]:
        frames=[]
        for i in range(4):
            name=f"{cam}_{i}.png"
            im=Image.new("RGB",(320,240),"white")
            d=ImageDraw.Draw(im);d.rectangle((30+i*40,80,80+i*40,130),fill="red")
            im.save(raw/name)
            frames.append(dict(frame_id=f"{cam}_{i}",timestamp_s=i+offset,path=name))
        cameras[cam]=frames
    row=dict(schema_version="1.0",episode_id="synthetic_demo",synthetic=True,source_root="raw",
        task="Observe a red square moving right",cameras=cameras,
        states=[dict(timestamp_s=i,gripper=.5,ee_position=[i*.01,0,0]) for i in range(4)],
        segments=[dict(segment_id="move",start_s=0,end_s=3.01,label="square_moves_right")],
        qa=[
            dict(segment_id="move",type="vqa",question="What color is the square?",answer="Red.",
                evidence_frame_ids=["front_0"],review_status="human_approved"),
            dict(segment_id="move",type="video_qa",question="In which direction does the square move?",
                answer="To the right.",evidence_frame_ids=["front_0","front_3"],review_status="human_approved"),
            dict(segment_id="move",type="vqa",question="Is the robot holding an object?",answer="Yes.",
                evidence_frame_ids=["front_0"],review_status="pending")
        ])
    manifest=folder/"episode.json";manifest.write_text(json.dumps(row,indent=2),encoding="utf-8")
    return manifest
