"""Serial per-camera, per-prompt segmentation. IDs never cross sessions."""
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from . import sam3_backend, dino_sam2
from .targets import prompts


def prepare_frames(root, frames, directory):
    size = None
    for i, frame in enumerate(frames):
        path = root / frame["path"]
        with Image.open(path) as im:
            if size is not None and im.size != size:
                raise ValueError("camera resolution changed")
            size = im.size
            dest = directory / f"{i:08d}"
            if path.suffix.lower() in {".jpg",".jpeg",".png"} and im.mode=="RGB":
                dest.with_suffix(path.suffix.lower()).symlink_to(path)
            else:
                im.convert("RGB").save(dest.with_suffix(".png"))
    return size


def decode(outputs, size):
    ids, scores, masks = (np.asarray(outputs[k]) for k in ("out_obj_ids","out_probs","out_binary_masks"))
    if len(ids)!=len(set(ids.tolist())) or len(ids)!=len(masks) or len(ids)!=len(scores):
        raise ValueError("invalid tracking instance arrays")
    for identity, prob, mask in zip(ids,scores,masks):
        if mask.shape != size[::-1] or not 0 <= float(prob) <= 1 or int(identity)<0:
            raise ValueError("invalid tracking mask, ID or probability")
        mask = (mask>0).astype("uint8")
        if mask.any():
            yield int(identity),float(prob),mask


def process(ep, root, observations, cfg, folder, predictor=None):
    # Injection is only available to Python tests. The CLI always loads the real model.
    targets = prompts(ep,cfg)
    injected = predictor is not None
    if not injected:
        predictor = dino_sam2.Models(cfg) if cfg["backend"]=="dino_sam2" else sam3_backend.load(cfg)
    base = folder / "object_tracking"
    base.mkdir()
    summary = dict(backend="test_fixture" if injected else cfg["backend"],targets=targets,
                   episode_id=ep["episode_id"],cameras={},complete=False)
    for ci,(cam, frames) in enumerate(ep["cameras"].items()):
        reference_times = defaultdict(list)
        for ob in observations:
            f = ob["cameras"][cam]
            if f:
                reference_times[f["frame_id"]].append(ob["timestamp_s"])
        with TemporaryDirectory(dir=base) as tmp:
            directory = Path(tmp)
            size = prepare_frames(root,frames,directory)
            results = []
            for ti,target in enumerate(targets):
                dest = base / f"cam_{ci:02}_target_{ti:02}"
                dest.mkdir()
                result = one_session(predictor,directory,frames,size,cam,target,dest,cfg,
                                     reference_times,summary["backend"],ep["episode_id"])
                results.append(result)
            summary["cameras"][cam] = results
    summary["complete"]=True
    (base/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary


def one_session(model,directory,frames,size,camera,target,dest,cfg,times,backend,episode):
    files = sorted(directory.iterdir())
    history = {}
    paths = defaultdict(list)
    flags = Counter()
    writer = None
    n = detected = gap = longest_gap = 0
    w,h = size
    if cfg.get("visualize",True):
        fps = (len(frames)-1)/(frames[-1]["timestamp_s"]-frames[0]["timestamp_s"]) if len(frames)>1 else 1
        writer = cv2.VideoWriter(str(dest/"preview.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,size)
        if not writer.isOpened():
            raise RuntimeError("MP4 unavailable, set visualize=false or install OpenCV with FFmpeg")
    try:
        with (dest/"tracks.jsonl").open("x") as file, closing(
                (dino_sam2 if backend=="dino_sam2" else sam3_backend).propagate(model,directory,target,len(frames))) as sequence:
            for i,outputs in sequence:
                f = frames[i]
                t = f["timestamp_s"]
                rec = dict(backend=backend,episode_id=episode,camera=camera,target=target,frame_id=f["frame_id"],
                           timestamp_s=t,reference_times_s=times[f["frame_id"]],instances=[])
                if writer:
                    image=cv2.imread(str(files[i]))
                if backend=="dino_sam2":
                    rec.update(confidence_source="grounding_dino",detection_frame_id=frames[outputs["detection_frame"]]["frame_id"])
                for oid,score,mask in decode(outputs,size):
                    x,y,bw,bh = cv2.boundingRect(mask)
                    area = int(mask.sum())
                    center = [x+bw/2,y+bh/2]
                    name = f"{i:08d}_{oid}.png"
                    if not cv2.imwrite(str(dest/name),mask*255):
                        raise IOError(name)
                    warnings=[]
                    if score<cfg.get("min_score",.5):
                        warnings.append("low_confidence")
                    speed=distance=None
                    if oid in history:
                        j,old,prev,prev_area=history[oid]
                        if i==j+1:
                            distance=math.dist(center,prev)
                            speed=distance/(t-old)
                            if distance>math.hypot(w,h)*cfg.get("jump_fraction",.25):
                                warnings.append("jump")
                            if max(area/prev_area,prev_area/area)>cfg.get("area_factor",3):
                                warnings.append("area_change")
                        else:
                            warnings.append("gap")
                            paths[oid].clear()
                    history[oid]=(i,t,center,area)
                    flags.update(warnings)
                    rec["instances"].append(dict(local_id=oid,confidence=score,xywh=[x,y,bw,bh],
                        center_px=center,mask=name,area_px=area,displacement_px=distance,
                        speed_px_s=speed,flags=warnings))
                    n+=1
                    if writer:
                        trail=paths[oid]
                        trail.append(center)
                        del trail[:-32]
                        image[mask>0]=(image[mask>0]*.65+np.array([30,80,5])).astype(np.uint8)
                        cv2.polylines(image,[np.int32(trail)],False,(0,180,255),2)
                        cv2.rectangle(image,(x,y),(x+bw-1,y+bh-1),(0,240,100),2)
                        cv2.putText(image,f"{target} #{oid} {score:.2f}",(x,max(16,y-5)),0,.5,(0,240,100),1)
                if rec["instances"]:
                    detected+=1
                    gap=0
                else:
                    gap+=1
                    longest_gap=max(gap,longest_gap)
                if writer:
                    if backend=="test_fixture":
                        cv2.putText(image,"TEST FIXTURE",(5,h-10),0,.6,(0,0,255),2)
                    writer.write(image)
                file.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+"\n")
    finally:
        if writer:
            writer.release()
    result=dict(directory=dest.name,target=target,frames=len(frames),detections=n,
                visibility=detected/len(frames),longest_empty_run=longest_gap,flags=dict(flags))
    (dest/"quality_report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def attach(observations, folder, summary):
    """Join by native frame ID; mask paths are relative to the prepared episode."""
    if not summary.get("complete"):
        raise ValueError("partial object tracking")
    for cam,results in summary["cameras"].items():
        by_frame = defaultdict(list)
        for ob in observations:
            f=ob["cameras"][cam]
            if f:
                by_frame[f["frame_id"]].append(ob)
        for result in results:
            base=Path("object_tracking") / result["directory"]
            file=(folder/base/"tracks.jsonl").resolve()
            if not file.is_relative_to((folder/"object_tracking").resolve()):
                raise ValueError("unsafe tracking path")
            with file.open() as stream:
                for line in stream:
                    row=json.loads(line)
                    if row["camera"]!=cam or row["episode_id"]!=summary["episode_id"] or row["backend"]!=summary["backend"]:
                        raise ValueError("wrong camera, episode or backend")
                    if row["frame_id"] not in by_frame:
                        continue
                    for instance in row["instances"]:
                        name=instance["mask"]
                        if Path(name).name!=name:
                            raise ValueError("unsafe mask name")
                        instance["mask"]=str(base/name)
                    for ob in by_frame[row["frame_id"]]:
                        ob.setdefault("object_tracks",{}).setdefault(cam,[]).append(row)
