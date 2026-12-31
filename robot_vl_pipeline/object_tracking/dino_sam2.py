"""Bounded video sessions, per-camera IDs, periodic text re-detection."""
from pathlib import Path
import numpy as np
from PIL import Image

WEIGHTS=Path(__file__).resolve().parents[2]/"weights"


def iou(a,b):
    x,y,w,h=a
    u,v,s,t=b
    inter=max(0,min(w,s)-max(x,u))*max(0,min(h,t)-max(y,v))
    return inter/max(1,(w-x)*(h-y)+(s-u)*(t-v)-inter)


def associate(boxes,previous,uid,threshold):
    # Greedy one-to-one association at the same overlapping boundary frame.
    pairs=sorted(((iou(box,old),i,key) for i,(box,_) in enumerate(boxes)
                  for key,old in previous.items()),reverse=True)
    matches={}
    for score,i,key in pairs:
        if score>=threshold and i not in matches and key not in matches.values():
            matches[i]=key
    ids=[]
    for i in range(len(boxes)):
        if i not in matches:
            uid+=1
            matches[i]=uid
        ids.append(matches[i])
    return ids,uid


class Models:
    def __init__(self,cfg):
        import torch
        from transformers import (AutoProcessor,AutoModelForZeroShotObjectDetection,
                                  Sam2VideoModel,Sam2VideoProcessor)
        self.device=cfg.get("device","cuda:"+str(cfg.get("gpu",0)) if torch.cuda.is_available() else "cpu")
        d=cfg.get("dino_path",WEIGHTS/"grounding-dino-tiny")
        s=cfg.get("sam2_path",WEIGHTS/"sam2.1-hiera-small")
        self.dp=AutoProcessor.from_pretrained(d,local_files_only=True)
        self.detector=AutoModelForZeroShotObjectDetection.from_pretrained(d,local_files_only=True).eval().to(self.device)
        self.sp=Sam2VideoProcessor.from_pretrained(s,local_files_only=True)
        self.sam=Sam2VideoModel.from_pretrained(s,local_files_only=True).eval().to(self.device)
        self.cfg=cfg

    def detect(self,image,target):
        import torch
        with torch.inference_mode():
            batch=self.dp(images=image,text=target.lower().rstrip(".")+".",return_tensors="pt").to(self.device)
            pred=self.dp.post_process_grounded_object_detection(self.detector(**batch),batch.input_ids,
                threshold=self.cfg.get("box_threshold",.3),text_threshold=.25,target_sizes=[image.size[::-1]])[0]
        keep=[]
        for score,box in sorted(zip(pred["scores"].tolist(),pred["boxes"].tolist()),reverse=True):
            box=[max(0,min(x,limit)) for x,limit in zip(box,image.size*2)]
            if box[2]>box[0] and box[3]>box[1] and all(iou(box,b)<.5 for b,_ in keep):
                keep.append((box,score))
                if len(keep)>=self.cfg.get("max_objects",8):
                    break
        return keep

    def track(self,images,boxes,ids):
        import torch
        with torch.inference_mode():
            session=self.sp.init_video_session(video=images,inference_device=self.device,video_storage_device="cpu")
            # Transformers consumes obj_ids in place on the first frame. Preserve our track IDs.
            self.sp.add_inputs_to_inference_session(session,frame_idx=0,obj_ids=list(ids),input_boxes=[boxes])
            for result in self.sam.propagate_in_video_iterator(session,start_frame_idx=0):
                masks=self.sp.post_process_masks([result.pred_masks],original_sizes=[images[0].size[::-1]])[0]
                yield masks[:,0].cpu().numpy()


def propagate(model,directory,target,count):
    files=sorted(directory.iterdir())
    step=model.cfg.get("redetect_every",16)
    threshold=model.cfg.get("match_iou",.3)
    if type(step)!=int or step<1 or not 0<threshold<=1 or len(files)!=count:
        raise ValueError("invalid redetection settings or frame count")
    previous={}
    uid=0
    for start in range(0,count,step):
        stop=min(count,start+step)
        images=[]
        for path in files[start:stop+1]:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        detections=model.detect(images[0],target)
        ids,uid=associate(detections,previous,uid,threshold)
        previous={}
        boxes=[b for b,_ in detections]
        scores=[s for _,s in detections]
        seq=model.track(images,boxes,ids) if ids else ([] for _ in images)
        n=0
        for j,masks in enumerate(seq):
            n+=1
            if len(masks)!=len(ids) or n>len(images):
                raise ValueError(f"invalid SAM 2 output {len(ids)=}, {len(masks)=}, {n=}")
            if start+j==stop:
                for key,mask in zip(ids,masks):
                    y,x=np.nonzero(mask)
                    if x.size:
                        previous[key]=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
                continue
            yield start+j,dict(out_obj_ids=ids,out_probs=scores,out_binary_masks=masks,
                               detection_frame=start)
        if n!=len(images):
            raise ValueError("incomplete SAM 2 output")
