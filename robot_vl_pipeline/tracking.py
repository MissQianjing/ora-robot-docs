"""Seeded 2D tracker for similar viewpoints. Never infer grasp success."""
def track(root, observations, objects):
    if not objects:
        return []
    import cv2
    import numpy as np
    templates={}
    previous={}
    results=[]
    if len({o["id"] for o in objects})!=len(objects):
        raise ValueError("duplicate object id")
    for obs in observations:
        frames=obs["cameras"]
        images={k:cv2.imread(str(root/f["path"])) for k,f in frames.items() if f}
        if any(x is None for x in images.values()):
            raise ValueError("unreadable frame")
        for obj in objects:
            oid=obj["id"]
            seed=obj["camera"]
            if seed not in frames:
                raise ValueError("missing seed camera")
            if oid not in templates:
                if not frames[seed] or frames[seed]["frame_id"]!=obj["frame_id"]:
                    continue
                x,y,w,h=obj["xywh"]
                im=images[seed]
                if min(x,y)<0 or min(w,h)<4 or x+w>im.shape[1] or y+h>im.shape[0]:
                    raise ValueError("seed outside image")
                patch=im[y:y+h,x:x+w].copy()
                if np.max(patch.std(axis=(0,1)))<2:
                    raise ValueError("seed needs visible texture or edges")
                templates[oid]=patch
                previous[oid,seed]=(x,y)
            patch=templates[oid]
            h,w=patch.shape[:2]
            for name,frame in frames.items():
                record=dict(timestamp_s=obs["timestamp_s"],object_id=oid,camera=name,
                            frame_id=frame["frame_id"] if frame else None,status="missing")
                results.append(record)
                if not frame:
                    continue
                if name==seed and frame["frame_id"]==obj["frame_id"]:
                    record.update(status="seed",xywh=obj["xywh"])
                    continue
                im=images[name]
                height,width=im.shape[:2]
                x0,y0,x1,y1=0,0,width,height
                if (oid,name) in previous:
                    x,y=previous[oid,name]
                    r=int(obj.get("radius_px",96))
                    x0,y0,x1,y1=max(0,x-r),max(0,y-r),min(width,x+w+r),min(height,y+h+r)
                record["status"]="lost"
                if x1-x0<w or y1-y0<h:
                    continue
                scores=cv2.matchTemplate(im[y0:y1,x0:x1],patch,cv2.TM_CCOEFF_NORMED)
                _,score,_,(u,v)=cv2.minMaxLoc(scores)
                scores[max(0,v-h//2):v+h//2+1,max(0,u-w//2):u+w//2+1]=-1
                margin=score-float(scores.max())
                record.update(score=score,margin=margin)
                if score<obj.get("min_score",.8) or margin<obj.get("min_margin",.05):
                    continue
                previous[oid,name]=(x0+u,y0+v)
                record.update(status="candidate",xywh=[x0+u,y0+v,w,h])
    return results
