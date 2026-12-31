"""Nearest-timestamp matching, no interpolation or invented observations."""
from bisect import bisect_left

def nearest(items,t,tolerance):
    if not items:return None
    times=items
    j=bisect_left(times,t,key=lambda v:v["timestamp_s"])
    candidates=[items[i] for i in (j-1,j) if 0<=i<len(items)]
    hit=min(candidates,key=lambda x:abs(x["timestamp_s"]-t))
    return hit if abs(hit["timestamp_s"]-t)<=tolerance else None

def align(episode,frame,tolerance):
    t=frame["timestamp_s"]
    cameras={name:nearest(rows,t,tolerance) for name,rows in episode["cameras"].items()}
    state=nearest(episode.get("states",[]),t,tolerance)
    action=nearest(episode.get("actions",[]),t,tolerance)
    errors={k:round(v["timestamp_s"]-t,9) if v else None for k,v in {**cameras,"states":state,"actions":action}.items()}
    return dict(timestamp_s=t,cameras=cameras,state=state,action=action,offsets_s=errors,
                missing_cameras=[k for k,v in cameras.items() if v is None])
