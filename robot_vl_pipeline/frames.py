"""Uniform keyframes from one reference camera, aligned to all other cameras."""
from .sync import align

def extract(episode,segment,reference,count,tolerance):
    frames=[f for f in episode["cameras"][reference] if segment["start_s"]<=f["timestamp_s"]<=segment["end_s"]]
    if not frames:raise ValueError("segment has no reference camera frames")
    n=min(count,len(frames))
    indices=sorted({round(i*(len(frames)-1)/max(1,n-1)) for i in range(n)})
    return [align(episode,frames[i],tolerance) for i in indices]
