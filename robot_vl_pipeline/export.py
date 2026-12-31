"""Image copies and ORA-compatible VL documents. Source bytes stay unchanged."""
from pathlib import Path
import hashlib,io,shutil
from PIL import Image
from .schema import resolve_image

def copy_image(root,frame,out):
    source=resolve_image(root,frame["path"])
    data=source.read_bytes()
    with Image.open(io.BytesIO(data)) as im:im.convert("RGB").load()
    digest=hashlib.sha256(data).hexdigest()
    rel=Path("media")/digest[:2]/(digest+source.suffix.lower())
    dest=out/rel
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    return str(rel)

def document(episode,segment,qa,visible,root,out):
    # Only include the evidence images in chronological/camera order.
    selected=sorted((visible[i] for i in dict.fromkeys(qa["evidence_frame_ids"])),key=lambda f:(f["timestamp_s"],f["camera"]))
    images=[copy_image(root,f,out) for f in selected]
    return dict(turns=[dict(images=images,prompt=qa["question"].strip(),answer=qa["answer"].strip())],
        provenance=dict(episode_id=episode["episode_id"],segment_id=segment["segment_id"],
            start_s=segment["start_s"],end_s=segment["end_s"],qa_type=qa["type"],
            evidence=[dict(frame_id=f["frame_id"],timestamp_s=f["timestamp_s"],camera=f["camera"]) for f in selected],
            review_status=qa["review_status"],annotation_source="provided",
            synthetic=episode.get("synthetic",False)))
