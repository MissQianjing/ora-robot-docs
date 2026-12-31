"""Run NVIDIA's original segmenter without loading the Captioner."""
import argparse
import os
import sys
from pathlib import Path
from .integrations.existing import FLORA
from .preprocess import save


def segment_only(pipeline, videos, canonical, instruction):
    session=pipeline.Session()
    try:
        rows,_=pipeline.segment(videos,pipeline.PROFILE_POOLS[canonical],session,instruction,lambda *args,**kw:None)
        return [dict(start_s=s["start_s"],end_s=s["end_s"]) for s in rows]
    finally:
        session.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--video",required=True)
    p.add_argument("--episode-id",required=True)
    p.add_argument("--profile",choices=["human","yam","dex","tianji"],required=True)
    p.add_argument("--left-wrist")
    p.add_argument("--right-wrist")
    p.add_argument("--instruction",default="")
    p.add_argument("--validate-only",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    from .basic_qc import check_video_files
    check_video_files(a.episode_id, dict(video=a.video,left_wrist=a.left_wrist,right_wrist=a.right_wrist),
                      a.output.with_suffix(".qc.json"))
    sys.path.insert(0,str(FLORA))
    os.environ.setdefault("FLORA_MODEL_CACHE",str(FLORA.parent.parent/"weights/model_cache"))
    from batch_utils.api import DataEnginePipeline
    videos,profile=DataEnginePipeline._inputs(a.video,a.profile,a.left_wrist,a.right_wrist,False,a.instruction)
    result=dict(episode_id=a.episode_id,profile=profile,duration_s=videos["main"].duration_s,
                input_sha256={k:v.sha256 for k,v in videos.items()},validated_only=a.validate_only)
    if not a.validate_only:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("NVIDIA TempSeg requires CUDA")
        from batch_utils import pipeline
        result["segments"]=segment_only(pipeline,videos,profile,a.instruction)
    save(a.output,result)


if __name__=="__main__":
    main()
