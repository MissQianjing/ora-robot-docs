from pathlib import Path
import json,hashlib,time
from .schema import load_episode
from .segment import split
from .frames import extract
from .annotate import ProvidedQA
from .quality import check
from .export import document

def run(manifest,output,reference=None,keyframes=4,tolerance=.05,provider=None):
    if keyframes<1 or tolerance<0:raise ValueError("invalid keyframes or tolerance")
    episode,root=load_episode(manifest)
    output=Path(output).resolve()
    # Output must be a fresh directory and cannot be nested in raw source data.
    if output.is_relative_to(root):raise ValueError("output must be outside source_root")
    output.mkdir(parents=True,exist_ok=False)
    from .basic_qc import inspect_episode
    qc=inspect_episode(episode,root)
    (output/"qc.json").write_text(json.dumps(qc,ensure_ascii=False))
    if qc["decision"]!="PASS":
        raise ValueError("EgoQC 0912 blocked export: "+qc["decision"])
    reference=reference or episode.get("sync_reference") or next(iter(episode["cameras"]))
    tolerance=min(tolerance,episode.get("sync_tolerance_s",tolerance))
    if reference not in episode["cameras"]:raise ValueError("unknown reference camera")
    provider=provider or ProvidedQA()
    tracking=episode.get("tracking_summary")
    if tracking:
        from .object_tracking.pipeline import attach
        directory=Path(manifest).resolve().parent
        if tracking!="object_tracking/summary.json":
            raise ValueError("unexpected tracking path")
        summary=json.loads((directory/tracking).read_text())
        if summary["backend"] not in ("sam3","dino_sam2") or summary["episode_id"]!=episode["episode_id"]:
            raise ValueError("test fixtures or mismatched tracking cannot be used for training")
    report=dict(episode_id=episode["episode_id"],accepted=0,rejected=0,segments=0,missing_camera_matches=0,complete=False,
                manifest_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
                config=dict(reference=reference,keyframes=keyframes,tolerance_s=tolerance,provider=type(provider).__name__),
                semantic_validation="human approval supplied in manifest; not automatically verified")
    def write_json(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
    with (output/"documents.partial").open("w",encoding="utf-8") as train,(output/"observations.jsonl").open("w",encoding="utf-8") as trace,(output/"rejected.jsonl").open("w",encoding="utf-8") as reject:
        for segment in split(episode):
            observations=extract(episode,segment,reference,keyframes,tolerance)
            if tracking:
                attach(observations,directory,summary)
            visible={}
            for obs in observations:
                report["missing_camera_matches"]+=len(obs["missing_cameras"])
                trace.write(json.dumps(dict(segment_id=segment["segment_id"],**obs),ensure_ascii=False)+"\n")
                for camera,f in obs["cameras"].items():
                    if f is not None:visible[f["frame_id"]]=dict(f,camera=camera)
            for q in provider.generate(episode,segment,observations):
                reason=check(q,visible)
                if reason is None:
                    try:
                        d=document(episode,segment,q,visible,root,output)
                        d["provenance"]["annotation_source"]=type(provider).__name__
                        train.write(json.dumps(d,ensure_ascii=False)+"\n");report["accepted"]+=1
                    except (OSError,ValueError) as e:reason="media_error: "+str(e)
                if reason:
                    reject.write(json.dumps(dict(segment_id=segment["segment_id"],reason=reason,qa=q),ensure_ascii=False)+"\n")
                    report["rejected"]+=1
            report["segments"]+=1;write_json(output/"report.json",report)
    (output/"documents.partial").replace(output/"documents.jsonl")
    report["complete"]=True;write_json(output/"report.json",report)
    return report
