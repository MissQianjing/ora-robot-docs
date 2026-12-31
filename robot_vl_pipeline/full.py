"""Whole-episode QC -> synchronized evidence -> optional approved VL documents."""
import argparse
import json
from pathlib import Path
from .preprocess import prepare, read
from .schema import load_episode
from .segment import split
from .runner import run
from .captions import caption_stage


def evidence(folder, episode):
    # Keep dense tracking in one place even when action intervals overlap.
    motion = read(folder/"motion.json")
    with (folder/"annotation_inputs.jsonl").open("x") as file:
        for seg in split(episode):
            start, end = seg["start_s"], seg["end_s"]
            row = dict(episode_id=episode["episode_id"],task=episode["task"],segment=seg,
                       observations="aligned.jsonl",source_root=episode["source_root"],
                       motion=[m for m in motion if start <= m["start_s"] and m["end_s"] <= end],
                       tracking_summary=episode.get("tracking_summary"))
            file.write(json.dumps(row, ensure_ascii=False,allow_nan=False)+"\n")


def full(manifest, output, cfg, *, flora=None, predictor=None, provider=None):
    out=Path(output).resolve()
    videos_input="videos" in read(manifest)
    if videos_input:
        if out.exists():
            raise FileExistsError(out)
        from .ingest import decode
        manifest=decode(manifest,out/"input")
    episode,root=load_episode(manifest)
    if out.is_relative_to(root):
        raise ValueError("output inside raw source")
    if cfg.get("allow_unchecked"):
        raise ValueError("full requires QC (EgoQC 0912)")
    out.mkdir(parents=True,exist_ok=videos_input)
    state=dict(episode_id=episode["episode_id"],status="preparing",documents=0)
    def mark(status):
        state["status"]=status
        tmp=out/"status.tmp"
        tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2))
        tmp.replace(out/"status.json")
        return state
    folder=out/"prepared"
    mark("preparing")
    try:
        report=prepare(manifest,folder,cfg,flora=flora,predictor=predictor)
        state["qc"]=report["qc"]["decision"]
        if state["qc"]!="PASS":
            return mark("qc_blocked")
        if not report["frames_kept"]:
            return mark("no_usable_frames")
        ep=read(folder/"episode.json")
        state.update(frames=report["frames_kept"],motion_rows=report["clips"][0]["motion_rows"],
                     tracking=report.get("object_tracking",{}).get("backend","legacy" if cfg.get("objects") else "off"),
                     track_rows=report["clips"][0]["track_rows"])
        evidence(folder,ep)
        if state["tracking"]=="test_fixture":
            return mark("test_only")
        if "language" in cfg or "captions" not in cfg:
            from .language import annotate
            mark("annotating")
            state["language"]=annotate(folder,out/"language",cfg.get("language",{}))
        else:
            state["captions"]=caption_stage(folder,ep,cfg["captions"])
        if not ep["qa"] and provider is None:
            if any(c.get("drafts") for c in state.get("language",{}).get("counts",{}).values()):
                return mark("needs_review")
            return mark("needs_annotation")
        mark("exporting")
        result=run(folder/"episode.json",out/"vl",keyframes=cfg.get("keyframes",4),
                   tolerance=cfg.get("tolerance_s",.05),provider=provider)
        state.update(documents=result["accepted"],rejected=result["rejected"])
        return mark("exported" if result["accepted"] else "needs_review")
    except Exception as exc:
        state["error"]=f"{type(exc).__name__}: {exc}"
        mark("failed")
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("output")
    parser.add_argument("config")
    parser.add_argument("--flora")
    args=parser.parse_args()
    print(json.dumps(full(args.manifest,args.output,read(args.config),flora=args.flora),ensure_ascii=False,indent=2))
