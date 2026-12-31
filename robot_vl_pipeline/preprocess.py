"""Prepare a whole episode with local EgoQC. All clocks map to episode seconds."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from .schema import load_episode
from .sync import align
from .tracking import track


def read(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    with p.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


def clock(config):
    scale = float(config.get("scale", 1))
    offset = float(config.get("offset_s", 0))
    if "anchors" in config:
        (x, a), (y, b) = config["anchors"]
        if y <= x or b <= a:
            raise ValueError("need two increasing source/episode clock pairs")
        scale = (b-a)/(y-x)
        offset = a-scale*x
    if scale <= 0 or not math.isfinite(scale) or not math.isfinite(offset):
        raise ValueError("invalid clock")
    return lambda t: round(t*scale+offset, 9)


def motion(states, cfg):
    """Compute forward differences only within continuous state samples."""
    max_gap = cfg.get("max_gap_s", .25)
    speed = cfg.get("speed_m_s", .02)
    grip = cfg.get("gripper_delta", .01)
    if not all(math.isfinite(v) and v>0 for v in (max_gap,speed,grip)):
        raise ValueError("invalid motion thresholds")
    for a,b in zip(states, states[1:]):
        dt = b["timestamp_s"]-a["timestamp_s"]
        if dt > max_gap:
            yield dict(start_s=a["timestamp_s"],end_s=b["timestamp_s"],event="gap")
            continue
        for arm in ("", "left_", "right_"):
            p,g = arm+"ee_position", arm+"gripper"
            event = dict(start_s=a["timestamp_s"],end_s=b["timestamp_s"],arm=arm or "default")
            if p in a and p in b:
                if len(a[p])!=3 or len(b[p])!=3:
                    raise ValueError("expected xyz in metres")
                delta = [y-x for x,y in zip(a[p], b[p])]
                v = math.hypot(*delta)/dt
                event.update(delta_m=delta,speed_m_s=v,moving=v>=speed)
            if g in a and g in b:
                delta=b[g]-a[g]
                event["gripper_delta"]=delta
                if abs(delta)>=grip:
                    event["gripper_event"]="opening" if (delta>0)==cfg.get("larger_is_open",True) else "closing"
            if p in a and p in b or g in a and g in b:
                yield event


def prepare(manifest, output, cfg, flora=None, *, predictor=None, on_qc=None):
    row,root=load_episode(manifest)
    out=Path(output).resolve()
    if out.is_relative_to(root):
        raise ValueError("output inside raw source")
    ref=cfg.get("reference",next(iter(row["cameras"])))
    tol=cfg.get("tolerance_s",.05)
    if not math.isfinite(tol) or tol<0 or ref not in row["cameras"]:
        raise ValueError("bad reference or tolerance")
    clocks=cfg.get("clocks",{})
    streams={**row["cameras"],"states":row.get("states",[]),"actions":row.get("actions",[])}
    if set(clocks)-set(streams) or {"actions","states"} & set(row["cameras"]):
        raise ValueError("invalid stream name")
    for name,items in streams.items():
        convert=clock(clocks.get(name,{}))
        last=-math.inf
        for item in items:
            t=item["timestamp_s"]
            item["source_timestamp_s"]=t
            item["timestamp_s"]=convert(t)
            if not math.isfinite(item["timestamp_s"]) or item["timestamp_s"]<=last:
                raise ValueError("invalid stream time")
            last=item["timestamp_s"]
    frames=streams[ref]
    if out.exists():
        raise FileExistsError(out)
    if cfg.get("allow_unchecked"):
        raise ValueError("EgoQC 0912 is mandatory")
    from .basic_qc import inspect_episode
    qc = inspect_episode(row,root)
    if on_qc is not None:
        on_qc(qc)
    if qc["decision"] != "PASS":
        out.mkdir(parents=True,exist_ok=False)
        report=dict(episode_id=row["episode_id"],qc=qc,frames_in=len(frames),frames_kept=0,
                    complete=True,clips=[],excluded=[dict(reason=qc["decision"])])
        save(out/"report.json",report)
        return report
    if callable(flora):
        flora=flora()
    segments=row.get("segments",[])
    if flora:
        data=read(flora)
        if data.get("episode_id")!=row["episode_id"]:
            raise ValueError("Flora episode mismatch; use a bound result")
        convert=clock(cfg["flora_clock"])
        segments=[dict(segment_id=f"flora_{i}",start_s=convert(s["start_s"]),end_s=convert(s["end_s"]),
                       label=s.get("caption",""),review_status="pending")
                  for i,s in enumerate(data["segments"])]
        if not segments:
            raise ValueError("no Flora intervals")
    if len({s["segment_id"] for s in segments})!=len(segments):
        raise ValueError("duplicate segment id")
    if any(not math.isfinite(s["start_s"]) or not math.isfinite(s["end_s"]) or
           s["start_s"]>=s["end_s"] for s in segments):
        raise ValueError("invalid segment")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(episode_id=row["episode_id"],reference=ref,config=cfg,source=str(Path(manifest).resolve()),
                qc=qc,flora=str(Path(flora).resolve()) if flora else None,
                frames_in=len(frames),frames_kept=0,clips=[],excluded=[],complete=False)
    cams={k:streams[k] for k in row["cameras"]}
    lo=min(v[0]["timestamp_s"] for v in cams.values())
    hi=max(v[-1]["timestamp_s"] for v in cams.values())
    clipped=[]
    for s in segments:
        start,end=max(lo,s["start_s"]),min(hi,s["end_s"])
        if any(start<=f["timestamp_s"]<=end for f in streams[ref]):
            cut=start!=s["start_s"] or end!=s["end_s"]
            c=dict(s,start_s=start,end_s=end,clipped=cut)
            if cut:
                c.update(label="",review_status="pending")
            clipped.append(c)
    if segments and not clipped:
        report["excluded"].append(dict(reason="no_segment"))
        report["complete"]=True
        save(out/"report.json",report)
        return report
    folder=out
    ids={s["segment_id"] for s in clipped if not s["clipped"]}
    if not segments:
        ids.add("whole")
    qa=[q for q in row.get("qa",[]) if not flora and q["segment_id"] in ids]
    unmapped=[q for q in row.get("qa",[]) if flora or q["segment_id"] not in ids]
    if unmapped:
        save(folder/"unmapped_qa.json",unmapped)
    ep=dict(row,source_root=str(root),cameras=cams,states=streams["states"],actions=streams["actions"],
            qa=qa,segments=clipped,qc_checked=qc["decision"]=="PASS",sync_tolerance_s=tol,sync_reference=ref)
    observations=[align(ep,f,tol) for f in streams[ref]]
    tracking_cfg=cfg.get("object_tracking")
    if tracking_cfg is not None:
        if tracking_cfg.get("backend") not in ("sam3","dino_sam2") or cfg.get("objects"):
            raise ValueError("choose sam3, dino_sam2 or legacy objects")
        from .object_tracking.pipeline import process, attach
        summary=process(ep,root,observations,tracking_cfg,folder,predictor)
        report["object_tracking"]=summary
        ep["tracking_summary"]="object_tracking/summary.json"
        attach(observations,folder,summary)
    with (folder/"aligned.jsonl").open("x") as file:
        for ob in observations:
            file.write(json.dumps(ob,allow_nan=False)+"\n")
    events=list(motion(streams["states"],cfg.get("motion",{})))
    save(folder/"motion.json",events)
    tracks=[]
    if tracking_cfg is None:
        tracks=track(root,observations,cfg.get("objects",[]))
        save(folder/"tracks.json",tracks)
    save(folder/"episode.json",ep)
    report["frames_kept"]+=len(observations)
    report["clips"].append(dict(path=".",frames=len(observations),
        missing_views=sum(len(o["missing_cameras"]) for o in observations),
        missing_states=sum(o["state"] is None for o in observations),
        missing_actions=sum(o["action"] is None for o in observations),
        motion_rows=len(events),track_rows=len(tracks) if tracking_cfg is None else sum(
            r["detections"] for rows in summary["cameras"].values() for r in rows),segments=len(clipped),
        tracking_status=Counter(x["status"] for x in tracks),
        unseeded_objects=[o["id"] for o in cfg.get("objects",[]) if not any(
            x["object_id"]==o["id"] and x["status"]=="seed" for x in tracks)]))
    report["complete"]=True
    save(out/"report.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("manifest","output","config"):
        p.add_argument(arg)
    p.add_argument("--flora")
    args=p.parse_args()
    print(json.dumps(prepare(args.manifest,args.output,read(args.config),args.flora),indent=2))
