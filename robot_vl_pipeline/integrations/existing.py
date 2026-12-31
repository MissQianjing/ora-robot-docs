from pathlib import Path
import json,subprocess,sys
BASE=Path(__file__).resolve().parents[2]
ORA=BASE/"third_party/ora_repro"
FLORA=BASE/"third_party/Flora-TempSeg"

def align(source,dest,python=sys.executable):
    """Invoke the original align.py unmodified, including its 30 Hz contract."""
    return subprocess.run([python,str(ORA/"repro/training/align.py"),str(Path(source).resolve()),str(Path(dest).resolve())],check=True)

def flora_command(arguments,python=sys.executable):
    """Keep Flora model/decoder/environment configuration in the existing codebase."""
    return [python,str(FLORA/"infer.py"),*arguments]

def import_flora(episode,annotation,dest,offset_s=0):
    """Import only time ranges/captions. Clock offset is explicit, no implicit inference."""
    episode=Path(episode).resolve();dest=Path(dest).resolve()
    row=json.loads(episode.read_text());result=json.loads(Path(annotation).read_text())
    segments=[]
    for i,s in enumerate(result["segments"]):
        if s.get("status") not in (None,"complete"):continue
        segments.append(dict(segment_id=f"flora_{i:05d}",start_s=float(s["start_s"])+offset_s,
            end_s=float(s["end_s"])+offset_s,label=s.get("caption",""),
            annotation_source=str(Path(annotation).resolve()),review_status="pending"))
    if not segments:raise ValueError("no complete Flora segments")
    row["source_root"]=str((episode.parent/row.get("source_root",".")).resolve())
    row["segments"]=segments
    if row.get("qa"):
        row["unmapped_qa"]=row.pop("qa")
        row["qa"]=[]
    row["flora_import"]=dict(source=str(Path(annotation).resolve()),offset_s=offset_s,
                            note="captions imported as segment metadata; no QA or success labels inferred")
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open("x",encoding="utf-8") as f:json.dump(row,f,ensure_ascii=False,indent=2)
    return row
