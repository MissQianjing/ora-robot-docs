"""Offline AgiBot Alpha batch conversion. All output is unreviewed."""
import argparse,hashlib,json,math,os,subprocess,sys,time,traceback,shutil,tempfile,fcntl
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from .language import annotate,parse
from .schema import resolve_image
from .preprocess import prepare
from .full import evidence
from .pack_ora import package

CAMS=('head','hand_left','hand_right')
def read(p):return json.loads(p.read_text())
def save(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False))
    tmp.replace(p)

class Generator:
    def __init__(self,path):
        import torch
        torch.set_num_threads(int(os.environ.get("ORA_CPU_THREADS","4")))
        from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
        self.proc=AutoProcessor.from_pretrained(path,local_files_only=True)
        self.proc.tokenizer.padding_side='left'
        self.model=Qwen3VLForConditionalGeneration.from_pretrained(path,local_files_only=True,attn_implementation=os.getenv('ORA_ATTENTION','sdpa'),dtype='auto').eval().to('cuda')
        self.calls=0
    def generate(self,jobs,root):
        import torch
        chats=[]
        for job in jobs:
            c=[]
            for i,f in enumerate(job['frames'],1):
                c.extend([dict(type='text',text=f"图{i} {f['timestamp_s']:.3f}s {f['camera']}"),
                          dict(type='image',image=str(resolve_image(root,f['path'])))])
            c.append(dict(type='text',text=job['prompt']))
            chats.append([dict(role='user',content=c)])
        with torch.inference_mode():
            ins=self.proc.apply_chat_template(chats,tokenize=True,padding=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to(self.model.device)
            out=self.model.generate(**ins,max_new_tokens=256,do_sample=False)
            self.calls+=1
            result=self.proc.batch_decode(out[:,ins['input_ids'].shape[1]:],skip_special_tokens=True)
            if len(result)!=len(jobs):raise ValueError('batch alignment')
            return [x.strip() for x in result]
    def safe(self,jobs,root):
        import torch
        try:return self.generate(jobs,root)
        except torch.cuda.OutOfMemoryError:
            if len(jobs)==1:raise
        torch.cuda.empty_cache()
        m=len(jobs)//2
        return self.safe(jobs[:m],root)+self.safe(jobs[m:],root)

def video(src,w):
    import h5py
    with h5py.File(src/'proprio_stats.h5') as h:n=len(h['timestamp'])
    parts=(n+2399)//2400
    for cam in CAMS:
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-threads','4','-i',str(src/(cam+'_color.mp4')),'-an','-vf','scale=640:-2','-c:v','libx264','-threads','5','-preset','ultrafast','-crf','16','-force_key_frames','expr:gte(t,n_forced*80)','-f','segment','-segment_time','80','-reset_timestamps','1',str(w/(cam+'%d.mp4'))],check=True)
    return n,parts

def manifest(src,w,meta,n,parts):
    import cv2,h5py
    root=w/'native';root.mkdir()
    ep=dict(episode_id='agibot_'+str(meta['episode_id']),source_root='native',task=meta['task_name'],schema_version='1.0',cameras={},qa=[],states=[],actions=[])
    for cam in CAMS:
        rows=ep['cameras'][cam]=[]
        for j in range(parts):
            cap=cv2.VideoCapture(str(w/f'{cam}{j}.mp4'))
            try:
                for _ in range(min(2400,n-j*2400)):
                    ok,im=cap.read()
                    i=len(rows);p=f'{cam}_{i}.jpg'
                    if not ok or not cv2.imwrite(str(root/p),im):raise ValueError('frame '+p)
                    rows.append(dict(timestamp_s=i/30,path=p,frame_id=p))
                if cap.read()[0]:raise ValueError('extra frames')
            finally:cap.release()
    with h5py.File(src/'proprio_stats.h5') as h:
        for k in ('state','action'):
            pos=h[k+'/end/position'][:];gr=h[k+'/effector/position'][:]
            for i in range(n):
                row=dict(timestamp_s=i/30)
                for j,a in enumerate(('left','right')):
                    row[a+'_ee_position']=pos[i,j].tolist()
                    row[a+'_gripper']=float(gr[i,j])
                ep[k+'s'].append(row)
    save(w/'native.json',ep)

def finish(w,d,g,batch):
    folder=w/'joint/prepared'
    report=read(folder/'report.json')
    ep=read(folder/'episode.json')
    if read(w/'seg.json').get('source')=='native':
        for i,row in enumerate(ep['segments']):row['segment_id']=f'native_{i}'
        save(folder/'episode.json',ep)
    if not ep['segments'] or any(report['clips'][0][k] for k in ('missing_views','missing_states','missing_actions')):
        raise ValueError('missing alignment or segments')
    evidence(folder,ep)
    lang=w/'joint/language'
    annotate(folder,lang,dict(types=['caption','cot','steering','vqa','video_qa'],frames=4))
    jobs=list(map(json.loads,(lang/'requests.jsonl').read_text().splitlines()))
    jobs.sort(key=lambda j:(j['type'],len(j['prompt'])))
    t=time.monotonic();calls=g.calls
    labels=[];ticks=set();counts=Counter()
    with (lang/'drafts.jsonl').open('w') as good,(lang/'invalid.jsonl').open('w') as bad:
        for i in range(0,len(jobs),batch):
            part=jobs[i:i+batch]
            for job,raw in zip(part,g.safe(part,w/'native')):
                try:
                    draft=parse(job,raw)
                    item=dict(id=draft['id'],evidence=draft['evidence_frame_ids'],question=draft['question'],answer=draft['answer'])
                    if draft['type']=='steering':
                        tick=math.ceil(draft['start_s']*6)*5
                        while tick in ticks:tick+=5
                        if tick/30>draft['end_s'] or tick>report['frames_kept']-10:raise ValueError('no available tick')
                        item['tick']=tick;ticks.add(tick)
                except ValueError as err:
                    print(json.dumps(dict(segment=job['segment_id'],type=job['type'],reason=str(err),raw=raw)),file=bad)
                    continue
                print(json.dumps(draft,ensure_ascii=False),file=good)
                labels.append(item);counts[draft['type']]+=1
    stats=dict(requests=len(jobs),accepted=len(labels),counts=counts,calls=g.calls-calls,seconds=time.monotonic()-t,status='pending_review')
    save(lang/'summary.json',stats)
    shutil.copytree(lang,d/'language',dirs_exist_ok=True)
    if not labels:raise ValueError('no valid drafts')
    save(w/'auto.json',dict(episode_id=ep['episode_id'],reviewer='automatic unreviewed',unreviewed=True,labels=labels))
    package(w,w/'auto.json',w/'documents.zip')
    partial=d/'documents.partial'
    shutil.copyfile(w/'documents.zip',partial)
    partial.replace(d/'documents.zip')
    print(stats,flush=True)
    return stats

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,nargs='+')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--model',default=os.getenv('ORA_QWEN',str(Path(__file__).resolve().parents[1]/'weights/Qwen3-VL-8B-Instruct')))
    p.add_argument('--segments',choices=['native','flora'],default='flora')
    p.add_argument('--flora-gpu',default='1')
    p.add_argument('--flora-batch',type=int,default=int(os.getenv('FLORA_BATCH','4')))
    a=p.parse_args()
    if min(a.batch,a.flora_batch)<1:p.error('batch must be positive')
    out=a.out.resolve()
    sources=set()
    for src in a.source:
        src=src.resolve()
        if not src.is_dir():p.error(str(src))
        if (src/'metadata.json').exists():sources.add(src)
        else:sources.update(x.parent for x in src.rglob('metadata.json') if not x.is_relative_to(out))
    if not sources:p.error('no metadata.json')
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    worker=g=None
    failed=0
    pool=ThreadPoolExecutor(max_workers=1)
    pending=None
    def consume(resources,src,w,d,sig,start):
        nonlocal g
        with resources:
            try:
                if g is None:g=Generator(a.model)
                result=finish(w,d,g,a.batch)
                if (d/'error.json').exists():(d/'error.json').replace(d/'previous_error.json')
                save(d/'done.json',dict(signature=sig,qc_sha256=hashlib.sha256((d/'qc.json').read_bytes()).hexdigest(),bytes=(d/'documents.zip').stat().st_size,language=result,elapsed=time.monotonic()-start))
                return 0
            except Exception:
                traceback.print_exc()
                save(d/'error.json',dict(source=str(src),error=traceback.format_exc()))
                return 1
    try:
        for src in sorted(sources):
            start=time.monotonic()
            d=out/hashlib.sha256(str(src).encode()).hexdigest()[:16]
            d.mkdir(exist_ok=True)
            try:
                paths=['metadata.json','proprio_stats.h5']+[c+'_color.mp4' for c in CAMS]
                sig=[[k,(src/k).stat().st_size,(src/k).stat().st_mtime_ns] for k in paths]+[a.model,a.batch,a.flora_batch,a.segments,'ego0912-v1']
                done=d/'done.json'
                if done.exists():
                    info=read(done)
                    if info['signature']!=sig:raise ValueError('input or options changed; use new output')
                    if (d/'qc.json').is_file() and read(d/'qc.json').get('decision')=='PASS' and info.get('qc_sha256')==hashlib.sha256((d/'qc.json').read_bytes()).hexdigest() and (d/'documents.zip').is_file() and (d/'documents.zip').stat().st_size==info['bytes']:
                        print('SKIP',src,flush=True);continue
                    done.replace(d/'previous_done.json')
                save(d/'source.json',str(src))
                meta=read(src/'metadata.json')
                with ExitStack() as stack:
                    w=Path(stack.enter_context(tempfile.TemporaryDirectory()))
                    for k in paths:
                        if k!='metadata.json':(w/k).symlink_to(src/k)
                    meta.setdefault('label_info',{}).setdefault('action_config',[])
                    save(w/'metadata.json',meta)
                    n,parts=video(src,w)
                    manifest(src,w,meta,n,parts)
                    def segment_after_pass():
                        nonlocal worker
                        if a.segments=='native':
                            ranges=meta['label_info']['action_config']
                            if not ranges:raise ValueError('missing native segments')
                            cuts=[int(x['start_frame']) for x in ranges]
                            if cuts!=sorted(set(cuts)) or cuts[-1]>=n:raise ValueError('invalid boundaries')
                            cuts[0]=0
                            ends=cuts[1:]+[n]
                            save(w/'seg.json',dict(episode_id='agibot_'+str(meta['episode_id']),source='native',
                                segments=[dict(start_s=round(x/30,9),end_s=round((y-1)/30,9)) for x,y in zip(cuts,ends)]))
                        else:
                            if worker is None or worker.poll() is not None:
                                worker=subprocess.Popen([sys.executable,'-um','robot_vl_pipeline.batch_flora'],stdin=subprocess.PIPE,text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.flora_gpu,FLORA_BATCH=str(a.flora_batch)))
                            job=dict(work=str(w),id='agibot_'+str(meta['episode_id']),task=meta['task_name'],parts=parts)
                            print(json.dumps(job),file=worker.stdin,flush=True)
                            while not (w/'seg.json').exists():
                                if (w/'flora.error').exists():raise RuntimeError((w/'flora.error').read_text())
                                if worker.poll() is not None:raise RuntimeError('Flora exited')
                                if time.monotonic()-start>max(1800,parts*600):raise TimeoutError('Flora')
                                time.sleep(.25)
                        return w/'seg.json'
                    report=prepare(w/'native.json',w/'joint/prepared',
                                   dict(reference='head',tolerance_s=.018,flora_clock={}),
                                   flora=segment_after_pass,on_qc=lambda qc:save(d/'qc.json',qc))
                    if report['qc']['decision']!='PASS':
                        raise ValueError('EgoQC 0912 blocked: '+report['qc']['decision'])
                    shutil.copyfile(w/'seg.json',d/'seg.json')
                    if pending is not None:failed+=pending.result()
                    pending=pool.submit(consume,stack.pop_all(),src,w,d,sig,start)
            except Exception:
                failed+=1
                traceback.print_exc()
                save(d/'error.json',dict(source=str(src),error=traceback.format_exc()))
                if worker and worker.poll() is None and sys.exc_info()[0] is TimeoutError:
                    worker.kill();worker.wait()
        if pending is not None:failed+=pending.result()
    finally:
        pool.shutdown(wait=True)
        lock.close()
        if worker and worker.poll() is None:
            worker.stdin.close();worker.wait(timeout=120)
    if failed:raise SystemExit(1)

if __name__=='__main__':main()
