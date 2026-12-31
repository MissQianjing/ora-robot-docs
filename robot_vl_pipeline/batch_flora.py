"""One offline TempSeg session for a queue of AgiBot episodes."""
import sys,os,json,time,subprocess,traceback
from pathlib import Path
from .integrations.existing import FLORA
import huggingface_hub

def local(repo,*args,**kwargs):
    return {'nvidia/Flora-TempSeg':os.getenv('FLORA_ADAPTER',str(FLORA.parent.parent/'weights/Flora-TempSeg')),'Qwen/Qwen3.5-9B':os.getenv('FLORA_BASE',str(FLORA.parent.parent/'weights/Qwen3.5-9B'))}[repo]

def main():
    huggingface_hub.snapshot_download=local
    sys.path.insert(0,str(FLORA))
    from batch_utils.api import DataEnginePipeline
    from batch_utils import pipeline
    from .flora_windows import install
    install(pipeline,int(os.getenv("FLORA_BATCH","4")))
    class Resident(pipeline.Session):
        def load(self,kind):
            if self.model is not None:
                return self.model,self.proc
            model,proc=super().load(kind)
            if os.getenv('FLORA_ATTENTION')=='flash_attention_2':
                model.get_base_model().set_attn_implementation('flash_attention_2')
            return model,proc
    session=Resident()
    try:
        for line in sys.stdin:
            job=json.loads(line)
            path=Path(job['work'])
            try:
                rows=[]
                for i in range(job['parts']):
                    cache=path/f'part{i}.json'
                    if not cache.exists():
                        cams=[str(path/f'{c}{i}.mp4') for c in ('head','hand_left','hand_right')]
                        videos,key=DataEnginePipeline._inputs(cams[0],'yam',*cams[1:],False,job['task'])
                        segs,_=pipeline.segment(videos,pipeline.PROFILE_POOLS[key],session,job['task'],lambda *a,**kw:None)
                        if not segs: raise ValueError('no intervals')
                        cache.with_suffix('.tmp').write_text(json.dumps([{k:s[k]+80*i for k in ('start_s','end_s')} for s in segs]))
                        cache.with_suffix('.tmp').replace(cache)
                    rows.extend(json.loads(cache.read_text()))
                (path/'seg.tmp').write_text(json.dumps(dict(episode_id=job['id'],segments=rows)))
                (path/'seg.tmp').replace(path/'seg.json')
            except Exception:
                (path/'flora.error').write_text(traceback.format_exc())
    finally:
        session.close()
if __name__=='__main__':main()
