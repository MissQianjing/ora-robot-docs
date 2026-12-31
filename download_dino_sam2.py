"""Anonymous, pinned per snapshot. Only fetch model data, never remote code."""
import json, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

def fetch(url,*args):
    return subprocess.check_output(['curl','-fsSL','--retry','2','--connect-timeout','12',*args,url])

def download(repo):
    meta=json.loads(fetch('https://huggingface.co/api/models/'+repo))
    if meta.get('gated') or meta['private']:
        raise RuntimeError(repo)
    dest=Path(__file__).resolve().parent/'weights'/repo.split('/')[-1]
    dest.mkdir(parents=True,exist_ok=True)
    rev=meta['sha']
    print(repo,rev,'public',flush=True)
    for item in sorted(meta['siblings'],key=lambda i:i['rfilename'].endswith('safetensors')):
        name=item['rfilename']
        if '/' in name or not name.endswith(('.json','.safetensors','vocab.txt')):
            continue
        out=dest/name
        if out.exists():
            continue
        tmp=dest/(name+'.part')
        fetch(f'https://huggingface.co/{repo}/resolve/{rev}/{name}', '-o',str(tmp))
        tmp.rename(out)
        print(out,out.stat().st_size,flush=True)
    (dest/'revision').write_text(rev)

if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(download,['IDEA-Research/grounding-dino-tiny','facebook/sam2.1-hiera-small']))
