"""Roundtrip the exported package without initializing a policy."""
import json,sys
from pathlib import Path
import h5py,numpy as np
from PIL import Image
from .ora_documents import require,vectors
from repro.cluster.documents import Documents
from repro.reference import read_sample
from repro.training.data import relative

def verify(root,h5):
    index=Documents(root/'documents.jsonl',seed=1)
    counts=dict(documents=len(index.offsets),robot=0,vl=0,blocks=0,images=0)
    def local(s):
        p=(root/s).resolve()
        require(p.is_relative_to(root),'external path')
        return p
    with h5py.File(h5) as f:
        ts=f['timestamp'][:]
        state=vectors(f,'state',len(ts))
        cmd=vectors(f,'action',len(ts))
    require(json.loads((root/'timestamps_ns.json').read_text())==ts.tolist(),'clock mismatch')
    for k in range(len(index.offsets)):
        doc=json.loads(index[k])
        require(doc['turns'],'empty document')
        robot='sample' in doc['turns'][0]
        counts['robot' if robot else 'vl']+=1
        if robot:require(len(doc['turns'])==len(range(0,len(ts)-9,5)),'missing blocks')
        for j,t in enumerate(doc['turns']):
            if robot:
                p=local(t['sample'])
                i=j*5
                meta=json.loads((p/'observation.json').read_text())
                require(meta['tick']==i and meta['capture_ns']==ts[i],'wrong tick')
                obs,_=read_sample(p)
                require(np.allclose(obs.state,state[i]),'state mismatch')
                require(t['absolute']==cmd[i+5:i+10],'target mismatch')
                require(np.isfinite(relative(obs.state,t['absolute'])).all(),'relative action')
                counts['blocks']+=1
                counts['images']+=3
            else:
                require(t['prompt'] and t['answer'] and t['images'],'empty VL')
                for image in t['images']:
                    with Image.open(local(image)) as im:im.load()
                    counts['images']+=1
    require(counts['robot']==1,'one trajectory expected')
    (root/'verified.json').write_text(json.dumps(counts,indent=2))
    print(counts)
if __name__=='__main__':verify(Path(sys.argv[1]).resolve(),sys.argv[2])
