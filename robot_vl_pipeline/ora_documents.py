"""Export AgiBot Alpha episodes and evidence-reviewed VL labels to ORA repro JSONL."""
import argparse,json,subprocess,sys,tempfile
from pathlib import Path
import h5py,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from .export import document
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'third_party/ora_repro'))
from repro.training.align import convert
from ora.utils.math_utils import rotmat_to_rot6d

def dump(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False)

def require(ok,reason):
    if not ok: raise ValueError(reason)

def vectors(f,name,n):
    xyz=f[name+'/end/position'][:]
    q=f[name+'/end/orientation'][:]
    g=f[name+'/effector/position'][:]
    require(xyz.shape==(n,2,3) and q.shape==(n,2,4) and g.shape==(n,2),'expected two flange poses and grippers')
    require(np.allclose(np.linalg.norm(q,axis=-1),1,atol=.01),'bad xyzw')
    rot=Rotation.from_quat(q.reshape(-1,4)).as_matrix()
    v=np.concatenate((xyz,rotmat_to_rot6d(rot).reshape(n,2,6),g[...,None]),axis=-1).reshape(n,20)
    require(np.isfinite(v).all(),'nonfinite pose')
    return v.tolist()

def camera(video,key,ticks,out):
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,avg_frame_rate','-of','json',str(video)]))['streams'][0]
    require(info['avg_frame_rate']=='30/1' and int(info['nb_frames'])==ticks,'video clock or length mismatch')
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['ffmpeg','-v','error','-xerror','-threads','4','-i',str(video),'-vf',
            r'select=not(mod(n\,5)),scale=640:-2','-vsync','0','-threads','3','-q:v','2','-start_number','0',tmp+'/%06d.jpg'],check=True)
        for i in range(0,ticks-9,5):
            folder=out/'samples'/str(i)
            folder.mkdir(parents=True,exist_ok=True)
            (folder/(key+'.jpg')).write_bytes((Path(tmp)/f'{i//5:06d}.jpg').read_bytes())

def export(src,out,review):
    meta=json.loads((src/'metadata.json').read_text())
    eid='agibot_'+str(meta['episode_id'])
    require(eid==review['episode_id'] and review['reviewer'].strip(),'wrong review')
    from .basic_qc import require_pass
    folder=src/'joint/prepared'
    ep=json.loads((folder/'episode.json').read_text())
    report=json.loads((folder/'report.json').read_text())
    qc=require_pass(report,ep)
    require(ep['episode_id']==eid and set(qc['cameras'])=={'head','hand_left','hand_right'},'wrong QC episode or cameras')
    with h5py.File(src/'proprio_stats.h5') as f:
        ts=f['timestamp'][:]
        n=len(ts)
        require(report['frames_in']==report['frames_kept']==n and all(len(v)==n for v in ep['cameras'].values()),'QC length mismatch')
        require(n>=10 and np.all(ts[1:]>ts[:-1]),'invalid H5 timestamps')
        state=vectors(f,'state',n)
        action=vectors(f,'action',n)
    out.mkdir(parents=True,exist_ok=False)
    (out/'qc.json').write_text(dump(qc))
    frames=[dict(tick=i,sample=f'samples/{i}',command=a) for i,a in enumerate(action)]
    prompts={}
    for s in meta['label_info']['action_config']:
        tick=((int(s['start_frame'])+4)//5)*5
        require(0<=tick<=n-10 and tick not in prompts and tick<s['end_frame']<=n,'invalid subtask')
        prompts[tick]=s['action_text']
    labels=[]
    if review['labels']:
        ep=json.loads((src/'joint/prepared/episode.json').read_text())
        require(ep['episode_id']==eid,'wrong prepared episode')
        visible={f['frame_id']:dict(f,camera=k) for k,v in ep['cameras'].items() for f in v}
        drafts={v['id']:v for v in map(json.loads,(src/'joint/language/drafts.jsonl').read_text().splitlines())}
        used=set()
        for item in review['labels']:
            d=drafts[item['id']]
            require(d['episode_id']==eid and d['id'] not in used,'draft mismatch')
            used.add(d['id'])
            ids=item['evidence']
            times=[visible[k]['timestamp_s'] for k in ids]
            require(ids and all(d['start_s']<=t<=d['end_s'] for t in times),'outside segment')
            require(d['type']!='video_qa' or len(set(times))>=2,'needs multiple times')
            require(item['answer'].strip(),'empty text')
            if d['type']=='steering':
                tick=item['tick']
                require(0<=tick<=n-10 and tick%5==0 and d['start_s']<=tick/30<=d['end_s'],'misaligned steering')
                prompts[tick]=item['answer']
                continue
            require(item['question'].strip(),'empty prompt')
            qa=dict(d,evidence_frame_ids=ids,question=item['question'],answer=item['answer'],review_status='pending' if review.get('unreviewed') or review.get('unchecked_test') else 'assistant_revised')
            doc=document(ep,d,qa,visible,src/'native',out)
            doc['provenance'].update(draft_id=d['id'],annotation_source=review['reviewer'])
            labels.append(doc)
    for key,cam in [('top','head'),('left','hand_left'),('right','hand_right')]:
        camera(src/(cam+'_color.mp4'),key,n,out)
    for i in range(0,n-9,5):
        if i in prompts:
            frames[i]['prompt']=(meta['task_name']+'. ' if i==0 else '')+prompts[i]
        obs=dict(state=state[i],prompt=frames[i].get('prompt',meta['task_name']),tick=i,capture_ns=int(ts[i]))
        (out/frames[i]['sample']/'observation.json').write_text(dump(obs))
    robot=convert(dict(hz=30,frames=frames),out,out)
    robot['provenance']=dict(episode_id=eid,source='AgiBotWorld Alpha',hz=30,alignment='shared frame index',ticks=n,
        state='flange m, rot6d, gripper opening mm',absolute='flange m, rot6d, gripper closure 0..1',
        calibration='native AgiBot, not YAM calibrated',prompt_ticks=sorted(prompts),qc='PASS',qc_engine=qc['engine'])
    for label in labels:
        label['provenance'].update(qc='PASS',qc_engine=qc['engine'])
    if review.get('unreviewed') or review.get('unchecked_test'):
        robot['provenance'].update(review_status='pending',test_only=True)
        for label in labels:
            label['provenance'].update(test_only=True)
    docs=[robot]+labels
    (out/'review.json').write_text(dump(review))
    (out/'timestamps_ns.json').write_text(dump(ts.tolist()))
    with (out/'documents.partial').open('x') as stream:
        for doc in docs:stream.write(dump(doc)+'\n')
    (out/'documents.partial').rename(out/'documents.jsonl')
    print(dump(dict(documents=len(docs),vl=len(labels),action_blocks=len(robot['turns']),ticks=n)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','review','output'):p.add_argument(k,type=Path)
    a=p.parse_args()
    export(a.source.resolve(),a.output.resolve(),json.loads(a.review.read_text()))
