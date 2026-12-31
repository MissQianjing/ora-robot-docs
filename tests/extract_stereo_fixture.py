import sys,io,glob,json,zipfile,numpy as np,cv2
from pathlib import Path
import h5py,av
base=Path(sys.argv[1])
base.mkdir(parents=True,exist_ok=False)
z=zipfile.ZipFile(sys.argv[2])
h=h5py.File(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('hdf5')))),'r')
start=int(h['rgb_left/timestamp_us'][0])
cams={}
for cam in ('rgb_left','rgb_right'):
    p=next(n for n in z.namelist() if cam in n and n.endswith('h264'))
    frames=cams[cam]=[]
    with z.open(p) as f,av.open(f,format="h264") as stream:
        for i,frame in enumerate(stream.decode(video=0)):
            img=cv2.resize(frame.to_ndarray(format='bgr24'),(640,360))
            name=f'{cam}_{i}'
            cv2.imwrite(str(base/(name+'.png')),img)
            frames.append(dict(frame_id=name,path=name+'.png',timestamp_s=(int(h[cam+'/timestamp_us'][i])-start)*1e-6))
            if i==29:break
print(cams['rgb_left'][:2],cams['rgb_right'][:2])
(base/'episode.json').write_text(json.dumps(dict(schema_version='1.0',episode_id='episode_20261119_084637',source_root='.',cameras=cams,task='stereo test')))
