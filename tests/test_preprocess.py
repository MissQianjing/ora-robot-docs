import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock
from PIL import Image, ImageDraw
from robot_vl_pipeline.demo import create
from robot_vl_pipeline.preprocess import prepare,read,save,clock,motion
from robot_vl_pipeline.runner import run
from robot_vl_pipeline.tempseg import segment_only


class TestPrepare(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.src=create(self.root/"demo")
        self.out=self.root/"out"
        self.cfg=dict(allow_unchecked=True,objects=[dict(id="square",camera="front",frame_id="front_0",
                                                        radius_px=150,xywh=[25,75,60,60])])

    def qc_sample(self, mode):
        import numpy as np
        rng=np.random.default_rng(10)
        row=read(self.src)
        for name in row["cameras"]:
            frames=[]
            for i in range(20):
                path=f"{name}{i}.png"
                if mode=="static":rng=np.random.default_rng(10)
                im=Image.fromarray(rng.integers(0,256,(240,320,3),dtype=np.uint8))
                if name=="wrist" and mode=="dark":
                    im=Image.new("RGB",(320,240))
                im.save(self.src.parent/"raw"/path)
                frames.append(dict(frame_id=path,path=path,timestamp_s=i/10))
            row["cameras"][name]=frames
        row.update(segments=[],qa=[])
        src=self.src.parent/"whole.json"
        save(src,row)
        return prepare(src,self.out,{})

    def test_qc_pass(self):
        report=self.qc_sample("normal")
        self.assertEqual(report["qc"]["decision"],"PASS")
        self.assertEqual(report["qc"]["engine"],"EgoQC-Merge-0912")
        self.assertEqual(report["frames_kept"],20)
        self.assertTrue(read(self.out/"episode.json")["qc_checked"])
        self.assertFalse(list(self.out.glob("clip_*")))

    def test_qc_reject(self):
        report=self.qc_sample("dark")
        self.assertEqual(report["qc"]["decision"],"REJECT")
        self.assertEqual(report["qc"]["cameras"]["front"]["decision"],"PASS")
        self.assertFalse((self.out/"episode.json").exists())

    def test_qc_review(self):
        report=self.qc_sample("static")
        self.assertEqual(report["qc"]["decision"],"REVIEW")
        self.assertFalse((self.out/"episode.json").exists())

    def test_sync(self):
        self.assertEqual(clock(dict(anchors=[[2,0],[12,11]]))(7),5.5)
        cfg=dict(allow_unchecked=True,tolerance_s=.001,clocks={"wrist":{"offset_s":-.01}})
        r=prepare(self.src,self.out,cfg)
        self.assertEqual(r["clips"][0]["missing_views"],0)
        result=run(self.out/"episode.json",self.root/"docs")
        self.assertEqual(result["accepted"],0)  # original label extended past calibrated end

    def test_motion(self):
        s=[dict(timestamp_s=0,left_ee_position=[0,0,0],right_gripper=.4),
           dict(timestamp_s=.1,left_ee_position=[0,0,.01],right_gripper=.2),
           dict(timestamp_s=1,right_gripper=.5)]
        a,b,c=motion(s,{})
        self.assertAlmostEqual(a["speed_m_s"],.1)
        self.assertEqual(b["gripper_event"],"closing")
        self.assertEqual(c["event"],"gap")

    def test_tracking_and_export(self):
        prepare(self.src,self.out,self.cfg)
        clips=self.out
        tracks=read(clips/"tracks.json")
        self.assertEqual(len(tracks),8)
        self.assertEqual(tracks[-1]["xywh"],[145,75,60,60])
        self.assertEqual(run(clips/"episode.json",self.root/"docs")["accepted"],2)

    def test_occlusion_and_duplicate(self):
        for i in (1,2):
            im=Image.new("RGB",(320,240),"white")
            if i==2:
                for x in (30,110):
                    ImageDraw.Draw(im).rectangle((x,80,x+50,130),fill="red")
            im.save(self.src.parent/"raw"/f"wrist_{i}.png")
        prepare(self.src,self.out,self.cfg)
        tracks=read(self.out/"tracks.json")
        self.assertEqual([o["status"] for o in tracks if o["camera"]=="wrist"],
                         ["candidate","lost","lost","candidate"])

    def test_tempseg(self):
        pipeline=Mock()
        pipeline.PROFILE_POOLS={"YAM":"yam"}
        pipeline.segment.return_value=([dict(start_s=0,end_s=1)],[])
        intervals=segment_only(pipeline,{},"YAM","")
        pipeline.Session.return_value.close.assert_called_once()
        pipeline.caption_single.assert_not_called()
        pipeline.caption_three.assert_not_called()
        result=self.root/"flora.json"
        save(result,dict(episode_id="synthetic_demo",segments=intervals))
        prepare(self.src,self.out,dict(allow_unchecked=True,flora_clock={"offset_s":1}),flora=result)
        ep=read(self.out/"episode.json")
        self.assertEqual(ep["segments"][0]["start_s"],1)
        self.assertFalse(ep["qa"])
