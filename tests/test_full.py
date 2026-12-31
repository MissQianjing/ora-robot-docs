import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from PIL import Image
from robot_vl_pipeline.full import full
from robot_vl_pipeline.preprocess import read,save
from test_sam3 import Fixture


class FullTest(TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base=Path(temp.name)
        self.src=base/"episode.json"
        self.out=base/"result"
        (base/"raw").mkdir()
        rng=np.random.default_rng(17)
        frames=[]
        for i in range(16):
            name=f"{i}.png"
            image=rng.integers(0,256,(240,320,3),dtype=np.uint8)
            image[80:110,50+i:80+i]=[255,0,0]
            Image.fromarray(image).save(base/"raw"/name)
            frames.append(dict(path=name,frame_id=name,timestamp_s=i/10))
        self.ep=dict(episode_id="test",synthetic=True,source_root="raw",schema_version="1.0",
                     cameras={"head":frames},task="red square",
                     states=[dict(timestamp_s=i/10,gripper=i*.01) for i in range(16)],
                     qa=[dict(type="vqa",segment_id="whole",question="What shape?",answer="square",
                              review_status="human_approved",evidence_frame_ids=["0.png"])])
        self.cfg=dict(object_tracking=dict(backend="sam3",targets=["red square"],visualize=False))

    def test_assisted(self):
        save(self.src,self.ep)
        before=self.src.read_bytes()
        res=full(self.src,self.out,self.cfg,predictor=Fixture())
        self.assertEqual(res["status"],"test_only")
        self.assertEqual(self.src.read_bytes(),before)
        self.assertFalse((self.out/"vl").exists())
        evidence=read(self.out/"prepared/annotation_inputs.jsonl")
        self.assertEqual(len(evidence["motion"]),15)
        with (self.out/"prepared"/evidence["observations"]).open() as file:
            first=json.loads(file.readline())
        self.assertIn("head",first["object_tracks"])

    def test_no_model(self):
        save(self.src,self.ep)
        with patch("robot_vl_pipeline.object_tracking.sam3_backend.load",side_effect=RuntimeError("no GPU")):
            with self.assertRaisesRegex(RuntimeError,"no GPU"):
                full(self.src,self.out,self.cfg)
        self.assertEqual(read(self.out/"status.json")["status"],"failed")
        self.assertFalse((self.out/"vl").exists())

    def test_approved(self):
        save(self.src,self.ep)
        res=full(self.src,self.out,{})
        self.assertEqual(res["documents"],1)
        self.assertEqual(read(self.out/"vl/documents.jsonl")["turns"][0]["answer"],"square")

    def test_no_qa(self):
        save(self.src,dict(self.ep,qa=[]))
        self.assertEqual(full(self.src,self.out,{})["status"],"needs_annotation")
        self.assertFalse((self.out/"vl").exists())

        job=json.loads((self.out/"language/requests.jsonl").read_text().splitlines()[0])
        self.assertEqual(job["model"],"Qwen/Qwen3-VL-8B-Instruct")
        self.assertEqual(len(job["frames"]),4)
        self.assertNotIn("answer",job)

    def test_caption_draft(self):
        save(self.src,dict(self.ep,qa=[]))
        with patch("robot_vl_pipeline.captions.local_generator",return_value=lambda job:"测试描述"):
            res=full(self.src,self.out,{"captions":{"local_path":"test"}})
        self.assertEqual(res["captions"]["status"],"pending_review")
        self.assertEqual(read(self.out/"prepared/caption_drafts.jsonl")["review_status"],"pending")
        self.assertFalse((self.out/"vl").exists())

    def test_mandatory_qc(self):
        save(self.src,self.ep)
        with self.assertRaisesRegex(ValueError,"requires QC"):
            full(self.src,self.out,{"allow_unchecked":True})
        with patch("robot_vl_pipeline.basic_qc.inspect_episode",return_value={"decision":"REJECT"}):
            self.assertEqual(full(self.src,self.out,self.cfg)["status"],"qc_blocked")
        self.assertFalse((self.out/"prepared/episode.json").exists())
