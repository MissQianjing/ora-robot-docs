import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import cv2
import numpy as np
from robot_vl_pipeline.demo import create
from robot_vl_pipeline.preprocess import prepare, read
from robot_vl_pipeline.runner import run
from robot_vl_pipeline.object_tracking.targets import prompts


class Fixture:
    def __init__(self, truncate=False):
        self.requests=[]
        self.truncate=truncate

    def handle_request(self, req):
        self.requests.append(req["type"])
        if req["type"]=="start_session":
            self.paths=sorted(Path(req["resource_path"]).iterdir())
            return {"session_id":"test"}

    def handle_stream_request(self,req):
        assert req["propagation_direction"]=="forward"
        for i,path in enumerate(self.paths):
            if i==2 and self.truncate:
                return
            image=cv2.imread(str(path))
            mask=(image[:,:,2]>200)&(image[:,:,1]<50)
            yield dict(frame_index=i,outputs=dict(out_obj_ids=[3],out_probs=[.4 if i==1 else .9],
                out_binary_masks=[mask if i!=2 else np.zeros_like(mask)]))


class TestTracking(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        self.src=create(self.base/"demo")
        self.dest=self.base/"prepared"
        self.cfg=dict(allow_unchecked=True,object_tracking=dict(backend="sam3",targets=["red square"]))

    def test_multicam(self):
        fake=Fixture()
        report=prepare(self.src,self.dest,self.cfg,predictor=fake)
        self.assertEqual(fake.requests,["start_session","add_prompt","close_session"]*2)
        self.assertEqual(report["clips"][0]["track_rows"],6)
        self.assertEqual(report["object_tracking"]["backend"],"test_fixture")
        rows=[json.loads(x) for x in (self.dest/"aligned.jsonl").read_text().splitlines()]
        inst=rows[1]["object_tracks"]["wrist"][0]["instances"][0]
        self.assertEqual(inst["speed_px_s"],40)
        self.assertIn("low_confidence",inst["flags"])
        self.assertTrue((self.dest/inst["mask"]).is_file())
        self.assertEqual(rows[2]["object_tracks"]["front"][0]["instances"],[])
        last=rows[3]["object_tracks"]["front"][0]["instances"][0]
        self.assertIsNone(last["speed_px_s"])
        self.assertIn("gap",last["flags"])
        for cam in ("front","wrist"):
            q=report["object_tracking"]["cameras"][cam][0]
            self.assertEqual(q["visibility"],.75)
            cap=cv2.VideoCapture(str(self.dest/"object_tracking"/q["directory"]/"preview.mp4"))
            self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT),4)
            cap.release()
        with self.assertRaisesRegex(ValueError,"test fixtures"):
            run(self.dest/"episode.json",self.base/"train")

    def test_missing_view_and_prompts(self):
        self.cfg["tolerance_s"]=.001
        self.cfg["object_tracking"].update(targets=["x","y"],visualize=False)
        fake=Fixture()
        prepare(self.src,self.dest,self.cfg,predictor=fake)
        self.assertEqual(fake.requests.count("close_session"),4)
        self.assertNotIn("wrist",json.loads((self.dest/"aligned.jsonl").read_text().splitlines()[0])["object_tracks"])
        self.assertEqual(prompts({"task":"把红色水杯放进收纳盒"},{}),["red cup","storage box"])

    def test_incomplete(self):
        fake=Fixture(True)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            prepare(self.src,self.dest,self.cfg,predictor=fake)
        self.assertEqual(fake.requests[-1],"close_session")
        self.assertFalse((self.dest/"episode.json").exists())
