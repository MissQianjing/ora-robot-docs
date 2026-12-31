import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from robot_vl_pipeline.demo import create
from robot_vl_pipeline.preprocess import prepare
from robot_vl_pipeline.object_tracking.dino_sam2 import associate


class Video:
    cfg={"redetect_every":2}
    calls=0

    def detect(self,image,target):
        self.calls+=1
        return [] if self.calls==3 else [([1,2,10,12],.8)]

    def track(self,images,boxes,ids):
        for f in images:
            mask=np.zeros((1,f.height,f.width),bool)
            mask[0,2:12,1:10]=True
            yield mask


class TestDino(TestCase):
    def test_overlapping_windows(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            src=create(root/"demo")
            cfg=dict(allow_unchecked=True,object_tracking=dict(backend="dino_sam2",targets=["cup"],visualize=False))
            with patch("robot_vl_pipeline.object_tracking.dino_sam2.Models",return_value=Video()):
                report=prepare(src,root/"out",cfg)
            self.assertEqual(report["object_tracking"]["backend"],"dino_sam2")
            rows=[json.loads(x)["object_tracks"] for x in (root/"out/aligned.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows),4)
            self.assertEqual([r["front"][0]["instances"][0]["local_id"] for r in rows],[1]*4)
            self.assertFalse(rows[0]["wrist"][0]["instances"])
            self.assertEqual(rows[2]["wrist"][0]["instances"][0]["local_id"],1)
            self.assertEqual(rows[2]["front"][0]["detection_frame_id"],rows[2]["front"][0]["frame_id"])

    def test_one_to_one(self):
        a,b=[0,0,10,10],[20,20,30,30]
        ids,last=associate([(b,.8),(a,.9),(a,.7)],{1:a,2:b},2,.3)
        self.assertEqual(ids[0],2)
        self.assertEqual(set(ids),{1,2,3})
        self.assertEqual(last,3)
