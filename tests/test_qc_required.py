import json
import sys
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from robot_vl_pipeline import batch_ora as batch
from robot_vl_pipeline.full import full
from robot_vl_pipeline.preprocess import prepare, read, save
from robot_vl_pipeline.language import annotate


class MandatoryQC(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.videos = {}
        for camera in ("main", "side"):
            name = camera + ".avi"
            writer = cv2.VideoWriter(str(self.base/name), cv2.VideoWriter_fourcc(*"MJPG"),
                                     10, (320,240))
            self.assertTrue(writer.isOpened())
            rng = np.random.default_rng(4)
            for _ in range(20):
                frame = rng.integers(0,256,(240,320,3),dtype=np.uint8)
                writer.write(frame if camera=="main" else np.zeros_like(frame))
            writer.release()
            self.videos[camera] = dict(path=name, fps=10, start_s=0)
        self.src = self.base/"robot.json"
        self.out = self.base/"out"

    def test_generic_block(self):
        save(self.src,dict(episode_id="custom",task="move",videos=self.videos))
        self.assertEqual(full(self.src,self.out,{})["status"],"qc_blocked")
        cameras = read(self.out/"prepared/report.json")["qc"]["cameras"]
        self.assertEqual(cameras["side"]["decision"],"REJECT")
        self.assertFalse((self.out/"language").exists())
        with self.assertRaises(ValueError):
            prepare(self.out/"input/episode.json",self.base/"bypass",dict(allow_unchecked=True))

    def test_generic_pass_and_report_required(self):
        self.videos.pop("side")
        save(self.src,dict(episode_id="custom",task="move",videos=self.videos))
        self.assertEqual(full(self.src,self.out,{})["status"],"needs_annotation")
        folder=self.out/"prepared"
        report=read(folder/"report.json")
        report["qc"]["cameras"]["main"]["decision"]="REVIEW"
        (folder/"report.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError,"EgoQC"):
            annotate(folder,self.base/"drafts",{})

    def test_batch_blocks_before_inference(self):
        src=self.base/"raw"
        src.mkdir()
        save(src/"metadata.json",dict(episode_id=1,task_name="test"))
        for name in ["proprio_stats.h5"]+[c+"_color.mp4" for c in batch.CAMS]:
            (src/name).touch()
        def manifest(src,w,*args):
            from robot_vl_pipeline.ingest import decode
            save(self.src,dict(episode_id="custom",task="test",videos={"head":self.videos["side"]},
                               source_root=str(self.base)))
            ep=read(decode(self.src,w/"input"))
            ep["source_root"]="input/frames"
            save(w/"native.json",ep)
        with patch.object(batch,"video",return_value=(20,1)),patch.object(batch,"manifest",manifest), \
             patch.object(batch,"Generator") as model,patch.object(batch.subprocess,"Popen") as flora, \
             patch.object(batch.traceback,"print_exc"),patch.object(sys,"argv",["batch",str(src),"--out",str(self.out)]):
            with self.assertRaises(SystemExit):
                batch.main()
            model.assert_not_called()
            flora.assert_not_called()
        self.assertEqual(read(next(self.out.glob("*/qc.json")))["decision"],"REJECT")
        self.assertFalse(list(self.out.glob("*/documents.zip")))
