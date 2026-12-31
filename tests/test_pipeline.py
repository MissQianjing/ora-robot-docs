import unittest,tempfile,json,hashlib
from pathlib import Path
from robot_vl_pipeline.demo import create
from robot_vl_pipeline.runner import run
from robot_vl_pipeline.sync import nearest
from robot_vl_pipeline.quality import check

class PipelineTests(unittest.TestCase):
    def test_roundtrip_source_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);manifest=create(base/"demo")
            before={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (base/"demo/raw").glob("*")}
            result=run(manifest,base/"result")
            self.assertEqual((result["accepted"],result["rejected"]),(2,1))
            docs=[json.loads(l) for l in (base/"result/documents.jsonl").read_text().splitlines()]
            self.assertEqual([len(d["turns"][0]["images"]) for d in docs],[1,2])
            for d in docs:
                for p in d["turns"][0]["images"]:self.assertTrue((base/"result"/p).is_file())
            after={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (base/"demo/raw").glob("*")}
            self.assertEqual(before,after)
            with self.assertRaises(FileExistsError):run(manifest,base/"result")
    def test_sync_tolerance(self):
        x=[dict(timestamp_s=0),dict(timestamp_s=1)]
        self.assertIsNone(nearest(x,.5,.1))
        self.assertEqual(nearest(x,.98,.05)["timestamp_s"],1)
    def test_unseen_evidence_rejected(self):
        q=dict(type="vqa",question="q",answer="a",review_status="human_approved",evidence_frame_ids=["missing"])
        self.assertEqual(check(q,{}),"evidence_not_in_model_input")
    def test_raw_output_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);p=create(base/"demo")
            with self.assertRaises(ValueError):run(p,base/"demo/raw/result")
    def test_invalid_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);p=create(base/"demo");a=json.loads(p.read_text())
            a["cameras"]["front"].reverse();p.write_text(json.dumps(a))
            with self.assertRaises(ValueError):run(p,base/"result")
if __name__=="__main__":unittest.main()
