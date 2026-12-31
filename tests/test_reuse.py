import unittest,json,tempfile,hashlib
from pathlib import Path
from robot_vl_pipeline.integrations.existing import align,import_flora,ORA,FLORA
from robot_vl_pipeline.demo import create
class ExistingCodeTests(unittest.TestCase):
    def test_original_align(self):
        with tempfile.TemporaryDirectory() as tmp:
            b=Path(tmp);src=b/"raw.jsonl";dst=b/"aligned.jsonl"
            row=dict(hz=30,completed=True,frames=[dict(tick=i,sample=str(ORA/"repro/evidence/seed0"),command=[0.0]*20,mistake=i==10) for i in range(15)])
            src.write_text(json.dumps(row)+"\n")
            before=hashlib.sha256(src.read_bytes()).hexdigest()
            align(src,dst)
            out=json.loads(dst.read_text())
            self.assertEqual(len(out["turns"]),3)
            self.assertEqual(out["turns"][0]["absolute"],[[0.0]*20]*5)
            self.assertTrue(out["turns"][0]["loss"])
            self.assertFalse(out["turns"][1]["loss"])
            self.assertTrue(out["turns"][-1]["done"])
            self.assertEqual(before,hashlib.sha256(src.read_bytes()).hexdigest())
    def test_flora_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            b=Path(tmp);episode=create(b/"demo");ann=b/"flora.json"
            ann.write_text(json.dumps(dict(segments=[dict(start_s=0,end_s=1,caption="Move a square.",status="complete")])))
            row=import_flora(episode,ann,b/"imported.json",offset_s=.2)
            self.assertEqual(row["segments"][0]["start_s"],.2)
            self.assertEqual(row["segments"][0]["review_status"],"pending")
            self.assertEqual(len(row["unmapped_qa"]),3)
            self.assertEqual(row["qa"],[])
    def test_sources_exist(self):
        self.assertTrue((ORA/"repro/training/data.py").is_file())
        self.assertTrue((FLORA/"infer.py").is_file())
if __name__=="__main__":unittest.main()
