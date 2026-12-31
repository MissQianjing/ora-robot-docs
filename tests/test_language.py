import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from robot_vl_pipeline import language as lang
from robot_vl_pipeline.preprocess import read,save
from robot_vl_pipeline.full import full
from robot_vl_pipeline.demo import create


def reply(job):
    return json.dumps(dict(question="目标运动方向？",answer="向右",evidence=[1,len(job["frames"])]))


class LanguageTest(TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.out=self.root/"result"
        self.src=create(self.root/"demo")
        self.events={"move":dict(failure_s=2.5,failure="测试失败",resume_s=1.5,
                                correction="测试纠正",rollout_id="r1")}
        self.folder=self.out/"language"

    def pipeline(self,events=None,model=None):
        ep=read(self.src)
        ep.update(qa=[],annotation_events=events or {})
        self.src.write_text(json.dumps(ep))
        with patch("robot_vl_pipeline.basic_qc.inspect_episode",return_value={"decision":"PASS"}), \
             patch("robot_vl_pipeline.captions.local_generator",return_value=model) as load:
            result=full(self.src,self.out,dict(language={"local_path":"fake"} if model else {}))
            self.assertEqual(load.call_count,int(bool(model)))
            return result

    def test_gate(self):
        result=self.pipeline()
        self.assertEqual(result["status"],"needs_annotation")
        self.assertEqual(len(list(lang.lines(self.folder/"requests.jsonl"))),5)
        self.assertEqual(len(list(lang.lines(self.folder/"skipped.jsonl"))),3)

    def test_types_and_review(self):
        result=self.pipeline(self.events,reply)
        self.assertEqual(result["status"],"needs_review")
        self.assertFalse((self.out/"vl").exists())
        jobs={j["type"]:j for j in lang.lines(self.folder/"requests.jsonl")}
        self.assertEqual(set(jobs),set(lang.TASKS))
        self.assertEqual(len(jobs["vqa"]["frames"]),1)
        for kind in ("cot","resume","reflection","qa_dagger"):
            self.assertTrue(all(f["timestamp_s"]<=jobs[kind]["end_s"] for f in jobs[kind]["frames"]))
        self.assertNotIn("测试纠正",jobs["reflection"]["prompt"])
        drafts=list(lang.lines(self.folder/"drafts.jsonl"))
        self.assertEqual(len(drafts),8)
        self.assertTrue(all(d["review_status"]=="pending" for d in drafts))
        decision=self.root/"approve.json"
        save(decision,dict(reviewer="unit test",episode_id="synthetic_demo",approved_ids=[d["id"] for d in drafts]))
        dest=self.root/"export"
        lang.publish(self.folder,decision,dest)
        self.assertEqual(len(list(lang.lines(dest/"documents.jsonl"))),7)
        self.assertEqual(read(dest/"instructions.jsonl")["role"],"user")
        self.assertNotIn("answer",read(dest/"instructions.jsonl"))
        drafts[0]["answer"]="tampered"
        (self.folder/"drafts.jsonl").write_text("\n".join(map(json.dumps,drafts)))
        with self.assertRaisesRegex(ValueError,"draft changed"):
            lang.publish(self.folder,decision,self.root/"changed")

    def test_invalid(self):
        def bad(job):
            if job["type"]=="video_qa":
                return json.dumps(dict(question="q",answer="a",evidence=[1,2]))
            return "invalid" if job["type"]=="vqa" else '{"answer":"a","evidence":[99]}'
        self.pipeline(None,bad)
        self.assertFalse(list(lang.lines(self.folder/"drafts.jsonl")))
        self.assertEqual(len(list(lang.lines(self.folder/"invalid.jsonl"))),5)
