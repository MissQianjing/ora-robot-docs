import unittest, tempfile, sys,json
from pathlib import Path
from unittest.mock import patch
from robot_vl_pipeline import batch_ora as b

class TestBatch(unittest.TestCase):
    def test_oom(self):
        import torch
        def gen(_,items,root):
            if len(items)>2:raise torch.cuda.OutOfMemoryError()
            return items
        with patch.object(b.Generator,'generate',gen):
            items=list(range(9))
            self.assertEqual(b.Generator.__new__(b.Generator).safe(items,None),items)

    def test_failure_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'src';out=Path(td)/'out'
            for name in ['bad','good']:
                p=src/name;p.mkdir(parents=True)
                b.save(p/'metadata.json',dict(episode_id=name,task_name='test'))
            for name in ['proprio_stats.h5']+[c+'_color.mp4' for c in b.CAMS]:
                (src/'good'/name).touch()
            def prepare(src, dest, config, *, flora, on_qc):
                on_qc({"decision":"PASS"})
                return {"qc":{"decision":"PASS"}}
            def finish(w,d,*args):
                (d/'documents.zip').write_bytes(b'fixture')
                return {}
            with patch.object(b,'prepare',side_effect=prepare),patch.object(sys,'argv',['batch',str(src),'--out',str(out)]),patch.object(b,'video',return_value=(600,1)),patch.object(b,'manifest',side_effect=lambda s,w,*args:b.save(w/'seg.json',{})),patch.object(b,'Generator'),patch.object(b,'finish',side_effect=finish) as mock,patch.object(b.subprocess,'Popen'),patch.object(b.traceback,'print_exc'):
                for i in range(2):
                    with self.assertRaises(SystemExit):b.main()
                self.assertEqual(mock.call_count,1)
                self.assertEqual(len(list(out.glob('*/error.json'))),1)
                self.assertEqual(len(list(out.glob('*/done.json'))),1)
