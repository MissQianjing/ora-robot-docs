import unittest
from types import SimpleNamespace
import torch
from robot_vl_pipeline.flora_windows import combine,generate

def row(n):
    x=torch.ones(1,n,dtype=torch.long)
    return dict(input_ids=x*n,attention_mask=x,mm_token_type_ids=x*2,
                video_grid_thw=torch.tensor([[1,n,2]]),pixel_values_videos=torch.full((n,2),n))

class TestWindows(unittest.TestCase):
    def test_padding(self):
        a=combine([row(2),row(3)],8)
        self.assertEqual(a['input_ids'].tolist(),[[8,2,2],[3,3,3]])
        self.assertEqual(a['attention_mask'][0].tolist(),[0,1,1])
        self.assertEqual(a['mm_token_type_ids'][0].tolist(),[0,2,2])
        self.assertEqual(a['pixel_values_videos'][:,0].tolist(),[2,2,3,3,3])
        self.assertEqual(a['video_grid_thw'].shape,(2,3))

    def test_generate(self):
        sizes=[]
        def run(**kw):
            x=kw['input_ids']
            sizes.append(len(x))
            if len(x)>2:raise torch.cuda.OutOfMemoryError()
            return torch.cat([x,x[:,-1:],torch.zeros_like(x[:,:1])],dim=1)
        model=SimpleNamespace(parameters=lambda:iter([torch.tensor(1)]),generate=run)
        proc=SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=8,eos_token_id=0,decode=lambda x,**kw:str(x[0])))
        self.assertEqual(generate(None,model,proc,[row(i) for i in range(2,6)]),['2','3','4','5'])
        self.assertEqual(sizes,[4,2,2])
