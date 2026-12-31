"""Batched YAM window predictor for the dedicated offline Flora process."""
import hashlib,time,json
import torch

def combine(rows,pad):
    keys={'attention_mask','input_ids','mm_token_type_ids','pixel_values_videos','video_grid_thw'}
    if any(set(row)!=keys for row in rows):
        raise ValueError('unexpected Flora processor fields')
    n=max(row['input_ids'].shape[1] for row in rows)
    merged={}
    for key in keys:
        xs=[r[key] for r in rows]
        if key in ('input_ids','attention_mask','mm_token_type_ids'):
            xs=[torch.nn.functional.pad(x,(n-x.shape[1],0),value=pad if key=='input_ids' else 0) for x in xs]
        merged[key]=torch.cat(xs,dim=0)
    return merged

def generate(p,model,proc,rows):
    if len(rows)==1:
        return [p.generate(model,proc,rows[0],1024)]
    tok=proc.tokenizer
    dev=next(model.parameters()).device
    start=time.monotonic()
    try:
        with torch.inference_mode():
            inputs=combine(rows,tok.pad_token_id)
            n=inputs['input_ids'].shape[1]
            if n+1024>32768:raise ValueError('context overflow')
            args={k:v.to(dev) for k,v in inputs.items()}
            ids=model.generate(**args,do_sample=False,num_beams=1,max_new_tokens=1024,
                eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,use_cache=True,max_time=300)
            tails=ids[:,n:].cpu().tolist()
            if len(tails)!=len(rows):raise ValueError('wrong batch length')
            print('FLORA_BATCH',json.dumps(dict(size=len(rows),width=n,seconds=time.monotonic()-start)),flush=True)
            texts=[]
            eos=tok.eos_token_id
            for row,tail in zip(rows,tails):
                end=next((i for i,x in enumerate(tail) if x in ([eos] if isinstance(eos,int) else eos)),None)
                text=tok.decode(tail[:end],skip_special_tokens=True).strip() if end is not None else ''
                texts.append(text or p.generate(model,proc,row,1024))
            return texts
    except torch.cuda.OutOfMemoryError:
        print('FLORA_OOM',len(rows),flush=True)
    torch.cuda.empty_cache()
    h=len(rows)//2
    return generate(p,model,proc,rows[:h])+generate(p,model,proc,rows[h:])

def install(p,size):
    if size==1:return
    if size<1:raise ValueError('positive batch size required')
    class Batched(p.Predictor):
        def predict(self,request):
            from flora_runtime.video_segmentation.fine_subtask import FINE_RESPONSE_SCHEMA
            if request['source']['source_id']!=self.source.source_id or request['model_binding']!=self.bound:
                raise RuntimeError('Production request binding changed')
            predictions=[]
            windows=request['windows']
            for i in range(0,len(windows),size):
                rows=[];meta=[]
                for payload in windows[i:i+size]:
                    w=p.a.window_from_payload(payload,self.source)
                    plan=p.a.temporal_frame_plan(w,list(self.videos['main'].pts_us))
                    indices=plan['source_frame_indices']
                    images=p.frames_for(self.videos,set(indices),mosaic='YAM')
                    inputs,prompt=p.temporal_inputs([images[j] for j in indices],w,self.pool,self.proc,list(self.videos),self.instruction)
                    rows.append(inputs)
                    meta.append((w,plan,hashlib.sha256(prompt.encode()).hexdigest()))
                for (w,plan,digest),text in zip(meta,generate(p,self.model,self.proc,rows),strict=True):
                    predictions.append(dict(scope_id=w.scope_id,prediction_json=text))
                    self.calls.append(dict(window=w.worker_payload(),frame_plan=plan,prompt_sha256=digest,output=text))
            return dict(schema_version=FINE_RESPONSE_SCHEMA,source_id=self.source.source_id,
                model_io_contract=self.bound['model_io_contract'],model_binding=self.bound,predictions=predictions)
    p.Predictor=Batched
