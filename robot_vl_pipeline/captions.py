"""Create per-segment caption requests. Only run a local model when configured."""
import json
from pathlib import Path
from .frames import extract
from .segment import split
from .schema import resolve_image

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
PROMPT = ("按时间顺序用一句中文描述画面中可见的机器人动作，注明操作对象、"
          "左右手和可见变化。只描述有画面证据的内容，看不清时明确说明，"
          "不要根据任务目标推断抓取成功。")


def requests(ep, count):
    if not isinstance(count,int) or count<1:
        raise ValueError("caption frames must be a positive integer")
    for seg in split(ep):
        obs=extract(ep,seg,ep["sync_reference"],count,ep["sync_tolerance_s"])
        refs={}
        for o in obs:
            for camera,f in o["cameras"].items():
                if f and seg["start_s"]<=f["timestamp_s"]<=seg["end_s"]:
                    refs[f["frame_id"]]=dict(camera=camera,frame_id=f["frame_id"],
                                              timestamp_s=f["timestamp_s"],path=f["path"])
        yield dict(episode_id=ep["episode_id"],segment_id=seg["segment_id"],model=MODEL,
                   prompt=PROMPT,frames=sorted(refs.values(),key=lambda f:f["timestamp_s"]))


def local_generator(path,root):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError("local Qwen caption inference requires CUDA")
    processor=AutoProcessor.from_pretrained(path,local_files_only=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(
        path,local_files_only=True,torch_dtype="auto").eval().to("cuda")

    @torch.inference_mode()
    def generate(job):
        content=[]
        for index,f in enumerate(job["frames"],1):
            content.extend([{"type":"text","text":f'图{index} {f["timestamp_s"]:.3f}s {f["camera"]}'},
                            {"type":"image","image":str(resolve_image(root,f["path"]))}])
        content.append({"type":"text","text":job["prompt"]})
        inputs=processor.apply_chat_template([dict(role="user",content=content)],tokenize=True,
            add_generation_prompt=True,return_dict=True,return_tensors="pt").to(model.device)
        output=model.generate(**inputs,max_new_tokens=256,do_sample=False)
        return processor.batch_decode(output[:,inputs["input_ids"].shape[1]:],skip_special_tokens=True)[0].strip()
    return generate


def caption_stage(folder,ep,cfg):
    if cfg.get("enabled",True) is False:
        return {"status":"disabled"}
    path=cfg.get("local_path")
    jobs=list(requests(ep,cfg.get("frames",4)))
    with (folder/"caption_requests.jsonl").open("x") as f:
        for job in jobs:
            f.write(json.dumps(job,ensure_ascii=False)+"\n")
    result=dict(model=MODEL,segments=len(jobs),status="queued")
    if path:
        generate=local_generator(path,Path(ep["source_root"]))
        with (folder/"caption_drafts.partial").open("x") as f:
            for job in jobs:
                text=generate(job)
                if not text:
                    raise ValueError("empty caption")
                f.write(json.dumps(dict(**job,caption=text,review_status="pending"),ensure_ascii=False)+"\n")
        (folder/"caption_drafts.partial").rename(folder/"caption_drafts.jsonl")
        result.update(status="pending_review",local_path=str(path))
    return result
