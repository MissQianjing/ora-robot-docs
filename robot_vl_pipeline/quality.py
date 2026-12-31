"""Structural/evidence gates. These do not prove the answer is visually correct."""

def check(qa,visible):
    if not isinstance(qa.get("question"),str) or not qa["question"].strip():return "empty_question"
    if not isinstance(qa.get("answer"),str) or not qa["answer"].strip():return "empty_answer"
    evidence=qa.get("evidence_frame_ids",[])
    if not evidence:return "missing_evidence"
    if not set(evidence)<=set(visible):return "evidence_not_in_model_input"
    if qa.get("review_status")!="human_approved":return "needs_human_review"
    if qa.get("type") not in ("vqa","video_qa","subtask_description"):return "unsupported_qa_type"
    if qa["type"]=="video_qa" and len({visible[i]["timestamp_s"] for i in evidence})<2:return "video_qa_needs_multiple_times"
    return None
