"""Use supplied segments, or return the complete episode with no inferred labels."""

def split(episode):
    starts=[rows[0]["timestamp_s"] for rows in episode["cameras"].values()]
    ends=[rows[-1]["timestamp_s"] for rows in episode["cameras"].values()]
    result=episode.get("segments") or [dict(segment_id="whole",start_s=min(starts),end_s=max(ends))]
    seen=set()
    for s in result:
        if not s.get("segment_id") or s["segment_id"] in seen:raise ValueError("segment_id must be unique")
        seen.add(s["segment_id"])
        if not min(starts)<=s["start_s"]<=s["end_s"]<=max(ends):raise ValueError("segment outside episode range")
    return result
