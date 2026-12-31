import re

WORDS = {"红色水杯":"red cup", "水杯":"cup", "杯子":"cup", "收纳盒":"storage box",
         "篮子":"basket", "瓶子":"bottle", "夹爪":"robot gripper", "苹果":"apple"}


def prompts(ep, cfg):
    names = cfg.get("targets") or ep.get("target_objects")
    if not names:
        task = ep["task"].lower()
        names = []
        for key, value in WORDS.items():
            if key in task:
                names.append(value)
                task = task.replace(key, " ")
        for key in ("red cup","storage box","cup","basket","bottle","apple","lid","robot gripper"):
            pattern = r"\b"+key+r"s?\b"
            if re.search(pattern,task):
                names.append(key)
                task = re.sub(pattern," ",task)
    if not isinstance(names,list) or not names or any(not isinstance(x,str) or not x.strip() for x in names):
        raise ValueError("supply object_tracking.targets as a nonempty list of object names")
    return list(dict.fromkeys(x.strip() for x in names))
