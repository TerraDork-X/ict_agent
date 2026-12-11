"""Shared pedestrian signal candidates for desktop image and video review."""
from pathlib import Path
import sys

import numpy as np
from small_lamp_candidates import compact_lamp_candidates

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ict_voice_demo"))
from signal_locator import locate_standing_red, locate_walking_green, locate_white_walk


def center(box):
    l,t,r,b=box
    return np.array([(l+r)/2,(t+b)/2])


def same_lamp(first, second):
    l,t,r,b=first
    return np.linalg.norm(center(first)-center(second)) <= .65*max(r-l,b-t)


def candidates(frame):
    pools = [("red",locate_standing_red(frame,all_candidates=True)),
             ("green",locate_walking_green(frame,all_candidates=True)),
             ("walk_white",locate_white_walk(frame,all_candidates=True))]
    if max(frame.shape[:2])>=1200:
        pools.extend([("green",locate_walking_green(frame,detailed=True,all_candidates=True)),
                      ("green",locate_walking_green(frame,tiny=True,all_candidates=True))])
    results=[]
    compact=compact_lamp_candidates(frame)
    for label,boxes in pools:
        for box in sorted(boxes,key=lambda b:(b[2]-b[0])*(b[3]-b[1]),reverse=True):
            existing=next((item for item in results if same_lamp(item["box"],box) and
                           same_lamp(box,item["box"])),None)
            if existing is None:
                results.append({"state":label,"box":list(box)})
            elif existing["state"]!=label:
                existing["state"]="unknown"
    for item in compact:
        if not any(same_lamp(other['box'],item['box']) for other in results):
            results.append(item)
    return results


