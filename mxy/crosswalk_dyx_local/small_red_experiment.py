"""Experimental second pass for compact red pedestrian symbols."""
from pathlib import Path

import cv2
import numpy as np

from lamp_context_baseline import LABELS, descriptor

WEIGHTS = Path(__file__).resolve().parent / "results/lamp_context_baseline/with_context.npy"


def small_red_candidates(frame, weights, *, require_red_core=False):
    hue, saturation, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    height, width = value.shape
    if not 600 <= max(height, width) <= 1000 or np.median(value) < 45:
        return []
    red = ((hue < 28) | (hue > 170)) & (saturation > 80) & (value > 105)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    hits = []
    for component, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (3 <= w <= 15 and 6 <= h <= 18 and h >= w
                and area >= 12 and .42 <= area / (w*h) <= .91
                and 25 <= y < .43*height):
            continue
        if require_red_core:
            # Keep orange in the outline under exposure, but require red in
            # the same component so amber lamps and adjacent pixels cannot vote.
            local_hue = hue[y:y+h, x:x+w]
            core = (local_hue <= 5) | (local_hue > 170)
            member = labels[y:y+h, x:x+w] == component
            if np.count_nonzero(core & member) < .25*area:
                continue
        left, right = x-max(3,w//2), x+w+max(3,w//2)
        top, bottom = y-max(3,h//3), y+h+max(3,h//3)
        if left < 0 or right > width or top < 0 or bottom > height:
            continue
        if (value[top:bottom,left:right] < 100).mean() < .59:
            continue
        strip = red[y:y+h,max(0,left-2*w):min(width,right+2*w)].copy()
        strip[:,x-max(0,left-2*w):x+w-max(0,left-2*w)] = False
        if strip.sum() > .4*area:
            continue
        box = list(map(int,(left,top,right,bottom)))
        scores = np.r_[descriptor(frame,box,True),1.] @ weights
        if LABELS[int(np.argmax(scores))] == "red":
            hits.append({"box":box,"state":"red","source":"experimental_small_red"})
    return hits

