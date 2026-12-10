"""Review-only candidates for pedestrian icons under roughly 20 image pixels."""
import cv2
import numpy as np


def compact_lamp_candidates(frame):
    height, width = frame.shape[:2]
    if not 600 <= max(height, width) <= 1000:
        return []
    hue, saturation, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    dark_frame = np.median(value) < 45
    if dark_frame:
        return []
    masks = {
        "red": ((hue < 32) | (hue > 171)) & (saturation > 105) & (value > 140),
        "green": (hue >= 45) & (hue <= 104) & (saturation > 65) & (value > 95),
    }
    hits = []
    for state, mask in masks.items():
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for component, (x, y, w, h, area) in enumerate(stats[1:], 1):
            tiny_green = state == "green" and h == 6 and area >= 14
            if not (4 <= w <= 18 and (7 <= h <= 22 and area >= 18 or tiny_green)
                    and 1.1 <= h/w <= 3 and y >= max(25,h) and y < .43*height
                    and x >= w and x+2*w <= width and y+2*h <= height):
                continue
            shape = labels[y:y+h,x:x+w] == component
            head, torso, feet = shape[:2].mean(), shape[h//3:2*h//3].mean(), shape[-2:].mean()
            side = np.r_[value[y:y+h,x-w:x].ravel(), value[y:y+h,x+w:x+2*w].ravel()]
            darkness = (side < 105).mean()
            below = np.median(value[y+h:y+2*h,x:x+w])
            above = np.median(value[y-h:y,x:x+w])
            silhouette = .18 <= head <= .64 and torso >= .5 and feet >= .48 and torso >= head+.08
            if state == "red":
                if not silhouette or darkness < .84 or below >= 60:
                    continue
            elif tiny_green:
                if not silhouette or darkness < .94 or below >= 60:
                    continue
            else:
                other_rows = masks["green"][max(0,y-2*h):y,x:x+w]
                separate_panel = (h >= 12 and darkness >= .54 and below < 110
                                  and .18 <= head <= .41 and torso >= .66 and feet >= .40
                                  and other_rows.sum() >= 2*w)
                plain = silhouette and darkness >= .58 and below < 115 and (darkness >= .83 or above >= 125)
                if not (plain or separate_panel):
                    continue
            if state == "red" and masks["green"][y+h:y+3*h,max(0,x-w):min(width,x+2*w)].sum() >= 18:
                continue
            hits.append({"state":state, "box":[int(x-w),int(y-h//2),int(x+2*w),int(y+h+h//2)],
                         "source":"compact_icon_housing"})
    return hits
