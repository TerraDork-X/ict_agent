"""Locate a single pedestrian signal using calibrated housing templates."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from lamp_visibility_demo import LampVisibility


# Existing calibrated examples. Lamp and landmark coordinates are relative to
# each exemplar, so inference on a video requires no rectangles from the user.
EXAMPLES = (
    ("countdown", "source_10097869.mp4", (130, 70, 780, 660), (345, 240, 555, 580)),
    ("stacked", "source_5665107.mp4", (520, 300, 1000, 845), (735, 395, 870, 795)),
)
SCALE = .25
MIN_SCORE = .67


def gray(frame, scale=SCALE):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA)


def locate_standing_red(frame, all_candidates=False):
    """Accept a bright standing-person symbol surrounded by a dark lamp housing."""
    height, width = frame.shape[:2]
    scale = min(1, 960 / max(height, width))
    thumbnail = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hue, saturation, value = cv2.split(cv2.cvtColor(thumbnail, cv2.COLOR_BGR2HSV))
    red = (((hue < 34) | (hue > 172)) & (saturation >= 125) & (value >= 215)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red)
    hits = []
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if h < 22 or w < 8 or not 1.8 <= h / w <= 3.2 or not .4 <= area / (w*h) <= .82:
            continue
        margin = w // 2
        if x < margin or x + w + margin > thumbnail.shape[1]:
            continue
        dark_left = np.mean(value[y:y+h, x-margin:x] < 110)
        dark_right = np.mean(value[y:y+h, x+w:x+w+margin] < 110)
        if min(dark_left, dark_right) < .7:
            continue
        shape = labels[y:y+h, x:x+w] == index
        head = shape[round(.02*h):round(.15*h)].mean()
        torso = shape[round(.25*h):round(.48*h)].mean()
        legs = shape[round(.60*h):round(.82*h)].mean()
        if .17 <= head <= .57 and torso >= .75 and .42 <= legs <= .75:
            box = (max(0, round((x - margin) / scale)), max(0, round((y - margin) / scale)),
                   min(width, round((x + w + margin) / scale)), min(height, round((y + h + margin) / scale)))
            hits.append(box)
    # A single candidate is required until crosswalk association is available.
    if all_candidates:
        return hits
    return (.67, "standing_red", hits[0]) if len(hits) == 1 else None


def has_upper_lens(frame, box):
    """Require additional evidence for small green symbols in stacked lights."""
    x1, y1, x2, y2 = box
    top = y1-round(1.25*(y2-y1))
    if top < 0:
        return False
    zone = cv2.cvtColor(frame[top:y1, x1:x2], cv2.COLOR_BGR2GRAY)
    zone = cv2.resize(zone, (40, 50), interpolation=cv2.INTER_AREA)
    roof = np.median(zone[11:21,12:28])
    for row in (28,34):
        stripe = zone[row-5:row+5]
        lens = stripe[:,12:28]
        middle = np.median(lens)
        sides = (np.median(stripe[:,:5]), np.median(stripe[:,35:]))
        if 40 <= middle <= 150 and middle-roof >= 20 and lens.std() < 24 and min(sides)>=12:
            return True
    return False


def locate_walking_green(frame, detailed=False, all_candidates=False, tiny=False):
    """Find a green person with a narrow head and two separated legs."""
    height, width = frame.shape[:2]
    scale = min(1, (1920 if tiny else 1600 if detailed else 960) / max(height, width))
    thumbnail = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hue, saturation, value = cv2.split(cv2.cvtColor(thumbnail, cv2.COLOR_BGR2HSV))
    hits = []
    for saturation_minimum, brightness_minimum in ((110, 180), (75, 115)):
        green = ((hue >= 44) & (hue <= 104) &
                 (saturation >= saturation_minimum) & (value >= brightness_minimum)).astype(np.uint8)
        if not tiny:
            green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(green)
        for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if h < (14 if tiny else 18 if detailed else 24) or w < (7 if tiny else 8 if detailed else 10) or not 1.22 <= h/w <= 2.8 or not .23 <= area/(w*h) <= .78:
                continue
            if tiny and h > 22:
                continue
            if detailed and not tiny and h / scale >= max(height,width) * 24 / 960:
                continue
            margin = w // 2
            if x < margin or x+w+margin > thumbnail.shape[1]:
                continue
            if min(np.mean(value[y:y+h, x-margin:x] < 115),
                   np.mean(value[y:y+h, x+w:x+w+margin] < 115)) < .7:
                continue
            shape = labels[y:y+h, x:x+w] == index
            head = shape[round(.02*h):round(.18*h)].mean()
            torso = shape[round(.30*h):round(.55*h)].mean()
            if not .08 <= head <= .51 or torso < .31:
                continue
            # A solid vehicle lens or a timer digit should lack a gap
            # between left and right lower strokes.
            legs = shape[round(.73*h):round(.91*h)].mean(axis=0)
            if min(legs[:w//2].max(), legs[w//2:].max()) < .40:
                continue
            if legs[round(.38*w):round(.62*w)].min() > (.72 if tiny else .27):
                continue
            box = (max(0, round((x-margin)/scale)), max(0, round((y-margin)/scale)),
                   min(width, round((x+w+margin)/scale)), min(height, round((y+h+margin)/scale)))
            if (not detailed and not tiny and h >= 50) or has_upper_lens(frame, box):
                hits.append(box)
        if hits and not all_candidates:
            return (.67, "walking_green", hits[0]) if len(hits) == 1 else None
    return hits if all_candidates else None


def locate_white_walk(frame, all_candidates=False):
    """Recognize a large white walking symbol in a dark scene."""
    height,width = frame.shape[:2]
    scale = min(1,960/max(height,width))
    small = cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    hue,saturation,value = cv2.split(cv2.cvtColor(small,cv2.COLOR_BGR2HSV))
    if np.median(value)>70:
        return [] if all_candidates else None
    bright = ((saturation<70)&(value>=230)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    hits = []
    for index,(x,y,w,h,area) in enumerate(stats[1:],1):
        if h<65 or not 1.6<=h/w<=2.9 or not .40<=area/(w*h)<=.73:
            continue
        margin=w//2
        if x+w+margin>small.shape[1] or x<margin:
            continue
        shape=labels[y:y+h,x:x+w]==index
        if not .13<=shape[round(.02*h):round(.17*h)].mean()<=.51:
            continue
        if shape[round(.30*h):round(.55*h)].mean()<.50:
            continue
        legs=shape[round(.73*h):round(.91*h)].mean(axis=0)
        if min(legs[:w//2].max(),legs[w//2:].max())<.5 or legs[round(.38*w):round(.62*w)].min()>.23:
            continue
        halo = (slice(y,y+h),slice(x+w,x+w+margin))
        if ((hue[halo]>=95)&(hue[halo]<=145)&(saturation[halo]>=75)&(value[halo]>=70)).mean()<.65:
            continue
        box=(round((x-margin)/scale),max(0,round((y-margin)/scale)),
             min(width,round((x+w+margin)/scale)),min(height,round((y+h+margin)/scale)))
        hits.append(box)
    if all_candidates:
        return hits
    return (.67,"white_walk",hits[0]) if len(hits)==1 else None


class SignalLocator:
    def __init__(self, directory):
        self.templates = []
        self.conflicting_colors = False
        for name, filename, (x, y, right, bottom), lamp in EXAMPLES:
            image = cv2.imread(str(directory / f"signal_template_{name}.png"))
            if image is None:
                raise FileNotFoundError(directory / f"signal_template_{name}.png")
            region = tuple(value - offset for value, offset in zip(lamp, (x, y, x, y)))
            template = gray(image)
            mask = np.full(template.shape, 255, dtype=np.uint8)
            x1, y1, x2, y2 = (round(value * SCALE) for value in region)
            mask[y1:y2, x1:x2] = 0
            self.templates.append((name, template, mask, region))

    def locate(self, frame):
        self.conflicting_colors = False
        scene = gray(frame)
        matches = []
        for name, template, mask, region in self.templates:
            for zoom in (.85, 1.0, 1.15):
                patch = cv2.resize(template, None, fx=zoom, fy=zoom)
                if any(a > b for a, b in zip(patch.shape, scene.shape)):
                    continue
                valid = cv2.resize(mask, patch.shape[::-1], interpolation=cv2.INTER_NEAREST)
                scores = cv2.matchTemplate(scene, patch, cv2.TM_CCOEFF_NORMED, mask=valid)
                scores[~np.isfinite(scores)] = -1
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < MIN_SCORE:
                    continue
                box = tuple(round(offset / SCALE + value * zoom)
                            for offset, value in zip((x, y, x, y), region))
                matches.append((score, name, box))
        if not matches:
            red = locate_standing_red(frame)
            green = locate_walking_green(frame)
            if green is None and red is None and max(frame.shape[:2]) >= 1200:
                green = locate_walking_green(frame, detailed=True)
            white = locate_white_walk(frame) if green is None else None
            self.conflicting_colors = red is not None and (green is not None or white is not None)
            return None if self.conflicting_colors else (red or green or white)
        return max(matches)


class GreenLampTrack:
    """Keep a confirmed green target while its housing and lamp stay visible."""
    def __init__(self):
        self.reference = None

    def reset(self):
        self.reference = None

    def confirm(self, frame, box, now):
        scale = min(1, max(SCALE, 16 / min(box[2]-box[0], box[3]-box[1])))
        scene = gray(frame, scale)
        x, y, right, bottom = (round(value*scale) for value in box)
        patch = scene[y:bottom, x:right]
        if min(patch.shape) < 12 or patch.std() < 5:
            self.reset()
            return
        self.reference = scene.shape, x, y, patch.copy(), now, scale

    def same_target(self, box):
        if self.reference is None:
            return True
        _, x, y, patch, _, scale = self.reference
        h,w = patch.shape
        cx,cy = (box[0]+box[2])*scale/2, (box[1]+box[3])*scale/2
        return abs(cx-(x+w/2)) <= w*.7 and abs(cy-(y+h/2)) <= h*.7

    def follow(self, frame, now):
        if self.reference is None:
            return None
        shape, x, y, patch, confirmed, scale = self.reference
        if now-confirmed > 1.5:
            self.reset()
            return None
        scene = gray(frame, scale)
        if scene.shape != shape:
            self.reset()
            return None
        h, w = patch.shape
        margin = max(4, min(w,h)//5)
        left, top = max(0,x-margin), max(0,y-margin)
        right, bottom = min(shape[1],x+w+margin), min(shape[0],y+h+margin)
        search = scene[top:bottom, left:right]
        if search.std() < 5:
            self.reset()
            return None
        scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx,dy) = cv2.minMaxLoc(scores)
        x, y = left+dx, top+dy
        height,width = frame.shape[:2]
        box = (round(x/scale),round(y/scale),
               min(width,round((x+w)/scale)),min(height,round((y+h)/scale)))
        if score >= .8:
            x1,y1,x2,y2 = box
            hue,saturation,value = cv2.split(cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2HSV))
            green = ((hue>=44)&(hue<=104)&(saturation>=75)&(value>=115)).mean()
            red = (((hue<23)|(hue>172))&(saturation>=100)&(value>=135)).mean()
            if green >= .035 and green > 2*red:
                return score, "walking_green_tracked", box
        self.reset()
        return None


def timer_box_for(name, lamp, shape):
    if name != "countdown":
        return None
    x, y, right, _ = lamp
    scale = (right - x) / 210
    # Offset of the separately mounted LED display in this calibrated housing.
    h, w = shape[:2]
    box = (max(0, round(x - 5 * scale)), max(0, round(y + 420 * scale)),
           min(w, round(x + 350 * scale)), min(h, round(y + 1000 * scale)))
    return box if box[0] < box[2] and box[1] < box[3] else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    locator = SignalLocator(Path(__file__).resolve().parent)
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError(f"Cannot read video: {args.video}")
    last_state = None
    last_box = None
    last_lit = -float("inf")
    with args.output.open("x", encoding="utf-8") as output:
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = index / fps
            match = locator.locate(frame)
            observed = "no_target_signal"
            state = observed
            if match:
                score, name, box = match
                observed = ({"standing_red": "red", "walking_green": "green", "white_walk": "walk_white"}.get(name)
                            or LampVisibility(frame, box).inspect(frame, registered=True)[0])
                state = observed
                if observed != "no_target_signal":
                    last_state, last_box, last_lit = state, box, now
                elif last_box and max(abs(a-b) for a,b in zip(box,last_box)) < 80:
                    hold = 1.0 if name == "countdown" and last_state == "red" else .12
                    if now - last_lit <= hold:
                        state = last_state
                record = {"box": box, "confidence": round(score,3), "template": name}
            else:
                last_state, last_box = None, None
                record = {"box": None}
            record.update(frame=index, timestamp_ms=round(now*1000), state=state, observed=observed)
            output.write(json.dumps(record) + "\n")
            index += 1
    cap.release()
    print(f"Processed {index} frames")


if __name__ == "__main__":
    main()
