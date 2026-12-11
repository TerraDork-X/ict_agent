"""Read a red seven-segment display in a manually selected video region."""
import cv2
import numpy as np


SEGMENTS = {
    (1, 1, 1, 0, 1, 1, 1): 0,
    (0, 0, 1, 0, 0, 1, 0): 1,
    (1, 0, 1, 1, 1, 0, 1): 2,
    (1, 0, 1, 1, 0, 1, 1): 3,
    (0, 1, 1, 1, 0, 1, 0): 4,
    (1, 1, 0, 1, 0, 1, 1): 5,
    (1, 1, 0, 1, 1, 1, 1): 6,
    (0, 1, 0, 1, 1, 1, 1): 6,
    (1, 0, 1, 0, 0, 1, 0): 7,
    (1, 1, 1, 1, 1, 1, 1): 8,
    (1, 1, 1, 1, 0, 1, 1): 9,
    (1, 1, 1, 1, 0, 1, 0): 9,
}


def red_led_mask(patch):
    b, g, r = cv2.split(patch.astype(np.int16))
    return ((r > 125) & (r - g > 40) & (r - b > 40)).astype(np.uint8)


def join_top_strokes(mask, regions):
    joined = []
    for left, right in regions:
        if joined:
            old_left, old_right = joined[-1]
            top_rows = np.flatnonzero(mask[:, old_left:old_right].any(axis=1))
            stem_rows = np.flatnonzero(mask[:, left:right].any(axis=1))
            if top_rows.size and stem_rows.size:
                height = np.ptp(stem_rows)
                if (height >= mask.shape[0] * .4
                        and np.ptp(top_rows) < height * .16
                        and abs(top_rows[0] - stem_rows[0]) < height * .14
                        and left - old_right < height * .16):
                    joined[-1] = (old_left, right)
                    continue
        joined.append((left, right))
    return joined


def read_display(patch, slope):
    mask = red_led_mask(patch)
    h, w = mask.shape
    mask = cv2.warpAffine(mask, np.float32([[1, 0, 0], [-slope, 1, abs(slope)*w]]),
                          (w, h + round(abs(slope)*w)), flags=cv2.INTER_NEAREST)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 9), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, cv2.CC_STAT_AREA] >= 250
    keep[0] = False
    mask = keep[labels].astype(np.uint8)
    columns = (mask.sum(axis=0) > 5).astype(np.int8)
    bounds = np.flatnonzero(np.diff(np.r_[0, columns, 0])).reshape(-1, 2)
    regions = []
    for left, right in bounds:
        if regions and left - regions[-1][1] < 22:
            regions[-1][1] = right
        else:
            regions.append([left, right])
    digits = []
    for left, right in join_top_strokes(mask, regions):
        y, x = np.nonzero(mask[:, left:right])
        if not len(y) or np.ptp(y) < h * .45:
            continue
        if right-left < np.ptp(y)*.24:
            digits.append(1)
            continue
        digit = cv2.resize(mask[y.min():y.max()+1, left:right].astype(np.float32), (60,100),
                           interpolation=cv2.INTER_AREA)
        boxes = [(16,38,0,15),(16,38,45,60),(40,60,18,42),
                 (62,85,0,15),(62,85,45,60),(82,100,16,43)]
        upper = digit[:14, 4:40].mean()
        levels = [digit[a:b,c:d].mean() for a,b,c,d in boxes]
        if any(.13 <= level <= .18 for level in levels):
            return None
        pattern = tuple(level > .18 for level in levels)
        value = None if .13 <= upper <= .18 else SEGMENTS.get((upper > .18, *pattern))
        if value is None:
            # Use the other six strokes to constrain upper-stroke recovery.
            candidate = SEGMENTS.get((True, *pattern))
            if candidate in (2, 3, 7):
                shifted_upper = max(digit[row:row+9, col:col+23].mean()
                                    for row in range(0, 17, 2) for col in range(4, 26, 3))
                if shifted_upper > .24:
                    value = candidate
        if value is None:
            return None
        digits.append(value)
    if len(digits) == 1 and digits[0] != 0:
        return digits[0]
    if len(digits) == 2 and digits[0]:
        return 10 * digits[0] + digits[1]
    return None
