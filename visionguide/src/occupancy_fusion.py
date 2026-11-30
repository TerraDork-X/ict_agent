import math

import numpy as np


def classify_occupancy(mask, box):
    """Compare a box's lower quarter with the visible tactile path."""
    height, width = mask.shape
    x1, y1, x2, y2 = box
    left, right = max(0, math.floor(x1)), min(width, math.ceil(x2))
    top = max(0, math.floor(y2 - (y2 - y1) * .25))
    bottom = min(height, math.ceil(y2))
    if x2 <= x1 or y2 <= y1 or left >= right or top >= bottom:
        return "unknown", None
    band = mask[top:bottom].any(axis=0)
    columns = np.flatnonzero(band)
    if not columns.size:
        return "unknown", None
    overlap = int(band[left:right].sum())
    fraction = overlap / int(columns.size)
    if fraction >= .75:
        return "possible_blockage", fraction
    if overlap:
        return "possible_partial_occupation", fraction
    distance = int(np.min(np.maximum(left - columns, columns - (right - 1))))
    return ("beside" if distance <= max(2, width * .05) else "outside"), 0.0
