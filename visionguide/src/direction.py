import numpy as np


def centerline(mask):
    return [(float(xs.mean()), y) for y, row in enumerate(mask)
            if (xs := np.flatnonzero(row)).size]


def direction(points, width):
    if len(points) < 2:
        return "unknown"
    x = np.array([point[0] for point in points])
    window = max(1, len(x) // 4)
    shift = float(x[:window].mean() - x[-window:].mean())
    if abs(shift) <= width * 0.05:
        return "straight"
    return "left" if shift < 0 else "right"
