import numpy as np


def constrain_endpoints(points, sizes, margin):
    """Constrain normalized image endpoints, optionally snapping the second near an edge."""
    result = np.clip(np.asarray(points), 0, 1).copy().reshape(-1, 4)
    end = result[:, 2:]
    gap = np.minimum(end, 1 - end) * sizes
    axis = gap.argmin(axis=1)
    idx = np.arange(len(end))
    near = gap[idx, axis] <= margin * np.min(sizes, axis=1)
    end[idx[near], axis[near]] = (end[idx[near], axis[near]] >= .5)
    return result
