from src.occupancy_fusion import classify_occupancy


def overlaps_tactile(mask, box):
    _, fraction = classify_occupancy(mask, box)
    return bool(fraction)
