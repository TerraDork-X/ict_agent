"""Replay validation with a shared-width check on neighboring stripes."""
import json
from pathlib import Path

from verify_neighbor_only import SOURCE, load

OUT = Path(__file__).resolve().parent / "results/red_sign_validation"


def supported_span(stripes):
    for i, first in enumerate(stripes):
        left, top, right, bottom = first
        for next_left, next_top, next_right, _ in stripes[i+1:]:
            overlap = min(right,next_right)-max(left,next_left)
            if not 3 <= next_top-top <= 36 or next_top < bottom-5:
                continue
            if overlap < .55*max(right-left,next_right-next_left):
                continue
            return [left,right]
    return None


def contains(span, box):
    return bool(span and span[0] <= (box[0]+box[2])/2 <= span[1])


def main():
    probe = load(OUT/"automatic_far_edge_regression.json")
    matches = {r["image"]:r["selected"] for r in load(OUT/"single_lamp_geometry_evaluation.json")["rows"]}
    rows = []
    for row in probe["rows"]:
        span = supported_span(row["stripes"])
        lamp = matches[row["image"]]
        rows.append(dict(image=row["image"], original=row["outcome"], span=span,
                         retained=bool(lamp and contains(span,lamp["box"]))))
    mixed = load(SOURCE/"mixed_0839_auto_v2.json")
    from verify_automatic_far_edge import estimate, IMAGES
    import cv2
    _,stripes = estimate(cv2.imread(str(IMAGES/"heon_IMG_0839.JPG")),mixed["endpoints_px"])
    span = supported_span(stripes)
    control = dict(span=span,target_admitted=contains(span,mixed["lamp_boxes"][0]),
                   neighbor_admitted=contains(span,mixed["lamp_boxes"][1]))
    (OUT/"stripe_overlap_regression.json").write_text(
        json.dumps(dict(rows=rows,mixed_light_control=control),indent=2),encoding="utf-8")
    print(rows)
    print(control)


if __name__=="__main__":
    main()
