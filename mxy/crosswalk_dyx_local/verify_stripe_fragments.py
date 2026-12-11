"""Offline stripe matching with support for partially visible stripes."""
import json

from verify_stripe_overlap import OUT, SOURCE, contains, load, supported_span
from verify_automatic_far_edge import IMAGES, estimate
import cv2


def fragment_span(stripes):
    for i, (left, top, right, bottom) in enumerate(stripes):
        width = right-left
        for a, y, b, end in stripes[i+1:]:
            overlap = min(right,b)-max(left,a)
            if 5 <= y-top <= 36 and y+(end-y)/2 >= top+(bottom-top)/2:
                if .35*width <= b-a <= width and overlap >= .85*(b-a):
                    return [left,right]
    return None


def evaluate():
    previous = load(OUT/"automatic_far_edge_regression.json")
    matches = {r["image"]:r["selected"] for r in load(OUT/"single_lamp_geometry_evaluation.json")["rows"]}
    mixed = load(SOURCE/"mixed_0839_auto_v2.json")
    _, stripes = estimate(cv2.imread(str(IMAGES/"heon_IMG_0839.JPG")),mixed["endpoints_px"])
    previous["rows"].append(dict(image="heon_IMG_0839.JPG",stripes=stripes))
    matches["heon_IMG_0839.JPG"] = dict(box=mixed["lamp_boxes"][0])
    rows = []
    for row in previous["rows"]:
        name = row["image"]
        strict = supported_span(row["stripes"])
        span = strict or fragment_span(row["stripes"])
        lamp = matches[name]
        rows.append(dict(image=name, strict_span=strict, trial_span=span,
                         target_detected=lamp is not None,
                         target_retained=bool(lamp and contains(span,lamp["box"]))))
    control = rows[-1]
    control["neighbor_admitted"] = contains(control["trial_span"],mixed["lamp_boxes"][1])
    (OUT/"stripe_fragment_regression.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    print(json.dumps(rows,indent=2))


if __name__=="__main__":
    evaluate()
