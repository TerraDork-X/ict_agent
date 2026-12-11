"""Validate full-frame detection and candidate routing on reviewed real photos."""
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from crosswalk_signal_candidates import candidates
from crosswalk_signal_review import review
from fusion import load_crosswalk, locate
from lamp_context_baseline import LABELS, descriptor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/red_sign_validation"
IMAGES = ROOT.parent / "PTL_Dataset_876x657/PTL_Dataset_876x657"
# Only reviewed regions. Same-place views share an intersection id.
CASES = (
    ("heon_IMG_1399.JPG", "validation", "x1", (729, 218, 743, 234), (492, 103, 610, 123)),
    ("heon_IMG_1397.JPG", "validation", "x1", (346, 227, 358, 241), (55, 100, 172, 132)),
    ("heon_IMG_1616.JPG", "training", "x1", (366, 188, 378, 207), (410, 55, 531, 92)),
    ("sam_IMG_1712.jpg", "testing", "x2", (105, 180, 123, 202), (141, 232, 240, 248)),
    ("sam_IMG_0951.jpg", "validation", "x3", (370, 206, 389, 233), (531, 258, 675, 279)),
    ("sam_IMG_1825.JPG", "testing", "x4", (253, 189, 274, 211), (164, 183, 250, 205)),
    ("sam_IMG_2102.JPG", "training", "x5", (399, 163, 413, 185), (415, 161, 501, 183)),
    ("john_IMG_1037.jpg", "training", "x6", (487, 118, 506, 137), (575, 129, 677, 148)),
)


def overlaps(first, second):
    x, y, r, b = first
    a, c, d, e = second
    intersection = max(0, min(r,d)-max(x,a))*max(0,min(b,e)-max(y,c))
    return intersection >= .25 * min((r-x)*(b-y),(d-a)*(e-c))


def role(light, target, sign):
    if overlaps(light["box"], target) and overlaps(light["box"], sign):
        return "overlapping_regions"
    if overlaps(light["box"], target):
        return "target"
    if overlaps(light["box"], sign):
        return "sign"
    return "other_unreviewed"


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    model, weight = load_crosswalk()
    classifier = np.load(ROOT / "results/lamp_context_baseline/with_context.npy",allow_pickle=False)
    rows = []
    for name, split, intersection, target, sign in CASES:
        frame = cv2.imread(str(IMAGES / name))
        detected = candidates(frame)
        for light in detected:
            light["role"] = role(light, target, sign)
        points = locate(model, frame, weight)
        status, index, _ = review(points, [item["box"] for item in detected], frame.shape)
        # Match the first-frame gate in crosswalk_signal_video.py.
        if len(detected) < 2:
            status, index = "insufficient_evidence", None
        elif index is not None and detected[index]["state"] == "unknown":
            status, index = "conflicting_light_state", None
        chosen = detected[index] if index is not None else None
        # Static photos never establish temporal stability. A selected known
        # non-target or wrong state is still counted as a potential bad cue.
        wrong = bool(chosen and (chosen["role"] != "target" or chosen["state"] != "red"))
        crop_predictions = {}
        x,y,r,b = sign
        # Test local LED text as well as the full marked sign.
        local_sign = (x+(r-x)//3,y,x+(r-x)//3+min(22,(r-x)//3),b)
        for label, box in (("target",target),("sign",sign),("sign_fragment",local_sign)):
            crop_predictions[label] = LABELS[int(np.argmax(np.r_[descriptor(frame,box,True),1.] @ classifier))]
        rows.append(dict(image=name,dataset_split=split,intersection=intersection,target=target,sign=sign,
                         endpoints=points,lights=detected,status=status,selected=chosen,
                         potential_wrong_cue=wrong,crop_predictions=crop_predictions))
        for box,color,label in ((target,(30,230,30),"RED TARGET"),(sign,(0,200,255),"LED SIGN")):
            x,y,r,b = box
            cv2.rectangle(frame,(x,y),(r,b),color,2)
            cv2.putText(frame,label,(x,max(14,y-7)),0,.46,color,1)
        cv2.imwrite(str(OUT / name),frame)
    result = dict(photo_count=len(rows), intersection_count=len({r["intersection"] for r in rows}),
                  target_red_found=sum(any(l["role"]=="target" and l["state"]=="red" for l in r["lights"]) for r in rows),
                  reviewed_sign_as_candidate=sum(any(l["role"]=="sign" for l in r["lights"]) for r in rows),
                  selected_correct_target=sum(bool(r["selected"] and not r["potential_wrong_cue"]) for r in rows),
                  potential_wrong_cue=sum(r["potential_wrong_cue"] for r in rows),
                  full_frame_status=dict(Counter(r["status"] for r in rows)),
                  audio_tested=False, rows=rows)
    (OUT/"evaluation.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print({key:value for key,value in result.items() if key!="rows"})
    for row in rows:
        print(row["image"],row["crop_predictions"])


if __name__ == "__main__":
    main()
