"""Probe crosswalk far-edge estimation from visible stripe segments."""
import json
from pathlib import Path

import cv2
import numpy as np

from verify_neighbor_only import SOURCE, load, score

IMAGES = Path(__file__).resolve().parent.parent / "PTL_Dataset_876x657/PTL_Dataset_876x657"


def estimate(frame, points):
    far, near = sorted(points, key=lambda point: point[1])
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, saturation, _ = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    x0, x1 = max(0, int(far[0]-.28*width)), min(width, int(far[0]+.28*width))
    y0, y1 = max(0, int(far[1]-.025*height)), min(height, int(far[1]+.16*(near[1]-far[1])))
    white = ((gray[y0:y1,x0:x1]>155)&(saturation[y0:y1,x0:x1]<60)).astype("uint8")
    if not white.size:
        return None, []
    white = cv2.morphologyEx(white,cv2.MORPH_CLOSE,np.ones((1,9),np.uint8))
    _, _, components, _ = cv2.connectedComponentsWithStats(white)
    stripes = []
    for x,y,w,h,area in components[1:]:
        left, right = int(x)+x0, int(x+w)+x0
        if .10*width<=w<=.52*width and 3<=h<=32 and w/h>=5 and area>=1.7*w:
            if left-.05*width <= far[0] <= right+.05*width:
                stripes.append([left,int(y)+y0,right,int(y+h)+y0])
    stripes.sort(key=lambda box: box[1])
    if len(stripes)<2:
        return None,stripes
    first,second = stripes[:2]
    if second[1]-first[1]> .055*height:
        return None,stripes
    return [first[0],first[2]],stripes


def main():
    auto = load(SOURCE/"mixed_0839_auto_v2.json")
    cases = [("heon_IMG_0839.JPG",auto["endpoints_px"],auto["lamp_boxes"],[234,466])]
    for row in load(SOURCE/"mixed_holdout.json"):
        manual = row.get("manual_box_comparison")
        if row["file"] in ("john_IMG_1024.jpg","heon_IMG_0971.JPG") and manual:
            cases.append((row["file"],row["crosswalk"],manual["lamp_boxes"],None))
    records = []
    for name,points,boxes,truth in cases:
        frame = cv2.imread(str(IMAGES/name))
        span,stripes = estimate(frame,points)
        row = dict(image=name,estimated_span=span,reviewed_span=truth,stripes=stripes)
        for label,indexes in (("both",[0,1]),("target_missing",[1])):
            allowed=[i for i in indexes if span and span[0] <= (boxes[i][0]+boxes[i][2])/2 <= span[1]]
            _, index, _ = score(points,[boxes[i] for i in allowed])
            row[label] = None if index is None else allowed[index]
        records.append(row)
    (SOURCE/"automatic_far_edge_probe.json").write_text(json.dumps(records,indent=2),encoding="utf8")
    print(records)


if __name__=="__main__":
    main()
