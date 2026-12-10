"""Review crosswalk-to-signal geometry on a single desktop image."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from fusion import load_crosswalk, locate

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ict_voice_demo"))
from signal_locator import SignalLocator
from crosswalk_signal_candidates import candidates


def review(points, boxes, shape):
    height,width=shape[:2]
    points=np.asarray(points,dtype=float)
    if points.shape != (2,2) or not np.isfinite(points).all():
        return "invalid_crosswalk", None, []
    bounds=np.array([width,height],dtype=float)
    if np.any(points < -.05*bounds) or np.any(points > 1.05*bounds):
        return 'invalid_crosswalk', None, []
    clipped=np.clip(points,0,bounds-1)
    far,near=clipped[np.argsort(clipped[:,1])]
    if near[1]-far[1]<height*.08:
        return "invalid_crosswalk", None, []
    # The light is elevated, so compare horizontal proximity to the far curb
    # endpoint. This ranks candidates for review and does not prove ownership.
    distances=[abs((box[0]+box[2])*.5-far[0])/width for box in boxes]
    scores=sorted(enumerate(distances),key=lambda v:v[1])
    if not scores or scores[0][1]>.23:
        return "unconfirmed",None,distances
    if len(scores)>1 and scores[1][1]-scores[0][1]<.07:
        return "ambiguous",None,distances
    return "geometry_candidate",scores[0][0],distances


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--multi", action="store_true", help="Search for all visible lamp candidates.")
    parser.add_argument("--lamp",nargs=4,action="append",type=int,help="Optional manually marked candidate box. Repeat for multiple lamps.")
    parser.add_argument("--crosswalk-visible",action="store_true",
                        help="Reviewer has confirmed a crosswalk is visible in the image.")
    args=parser.parse_args()
    torch.set_num_threads(2)
    frame=cv2.imread(str(args.image))
    if frame is None:parser.error("Cannot read image")
    model,flip=load_crosswalk()
    points=locate(model,frame,flip)
    height,width=frame.shape[:2]
    match=None
    detected=[]
    if args.multi and args.lamp is not None:
        parser.error('--multi and --lamp are mutually exclusive')
    if args.multi:
        detected=candidates(frame)
        boxes=[item['box'] for item in detected]
    elif args.lamp is None:
        folder=Path(__file__).resolve().parent.parent/"ict_voice_demo"
        match=SignalLocator(folder).locate(frame)
        boxes=[match[2]] if match else []
    else:
        boxes=args.lamp
    if any(not (0<=a<c<=width and 0<=b<d<=height) for a,b,c,d in boxes):
        parser.error("Candidate box is outside the image.")
    status,choice,distances=review(points,boxes,frame.shape)
    if not args.crosswalk_visible and status=="geometry_candidate":
        status,choice="crosswalk_presence_unconfirmed",None
    if args.multi and not detected:
        status,choice="no_lamp_candidate",None
    elif args.multi and choice is not None and detected[choice]["state"]=="unknown":
        status,choice="conflicting_light_state",None
    elif args.multi and choice is not None and len(detected)==1:
        status="single_lamp_geometry_candidate"
    elif args.lamp is None and not args.multi and status=="geometry_candidate":
        status,choice="single_detector_candidate",None
    out=frame.copy()
    ends=np.clip(np.array(points),0,[width-1,height-1]).round().astype(int)
    for point in ends:
        cv2.circle(out,tuple(point),8,(255,210,40),-1)
    cv2.line(out,tuple(ends[0]),tuple(ends[1]),(255,210,40),4)
    for index,(x,y,x2,y2) in enumerate(boxes):
        color=(70,230,120) if index==choice else (0,210,255)
        cv2.rectangle(out,(x,y),(x2,y2),color,3)
        cv2.putText(out,str(index+1),(x,max(18,y-8)),0,.7,color,2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(args.output),out):
        raise OSError(f"Cannot write {args.output}")
    payload={"status":status,"endpoints_px":points,"lamp_boxes":boxes,"geometric_distances":distances,
             "selected_index":choice,"candidate_source":"manual" if args.lamp else "automatic_multi" if args.multi else "automatic_single",
             "lights":detected,
             "detector":match[1] if match else None}
    args.output.with_suffix(".json").write_text(json.dumps(payload,indent=2),encoding="utf8")
    print(json.dumps(payload))


if __name__=="__main__":
    main()
