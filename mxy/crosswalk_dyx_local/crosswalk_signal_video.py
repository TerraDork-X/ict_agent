"""Desktop crosswalk and multiple pedestrian-light review."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from crosswalk_signal_review import review
from fusion import load_crosswalk, locate
from crosswalk_signal_candidates import candidates, same_lamp


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--start",type=float,default=0)
    parser.add_argument("--seconds",type=float,default=12)
    parser.add_argument("--sample-fps",type=float,default=4)
    parser.add_argument("--crosswalk-visible",action="store_true",
                        help="Reviewer confirms that the selected segment shows a crosswalk.")
    args=parser.parse_args()
    if not 0<args.sample_fps<=12 or args.start<0 or not 0<args.seconds<=60:
        parser.error("Use positive duration up to 60s and sampling rate up to 12fps.")
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    model,flip=load_crosswalk()
    cap=cv2.VideoCapture(str(args.video))
    fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0: parser.error("Cannot read video")
    args.output.mkdir(parents=True,exist_ok=False)
    previous=None
    seen=0
    metrics=Counter()
    with (args.output/"frames.jsonl").open("w",encoding="utf8") as log:
        for time in np.arange(args.start,args.start+args.seconds,1/args.sample_fps):
            index=round(time*fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,frame=cap.read()
            if not ok:break
            lights=candidates(frame)
            points=locate(model,frame,flip)
            status,selected,distances=review(points,[x["box"] for x in lights],frame.shape)
            if not args.crosswalk_visible:
                selected=None
                status="insufficient_evidence"
            elif selected is not None and lights[selected]["state"]=="unknown":
                selected=None
                status="conflicting_light_state"
            elif not lights:
                status="no_lamp_candidate"
            elif selected is not None and len(lights)==1:
                status="single_lamp_geometry_candidate"
            current=lights[selected]["box"] if selected is not None else None
            seen=seen+1 if current is not None and previous is not None and same_lamp(previous,current) else int(current is not None)
            previous=current
            stable=selected if seen>=2 else None
            metrics["frames"]+=1
            metrics["multiple"]+=len(lights)>=2
            metrics["stable_candidate"]+=stable is not None
            metrics[status]+=1
            row={"frame":index,"time_s":round(index/fps,3),"status":status,
                 "endpoints_px":points,"lights":lights,"distances":distances,
                 "frame_candidate":selected,"stable_candidate":stable}
            log.write(json.dumps(row)+"\n")
            if lights:
                h,w=frame.shape[:2]
                ends=np.clip(np.array(points),0,[w-1,h-1]).round().astype(int)
                cv2.line(frame,tuple(ends[0]),tuple(ends[1]),(255,210,40),5)
                for i, item in enumerate(lights):
                    x,y,x2,y2=item["box"]
                    color=(50,220,80) if i==stable else (0,200,255)
                    cv2.rectangle(frame,(x,y),(x2,y2),color,4)
                    cv2.putText(frame,str(i+1),(x,max(20,y-5)),0,.8,color,2)
                cv2.imwrite(str(args.output/f"frame_{index:05d}.jpg"),frame)
    cap.release()
    (args.output/"summary.json").write_text(json.dumps(dict(metrics),indent=2),encoding="utf8")
    print(dict(metrics))


if __name__=="__main__":
    main()
