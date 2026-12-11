"""Compare the crop classifier with the same classifier given surrounding pixels."""
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from lamp_crop_baseline import LABELS, REVIEW, ROOT, TRAIN, features

SOURCES = (
    TRAIN,
    ROOT / "lamp_crop_training_supplement",
    ROOT / "illuminated_distractor_annotations" / "training",
    ROOT / "dark_red_training_supplement",
)
VALIDATION = ROOT / "illuminated_distractor_annotations" / "validation"
OUTPUT = ROOT / "lamp_context_baseline"


def samples(directory):
    records = json.loads((directory / "annotations.json").read_text(encoding="utf8"))
    for record in records:
        path = directory / record["image"]
        if not path.is_file():
            path = directory / "images" / record["image"]
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot read {path}")
        if "lamps" in record:
            for item in record["lamps"]:
                if item["review_status"] == "reviewed":
                    state = "green" if item["state"] == "countdown_green" else item["state"]
                    yield path.name, frame, item["box_xyxy"], state
            for item in record["known_distractors"]:
                yield path.name, frame, item["box_xyxy"], "non_pedestrian_signal"
        else:
            yield path.name, frame, record["box_xyxy"], record.get("class") or record["label"]


def descriptor(frame, box, use_context):
    x,y,right,bottom = box
    h,w = frame.shape[:2]
    crop = frame[y:bottom,x:right]
    local = features(crop)
    if not use_context:
        return local
    dx,dy = right-x, bottom-y
    canvas = cv2.copyMakeBorder(
        frame[max(0,y-dy):min(h,bottom+dy),max(0,x-dx):min(w,right+dx)],
        max(0,dy-y),max(0,bottom+dy-h),max(0,dx-x),max(0,right+dx-w),
        cv2.BORDER_REPLICATE,
    )
    ring = np.ones(canvas.shape[:2], dtype=bool)
    ring[dy:2*dy,dx:2*dx] = False
    hue,saturation,value = cv2.split(cv2.cvtColor(canvas,cv2.COLOR_BGR2HSV))
    vivid = (saturation>65)&(value>105)
    red = vivid & ((hue<36)|(hue>170))
    green = vivid & (hue>=43)&(hue<=105)
    surroundings = np.array([red[ring].mean(),green[ring].mean(),
                             (value[ring]<95).mean(),(value[ring]>185).mean()],np.float32)
    return np.r_[local, .65*features(canvas), 2*surroundings]


def train(items,use_context):
    data,labels=[],[]
    for _,frame,box,state in items:
        for factor in (.78,1.,1.18):
            adjusted = np.clip(frame.astype(np.float32)*factor,0,255).astype(np.uint8)
            data.append(descriptor(adjusted,box,use_context))
            labels.append(LABELS.index(state))
    x=np.c_[data,np.ones(len(data),np.float32)]
    y=np.array(labels)
    weights=np.array([len(y)/(len(LABELS)*(y==i).sum()) for i in y])
    regularizer=np.eye(x.shape[1])*.7
    regularizer[-1,-1]=.001
    targets=np.eye(len(LABELS),dtype=np.float32)[y]
    return np.linalg.solve(x.T@(weights[:,None]*x)+regularizer,x.T@(weights[:,None]*targets)).astype(np.float32)


def evaluate(model,items,use_context):
    rows=[]
    scores={label:{"n":0,"correct":0} for label in LABELS}
    for name,frame,box,truth in items:
        predicted=LABELS[int(np.argmax(np.r_[descriptor(frame,box,use_context),1.]@model))]
        scores[truth]["n"]+=1
        scores[truth]["correct"]+=predicted==truth
        rows.append({"image":name,"box":box,"label":truth,"prediction":predicted})
    return {"scores":scores,"samples":rows}


def main():
    cv2.setNumThreads(1)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    training=[item for source in SOURCES for item in samples(source)]
    review=list(samples(REVIEW))
    validation=list(samples(VALIDATION))
    train_names={item[0] for item in training}
    assert not train_names & {item[0] for item in review+validation}
    result={"train_crop_counts":dict(Counter(item[3] for item in training)),
            "note":"Pre-cropped development regression and validation distractors; not a full-frame detector."}
    for tag,context in (("crop_only",False),("with_context",True)):
        model=train(training,context)
        path=OUTPUT/(tag+".npy")
        np.save(path,model,allow_pickle=False)
        restored=np.load(path,allow_pickle=False)
        result[tag]={"regression":evaluate(restored,review,context),
                     "extra_negative_validation":evaluate(restored,validation,context)}
    (OUTPUT/"validation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(result["train_crop_counts"])
    for key in ("crop_only","with_context"):
        print(key,result[key]["regression"]["scores"],result[key]["extra_negative_validation"]["scores"])
        print([row for row in result[key]["regression"]["samples"] if row["label"]!=row["prediction"]])


if __name__=="__main__":
    main()
