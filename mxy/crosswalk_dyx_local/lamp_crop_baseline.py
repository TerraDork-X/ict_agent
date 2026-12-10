"""Train and check a small lamp-crop classifier on local human-reviewed boxes."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

LABELS = ("red", "green", "non_pedestrian_signal")
ROOT = Path(__file__).resolve().parent / "results"
TRAIN = ROOT / "pedestrian_lamp_training_annotations_v1"
REVIEW = ROOT / "pedestrian_lamp_annotations_v1"
OUTPUT = ROOT / "lamp_crop_baseline"


def features(image):
    small = cv2.resize(image, (24, 32), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue,saturation,value = cv2.split(hsv)
    active = (saturation > 65) & (value > 85)
    red = active & ((hue < 36) | (hue > 170))
    green = active & (hue >= 43) & (hue <= 105)
    gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    maps = [red, green, gray, (value > 195)]
    descriptor = [cv2.resize(m.astype(np.float32),(4,6),interpolation=cv2.INTER_AREA).ravel() for m in maps]
    return np.concatenate(descriptor).astype(np.float32)


def train(sources=(TRAIN,)):
    x,y=[],[]
    counts=Counter()
    for index,label in enumerate(LABELS):
        for path in sorted(p for source in sources for p in (source/"crops"/label).glob("*.png")):
            frame=cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Cannot read {path}")
            counts[label]+=1
            for factor in (.78,1.,1.18):
                variant=np.clip(frame.astype(np.float32)*factor,0,255).astype(np.uint8)
                x.append(features(variant))
                y.append(index)
    x,y=np.array(x,np.float32),np.array(y,np.int32)
    # Fit a compact, class-balanced linear ridge classifier without relying on
    # optional OpenCV modules. Bias is the final coefficient.
    x=np.c_[x,np.ones(len(x),np.float32)]
    weights=np.array([len(y)/(len(LABELS)*(y==i).sum()) for i in y])
    targets=np.eye(len(LABELS),dtype=np.float32)[y]
    regularizer=np.eye(x.shape[1])*.7
    regularizer[-1,-1]=.001
    model=np.linalg.solve(x.T@(weights[:,None]*x)+regularizer,x.T@(weights[:,None]*targets))
    return model.astype(np.float32),dict(counts)


def predict(model,crop):
    scores=np.r_[features(crop),1.]@model
    return LABELS[int(np.argmax(scores))]


def evaluate(model):
    data=json.loads((REVIEW/"annotations.json").read_text(encoding="utf8"))
    rows=[]
    crops=[]
    for item in data:
        name=item["image"]
        frame=cv2.imread(str(REVIEW/name))
        if frame is None:
            raise ValueError(name)
        boxes=[(l["box_xyxy"],"green" if l["state"]=="countdown_green" else l["state"])
               for l in item["lamps"] if l["review_status"]=="reviewed"]
        boxes.extend((d["box_xyxy"],"non_pedestrian_signal") for d in item["known_distractors"])
        for rect,target in boxes:
            x,y,right,bottom=rect
            crop=frame[y:bottom,x:right]
            rows.append({"image":name,"box":rect,"label":target,"prediction":predict(model,crop)})
            crops.append(crop)
    start=perf_counter()
    for _ in range(50):
        for crop in crops:
            predict(model,crop)
    mean_ms=(perf_counter()-start)*1000/(50*len(crops))
    return rows,mean_ms


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument('--supplement', action='append', type=Path, default=[])
    parser.add_argument('--negative-eval', type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    model,count=train([TRAIN,*args.supplement])
    np.save(args.output/"lamp_crop_ridge.npy",model,allow_pickle=False)
    restored=np.load(args.output/"lamp_crop_ridge.npy",allow_pickle=False)
    rows,mean_ms=evaluate(restored)
    scores={label:{"n":sum(row["label"]==label for row in rows),
                   "correct":sum(row["label"]==label==row["prediction"] for row in rows)}
            for label in LABELS}
    result={"train_original_crop_counts":count,"eval_scope":"manually cropped development regression images",
            "eval_class_scores":scores,"mean_crop_ms_windows_cpu":mean_ms,"samples":rows}
    if args.negative_eval:
        distractors=[]
        for path in sorted((args.negative_eval/"crops/non_pedestrian_signal").glob("*.png")):
            crop=cv2.imread(str(path))
            if crop is None:
                raise ValueError(path)
            distractors.append({"image":path.name,"prediction":predict(restored,crop)})
        result["extra_negative_eval"]={"n":len(distractors),
            "correct":sum(x["prediction"]=="non_pedestrian_signal" for x in distractors),"samples":distractors}
    (args.output/"validation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()

