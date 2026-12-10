"""Merge full-frame tracks with local two-wheeler tracks on a shared video timeline."""
import argparse
import json
from pathlib import Path

import cv2
from PIL import Image

from vehicle_filter import keep_observations


def load_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def overlaps(a, b):
    x1, y1, x2, y2 = a
    u1, v1, u2, v2 = b
    intersection = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    union = (x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - intersection
    return union > 0 and intersection / union >= 0.45


def draw(frame, vehicles):
    for v in vehicles:
        x1, y1, x2, y2 = map(round, v["bbox_xyxy"])
        color = {"roi": (75, 255, 145), "right": (255, 110, 200), "full": (45, 225, 255)}[v["source"]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        uid = v["track_id"] if v["track_id"] is not None else "-"
        label = f"{uid} {v['class']} {v['score']:.2f}"
        cv2.putText(frame, label, (max(x1, 0), max(y1 - 5, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("whole_frame", type=Path)
    parser.add_argument("local_roi", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument('--right-roi', type=Path)
    args = parser.parse_args()
    base = load_rows(args.whole_frame)
    local = {r["frame_index"]: r["vehicles"] for r in load_rows(args.local_roi)}
    if not local:
        parser.error("No local frames were provided")
    right = {r["frame_index"]: r["vehicles"] for r in load_rows(args.right_roi)} if args.right_roi else {}
    start, stop = min(local.keys() | right.keys()), max(local.keys() | right.keys())
    right_history = {}
    if not 0 <= start <= stop < len(base) or any(
        base[i]["frame_index"] != i for i in range(start, stop + 1)
    ):
        parser.error("The two inputs do not have matching frame indices")

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps > 0 or not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
        cap.release()
        parser.error("Cannot seek to the evaluation clip")
    args.output.mkdir(parents=True, exist_ok=False)
    history, previews, supplemented = {}, [], set()
    base_count = local_count = 0
    try:
        with (args.output / "vehicles.jsonl").open("x", encoding="utf-8") as sink:
            for index in range(start, stop + 1):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Could not decode frame {index}")
                row = base[index]
                full = row["vehicles"]
                confirmed = keep_observations(index, local.get(index, []), history)
                added = [v for v in confirmed if not any(
                    w["class"] in {"bicycle", "motorcycle"}
                    and overlaps(v["bbox_xyxy"], w["bbox_xyxy"]) for w in full
                )]
                added_right = [
                    v for v in keep_observations(index, right.get(index, []), right_history)
                    if not any(w["class"] in {"bicycle", "motorcycle"}
                               and overlaps(v["bbox_xyxy"], w["bbox_xyxy"]) for w in full + added)
                ]
                merged = [
                    {**v, "track_id": f"{source}:{v['track_id']}" if v["track_id"] is not None else None,
                     "source": source}
                    for source, group in (("full", full), ("roi", added), ("right", added_right))
                    for v in group
                ]
                supplemented.update(v["track_id"] for v in merged if v["source"] != "full")
                base_count += len(full)
                local_count += len(added) + len(added_right)
                sink.write(json.dumps({**row, "vehicles": merged}) + "\n")
                if (index - start) % 4 == 0:
                    draw(frame, merged)
                    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    image.thumbnail((630, 580))
                    previews.append(image)
    finally:
        cap.release()
    previews[0].save(args.output / "preview.gif", save_all=True, append_images=previews[1:],
                     duration=round(4000 / fps), loop=0)
    print(f"Frames {start}–{stop}: full-frame boxes={base_count}; "
          f"added local boxes={local_count}; added track IDs={len(supplemented)}")


if __name__ == "__main__":
    main()


