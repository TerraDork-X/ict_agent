"""Run an offline candidate review on one uploaded JPEG."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crosswalk_dyx_local"))
from crosswalk_signal_candidates import candidates
from crosswalk_signal_review import review
from fusion import load_crosswalk, locate

torch.set_num_threads(2)
cv2.setNumThreads(2)
frame = cv2.imdecode(np.frombuffer(sys.stdin.buffer.read(), np.uint8), cv2.IMREAD_COLOR)
if frame is None:
    sys.exit("Invalid JPEG")
lights = candidates(frame)
result = {"candidate": None, "count": len(lights)}
if lights:
    model, flip = load_crosswalk()
    points = locate(model, frame, flip)
    height, width = frame.shape[:2]
    result["endpoints"] = [[x/width, y/height] for x, y in points]
    status, index, _ = review(points, [light["box"] for light in lights], frame.shape)
    if index is not None and lights[index]["state"] != "unknown":
        result["candidate"] = lights[index]["state"]
        result["box"] = [int(v)/size for v,size in zip(lights[index]["box"], (width,height,width,height))]
    result["geometry_status"] = status
print(json.dumps(result))

