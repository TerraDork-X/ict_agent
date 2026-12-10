"""Check that a fixed-camera pedestrian signal is visible before announcing it."""
import argparse
import json
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np

from speech_scheduler import SilentPlayback, SpeechScheduler, WindowsPlayback, load_audio
from voice_countdown_demo import CountdownSpeech
from voice_stream_demo import CrosswalkSpeech, MESSAGES


class LampVisibility:
    def __init__(self, reference, roi, minimum_similarity=0.72):
        self.shape = reference.shape
        self.minimum_similarity = minimum_similarity
        self.x1, self.y1, self.x2, self.y2 = roi
        h, w = reference.shape[:2]
        if not (0 <= self.x1 < self.x2 <= w and 0 <= self.y1 < self.y2 <= h):
            raise ValueError("Lamp ROI is outside the reference image")
        x1, y1, x2, y2 = self.x1, self.y1, self.x2, self.y2
        self.anchor = (max(0, x1 - 26), max(0, y1 - 24), min(w, x2 + 30), min(h, y2 + 24))
        a, b, c, d = self.anchor
        self.background = np.ones((d - b, c - a), dtype=bool)
        self.background[y1 - b:y2 - b, x1 - a:x2 - a] = False
        self.texture = self.context(reference)
        if np.linalg.norm(self.texture) < 1:
            raise ValueError("Reference anchor has too little texture")

    def context(self, frame):
        a, b, c, d = self.anchor
        gray = cv2.cvtColor(frame[b:d, a:c], cv2.COLOR_BGR2GRAY)
        sampled = gray[self.background].astype(np.float32)
        return sampled - sampled.mean()

    def inspect(self, frame, registered=False):
        if frame is None or frame.shape != self.shape:
            return "no_target_signal", 0.0
        texture = self.context(frame)
        similarity = float(np.dot(texture, self.texture) /
                           max(1, np.linalg.norm(texture) * np.linalg.norm(self.texture)))
        if not registered and similarity < self.minimum_similarity:
            return "no_target_signal", similarity
        lamp = frame[self.y1:self.y2, self.x1:self.x2]
        hue, saturation, brightness = cv2.split(cv2.cvtColor(lamp, cv2.COLOR_BGR2HSV))
        lit = (saturation >= (55 if registered else 95)) & (brightness >= 115)
        red = np.mean(lit & ((hue < 12) | (hue > 170)))
        green = np.mean(lit & (hue >= 37) & (hue <= 101))
        minimum_color = 0.025 if registered else 0.05
        if red >= minimum_color and red > 1.5 * green:
            return "red", similarity
        if green >= minimum_color and green > 1.5 * red:
            return "green", similarity
        return "no_target_signal", similarity


def read_video_frame(path, seconds, shape):
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Unable to read scene at {seconds}s")
        return cv2.resize(frame, (shape[1], shape[0]))
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speak", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    image = root.parent / "PTL_Dataset_876x657" / "PTL_Dataset_876x657" / "john_IMG_2313.jpg"
    reference = cv2.imread(str(image))
    if reference is None:
        raise FileNotFoundError(image)
    roi = (515, 102, 538, 122)
    guard = LampVisibility(reference, roi)
    covered = reference.copy()
    x1, y1, x2, y2 = roi
    covered[y1:y2, x1:x2] = 0
    video = root / "anaheim_crossing_480p.webm"
    sign_a = read_video_frame(video, 12, reference.shape)
    sign_b = read_video_frame(video, 76, reference.shape)
    cases = {"visible": reference, "lamp_covered": covered,
             "sign_12s": sign_a, "sign_76s": sign_b, "missing": None}

    states = {}
    rows = []
    for name, frame in cases.items():
        state, similarity = guard.inspect(frame)
        states[name] = state
        rows.append({"case": name, "state": state, "anchor_similarity": round(similarity, 3)})
    if states["visible"] != "green" or any(
        states[name] != "no_target_signal" for name in cases if name != "visible"
    ):
        raise RuntimeError(f"Unexpected visibility checks: {rows}")

    start = monotonic() if args.speak else 0.0

    def log(now, action, event, **details):
        rows.append({"timestamp_ms": round((now - start) * 1000), "action": action,
                     "event_id": event.event_id, **details})

    playback = WindowsPlayback(load_audio(root / "audio_vision", MESSAGES)) if args.speak else SilentPlayback()
    scheduler = SpeechScheduler(playback, log)
    lamp = CrosswalkSpeech(scheduler, "fixed_demo")
    countdown = CountdownSpeech(scheduler, "fixed_demo")

    def step(name, elapsed):
        if args.speak:
            sleep(max(0, start + elapsed - monotonic()))
        now = start + elapsed
        state = states[name]
        if state == "no_target_signal":
            countdown.observe(None, now, "unknown")
            lamp.candidate, lamp.count = None, 0
            lamp.change(state, now)
        else:
            lamp.observe(state, now)
            if elapsed in (0.4, 0.5):
                countdown.observe(10, now, state)
        scheduler.tick(now)

    try:
        for elapsed, name in ((0, "visible"), (0.2, "visible"), (0.4, "visible"), (0.5, "visible"),
                              (0.8, "sign_12s"), (1.0, "sign_76s"), (1.2, "lamp_covered")):
            step(name, elapsed)
        if args.speak:
            sleep(max(0, start + 4.6 - monotonic()))
        scheduler.tick(start + 4.6)
    finally:
        if scheduler.playing is not None:
            playback.stop()
    started = [row["text"] for row in rows if row.get("action") == "started"]
    if started != [MESSAGES["green"], MESSAGES["no_target_signal"]] or not any(
        row.get("action") == "interrupted" and row["event_id"] == "signal_1" for row in rows
    ):
        raise RuntimeError(f"Unexpected speech events: {started}")
    if not any(row.get("action") == "cancelled" and row.get("event_id", "").endswith(":10") for row in rows):
        raise RuntimeError("The simulated queued countdown was not cancelled.")
    path = root / ("lamp_visibility_playback.jsonl" if args.speak else "lamp_visibility_checks.jsonl")
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))
    print(f"PASS: {path}")


if __name__ == "__main__":
    main()

