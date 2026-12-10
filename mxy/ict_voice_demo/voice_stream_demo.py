"""Replay real single-image predictions as a controlled traffic event sequence."""
import argparse
import json
from pathlib import Path
from time import monotonic, sleep

from speech_scheduler import SilentPlayback, SpeechEvent, SpeechScheduler, WindowsPlayback, load_audio
from voice_vision_demo import MESSAGES, vision


MESSAGES = {**MESSAGES, 'walk_white': '识别到白色行走信号。'}


class CrosswalkSpeech:
    def __init__(self, scheduler, crosswalk_id):
        self.scheduler = scheduler
        self.prefix = f"signal:{crosswalk_id}:"
        self.last_frame = None
        self.state = None
        self.candidate = None
        self.count = 0
        self.transition = 0

    def change(self, state, now):
        if self.state == state:
            return
        self.scheduler.cancel_prefix(self.prefix, now)
        self.state = state
        self.transition += 1
        self.scheduler.submit(SpeechEvent(
            f"signal_{self.transition}", self.prefix + str(self.transition),
            1 if state in ("red", "no_target_signal") else 2,
            now + 1.2, MESSAGES[state],
        ), now)

    def observe(self, state, now):
        self.last_frame = now
        self.count = self.count + 1 if state == self.candidate else 1
        self.candidate = state
        if self.count >= 2:
            self.change(state, now)

    def tick(self, now):
        if self.last_frame is not None and now - self.last_frame >= 0.8:
            self.candidate, self.count = None, 0
            self.change("no_target_signal", now)
        self.scheduler.tick(now)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speak", action="store_true")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    images = folder.parent / "PTL_Dataset_876x657" / "PTL_Dataset_876x657"
    model = vision.load_model()
    labels = [vision.labels[vision.predict(model, images / name)[0]]
              for name in ("john_IMG_2193.jpg", "john_IMG_2789.jpg")]
    if labels != ["red", "green"]:
        raise RuntimeError(f"Unexpected model result: {labels}")
    records = []
    origin = monotonic() if args.speak else 0.0

    def log(now, action, event, **details):
        records.append({"timestamp_ms": round((now - origin) * 1000),
                        "action": action, "event_id": event.event_id, **details})

    playback = WindowsPlayback(load_audio(folder / "audio_vision", MESSAGES)) if args.speak else SilentPlayback()
    scheduler = SpeechScheduler(playback, log)
    adapter = CrosswalkSpeech(scheduler, "crosswalk_01")
    # Feed repeated red and green observations. The gap after 2.0s simulates video loss.
    try:
        for step in range(71):
            elapsed = step / 10
            if args.speak:
                sleep(max(0, origin + elapsed - monotonic()))
            now = origin + elapsed
            if step <= 20 and step % 2 == 0:
                adapter.observe(labels[0] if step <= 8 else labels[1], now)
            adapter.tick(now)
    finally:
        if scheduler.playing is not None:
            playback.stop()
    starts = [row["text"] for row in records if row["action"] == "started"]
    expected = [MESSAGES[state] for state in ("red", "green", "no_target_signal")]
    if starts != expected:
        raise RuntimeError(f"Unexpected announcements: {starts}")
    path = folder / ("voice_stream_playback.jsonl" if args.speak else "voice_stream_simulation.jsonl")
    with path.open("w", encoding="utf-8") as output:
        for row in records:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    for row in records:
        if row["action"] in ("started", "interrupted"):
            print(row)
    print(f"PASS: {path}")


if __name__ == "__main__":
    main()
