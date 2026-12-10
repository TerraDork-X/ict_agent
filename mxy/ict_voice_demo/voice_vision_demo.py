"""Connect one real 04 image prediction to the 05 speech scheduler."""
import argparse
import json
from pathlib import Path
import sys
from time import monotonic, sleep

import torch

from speech_scheduler import (
    SilentPlayback, SpeechEvent, SpeechScheduler, WindowsPlayback, load_audio, render_audio,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import imvisible_predict as vision


MESSAGES = {
    "red": "前方人行信号灯识别为红灯。",
    "green": "前方人行信号灯识别为绿灯。",
    "countdown_green": "前方人行信号灯处于绿色倒计时阶段，秒数暂未确认。",
    "countdown_blank": "前方行人信号灯的倒计时显示为空。",
    "no_target_signal": "暂时无法确认前方人行信号灯。",
}


def recognize_event(image):
    torch.set_num_threads(4)
    model = vision.load_model()
    index, score, endpoints = vision.predict(model, image)
    label = vision.labels[index]
    now = monotonic()
    event = SpeechEvent(
        event_id="crosswalk_observation_01",
        key=f"crosswalk:01:{label}",
        priority=1 if label == "red" else 2,
        expires_at=now + 8,
        text=MESSAGES[label],
    )
    return event, {
        "source": "04.crosswalk",
        "image": str(image),
        "state": label,
        "score": round(score, 5),
        "endpoints_px": [round(value, 1) for value in endpoints],
        "countdown_s": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--render", action="store_true", help="Prepare the Chinese audio clips.")
    parser.add_argument("--speak", action="store_true", help="Play the selected clip.")
    parser.add_argument("--log", type=Path, help="Write vision and playback records.")
    args = parser.parse_args()
    audio_dir = Path(__file__).resolve().parent / "audio_vision"
    if args.render:
        render_audio(audio_dir, MESSAGES)
    playback = WindowsPlayback(load_audio(audio_dir, MESSAGES)) if args.speak else SilentPlayback()
    event, observation = recognize_event(args.image)
    origin = monotonic()
    records = [{"stage": "vision", **observation}]

    def log(now, action, speech, **details):
        records.append({
            "stage": "speech", "time_ms": round((now - origin) * 1000),
            "event_id": speech.event_id, "action": action, **details,
        })

    scheduler = SpeechScheduler(playback, log)
    try:
        scheduler.submit(event, origin)
        if args.speak:
            while scheduler.playing is not None:
                sleep(0.05)
                scheduler.tick(monotonic())
        else:
            scheduler.tick(origin + 3.1)
    finally:
        if scheduler.playing is not None:
            playback.stop()
    actions = [record.get("action") for record in records[1:]]
    if actions != ["queued", "started", "finished"]:
        raise RuntimeError(f"Unexpected speech actions: {actions}")

    if args.log is not None:
        with args.log.open("x", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"04 prediction: {observation['state']} ({observation['score']:.3f})")
    print(f"05 {'playback' if args.speak else 'simulation'}: {' -> '.join(actions)}")


if __name__ == "__main__":
    main()
