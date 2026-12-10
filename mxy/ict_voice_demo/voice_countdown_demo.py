"""Replay causal countdown observations and speak selected milestones."""
import argparse
import json
from pathlib import Path
from time import monotonic, sleep

from speech_scheduler import SilentPlayback, SpeechEvent, SpeechScheduler, WindowsPlayback, load_audio, render_audio


MESSAGES = {20: "倒计时二十秒。", 10: "倒计时十秒。", 5: "倒计时五秒。"}


REMINDER_FREQUENCIES = {
    "low": (5,),
    "standard": (10, 5),
    "high": (20, 10, 5),
}
DEFAULT_FREQUENCY = "high"


class CountdownSpeech:
    def __init__(self, scheduler, crosswalk_id, priority=2, frequency=DEFAULT_FREQUENCY):
        self.scheduler = scheduler
        self.priority = priority
        self.reminders = REMINDER_FREQUENCIES[frequency]
        self.prefix = f"countdown:{crosswalk_id}:"
        self.phase = None
        self.cycle = 0
        self.previous = None
        self.confirmations = 0
        self.spoken = set()
        self.last_time = None

    def reset(self, now):
        self.scheduler.cancel_prefix(self.prefix, now)
        self.cycle += 1
        self.previous = None
        self.confirmations = 0
        self.spoken.clear()

    def observe(self, seconds, now, phase=None):
        if phase is not None and phase != self.phase:
            self.reset(now)
            self.phase = phase
        if phase == "unknown":
            seconds = None
        if seconds is None:
            self.scheduler.cancel_prefix(self.prefix, now)
            self.confirmations = 0
            self.last_time = None
            return

        if self.previous is not None and seconds >= self.previous + 3:
            self.reset(now)
        if self.previous != seconds:
            self.scheduler.cancel_prefix(self.prefix, now, interrupt=False)
        self.confirmations = self.confirmations + 1 if self.previous == seconds else 1
        self.previous = seconds
        self.last_time = now
        if self.confirmations == 2 and seconds in self.reminders and seconds not in self.spoken:
            self.spoken.add(seconds)
            key = f"{self.prefix}{self.cycle}:{seconds}"
            self.scheduler.submit(SpeechEvent(key, key, self.priority, now + 0.45, MESSAGES[seconds]), now)

    def tick(self, now):
        if self.last_time is not None and now - self.last_time >= 0.4:
            self.observe(None, now)
        self.scheduler.tick(now)


def self_check():
    records = []
    scheduler = SpeechScheduler(
        SilentPlayback(), lambda now, action, event, **kwargs: records.append((action, event.event_id))
    )
    voice = CountdownSpeech(scheduler, "test")
    scheduler.submit(SpeechEvent("urgent", "camera:fault", 0, 10, "紧急提示"), 0)
    voice.observe(10, 0.1, "green")
    voice.observe(10, 0.2, "green")
    voice.observe(None, 0.3, "green")
    voice.tick(3.1)
    assert ("cancelled", "countdown:test:1:10") in records
    assert ("started", "countdown:test:1:10") not in records
    voice.observe(5, 3.2, "green")
    voice.observe(5, 3.3, "green")
    voice.observe(5, 3.4, "green")
    voice.observe(8, 3.5, "red")
    assert records.count(("started", "countdown:test:1:5")) == 1
    assert ("interrupted", "countdown:test:1:5") in records
    print("PASS: stale countdown cancelled; duplicate suppressed; phase change interrupts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readings", type=Path)
    parser.add_argument("--reminder-frequency", choices=REMINDER_FREQUENCIES, default=DEFAULT_FREQUENCY)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--speak", action="store_true")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    self_check()
    rows = [json.loads(line) for line in args.readings.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(a["timestamp_ms"] >= b["timestamp_ms"] for a, b in zip(rows, rows[1:])):
        parser.error("Readings need a strictly increasing timestamp_ms.")
    directory = Path(__file__).resolve().parent / "audio_countdown"
    if args.render:
        render_audio(directory, MESSAGES)
    playback = WindowsPlayback(load_audio(directory, MESSAGES)) if args.speak else SilentPlayback()
    start = monotonic() if args.speak else 0
    events = []

    def log(now, action, event, **details):
        events.append({"timestamp_ms": round((now - start) * 1000), "action": action,
                       "event_id": event.event_id, **details})

    controller = CountdownSpeech(SpeechScheduler(playback, log), "demo", frequency=args.reminder_frequency)
    elapsed = 0
    try:
        for row in rows:
            deadline = row["timestamp_ms"] / 1000
            while elapsed + 0.05 < deadline:
                elapsed += 0.05
                if args.speak:
                    sleep(max(0, start + elapsed - monotonic()))
                controller.tick(start + elapsed)
            elapsed = deadline
            if args.speak:
                sleep(max(0, start + elapsed - monotonic()))
            controller.observe(row["countdown_s"], start + elapsed, row.get("state"))
            controller.tick(start + elapsed)
    finally:
        if controller.scheduler.playing is not None:
            playback.stop()
    if args.log:
        with args.log.open("x", encoding="utf-8") as sink:
            for entry in events:
                sink.write(json.dumps(entry, ensure_ascii=False) + "\n")
    for entry in events:
        if entry["action"] == "started":
            print(entry)


if __name__ == "__main__":
    main()


