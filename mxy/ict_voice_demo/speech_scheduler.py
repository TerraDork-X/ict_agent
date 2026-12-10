"""Local Chinese speech scheduler and deterministic demonstration."""
import argparse
import base64
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from time import monotonic, sleep
import wave


@dataclass(frozen=True)
class SpeechEvent:
    event_id: str
    key: str
    priority: int
    expires_at: float
    text: str

    def __post_init__(self):
        if not 0 <= self.priority <= 4 or not self.key or not self.text:
            raise ValueError("A speech event needs priority 0–4, a semantic key and text.")


class SpeechScheduler:
    def __init__(self, playback, log, cooldown=6):
        self.playback = playback
        self.log = log
        self.cooldown = cooldown
        self.pending = {}
        self.last_started = {}
        self.playing = None

    def submit(self, event, now):
        if event.expires_at <= now:
            self.log(now, "expired", event)
            return
        queued = self.pending.get(event.key)
        if queued is not None and queued.expires_at <= now:
            del self.pending[event.key]
            self.log(now, "expired", queued)
            queued = None
        recent = self.last_started.get(event.key)
        if queued is not None and queued.priority <= event.priority:
            self.log(now, "duplicate", event)
            return
        if recent is not None:
            started_at, previous_priority = recent
            active = self.playing is not None and self.playing.key == event.key and self.playback.busy(now)
            if event.priority >= previous_priority and (active or now - started_at < self.cooldown):
                self.log(now, "duplicate", event)
                return
        self.pending[event.key] = event
        self.log(now, "queued", event)
        self.tick(now)

    def cancel_prefix(self, prefix, now, interrupt=True):
        """Cancel scheduled speech from a source whose state has changed."""
        for key, event in list(self.pending.items()):
            if key.startswith(prefix):
                del self.pending[key]
                self.log(now, "cancelled", event)
        if interrupt and self.playing is not None and self.playing.key.startswith(prefix):
            if self.playback.busy(now):
                self.playback.stop()
                self.log(now, "interrupted", self.playing, reason="state_changed")
            else:
                self.log(now, "finished", self.playing)
            self.playing = None
    def tick(self, now):
        if self.playing is not None and not self.playback.busy(now):
            self.log(now, "finished", self.playing)
            self.playing = None

        for key, event in list(self.pending.items()):
            if event.expires_at <= now:
                del self.pending[key]
                self.log(now, "expired", event)

        for key, (started_at, _) in list(self.last_started.items()):
            if now - started_at >= self.cooldown and (
                self.playing is None or key != self.playing.key
            ):
                del self.last_started[key]

        candidate = min(self.pending.values(), key=lambda item: item.priority, default=None)
        if candidate is None or (self.playing is not None and candidate.priority >= self.playing.priority):
            return
        if self.playing is not None:
            self.playback.stop()
            self.log(now, "interrupted", self.playing, by=candidate.event_id)
            self.playing = None
        self.playback.start(candidate.text, now)
        self.playing = candidate
        self.last_started[candidate.key] = (now, candidate.priority)
        del self.pending[candidate.key]
        self.log(now, "started", candidate, text=candidate.text)


class SilentPlayback:
    def __init__(self):
        self.until = 0

    def start(self, text, now):
        self.until = now + 3

    def busy(self, now):
        return now < self.until

    def stop(self):
        self.until = 0


class WindowsPlayback:
    def __init__(self, audio):
        import winsound

        self.winsound = winsound
        self.audio = audio
        self.until = 0

    def start(self, text, now):
        path, duration = self.audio[text]
        flags = self.winsound.SND_FILENAME | self.winsound.SND_ASYNC | self.winsound.SND_NODEFAULT
        self.winsound.PlaySound(str(path), flags)
        self.until = now + duration

    def busy(self, now):
        return now < self.until

    def stop(self):
        self.winsound.PlaySound(None, 0)
        self.until = 0


MESSAGES = {
    "route": "路线提示：沿当前人行道向前，下一处路口的位置正在查询，请稍候。",
    "countdown": "前方行人信号灯显示剩余八秒。",
    "fault": "摄像头画面中断，暂时无法提供道路感知。",
    "obstacle": "前方疑似有自行车占用盲道。",
    "upgrade": "前方盲道疑似被完全挡住。",
}


def render_audio(directory, messages=MESSAGES):
    directory.mkdir(parents=True, exist_ok=True)
    phrases = []
    for name, text in messages.items():
        path = directory / f"{name}.wav"
        phrases.append({"path": str(path), "text": text})
    ps_data = json.dumps(phrases, ensure_ascii=False).replace("'", "''")
    powershell = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$voice = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {{
    $zh = $voice.GetInstalledVoices() | Where-Object {{
        $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'zh-*'
    }} | Select-Object -First 1
    if (-not $zh) {{ throw 'No enabled Chinese voice is installed.' }}
    $voice.SelectVoice($zh.VoiceInfo.Name)
    $voice.Rate = 1
    foreach ($item in (ConvertFrom-Json -InputObject '{ps_data}')) {{
        $voice.SetOutputToWaveFile($item.path)
        $voice.Speak($item.text)
        $voice.SetOutputToNull()
    }}
    Write-Output $zh.VoiceInfo.Name
}} finally {{ $voice.Dispose() }}
"""
    encoded = base64.b64encode(powershell.encode("utf-16-le")).decode("ascii")
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    print("Chinese voice:", result.stdout.decode(errors="replace").strip())


def load_audio(directory, messages=MESSAGES):
    audio = {}
    for name, text in messages.items():
        path = directory / f"{name}.wav"
        with wave.open(str(path), "rb") as sound:
            duration = sound.getnframes() / sound.getframerate()
        if duration <= 0:
            raise ValueError(f"Empty speech output: {path}")
        audio[text] = path, duration
        print(f"{name}.wav: {duration:.2f}s")
    return audio


def demo(playback, events, live=False):
    origin = monotonic() if live else 0

    def log(now, action, event, **details):
        events.append({"time_ms": round((now - origin) * 1000), "action": action,
                       "event_id": event.event_id, "key": event.key,
                       "priority": event.priority, **details})

    scheduler = SpeechScheduler(playback, log)
    now = origin

    def add(event_id, key, priority, ttl, message):
        scheduler.submit(SpeechEvent(event_id, key, priority, now + ttl, MESSAGES[message]), now)

    def advance(seconds):
        nonlocal now
        if not live:
            now += seconds
            scheduler.tick(now)
            return
        deadline = now + seconds
        while monotonic() < deadline:
            sleep(min(0.05, max(0, deadline - monotonic())))
            scheduler.tick(monotonic())
        now = monotonic()

    def finish_playback():
        while scheduler.playing is not None:
            advance(0.05 if live else 3)

    try:
        add("nav", "navigation", 3, 15, "route")
        advance(0.25)
        add("old_signal", "signal:crosswalk_01", 3, 0.3, "countdown")
        advance(0.65)
        add("camera_fault", "camera:fault", 0, 7, "fault")
        finish_playback()
        add("bike", "obstacle:bicycle:12", 2, 10, "obstacle")
        advance(0.2)
        add("bike_repeat", "obstacle:bicycle:12", 2, 10, "obstacle")
        advance(0.8)
        add("bike_upgrade", "obstacle:bicycle:12", 1, 10, "upgrade")
        finish_playback()
    finally:
        if scheduler.playing is not None:
            playback.stop()

    expected = {
        ("expired", "old_signal", None),
        ("interrupted", "nav", "camera_fault"),
        ("duplicate", "bike_repeat", None),
        ("interrupted", "bike", "bike_upgrade"),
    }
    actual = {(entry["action"], entry["event_id"], entry.get("by")) for entry in events}
    starts = [entry["event_id"] for entry in events if entry["action"] == "started"]
    if not expected <= actual or starts != ["nav", "camera_fault", "bike", "bike_upgrade"]:
        raise RuntimeError("The demo did not meet the playback order and suppression checks.")
    print("PASS: duplicate, expired, priority interrupt, risk escalation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speak", action="store_true", help="Play the demo through Windows audio.")
    parser.add_argument("--render", action="store_true", help="Generate Chinese preview WAV files.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audio_dir = args.output / "audio"
    if args.render:
        render_audio(audio_dir)
    audio = load_audio(audio_dir) if args.render or args.speak else None
    events = []
    try:
        demo(WindowsPlayback(audio) if args.speak else SilentPlayback(), events, args.speak)
    finally:
        filename = "speech_playback_log.jsonl" if args.speak else "speech_scheduler_log.jsonl"
        path = args.output / filename
        with path.open("w", encoding="utf-8") as log:
            for event in events:
                log.write(json.dumps(event, ensure_ascii=False) + "\n")
        print(f"Log: {path}")


if __name__ == "__main__":
    main()



