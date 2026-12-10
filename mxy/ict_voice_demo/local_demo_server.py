"""Serve the local demo and analyze an uploaded MP4 with the installed recognizer."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import wave
import webbrowser

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "交付演示"
LIMIT = 100 * 1024 * 1024
ANALYSIS_LOCK = Lock()


def replay_result(log):
    frames, cues, events = [], [], []
    confirmed = False
    with log.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            time = row["timestamp_ms"] / 1000
            if row["kind"] == "observation":
                state = row["state"]
                if state == "no_target_signal":
                    state = "lost_after_lock" if confirmed else "initial_unseen"
                else:
                    confirmed = True
                frames.append([time, state, row["countdown_s"], row["lamp_box"], row["timer_box"]])
            elif row["action"] == "started":
                text = row["text"]
                if text == "倒计时已结束。":
                    key = "audio_countdown/end"
                elif "白色行走信号" in text:
                    key = "audio_vision/walk_white"
                elif "红灯" in text:
                    key = "audio_vision/red"
                elif "绿灯" in text:
                    key = "audio_vision/green"
                elif "无法确认" in text:
                    key = "audio_vision/lost_after_lock" if confirmed else "audio_vision/initial_unseen"
                    text = ("暂时无法确认行人信号灯。" if confirmed else "未找到可确认的行人信号灯。")
                else:
                    continue
                with wave.open(str(ROOT / (key + ".wav")), "rb") as audio:
                    duration = audio.getnframes() / audio.getframerate()
                cues.append([time, round(time + duration, 6), text, key])
                events.append([time, "started", row["event_id"], text])
    return {"frames": frames, "cues": cues, "events": events,
            "located": sum(frame[3] is not None for frame in frames)}


class Handler(SimpleHTTPRequestHandler):
    def json_response(self, code, value):
        payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        if self.path != "/analyze" or self.headers.get("X-ICT-Demo") != "local-video":
            return self.json_response(404, {"error": "未知请求。"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.json_response(400, {"error": "文件大小无效。"})
        if not 0 < length <= LIMIT:
            return self.json_response(413, {"error": "请选择不超过 100 MB 的 MP4 视频。"})
        if not ANALYSIS_LOCK.acquire(blocking=False):
            return self.json_response(409, {"error": "正在处理另一段视频，请稍候。"})
        try:
            with TemporaryDirectory(prefix="ict-import-") as temporary:
                video = Path(temporary, "input.mp4")
                log = Path(temporary, "observations.jsonl")
                self.connection.settimeout(30)
                with video.open("wb") as target:
                    remaining = length
                    while remaining:
                        block = self.rfile.read(min(remaining, 1024 * 1024))
                        if not block:
                            return
                        target.write(block)
                        remaining -= len(block)
                subprocess.run(
                    [sys.executable, str(ROOT / "voice_video_demo.py"), str(video), str(log),
                     "--auto-lamp", "--reminder-frequency", "low"],
                    cwd=ROOT, check=True, capture_output=True, timeout=180,
                )
                self.json_response(200, replay_result(log))
        except subprocess.TimeoutExpired:
            self.json_response(504, {"error": "识别超时，请截取较短的片段再试。"})
        except subprocess.CalledProcessError:
            self.json_response(422, {"error": "无法分析此视频，请确认文件是可播放的 MP4。"})
        finally:
            ANALYSIS_LOCK.release()


def main():
    address = ("127.0.0.1", 8765)
    with ThreadingHTTPServer(address, partial(Handler, directory=str(DEMO))) as server:
        url = f"http://{address[0]}:{address[1]}/"
        print(url, flush=True)
        if "--open" in sys.argv:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
