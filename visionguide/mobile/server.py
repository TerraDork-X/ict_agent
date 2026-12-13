"""Single-phone VisionGuide demonstration server."""
import argparse
import io
import json
import os
import secrets
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "crosswalk")]
from main import VisionSession, load_models
from fusion import Guidance, analyze, load_crosswalk

sys.path.append(str(REPO / "mxy" / "crosswalk_dyx_local"))
from crosswalk_signal_candidates import candidates
from crosswalk_signal_review import review


def signal_candidate(frame, crossing):
    if crossing["region_status"] != "estimated":
        return None
    lights = candidates(frame)
    _, index, _ = review(crossing["endpoints_px"], [light["box"] for light in lights], frame.shape)
    return {"red": "红灯", "green": "绿灯", "walk_white": "白色行人灯"}.get(
        lights[index]["state"]) if index is not None else None



class Problem(Exception):
    def __init__(self, status, message):
        self.status = status
        self.message = message


def decode(data):
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG",)) as image:
            if image.format != "JPEG" or max(image.size) > 1280:
                raise Problem(400, "请发送长边不超过 1280 像素的 JPEG。")
            return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
        raise Problem(400, "画面损坏，请重新连接。")


class Calls:
    def __init__(self):
        self.models = load_models()
        self.crosswalk, self.flip = load_crosswalk()
        self.key = None
        self.last_seen = 0
        self.lock = threading.Lock()

    def request(self, path, key, data):
        with self.lock:
            now = time.monotonic()
            if path in ("/start/crosswalk", "/start/tactile"):
                if self.key and now - self.last_seen < 20:
                    raise Problem(409, "已有手机连接，请结束通话或等待 20 秒。")
                self.session = VisionSession(models=self.models)
                self.guidance = Guidance()
                self.mode = path.split("/")[-1]
                self.key = secrets.token_urlsafe(24)
                self.last_seen = now
                self.last_spoken = None
                return {"session": self.key}
            if not self.key or not secrets.compare_digest(self.key, key) or now - self.last_seen >= 20:
                raise Problem(409, "连接已结束，请重新开始。")
            if path == "/end":
                self.key = self.session = self.guidance = None
                return {}
            if path != "/frame":
                raise Problem(404, "地址不存在。")
            frame = decode(data)
            stamp = round(now * 1000)
            signal = None
            if self.mode == "crosswalk":
                record, _ = analyze(self.session, self.crosswalk, frame, self.flip, stamp,
                                    (.045, .18), self.guidance, plot=False)
                crossing = record["crosswalk"]
                status = crossing["region_status"]
                cue = crossing["guidance"]["announcement"]
                speech = cue["text"] if cue else None
                signal = signal_candidate(frame, crossing)
            else:
                record, _ = self.session.process(frame, stamp)
                status = record["scene"]["tactile_state"]
                events = record["scene"]["events"]
                ranks = {"R3": 3, "R2": 2, "R1": 1}
                event = max(events, key=lambda e: ranks.get(e["risk_level"], 0), default=None)
                message = event["message"] if event else None
                speech = None
                if message and (message != self.last_spoken or now - self.spoken_at >= 5):
                    speech, self.last_spoken, self.spoken_at = message, message, now
            self.last_seen = time.monotonic()
            return {"frame": record["frame"], "status": status, "speech": speech,
                    "objects": record["obstacle"]["count"], "tactile": record["tactile"]["count"],
                    "signal_candidate": signal}


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(12)

    def reply(self, status, data, mime="application/json"):
        if mime == "application/json":
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        paths = {"/": ("index.html", "text/html; charset=utf-8"),
                 "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                 "/style.css": ("style.css", "text/css; charset=utf-8"),
                 "/sample.jpg": ("../crosswalk/alignment-input.jpg", "image/jpeg"),
                 "/navigation": ("../../index.html", "text/html; charset=utf-8"),
                 "/camera-check": ("../../camera.html", "text/html; charset=utf-8"),
                 "/fall-alert": ("../../fall.html", "text/html; charset=utf-8")}
        if self.path not in paths:
            return self.reply(404, {})
        name, mime = paths[self.path]
        self.reply(200, (HERE / name).read_bytes(), mime)

    def do_POST(self):
        try:
            if not secrets.compare_digest(self.headers.get("Authorization", "").encode(),
                                          ("Bearer " + self.server.token).encode()):
                raise Problem(401, "配对链接无效，请使用终端显示的完整链接。")
            length = self.headers.get("Content-Length", "")
            if not length.isdecimal() or int(length) > 750000:
                raise Problem(413, "画面太大。")
            data = self.rfile.read(int(length))
            result = self.server.calls.request(self.path, self.headers.get("X-Session", ""), data)
        except Problem as exc:
            return self.reply(exc.status, {"error": exc.message})
        self.reply(200, result)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cert")
    parser.add_argument("--key")
    args = parser.parse_args()
    if bool(args.cert) != bool(args.key):
        parser.error("--cert and --key are required together")
    if args.host not in ("127.0.0.1", "localhost") and not args.cert:
        parser.error("Use trusted HTTPS for network access")
    torch.set_num_threads(4)
    calls = Calls()
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        if args.cert:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(args.cert, args.key)
            server.socket = context.wrap_socket(server.socket, server_side=True)
        server.token = os.environ.get("VISIONGUIDE_PAIRING_TOKEN") or secrets.token_urlsafe(24)
        server.calls = calls
        if os.environ.get("VISIONGUIDE_PAIRING_TOKEN"):
            print("VisionGuide ready", flush=True)
        else:
            print(f"{'https' if args.cert else 'http'}://{args.host}:{server.server_port}/#{server.token}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
