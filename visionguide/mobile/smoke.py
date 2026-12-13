"""Start a loopback server, exercise both modes with the real models, and shut down."""
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent


def main():
    server = subprocess.Popen([sys.executable, str(HERE / "server.py"), "--port", "0"],
                              stdout=subprocess.PIPE, text=True,
                              env={k: v for k, v in os.environ.items() if k != "VISIONGUIDE_PAIRING_TOKEN"})
    try:
        link = next(line for line in server.stdout if line.startswith("http://"))
        base, token = link.strip().split("/#")
        with urlopen(base, timeout=10) as r:
            assert "视频辅助" in r.read().decode()

        for path in ("/navigation", "/camera-check", "/fall-alert"):
            with urlopen(base + path, timeout=10) as r:
                assert r.status == 200 and r.headers.get_content_type() == "text/html"
                assert "返回视路首页" in r.read().decode()

        def post(path, session="", data=b"", auth=token):
            req = Request(base + path, data=data, headers={"Authorization": "Bearer " + auth,
                          "X-Session": session}, method="POST")
            with urlopen(req, timeout=30) as r:
                return json.load(r)

        def rejected(code, *args, **kwargs):
            try:
                post(*args, **kwargs)
            except HTTPError as exc:
                assert exc.code == code, exc
            else:
                raise AssertionError("Expected rejection")

        with urlopen(base + "/sample.jpg", timeout=10) as r:
            assert r.headers.get_content_type() == "image/jpeg"
            photo = r.read()
        rejected(401, "/start/tactile", auth="incorrect")
        for mode in ("tactile", "crosswalk"):
            session = post("/start/" + mode)["session"]
            rejected(409, "/start/tactile")
            rejected(400, "/frame", session, b"invalid")
            for index in range(2):
                record = post("/frame", session, photo)
                assert record["frame"] == index and isinstance(record["objects"], int)
                assert record["signal_candidate"] in (None, "红灯", "绿灯", "白色行人灯")
                print(mode, record)
            post("/end", session)
            rejected(409, "/frame", session, photo)
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    main()
