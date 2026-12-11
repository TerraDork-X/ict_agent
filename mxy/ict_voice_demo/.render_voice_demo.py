import cv2, json, numpy as np, subprocess, wave
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image, ImageDraw, ImageFont

ffmpeg = next(Path.cwd().glob(".video_encoder/imageio_ffmpeg/binaries/ffmpeg*.exe"))
fonts = {n: ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", n) for n in (17, 22, 32, 40)}
labels = {"red": "红灯", "green": "绿灯", "no_target_signal": "暂无法确认"}


def render(source, log, title, output):
    records = [json.loads(line) for line in Path(log).read_text(encoding="utf-8").splitlines()]
    frames = [row for row in records if row["kind"] == "observation"]
    events = [row for row in records if row["kind"] == "speech"]
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = max(len(frames), int(np.ceil((events[-1]["timestamp_ms"] + 120) * fps / 1000)))
    segments = []
    samples = None
    for event in events:
        if event["action"] != "started":
            continue
        text = event["text"]
        if text.startswith("倒计时"):
            wav = Path("audio_countdown", event["event_id"].split(":")[-1] + ".wav")
        else:
            key = "no_target_signal" if "无法确认" in text else ("green" if "绿灯" in text else "red")
            wav = Path("audio_vision", key + ".wav")
        with wave.open(str(wav), "rb") as reader:
            rate = reader.getframerate()
            assert reader.getnchannels() == 1 and reader.getsampwidth() == 2
            data = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2")
        if samples is None:
            samples = np.zeros(round(count / fps * rate), dtype="<i2")
            sample_rate = rate
        assert sample_rate == rate
        start = event["timestamp_ms"] / 1000
        stop = min([start + len(data) / rate] + [
            row["timestamp_ms"] / 1000 for row in events
            if row["event_id"] == event["event_id"] and row["action"] in {"interrupted", "finished"}])
        left, right = round(start * rate), min(round(stop * rate), len(samples))
        if right > left:
            samples[left:right] = data[:right-left]
            segments.append((start, right / rate, text))
    with TemporaryDirectory(dir=Path.cwd()) as temp:
        audio = Path(temp, "speech.wav")
        with wave.open(str(audio), "wb") as writer:
            writer.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            writer.writeframes(samples.tobytes())
        command = [str(ffmpeg), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "960x540", "-r", str(fps), "-i", "-", "-i", str(audio), "-c:v", "libx264",
                   "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac",
                   "-movflags", "+faststart", output]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for index in range(count):
                canvas = Image.new("RGB", (960, 540), "#101721")
                draw = ImageDraw.Draw(canvas)
                def put(x, y, value, size, color="#f0f4fc"):
                    draw.text((x, y), value, font=fonts[size], fill=color)
                now = index / fps
                put(24, 18, title, 32)
                put(812, 26, f"{now:05.2f} s", 22, "#a8b5c9")
                draw.rounded_rectangle((612, 76, 934, 486), 14, fill="#202b3b")
                if index < len(frames):
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError(f"Cannot read frame {index}")
                    height, width = frame.shape[:2]
                    scale = min(580 / width, 410 / height)
                    size = (round(width * scale), round(height * scale))
                    rgb = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    canvas.paste(Image.fromarray(rgb), (20+(580-size[0])//2, 76+(410-size[1])//2))
                    state, seconds = frames[index]["state"], frames[index]["countdown_s"]
                else:
                    put(192, 248, "原视频画面已结束", 22, "#a8b5c9")
                    state, seconds = "no_target_signal", None
                put(635, 98, "行人灯识别", 22, "#a8b5c9")
                put(635, 135, labels[state], 40, {"red":"#ff8985", "green":"#75e7a6"}.get(state, "#f0f4fc"))
                put(635, 205, "倒计时读数", 22, "#a8b5c9")
                put(635, 239, f"{seconds} 秒" if seconds is not None else "—", 40)
                draw.line((635, 305, 905, 305), fill="#45536a")
                put(635, 323, "正在播报", 22, "#a8b5c9")
                active = next((text for start, stop, text in segments if start <= now < stop), "—")
                for offset in range(0, len(active), 11):
                    put(635, 365 + 32 * (offset // 11), active[offset:offset+11], 22)
                put(24, 503, "实拍素材 Pexels  ·  语音按验证日志合成", 17, "#a8b5c9")
                encoder.stdin.write(canvas.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(output)
    cap.release()
    subprocess.run([str(ffmpeg), "-v", "error", "-i", output, "-map", "0:v", "-map", "0:a", "-f", "null", "-"], check=True)
    print(output, Path(output).stat().st_size, round(count/fps, 2), len(segments))


render("source_10097869.mp4", "real_countdown_end_verified.jsonl", "行人灯倒计时语音提醒", "pedestrian_countdown_end_voice.mp4")
