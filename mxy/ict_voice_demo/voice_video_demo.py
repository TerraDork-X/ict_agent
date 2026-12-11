"""Run fixed-camera pedestrian-signal observations and speech on a video timeline."""
import argparse
import json
from pathlib import Path
import sys
from time import monotonic, sleep

import cv2
import numpy as np
import torch

from seven_segment_video import read_display, red_led_mask
from signal_locator import GreenLampTrack, SignalLocator, timer_box_for
from video_registration import VideoRegistration
from lamp_visibility_demo import LampVisibility
from speech_scheduler import SilentPlayback, SpeechEvent, SpeechScheduler, WindowsPlayback, load_audio
from voice_countdown_demo import (CountdownSpeech, DEFAULT_FREQUENCY, REMINDER_FREQUENCIES,
                                  MESSAGES as COUNTDOWN_MESSAGES)
from voice_stream_demo import CrosswalkSpeech, MESSAGES as LAMP_MESSAGES

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from udi_countdown_causal import CausalCountdown, model_for
from udi_countdown_sequence import digit_probabilities, image_cues
from udi_train_digit_reader import features_from_pixels


END_MESSAGE = "倒计时已结束。"
END_PREFIX = "countdown_end:fixed_01:"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="New JSONL recording observations and speech decisions.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lamp", nargs=4, type=int)
    mode.add_argument("--auto-lamp", action="store_true")
    parser.add_argument("--anchor", nargs=4, type=int, help="Static landmark rectangle for camera translation.")
    parser.add_argument("--timer", nargs=4, type=int)
    parser.add_argument("--seven-segment-slope", type=float, help="Use red LED segment recognition with this display slope.")
    parser.add_argument("--reference", type=Path, help="Optional reference image from the fixed camera.")
    parser.add_argument('--speak', action='store_true')
    parser.add_argument("--reminder-frequency", choices=REMINDER_FREQUENCIES,
                        help="Choose 5s, 10s/5s, or 20s/10s/5s reminders.")
    parser.add_argument("--remember-frequency", action="store_true",
                        help="Save the selected reminder frequency as the default.")
    args = parser.parse_args()
    if args.remember_frequency and not args.reminder_frequency:
        parser.error("--remember-frequency requires --reminder-frequency")
    prefs = Path(__file__).resolve().with_name("voice_preferences.json")
    frequency = args.reminder_frequency
    if frequency is None:
        try:
            frequency = json.loads(prefs.read_text(encoding="utf-8"))["reminder_frequency"]
            if frequency not in REMINDER_FREQUENCIES:
                raise ValueError("Unexpected frequency")
        except FileNotFoundError:
            frequency = DEFAULT_FREQUENCY
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Cannot load {prefs.name}: {exc}")
    if args.auto_lamp and any((args.anchor, args.timer, args.reference, args.seven_segment_slope is not None)):
        parser.error("--auto-lamp uses the calibrated lamp and timer geometry")
    if args.seven_segment_slope is not None and not args.timer:
        parser.error("--seven-segment-slope requires --timer")
    cap = cv2.VideoCapture(str(args.video))
    try:
        ok, first = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not ok or not np.isfinite(fps) or fps <= 0:
            parser.error("Cannot decode a frame and determine the rate.")
        reference = cv2.imread(str(args.reference)) if args.reference else first
        if reference is None or reference.shape != first.shape:
            parser.error("Reference must match the decoded video dimensions.")
        guard = LampVisibility(reference, args.lamp) if args.lamp else None
        if args.timer:
            left, top, right, bottom = args.timer
            height, width = first.shape[:2]
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                parser.error("Timer rectangle is outside the frame.")
        if args.timer and args.seven_segment_slope is None:
            torch.set_num_threads(2)
            model, _ = model_for(Path(__file__).resolve().parent.parent / "udi_digit_reader.pt")

        screen_contrast = (cv2.cvtColor(reference[top:bottom, left:right], cv2.COLOR_BGR2GRAY).std()
                           if args.seven_segment_slope is not None else None)
        registration = VideoRegistration(reference, args.anchor) if args.anchor else None
        locator = SignalLocator(Path(__file__).resolve().parent) if args.auto_lamp else None
        if locator:
            cv2.setNumThreads(2)
            green_track = GreenLampTrack()
        use_led = locator is not None or args.seven_segment_slope is not None

        with args.output.open("x", encoding="utf-8") as sink:
            def emit(record):
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")

            def speech(now, action, event, **details):
                emit({"kind": "speech", "timestamp_ms": round((now - origin) * 1000), "action": action,
                      "event_id": event.event_id, **details})

            root = Path(__file__).resolve().parent
            audio = (load_audio(root / "audio_vision", LAMP_MESSAGES)
                     | load_audio(root / "audio_countdown", COUNTDOWN_MESSAGES)) if args.speak else None
            if args.speak and use_led:
                audio.update(load_audio(root / "audio_countdown", {"end": END_MESSAGE}))
            scheduler = SpeechScheduler(WindowsPlayback(audio) if args.speak else SilentPlayback(), speech)
            origin = monotonic() if args.speak else 0
            signal = CrosswalkSpeech(scheduler, "fixed_01")
            countdown = CountdownSpeech(scheduler, "fixed_01", priority=0 if use_led else 1,
                                        frequency=frequency)
            timer_reader = CausalCountdown()
            index = 0
            frame = first
            last_time = -1
            previous_state = None
            last_lit = -float("inf")
            last_segment = None
            last_segment_time = -float("inf")
            blank_since = None
            end_announced = False
            end_count = 0
            loss_since = None
            while ok:
                decoded = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                now = decoded if decoded > last_time else max(index / fps, last_time + 1 / fps)
                aligned = registration.align(frame) if registration else frame
                lamp_box = None
                timer_box = None
                timer_patch = None
                slope = args.seven_segment_slope
                if locator:
                    match = locator.locate(frame)
                    if match and match[1] == "walking_green":
                        if green_track.same_target(match[2]):
                            green_track.confirm(frame, match[2], now)
                        else:
                            # Prefer the current verified housing. Once it is
                            # lost, clear the target before confirming another.
                            match = green_track.follow(frame, now)
                    elif match or locator.conflicting_colors:
                        green_track.reset()
                    else:
                        match = green_track.follow(frame, now)
                    if match:
                        similarity, template, lamp_box = match
                        observed_state = ({"standing_red": "red", "walking_green": "green",
                                           "walking_green_tracked": "green", "white_walk": "walk_white"}.get(template)
                                          or LampVisibility(frame, lamp_box).inspect(frame, registered=True)[0])
                        timer_box = timer_box_for(template, lamp_box, frame.shape)
                        if timer_box:
                            x, y, right_x, bottom_y = timer_box
                            timer_patch = frame[y:bottom_y, x:right_x]
                            slope = .14
                    else:
                        aligned = None
                        observed_state, similarity = "no_target_signal", 0.0
                else:
                    observed_state, similarity = guard.inspect(aligned, registered=registration is not None)
                    if aligned is not None and slope is not None:
                        timer_patch = frame[top:bottom, left:right]
                state = observed_state
                segment_seconds = None
                display_blank = False
                if timer_patch is not None:
                    segment_seconds = read_display(timer_patch, slope)
                    gray_timer = cv2.cvtColor(timer_patch, cv2.COLOR_BGR2GRAY)
                    display_blank = (red_led_mask(timer_patch).mean() < .004
                                     and gray_timer.std() >= max(5, (screen_contrast or 0) * .2))
                if observed_state in ("red", "green"):
                    last_lit = now
                elif (registration or locator) and aligned is not None:
                    hold = 1.0 if timer_patch is not None and previous_state == "red" else 0.12
                    if now - last_lit <= hold and previous_state in ("red", "green"):
                        state = previous_state
                if args.speak:
                    sleep(max(0, origin + now - monotonic()))
                clock = origin + now
                seconds = None
                if state != previous_state:
                    timer_reader = CausalCountdown()
                    last_segment = None
                    blank_since = None
                previous_state = state
                if state == "no_target_signal":
                    timer_reader = CausalCountdown()
                    countdown.observe(None, clock, None if registration or locator else "unknown")
                    scheduler.cancel_prefix(END_PREFIX, clock)
                    signal.candidate, signal.count = None, 0
                    if locator and signal.state == "green":
                        if loss_since is None:
                            loss_since = now
                            scheduler.cancel_prefix(signal.prefix, clock)
                        if now-loss_since >= .18:
                            signal.change(state, clock)
                    else:
                        signal.change(state, clock)
                else:
                    loss_since = None
                    signal.observe(state, clock)
                    if use_led:
                        if segment_seconds is not None:
                            if last_segment is None or now - last_segment_time > 1.0 or last_segment - 1 <= segment_seconds <= last_segment:
                                seconds = segment_seconds
                                last_segment = segment_seconds
                                last_segment_time = now
                    elif args.timer:
                        pixels = cv2.cvtColor(aligned[top:bottom, left:right], cv2.COLOR_BGR2RGB)
                        hue, visible, dark = image_cues(pixels.astype(np.float32))
                        probs = digit_probabilities(model, features_from_pixels(pixels).unsqueeze(0))
                        seconds = timer_reader.update(now, probs[0][0], probs[1][0], hue, visible, dark)
                    countdown.observe(seconds, clock, state)
                    if seconds is not None or not display_blank:
                        blank_since = None
                        if seconds is not None and seconds > 1:
                            end_announced = False
                            scheduler.cancel_prefix(END_PREFIX, clock)
                    elif last_segment == 1 and not end_announced:
                        if blank_since is None:
                            blank_since = now
                        if now - blank_since >= .60 and observed_state == state:
                            end_announced = True
                            end_count += 1
                            key = f"{END_PREFIX}{end_count}:end"
                            scheduler.submit(SpeechEvent(key, key, 1, clock + 1, END_MESSAGE), clock)
                emit({"kind": "observation", "frame": index, "timestamp_ms": round(now * 1000),
                      "state": state, "observed_state": observed_state, "countdown_s": seconds, "lamp_box": lamp_box, "timer_box": timer_box, "similarity": round(similarity, 3)})
                scheduler.tick(clock)
                last_time = now
                ok, frame = cap.read()
                index += 1
            playback = scheduler.playback
            if args.speak:
                while scheduler.playing is not None and playback.busy(monotonic()):
                    sleep(0.05)
                scheduler.tick(monotonic())
    finally:
        cap.release()
    if args.remember_frequency:
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=prefs.parent, delete=False) as temporary:
            json.dump({"reminder_frequency": frequency}, temporary)
        Path(temporary.name).replace(prefs)
    print(f"Processed {index} frames ({frequency}): {args.output}")


if __name__ == "__main__":
    main()

