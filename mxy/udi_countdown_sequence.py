"""Read a timestamped UDI-CTTL crop sequence using digit evidence and elapsed time."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import udi_train_digit_reader as digits


def read_frames(sequence):
    records = [line.split() for line in (sequence / "timestamp.txt").read_text().splitlines()
               if line.strip()]
    frame_ids = [int(frame) for frame, _ in records]
    times = np.array([float(seconds) for _, seconds in records])
    if len(times) == 0 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Timestamps must be finite and strictly increasing.")
    return frame_ids, times - times[0]


def image_cues(pixels):
    red, green, _ = pixels.transpose(2, 0, 1)
    brightness = pixels.max(axis=2)
    chroma = brightness - pixels.min(axis=2)
    weight = chroma * (brightness / 255) ** 2
    bright_color = weight >= np.percentile(weight, 85)
    hue = np.median(((red - green) / np.maximum(chroma, 1))[bright_color])
    left, right = np.split(brightness, [brightness.shape[1] // 2], axis=1)
    left_value, right_value = np.percentile(left, 90), np.percentile(right, 90)
    left_chroma, right_chroma = np.split(chroma, [chroma.shape[1] // 2], axis=1)
    right_color = np.percentile(right_chroma, 90)
    visible = left_value > 15 and right_value > 35 and right_color > 18
    dark_tens = left_value < 0.75 * right_value and np.percentile(left_chroma, 90) < 0.75 * right_color
    return hue, visible, dark_tens


def read_images(sequence, frame_ids, masks):
    features, cues = [], []
    for frame in frame_ids:
        with Image.open(sequence / f"{frame}.jpg") as source:
            pixels = np.array(source.convert("RGB"))
        if frame in masks:
            pixels[:, masks[frame]] = 0
        cues.append(image_cues(pixels.astype(np.float32)))
        features.append(digits.features_from_pixels(pixels))
    return torch.stack(features), np.asarray(cues)


@torch.inference_mode()
def digit_probabilities(model, images):
    model.eval()
    left, right = zip(*(model(batch) for batch in images.split(64)))
    return tuple(torch.cat(logits).softmax(dim=1).numpy() for logits in (left, right))


def phase_slices(times, hue, visible):
    signal = np.where(hue < -0.3, 2, np.where(hue < 0.27, 3, 1))
    # Keep brief masked frames from causing a fictitious color transition.
    good = np.flatnonzero(visible)
    if len(good) == 0:
        return
    nearest = np.minimum(np.searchsorted(good, np.arange(len(times))), len(good) - 1)
    previous = np.maximum(nearest - 1, 0)
    nearest = np.where(abs(good[previous] - np.arange(len(times)))
                       < abs(good[nearest] - np.arange(len(times))), previous, nearest)
    signal = np.where(visible, signal, signal[good[nearest]])
    padded = np.pad(signal, (1, 1), mode="edge")
    stable = np.median(np.lib.stride_tricks.sliding_window_view(padded, 3), axis=1)
    boundaries = np.flatnonzero((stable[1:] != stable[:-1]) | (np.diff(times) > 0.35)) + 1
    for start, end in zip(np.r_[0, boundaries], np.r_[boundaries, len(times)]):
        yield slice(start, end)


def fit_phase(times, left, right, visible, dark_tens):
    duration = times[-1] - times[0]
    if visible.sum() < 12 or not 1.1 <= duration < 106:
        return None

    # A visually dark tens field supports a single-digit hypothesis, but
    # the output will still have to agree with other readings in this phase.
    left = left.copy()
    left[dark_tens, 0] = np.maximum(left[dark_tens, 0], 0.75)
    numbers = np.arange(100)
    likelihood = np.log(np.maximum(left[:, numbers // 10], 0.02))
    likelihood += np.log(np.maximum(right[:, numbers % 10], 0.02))
    likelihood[~visible] = 0

    elapsed = (times - times[0])[None, None, :]
    periods = np.arange(0.94, 1.061, 0.01)
    offsets = np.arange(0, 1, 0.05)
    ticks = (elapsed / periods[:, None, None] + offsets[None, :, None]).astype(int)
    scores = np.full((len(periods), len(offsets), len(numbers)), -np.inf)
    frame_indices = np.arange(len(times))
    for period_index, phase_ticks in enumerate(ticks):
        paths = numbers[None, :, None] - phase_ticks[:, None, :]
        valid = paths[:, :, -1] >= 0
        scores[period_index][valid] = likelihood[frame_indices, paths[valid]].sum(axis=1)
    best = np.unravel_index(scores.argmax(), scores.shape)
    if not np.isfinite(scores[best]):
        return None
    value = best[2] - ticks[best[:2]]
    alternatives = np.argwhere(scores >= scores[best] - 1.5)
    votes = np.zeros(len(times), dtype=int)
    for period_index, offset_index, start_number in alternatives:
        votes += start_number - ticks[period_index, offset_index] == value
    agreed = votes >= 0.8 * len(alternatives)

    frame = np.arange(len(times))
    visual_match = (
        (left[frame, value // 10] >= 0.55)
        & (right[frame, value % 10] >= 0.55)
        & visible
    )
    # Require agreement with at least two distinct, actually seen values.
    if len(np.unique(value[visual_match])) < 2:
        return None
    agrees_with_image = visual_match & (right.argmax(axis=1) == value % 10)
    return value, visible & (agreed | agrees_with_image)


def sequence_readings(times, left, right, cues):
    hue, visible, dark_tens = cues.T
    visible, dark_tens = visible.astype(bool), dark_tens.astype(bool)
    tens, units = left.argmax(axis=1), right.argmax(axis=1)
    raw = 10 * tens + units
    raw[(tens == digits.UNKNOWN) | (units == digits.UNKNOWN)] = -1
    output = np.full(len(times), -1)
    for phase in phase_slices(times, hue, visible):
        fitted = fit_phase(times[phase], left[phase], right[phase], visible[phase], dark_tens[phase])
        if fitted is not None:
            value, accepted = fitted
            output[phase] = np.where(accepted, value, -1)
    return raw, output


def evaluate(sequence, frame_ids, raw, readings):
    with (sequence / "gt.txt").open(encoding="utf-8-sig") as source:
        truth = {int(frame): int(seconds) for frame, _, seconds in
                 (line.split() for line in source if line.strip())}
    expected = np.array([truth[frame] for frame in frame_ids])
    for label, values in (("Image model", raw), ("Timed sequence", readings)):
        known = values >= 0
        correct = (values == expected) & known
        print(f"{label}: {correct.sum()}/{len(expected)} correct, "
              f"{(known & ~correct).sum()} wrong, {(~known).sum()} null")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--evaluate", action="store_true", help="Compare readings with gt.txt.")
    parser.add_argument("--jsonl", type=Path, help="Save a per-frame record for downstream use.")
    parser.add_argument("--stress", action="store_true", help="Check synthetic blackout handling.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    frames, times = read_frames(args.sequence)
    model = digits.DigitReader()
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    images, cues = read_images(args.sequence, frames, {})
    left, right = digit_probabilities(model, images)
    raw, readings = sequence_readings(times, left, right, cues)
    raw[(left.max(axis=1) < checkpoint["threshold"])
        | (right.max(axis=1) < checkpoint["threshold"])] = -1

    if args.evaluate:
        evaluate(args.sequence, frames, raw, readings)
    if args.jsonl is not None:
        with args.jsonl.open("x", encoding="utf-8") as destination:
            for frame, time, image_value, timed_value in zip(frames, times, raw, readings):
                record = {
                    "frame_id": frame,
                    "timestamp_ms": round(time * 1000),
                    "image_countdown_s": int(image_value) if image_value >= 0 else None,
                    "countdown_s": int(timed_value) if timed_value >= 0 else None,
                    "source": ("unknown" if timed_value < 0 else
                               "image_and_time" if image_value == timed_value else "temporal"),
                }
                destination.write(json.dumps(record) + "\n")
    if args.stress:
        candidates = np.flatnonzero((raw >= 10) & (raw == readings))
        if candidates.size < 9:
            raise ValueError("Need at least 9 clearly read two-digit frames for the blackout test.")
        targets = candidates[np.linspace(0, len(candidates) - 1, 9, dtype=int)]
        for name, width_frac in (("full", (0, 1)), ("tens", (0, 0.5)), ("units", (0.5, 1))):
            masks = {}
            for index in targets:
                with Image.open(args.sequence / f"{frames[index]}.jpg") as source:
                    masks[frames[index]] = slice(*(int(source.width * fraction) for fraction in width_frac))
            blocked_images, blocked_cues = read_images(args.sequence, frames, masks)
            blocked_left, blocked_right = digit_probabilities(model, blocked_images)
            _, blocked = sequence_readings(times, blocked_left, blocked_right, blocked_cues)
            print(f"{name} blackout: {(blocked[targets] == -1).sum()}/{len(targets)} null")
    if not (args.evaluate or args.jsonl or args.stress):
        for frame, value in zip(frames, readings):
            print(f"{frame}\t{value if value >= 0 else 'null'}")


if __name__ == "__main__":
    main()
