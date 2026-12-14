"""Causal countdown reader for timestamped crops."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

import udi_countdown_sequence as replay
import udi_train_digit_reader as digits


class CausalCountdown:
    """Use only evidence available at or before the current frame."""

    def __init__(self):
        periods = np.arange(0.94, 1.061, 0.01)
        offsets = np.arange(0, 1, 0.05)
        self.periods = periods[:, None, None]
        self.offsets = offsets[None, :, None]
        self.numbers = np.arange(100)[None, None, :]
        self.last_seen = None
        self.phase_color = None
        self.pending_color = None

    def start_phase(self, time, color):
        self.phase_start = time
        self.phase_color = color
        self.pending_color = None
        shape = (self.periods.size, self.offsets.size, self.numbers.size)
        self.scores = np.zeros(shape)
        self.last_anchor = np.full(shape, -1, dtype=np.int16)
        self.anchor_count = np.zeros(shape, dtype=np.int16)

    def update(self, time, left, right, hue, visible, dark_tens):
        if not visible:
            self.pending_color = None
            return None
        color = 2 if hue < -0.3 else 3 if hue < 0.27 else 1
        restart = self.last_seen is None or time - self.last_seen > 0.35
        self.last_seen = time
        if restart or self.phase_color is None:
            self.start_phase(time, color)
        elif color != self.phase_color:
            if self.pending_color != color:
                self.pending_color = color
                return None
            self.start_phase(time, color)
        else:
            self.pending_color = None

        left = left.copy()
        if dark_tens:
            left[0] = max(left[0], 0.75)

        tick = ((time - self.phase_start) / self.periods + self.offsets).astype(int)
        values = self.numbers - tick
        positions = np.maximum(values, 0)
        tens, units = positions // 10, positions % 10
        left_support, right_support = left[tens], right[units]
        emission = np.log(np.maximum(left_support, 0.02))
        emission += np.log(np.maximum(right_support, 0.02))
        self.scores += emission
        self.scores[values < 0] = -np.inf
        if not np.isfinite(self.scores).any():
            self.phase_color = None
            return None

        observed = (left_support >= 0.55) & (right_support >= 0.55) & (values >= 0)
        new_anchor = observed & (values != self.last_anchor)
        self.anchor_count[new_anchor] += 1
        self.last_anchor[new_anchor] = values[new_anchor]

        best = np.unravel_index(self.scores.argmax(), self.scores.shape)
        if self.anchor_count[best] < 2:
            return None
        plausible = self.scores >= self.scores[best] - 1.5
        reading = int(values[best])
        vote = (values[plausible] == reading).mean()
        directly_supported = observed[best] and right.argmax() == reading % 10
        if vote < 0.8 and not directly_supported:
            return None
        return reading


def model_for(weights):
    model = digits.DigitReader()
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint["threshold"]


def read_sequence(model, threshold, sequence, frame_ids, times, masks=None):
    reader = CausalCountdown()
    rows = []
    for frame, time in zip(frame_ids, times):
        start = perf_counter()
        with Image.open(sequence / f"{frame}.jpg") as source:
            pixels = np.array(source.convert("RGB"))
        if masks and frame in masks:
            side = masks[frame]
            split = pixels.shape[1] // 2
            selections = {"tens": slice(0, split), "units": slice(split, None), "full": slice(None)}
            pixels[:, selections[side]] = 0
        hue, visible, dark_tens = replay.image_cues(pixels.astype(np.float32))
        features = digits.features_from_pixels(pixels)
        left, right = (prob[0] for prob in replay.digit_probabilities(model, features.unsqueeze(0)))
        tens, units = int(left.argmax()), int(right.argmax())
        raw = 10 * tens + units if (
            tens != digits.UNKNOWN and units != digits.UNKNOWN
            and min(left.max(), right.max()) >= threshold
        ) else None
        reading = reader.update(time, left, right, hue, visible, dark_tens)
        elapsed = (perf_counter() - start) * 1000
        rows.append({
            "frame_id": frame, "timestamp_ms": round(time * 1000),
            "image_countdown_s": raw, "countdown_s": reading,
            "source": ("unknown" if reading is None else
                       "image_and_time" if raw == reading else "temporal"),
            "processing_ms": round(elapsed, 3),
        })
    return rows


def report(sequence, rows):
    truth = {int(frame): (int(color), int(seconds)) for frame, color, seconds in
             (line.split() for line in (sequence / "gt.txt").read_text().splitlines() if line.strip())}
    for field in ("image_countdown_s", "countdown_s"):
        correct = sum(row[field] == truth[row["frame_id"]][1] for row in rows)
        unknown = sum(row[field] is None for row in rows)
        print(f"{field}: {correct}/{len(rows)} correct, {len(rows) - correct - unknown} wrong, {unknown} null")

    delays = defaultdict(list)
    total = defaultdict(int)
    first = None
    phase_times = []
    phase_count = 0
    for row in rows:
        label = truth[row["frame_id"]]
        phase_changed = first is None or first[0] != label[0]
        if phase_changed:
            phase_started = row["timestamp_ms"]
            phase_read = False
            phase_count += 1
        if label != first:
            kind = "initial seconds value" if phase_changed else "seconds change"
            first = label
            started = row["timestamp_ms"]
            found = False
            total[kind] += 1
        if row["countdown_s"] == label[1]:
            if not phase_read:
                phase_times.append(row["timestamp_ms"] - phase_started)
                phase_read = True
            if not found:
                delays[kind].append(row["timestamp_ms"] - started)
                found = True
    for kind, count in total.items():
        samples = delays[kind]
        stats = f"median={np.median(samples):.0f} ms, max={max(samples)} ms" if samples else "no correct read"
        print(f"{kind}: {len(samples)}/{count} values read, {stats}")
    print(f"Time to first correct reading in each phase: {phase_times} ms ({len(phase_times)}/{phase_count})")
    processing = [row["processing_ms"] for row in rows]
    print(f"Frame processing: median={np.median(processing):.1f} ms, "
          f"p95={np.percentile(processing, 95):.1f} ms")


def verify(sequence, model, threshold, frames, times, rows):
    cutoff = len(rows) // 2
    prefix = read_sequence(model, threshold, sequence, frames[:cutoff], times[:cutoff])
    if any(a["countdown_s"] != b["countdown_s"] for a, b in zip(rows, prefix)):
        raise RuntimeError("Prefix check failed: later images changed earlier readings.")
    print(f"Prefix check: all {cutoff} readings unchanged")
    choices = [row["frame_id"] for row in rows if row["countdown_s"] is not None
               and row["countdown_s"] >= 10]
    if len(choices) < 9:
        raise ValueError("Need at least nine already-read two-digit frames for the blackout check.")
    for side in ("full", "tens", "units"):
        masks = {choices[index]: side for index in np.linspace(0, len(choices) - 1, 9, dtype=int)}
        blocked = read_sequence(model, threshold, sequence, frames, times, masks)
        passed = sum(row["countdown_s"] is None for row in blocked if row["frame_id"] in masks)
        print(f"{side} blackout: {passed}/{len(masks)} null")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Run prefix and blackout checks.")
    parser.add_argument("--jsonl", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, threshold = model_for(args.weights)
    frames, times = replay.read_frames(args.sequence)
    rows = read_sequence(model, threshold, args.sequence, frames, times)
    if args.evaluate:
        report(args.sequence, rows)
    if args.verify:
        verify(args.sequence, model, threshold, frames, times, rows)
    if args.jsonl:
        with args.jsonl.open("x", encoding="utf-8") as destination:
            for row in rows:
                destination.write(json.dumps(row) + "\n")
    if not (args.evaluate or args.verify or args.jsonl):
        for row in rows:
            print(json.dumps(row))


if __name__ == "__main__":
    main()
