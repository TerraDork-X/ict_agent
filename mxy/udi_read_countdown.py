import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def digit_images(source):
    if isinstance(source, Path):
        with Image.open(source) as image:
            return digit_images(image)
    rgb = np.asarray(source.convert("RGB"), dtype=np.float32)
    # Subtract the darkest channel to emphasize colored LEDs.
    signal = rgb.max(axis=2) - rgb.min(axis=2)
    peak = float(np.percentile(signal, 97))
    if peak < 25:
        return [None, None]

    digits = []
    for field in np.split(signal, [signal.shape[1] // 2], axis=1):
        ys, xs = np.where(field > max(24, peak * 0.42))
        if len(ys) < 4 or np.ptp(ys) < field.shape[0] * 0.34:
            digits.append(None)
            continue
        crop = field[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        glyph = np.uint8(np.clip(crop / peak, 0, 1) * 255)
        h, w = glyph.shape
        scale = min(22 / w, 30 / h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        resized = Image.fromarray(glyph).resize(size, Image.Resampling.BILINEAR)
        canvas = Image.new("L", (26, 34))
        canvas.paste(resized, ((26 - size[0]) // 2, (34 - size[1]) // 2))
        digits.append(np.asarray(canvas, dtype=np.float32) / 255)
    return digits


def build_templates(sequence, rows):
    templates, labels = [], []
    for frame, color, seconds in rows:
        if color != 1 or seconds in (10, 11, 12):
            continue
        fields = digit_images(sequence / f"{frame}.jpg")
        expected = (None if seconds < 10 else seconds // 10, seconds % 10)
        if any((glyph is None) != (digit is None) for glyph, digit in zip(fields, expected)):
            continue
        for glyph, digit in zip(fields, expected):
            if digit is not None:
                templates.append(glyph)
                labels.append(digit)
    return np.stack(templates), np.asarray(labels)


def read_seconds(path, templates, labels):
    left, right = digit_images(path)
    if right is None:
        return None
    value = 0
    for glyph in (left, right):
        if glyph is None:
            continue
        distances = np.mean((templates - glyph) ** 2, axis=(1, 2))
        best = int(distances.argmin())
        if distances[best] > 0.12:
            return None
        value = 10 * value + int(labels[best])
    return value


def evaluate(sequence, templates, labels):
    correct = rejected = wrong = 0
    for frame, _, target in read_rows(sequence):
        reading = read_seconds(sequence / f"{frame}.jpg", templates, labels)
        if reading is None:
            rejected += 1
        elif reading == target:
            correct += 1
        else:
            wrong += 1
    total = correct + rejected + wrong
    print(f"Sequence {sequence.name}: {correct}/{total} exact, "
          f"{wrong} wrong numbers, {rejected} unreadable")


def test_obstructions(sequence, templates, labels):
    print("Synthetic failures (null = rejected):")
    rejected = total = 0
    for frame in (22479, 22489, 22498):
        with Image.open(sequence / f"{frame}.jpg") as source:
            pixels = np.array(source.convert("RGB"))
        height, width = pixels.shape[:2]
        for title, region in (
            ("blank", np.s_[:, :]),
            ("left digit covered", np.s_[:, :width // 2]),
            ("right digit covered", np.s_[:, width // 2:]),
            ("right digit partly covered", np.s_[height // 3:height // 2, width // 2:]),
        ):
            obscured = pixels.copy()
            obscured[region] = 0
            reading = read_seconds(Image.fromarray(obscured), templates, labels)
            result = "null" if reading is None else str(reading)
            print(f"{frame}.jpg | {title}: {result}")
            rejected += reading is None
            total += 1
    print(f"Synthetic crops rejected: {rejected}/{total}")


def read_rows(sequence):
    with (sequence / "gt.txt").open(encoding="utf-8-sig") as source:
        return [tuple(map(int, line.split())) for line in source if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Read UDI-CTTL countdown crops.")
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--evaluate", type=Path, nargs="+", default=[])
    parser.add_argument("--stress", action="store_true",
                        help="Test artificial obstructions on the three sequence 01 samples.")
    args = parser.parse_args()
    if args.stress and args.sequence.name != "01":
        parser.error("--stress uses the sample frame numbers in sequence 01.")
    if any(path.resolve() == args.sequence.resolve() for path in args.evaluate):
        parser.error("Use a different sequence for --evaluate.")
    rows = read_rows(args.sequence)
    templates, labels = build_templates(args.sequence, rows)
    print(f"Digit templates: {len(labels)}")
    sample_frames = (22479, 22489, 22498)
    for title, group in (
        ("Held-out red values 10 to 12", [r for r in rows if r[1] == 1 and r[2] in (10, 11, 12)]),
        ("Green phase", [r for r in rows if r[1] == 2]),
    ):
        correct = unreadable = 0
        for frame, _, truth in group:
            reading = read_seconds(args.sequence / f"{frame}.jpg", templates, labels)
            correct += reading == truth
            unreadable += reading is None
            if frame in sample_frames:
                print(f"{frame}.jpg: predicted {reading}, GT {truth}")
        print(f"{title}: {correct}/{len(group)} correct, {unreadable} unreadable")

    for sequence in args.evaluate:
        evaluate(sequence, templates, labels)
    if args.stress:
        test_obstructions(args.sequence, templates, labels)


if __name__ == "__main__":
    main()
