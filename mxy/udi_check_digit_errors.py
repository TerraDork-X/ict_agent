import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import udi_train_digit_reader as reader


def left_to_right(values):
    left, right = np.split(values, [values.shape[1] // 2], axis=1)
    return np.percentile(left, 90) / max(1, np.percentile(right, 90))


def intensity_ratios(sequence):
    ratios = []
    for line in (sequence / "gt.txt").read_text().splitlines():
        if not line.strip():
            continue
        frame = line.split()[0]
        with Image.open(sequence / f"{frame}.jpg") as source:
            pixels = np.asarray(source.convert("RGB"), dtype=np.float32)
        peak = pixels.max(axis=2)
        ratios.append((left_to_right(peak - pixels.min(axis=2)), left_to_right(peak)))
    return torch.tensor(ratios)


@torch.inference_mode()
def predict_digits(model, images):
    model.eval()
    pairs = [model(batch) for batch in images.split(64)]
    return [torch.cat(outputs).argmax(dim=1) for outputs in zip(*pairs)]


def report(digits, labels, ratios, threshold=0):
    left, right = digits
    blank = (ratios < threshold).all(dim=1)
    tens = torch.where(blank, 0, left)
    reject = (tens == reader.UNKNOWN) | (right == reader.UNKNOWN)
    exact = ~reject & (10 * tens + right == 10 * labels[:, 0] + labels[:, 1])
    return int(exact.sum()), int((~reject & ~exact).sum()), int(reject.sum())


def choose_threshold(model, validation, ratios):
    digits = predict_digits(model, validation[0])
    scores = []
    for threshold in (0, 0.35, 0.45, 0.55, 0.65, 0.75):
        correct, wrong, _ = report(digits, validation[1], ratios, threshold)
        scores.append((correct - 2 * wrong, correct, -threshold))
    return -max(scores)[2]


def evaluate(model, name, root, threshold):
    images, labels = reader.load_sequences(root, (name,))
    ratios = intensity_ratios(root / name)
    digits = predict_digits(model, images)
    print(f"{name} ({len(labels)} frames): base {report(digits, labels, ratios)}, "
          f"guard {report(digits, labels, ratios, threshold)}", flush=True)
    selection = (labels[:, 0] != 0).nonzero().flatten()[:10]
    blocked = images[selection].clone()
    blocked[:, :, :, :24] = 0
    dark = torch.zeros((len(selection), 2))
    blocked_digits = predict_digits(model, blocked)
    return report(blocked_digits, labels[selection], dark, 0), report(
        blocked_digits, labels[selection], dark, threshold
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--holdout-09", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    validation = reader.load_sequences(args.root, ("10",))
    model = reader.DigitReader()
    if args.holdout_09:
        training = reader.load_sequences(args.root, tuple(n for n in reader.TRAIN if n != "09"))
        reader.train(model, training, validation)
    else:
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
    threshold = choose_threshold(model, validation, intensity_ratios(args.root / "10"))
    print(f"Guard threshold from validation 10: {threshold}", flush=True)
    print("Tuple order: exact, wrong, rejected")
    for name in (("09",) if args.holdout_09 else ("10", "02", "08")):
        base, guard = evaluate(model, name, args.root, threshold)
        print(f"{name} synthetic left blackout: base {base}, guard {guard}", flush=True)


if __name__ == "__main__":
    main()
