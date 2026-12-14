import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

import udi_train_digit_reader as reader


def augment(images, labels):
    images, labels = reader.augment(images, labels)
    count = len(images)

    # Simulate LED bloom separately from shifts and brightness augmentation.
    bloom = F.max_pool2d(images, 3, stride=1, padding=1)
    halo = F.avg_pool2d(bloom, 5, stride=1, padding=2)
    strength = torch.rand(count, 1, 1, 1) * 0.42
    strength[torch.rand(count) > 0.45] = 0
    images = (images + strength * (halo + bloom)).clamp(0, 1)

    # Keep true single-digit examples intact. A covered tens field in
    # a two-digit example is labeled unknown, not zero.
    hide_left = (labels[:, 0] > 0) & (torch.rand(count) < 0.12)
    images[hide_left, :, :, :24] = 0
    labels[hide_left, 0] = reader.UNKNOWN

    # Some unreadable units are dim or partially covered rather than black.
    hide_right = (labels[:, 1] != reader.UNKNOWN) & (torch.rand(count) < 0.08)
    images[hide_right, :, 5:30, 24:] *= 0.08
    labels[hide_right, 1] = reader.UNKNOWN
    return images, labels


def choose_threshold(result, targets):
    trials = []
    for threshold in (0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        correct, wrong, rejected = reader.summarize(result, targets, threshold)
        trials.append((correct - 3 * wrong, -wrong, -rejected, threshold))
    return max(trials)[3]


def evaluate(model, threshold, name, images, targets):
    result = reader.predictions(model, images)
    reader.report(name, result, targets, threshold)
    # Use genuine two-digit examples, including examples whose tens will be hidden.
    chosen = images[targets[:, 0] != 0][:20]
    for side, region in (("left", slice(0, 24)), ("right", slice(24, 48))):
        covered = chosen.clone()
        covered[:, :, :, region] = 0
        _, scores, unknown = reader.predictions(model, covered)
        rejected = (unknown | (scores < threshold)).sum().item()
        print(f"  {side} fully masked: {rejected}/{len(chosen)} rejected", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.candidate.exists():
        parser.error(f"Candidate weights already exist: {args.candidate}")

    torch.set_num_threads(2)
    torch.manual_seed(42)
    validation = reader.load_sequences(args.root, ("10",))
    training_names = tuple(name for name in reader.TRAIN if name != "09")
    training = reader.load_sequences(args.root, training_names)
    candidate = reader.DigitReader()
    reader.train(candidate, training, validation, augment_batch=augment)
    threshold = choose_threshold(reader.predictions(candidate, validation[0]), validation[1])
    print(f"Candidate threshold from sequence 10: {threshold}", flush=True)
    reader.report("Candidate validation 10", reader.predictions(candidate, validation[0]),
                  validation[1], threshold)

    baseline = reader.DigitReader()
    old = torch.load(args.baseline, map_location="cpu", weights_only=True)
    baseline.load_state_dict(old["model"])
    for name in ("02", "08", "09"):
        images, targets = reader.load_sequences(args.root, (name,))
        if name != "09":
            evaluate(baseline, old["threshold"], f"Original {name}", images, targets)
        evaluate(candidate, threshold, f"Candidate {name}", images, targets)
    with args.candidate.open("xb") as output:
        torch.save({"model": candidate.state_dict(), "threshold": threshold}, output)
    print(f"Saved candidate: {args.candidate}", flush=True)


if __name__ == "__main__":
    main()
