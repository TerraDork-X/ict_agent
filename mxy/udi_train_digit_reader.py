import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


TRAIN = ("01", "03", "04", "05", "06", "07", "09")
VALIDATION = "10"
TEST = ("02", "08")
UNKNOWN = 10


class DigitReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 40, 3, padding=1), nn.BatchNorm2d(40), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(40, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 3)), nn.Flatten(),
            nn.Linear(64 * 4 * 3, 96), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(96, 11),
        )

    def forward(self, frames):
        left, right = frames.split(24, dim=3)
        return self.features(torch.cat((left, right))).chunk(2)


def features(path):
    with Image.open(path) as source:
        return features_from_pixels(np.asarray(source.convert("RGB")))


def features_from_pixels(pixels):
    resized = Image.fromarray(pixels).resize((48, 36), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.float32)
    peak = rgb.max(axis=2)
    chroma = peak - rgb.min(axis=2)
    channels = np.stack((peak, chroma))
    baseline = np.percentile(channels, 12, axis=(1, 2), keepdims=True)
    contrast = np.percentile(channels, 97, axis=(1, 2), keepdims=True) - baseline
    return torch.from_numpy(np.clip((channels - baseline) / np.maximum(contrast, 35), 0, 1)
                            .astype(np.float32))


def load_sequences(root, sequences):
    images, targets = [], []
    for name in sequences:
        directory = root / name
        for line in (directory / "gt.txt").read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            frame, _, seconds = map(int, line.split())
            images.append(features(directory / f"{frame}.jpg"))
            targets.append(divmod(seconds, 10))
    return torch.stack(images), torch.tensor(targets)


def augment(images, targets):
    count = len(images)
    transform = torch.eye(2, 3).repeat(count, 1, 1)
    transform[:, :, :2] += torch.randn(count, 2, 2) * 0.09
    transform[:, :, 2] = torch.randn(count, 2) * 0.08
    grid = F.affine_grid(transform, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
    images = (images * (0.65 + torch.rand(count, 2, 1, 1) * 0.7)
              + torch.randn_like(images) * 0.04).clamp(0, 1)
    labels = targets.clone()
    # Include displays with the entire units field blanked.
    blank = torch.rand(count) < 0.09
    images[blank, :, :, 24:] = 0
    labels[blank, 1] = UNKNOWN
    return images, labels


@torch.inference_mode()
def predictions(model, images):
    model.eval()
    probabilities = [[], []]
    for batch in images.split(64):
        for group, logits in zip(probabilities, model(batch)):
            group.append(logits.softmax(dim=1))
    left, right = [torch.cat(group).max(dim=1) for group in probabilities]
    return left.indices * 10 + right.indices, torch.minimum(left.values, right.values), (
        (left.indices == UNKNOWN) | (right.indices == UNKNOWN)
    )


def summarize(result, targets, threshold):
    numbers, scores, unknown = result
    rejected = unknown | (scores < threshold)
    correct = ~rejected & (numbers == targets[:, 0] * 10 + targets[:, 1])
    return int(correct.sum()), int((~rejected & ~correct).sum()), int(rejected.sum())


def train(model, train_set, validation, augment_batch=augment):
    images, labels = train_set
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = (-1, None)
    for epoch in range(36):
        model.train()
        for indices in torch.randperm(len(images)).split(48):
            batch, targets = augment_batch(images[indices], labels[indices])
            left, right = model(batch)
            loss = F.cross_entropy(left, targets[:, 0]) + F.cross_entropy(right, targets[:, 1])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        result = predictions(model, validation[0])
        correct, _, _ = summarize(result, validation[1], 0)
        if correct > best[0]:
            best = (correct, {key: value.clone() for key, value in model.state_dict().items()})
        if (epoch + 1) % 6 == 0:
            print(f"Epoch {epoch + 1}: validation exact {correct}/{len(validation[1])}", flush=True)
    model.load_state_dict(best[1])


def report(name, result, targets, threshold):
    correct, wrong, rejected = summarize(result, targets, threshold)
    print(f"{name}: {correct}/{len(targets)} exact, {wrong} wrong, {rejected} rejected", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a two-digit countdown reader.")
    parser.add_argument("root", nargs="?", type=Path, help="UDI-CTTL 0_offset directory")
    parser.add_argument("--weights", type=Path, help="Save trained weights, or load them with --image.")
    parser.add_argument("--image", type=Path, help="Read a single countdown crop.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = DigitReader()
    if args.image is not None:
        if args.weights is None:
            parser.error("--image needs --weights.")
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        number, score, unknown = predictions(model, features(args.image).unsqueeze(0))
        print("null" if unknown.item() or score.item() < checkpoint["threshold"] else number.item())
        return
    if args.weights is not None and args.weights.exists():
        parser.error(f"Weights file already exists: {args.weights}")
    if args.root is None:
        parser.error("Provide the UDI-CTTL 0_offset directory for training.")
    training = load_sequences(args.root, TRAIN)
    validation = load_sequences(args.root, (VALIDATION,))
    train(model, training, validation)

    # Choose the threshold on validation alone, favoring fewer incorrect readouts
    # while keeping at least 80 percent of readable validation frames.
    validation_result = predictions(model, validation[0])
    options = []
    for threshold in (0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        _, wrong, rejected = summarize(validation_result, validation[1], threshold)
        if rejected <= 0.2 * len(validation[1]):
            options.append((wrong, rejected, threshold))
    if options:
        threshold = min(options)[2]
    else:
        threshold = 0.5
        print("Validation did not meet the coverage target at any candidate threshold.")
    print(f"Selected rejection threshold: {threshold:.2f}", flush=True)
    report(f"Validation {VALIDATION}", validation_result, validation[1], threshold)
    if args.weights is not None:
        with args.weights.open("xb") as output:
            torch.save({"model": model.state_dict(), "threshold": threshold}, output)
        print(f"Saved weights: {args.weights}", flush=True)
    for name in TEST:
        images, labels = load_sequences(args.root, (name,))
        result = predictions(model, images)
        report(f"Test {name} (native rejection only)", result, labels, 0)
        report(f"Test {name} (validation threshold)", result, labels, threshold)
        blank = images[:10].clone()
        blank[:, :, :, 24:] = 0
        scores = predictions(model, blank)
        print(f"Test {name} (units blanked): "
              f"{int((scores[2] | (scores[1] < threshold)).sum())}/{len(blank)} rejected")


if __name__ == "__main__":
    main()


