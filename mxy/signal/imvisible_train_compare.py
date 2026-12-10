"""Train a new ImVisible classification head and compare it on held-out images."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

import imvisible_predict as original


SIZE = (768, 576)
IMAGE_DIR = original.downloads / "PTL_Dataset_876x657" / "PTL_Dataset_876x657"
CLASSES = len(original.labels)
BATCH_SIZE = 8


def prepare(image, simulation, key):
    frame = image.convert("RGB")
    if simulation:
        # Keep every part of the scene while varying exposure and black bars.
        rng = np.random.default_rng(key)
        gamma = rng.uniform(1.35, 1.9)
        gain = rng.uniform(0.52, 0.82)
        lookup = [round(255 * gain * (value / 255) ** gamma) for value in range(256)]
        frame = frame.point(lookup * 3)
        fraction = rng.uniform(0.075, 0.18)
        border = round(frame.height * fraction / (1 - 2 * fraction))
        canvas = Image.new("RGB", (frame.width, frame.height + 2 * border))
        canvas.paste(frame, (0, border))
        frame = canvas
    return np.array(frame.resize(SIZE, Image.Resampling.BILINEAR), dtype=np.float32)


@torch.inference_mode()
def describe(backbone, pixels):
    images = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2)
    maps = backbone.features(images.contiguous(memory_format=torch.channels_last))
    means = maps.mean(dim=(2, 3))
    maxima = maps.amax(dim=(2, 3))
    logits = backbone.classifier_light[:-1](means)
    return torch.cat((means, maxima), dim=1), logits


def dataset(backbone, split, simulation):
    with (original.downloads / f"{split}_file.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    collected, old_logits, targets = [], [], []
    for start in range(0, len(rows), BATCH_SIZE):
        pixels = []
        for index, row in enumerate(rows[start:start + BATCH_SIZE], start):
            with Image.open(IMAGE_DIR / row["file"]) as image:
                pixels.append(prepare(image, simulation, index + 97))
            targets.append(int(row["mode"]))
        features, logits = describe(backbone, pixels)
        collected.append(features)
        old_logits.append(logits)
        end = start + len(pixels)
        if end % 512 == 0 or end == len(rows):
            print(f"{split} simulated={simulation}: {end}/{len(rows)}", flush=True)
    # torch.cat outside inference_mode creates ordinary tensors for head training.
    return torch.cat(collected), torch.cat(old_logits), torch.tensor(targets)


def head(width):
    return nn.Sequential(nn.Linear(width, 160), nn.LayerNorm(160), nn.ReLU(),
                         nn.Dropout(0.2), nn.Linear(160, CLASSES))


def evaluate(net, data, mean, scale, blend):
    embeddings, legacy, targets = data
    with torch.no_grad():
        net.eval()
        logits = net((embeddings - mean) / scale)
        return (legacy + blend * logits).argmax(dim=1), targets


def accuracy(prediction, targets):
    return float((prediction == targets).float().mean())


def fit(training, validation):
    embeddings = torch.cat([data[0] for data in training])
    targets = torch.cat([data[2] for data in training])
    mean = embeddings.mean(dim=0)
    scale = embeddings.std(dim=0).clamp(min=0.02)
    normalized = (embeddings - mean) / scale
    net = head(normalized.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    min_clean = accuracy(validation[0][1].argmax(dim=1), validation[0][2]) - 0.01
    best = None
    for epoch in range(24):
        net.train()
        for indices in torch.randperm(len(targets)).split(128):
            loss = nn.functional.cross_entropy(net(normalized[indices]), targets[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        for blend in (0.25, 0.5, 1.0, 2.0, 4.0):
            clean, dark = [accuracy(*evaluate(net, data, mean, scale, blend)) for data in validation]
            score = (clean >= min_clean, (clean + dark) / 2, clean)
            if best is None or score > best[0]:
                state = {name: value.detach().clone() for name, value in net.state_dict().items()}
                best = (score, epoch + 1, blend, state, clean, dark)
    _, epoch, blend, state, clean, dark = best
    net.load_state_dict(state)
    print(f"Selected using validation: epoch={epoch}, blend={blend}, "
          f"clean={clean:.2%}, simulated={dark:.2%}", flush=True)
    return net, mean, scale, blend


def show_results(name, net, data, mean, scale, blend):
    _, legacy, truth = data
    before = legacy.argmax(dim=1)
    after, _ = evaluate(net, data, mean, scale, blend)
    print(f"{name}: before={(before == truth).sum().item()}/{len(truth)} "
          f"({accuracy(before, truth):.2%}), after={(after == truth).sum().item()}/{len(truth)} "
          f"({accuracy(after, truth):.2%})")
    for class_id, label in enumerate(original.labels):
        selected = truth == class_id
        correct_before = ((before == truth) & selected).sum().item()
        correct_after = ((after == truth) & selected).sum().item()
        print(f"  {label}: {correct_before} -> {correct_after} / {selected.sum().item()}")
    print("  newly correct:", ((before != truth) & (after == truth)).sum().item())
    print("  newly wrong:", ((before == truth) & (after != truth)).sum().item(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--image", type=Path, help="Compare both models on one image.")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    backbone = original.load_model().to(memory_format=torch.channels_last)
    if args.image is not None:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        net = head(len(checkpoint["mean"]))
        net.load_state_dict(checkpoint["state"])
        net.eval()
        with Image.open(args.image) as image:
            features, legacy = describe(backbone, [prepare(image, False, 0)])
        with torch.no_grad():
            updated = legacy + checkpoint["blend"] * net((features - checkpoint["mean"]) / checkpoint["scale"])
        for name, logits in (("Before", legacy), ("After", updated)):
            probabilities = logits.softmax(dim=1)[0]
            result = int(probabilities.argmax())
            print(f"{name}: {original.labels[result]} ({probabilities[result].item():.3f})")
        return
    if args.checkpoint.exists():
        parser.error("A checkpoint already exists at that path.")

    training = [dataset(backbone, "training", mode) for mode in (False, True)]
    validation = [dataset(backbone, "validation", mode) for mode in (False, True)]
    net, mean, scale, blend = fit(training, validation)
    with args.checkpoint.open("xb") as destination:
        torch.save({"state": net.state_dict(), "mean": mean, "scale": scale, "blend": blend}, destination)
    for mode in (False, True):
        data = dataset(backbone, "testing", mode)
        show_results("Simulated low light with bars" if mode else "Original test images",
                     net, data, mean, scale, blend)


if __name__ == "__main__":
    main()
