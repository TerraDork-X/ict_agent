import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

downloads = Path(__file__).resolve().parent
model_dir = downloads / "ImVisible-master" / "ImVisible-master" / "Model"
sys.path.insert(0, str(model_dir))
from LYTNet import LYTNet

labels = ("red", "green", "countdown_green", "countdown_blank", "no_target_signal")


def load_model():
    model = LYTNet()
    for layer in model.modules():
        if isinstance(layer, torch.nn.Softmax):
            layer.dim = 1
    weights = torch.load(model_dir / "LytNetV1_weights", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.eval()


def predict(model, image_path, crop=None):
    with Image.open(image_path) as image:
        offset_x, offset_y = 0, 0
        if crop is not None:
            offset_x, offset_y, right, bottom = crop
            if not (0 <= offset_x < right <= image.width and 0 <= offset_y < bottom <= image.height):
                raise ValueError("Crop must be a nonempty rectangle inside the original image.")
            image = image.crop(crop)
        width, height = image.size
        resized = image.convert("RGB").resize((768, 576), Image.Resampling.BILINEAR)
        pixels = np.array(resized, dtype=np.float32)
        batch = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        scores, endpoints = model(batch)
    index = int(scores[0].argmax())
    x1, y1, x2, y2 = endpoints[0].tolist()
    return index, scores[0, index].item(), (x1 * width + offset_x, y1 * height + offset_y, x2 * width + offset_x, y2 * height + offset_y)


def evaluate_sample(model):
    dataset = "PTL_Dataset_876x657"
    images = downloads / dataset / dataset
    with (downloads / "testing_file.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    correct, total = 0, 0
    print(f"{'Image':22} {'CSV label':19} {'Prediction':19} {'Score':>6}  Match")
    for mode, label in enumerate(labels):
        samples = [
            row for row in rows
            if int(row["mode"]) == mode and row["block"] == "not_blocked"
        ][:2]
        for row in samples:
            index, score, _ = predict(model, images / row["file"])
            matches = index == mode
            correct += matches
            total += 1
            print(f"{row['file']:22} {label:19} {labels[index]:19} {score:6.3f}  "
                  f"{'yes' if matches else 'no'}")
    print(f"Sample correct: {correct}/{total}")


def evaluate_test(model):
    dataset = "PTL_Dataset_876x657"
    images = downloads / dataset / dataset
    with (downloads / "testing_file.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for count, row in enumerate(rows, start=1):
        index, _, _ = predict(model, images / row["file"])
        matrix[int(row["mode"]), index] += 1
        if count % 100 == 0:
            print(f"Processed {count}/{len(rows)}", flush=True)

    print("Confusion matrix: rows = CSV labels, columns = predictions")
    print(f"{'Class':22}" + "".join(f"{i:>6}" for i in range(len(labels))) + "    Recall")
    for i, label in enumerate(labels):
        total = matrix[i].sum()
        counts = "".join(f"{value:>6}" for value in matrix[i])
        print(f"{i} {label:20}{counts}    {matrix[i, i]}/{total}")
    print(f"Test correct: {matrix.trace()}/{matrix.sum()} ({matrix.trace() / matrix.sum():.2%})")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", type=Path)
    parser.add_argument("--sample", action="store_true", help="Check two test images per class.")
    parser.add_argument('--test', action='store_true', help='Evaluate the complete test split.')
    parser.add_argument('--crop', type=int, nargs=4, metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'))
    args = parser.parse_args()
    if args.crop is not None and args.image is None:
        parser.error("--crop requires an image path.")
    if sum((args.image is not None, args.sample, args.test)) != 1:
        parser.error("Provide an image path, --sample, or --test.")
    model = load_model()
    if args.test:
        torch.set_num_threads(2)
        evaluate_test(model)
        return
    if args.sample:
        evaluate_sample(model)
        return
    index, score, (x1, y1, x2, y2) = predict(model, args.image, args.crop)
    print(f"Image: {args.image.name}")
    print(f"Prediction: {labels[index]} (class {index}, score {score:.3f})")
    print(f"Crosswalk endpoints (image pixels): ({x1:.0f}, {y1:.0f}), ({x2:.0f}, {y2:.0f})")


if __name__ == "__main__":
    main()




