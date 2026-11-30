"""Compare per-frame VisionGuide JSONL against human labels in a CSV."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def occupancy(record):
    detections = record["obstacle"]["detections"]
    relations = {item["occupancy"] for item in detections}
    for relation in ("possible_blockage", "possible_partial_occupation", "unknown",
                     "beside", "outside"):
        if relation in relations:
            return relation
    return "no_detection"


def per_class(matrix):
    expected_counts = Counter()
    predicted_counts = Counter()
    for (expected, predicted), count in matrix.items():
        expected_counts[expected] += count
        predicted_counts[predicted] += count
    result = {}
    for label in sorted(expected_counts.keys() | predicted_counts.keys()):
        actual = expected_counts[label]
        predicted = predicted_counts[label]
        matched = matrix[label, label]
        result[label] = {
            "true_positive": matched,
            "false_positive": predicted - matched,
            "false_negative": actual - matched,
            "precision": matched / predicted if predicted else None,
            "recall": matched / actual if actual else None,
        }
    return result


def evaluate(records, labels):
    matrices = {"tactile_state": Counter(), "occupancy": Counter()}
    seen = set()
    for label in labels:
        frame = int(label["frame"])
        if frame in seen or frame not in records:
            raise ValueError(f"Duplicate label or missing prediction for frame {frame}")
        seen.add(frame)
        record = records[frame]
        predicted = {"tactile_state": record["scene"]["tactile"]["tactile_state"],
                     "occupancy": occupancy(record)}
        for field, matrix in matrices.items():
            expected = label[field].strip()
            if expected:
                matrix[expected, predicted[field]] += 1
    if not any(matrices.values()):
        raise ValueError("No labeled fields to evaluate")
    return {
        field: {
            "labeled": sum(matrix.values()),
            "correct": sum(count for (expected, actual), count in matrix.items() if expected == actual),
            "per_class": per_class(matrix),
            "confusion": [{"expected": expected, "predicted": actual, "frames": count}
                          for (expected, actual), count in sorted(matrix.items())],
        }
        for field, matrix in matrices.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    try:
        records = {}
        with args.predictions.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                frame = row["frame"]
                if frame in records:
                    raise ValueError(f"Duplicate prediction for frame {frame}")
                records[frame] = row
        with args.labels.open(encoding="utf-8-sig", newline="") as stream:
            report = evaluate(records, csv.DictReader(stream))
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
