from pathlib import Path

from ultralytics import YOLO


def load_tactile_model() -> YOLO:
    weights = Path(__file__).resolve().parents[1] / "models" / "yolo11n_tactile.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    return YOLO(str(weights))
