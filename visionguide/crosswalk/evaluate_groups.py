"""Evaluate the selected crosswalk model on the original test visibility groups."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from fusion import load_crosswalk
from train_spatial import extract, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, flip = load_crosswalk()
    if not hasattr(model, 'fusion_heads') or flip != .5:
        raise ValueError('This evaluation requires the selected mirrored ensemble.')
    with ZipFile(args.dataset) as archive:
        data = extract(model, archive, 'testing')
    report = evaluate(data, endpoint_margin=getattr(model, "endpoint_margin", None))
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
