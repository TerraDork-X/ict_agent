"""Calibrate flip disagreement on validation and report endpoint errors on test."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
from fusion import load_crosswalk
from train_spatial import extract
from train_improved import mirror_coordinates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, _ = load_crosswalk()
    report = {}
    with ZipFile(args.dataset) as archive:
        for split in ('validation', 'testing'):
            _, predictions, truth, sizes, _ = extract(model, archive, split)
            original, mirror = predictions[:, 0], mirror_coordinates(predictions[:, 1])
            scale = sizes[:, None, :]
            delta = (original - mirror).numpy().reshape(-1, 2, 2) * scale
            disagreement = np.linalg.norm(delta,axis=2).max(1) / np.linalg.norm(sizes,axis=1)
            delta = ((original + mirror)/2 - truth).numpy().reshape(-1, 2, 2) * scale
            error = np.linalg.norm(delta,axis=2).max(1)
            if split == 'validation':
                threshold = float(np.quantile(disagreement,.9))
                report['threshold_diagonal_fraction'] = threshold
            flagged = disagreement >= threshold
            report[split] = {name:{'images':int(mask.sum()),
                                   'over_100px':int((error[mask]>100).sum())}
                             for name,mask in [('flagged',flagged),('other',~flagged)]}
    Path(__file__).with_name('disagreement_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
