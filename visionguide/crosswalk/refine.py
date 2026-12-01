"""Validate horizontal-flip prediction averaging, then evaluate the selected setting."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from crosswalk import load_model, measure, photo, rows, target


def run(archive, split, model):
    labels, sizes, outputs, flipped = [], [], [], []
    samples = rows(archive, split)
    with torch.inference_mode():
        for start in range(0, len(samples), 8):
            chunk = samples[start:start+8]
            images = [photo(archive, row) for row in chunk]
            sizes.extend(im.size for im in images)
            labels.extend(target(row) for row in chunk)
            data = np.stack([np.asarray(im.resize((768,576), Image.Resampling.BILINEAR),
                                        dtype=np.float32) for im in images])
            batch = torch.from_numpy(data).permute(0,3,1,2).contiguous()
            outputs.append(model(batch)[1])
            mirror = model(batch.flip(-1))[1]
            mirror[:,::2] = 1 - mirror[:,::2]
            flipped.append(mirror)
    raw, flip = torch.cat(outputs), torch.cat(flipped)
    return raw, flip, torch.tensor(np.asarray(labels)), np.asarray(sizes)


def stats(p, truth, size):
    result = measure(p, truth, size)
    errors = np.linalg.norm(((p-truth).numpy()*np.tile(size, (1,2))).reshape(-1,2,2),axis=2)
    result['both_endpoints_within_50px'] = float((errors.max(axis=1) <= 50).mean())
    result['both_endpoints_within_100px'] = float((errors.max(axis=1) <= 100).mean())
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    archive_path = parser.parse_args().dataset
    root = Path(__file__).resolve().parent
    torch.set_num_threads(4)
    model = load_model()
    model.regression_direction.load_state_dict(torch.load(root/'selected_head.pt',weights_only=True))
    with ZipFile(archive_path) as archive:
        raw, flip, truth, size = run(archive,'validation',model)
        weights = (0, .25, .5)
        validation = {weight:stats(raw.lerp(flip,weight),truth,size) for weight in weights}
        chosen = min(weights,key=lambda weight:validation[weight]['mean_endpoint_px'])
        print('Validation and selected flip weight', validation, chosen, flush=True)
        raw, flip, truth, size = run(archive,'testing',model)
    report = {'validation':validation,'flip_weight':chosen,
              'test_unmodified':stats(raw,truth,size),'test_selected':stats(raw.lerp(flip,chosen),truth,size)}
    (root/'refinement.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__ == '__main__':
    main()
