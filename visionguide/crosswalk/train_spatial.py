"""Fit regularized spatial residuals, comparing visibility groups on validation."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from crosswalk import rows, photo, target
from fusion import load_crosswalk
from refine import stats
from spatial import corrected_endpoints, spatial_features
from train_improved import mirror_coordinates


@torch.inference_mode()
def extract(model, archive, split):
    samples = rows(archive, split)
    grids, base, sizes = [], [], []
    for i in range(0, len(samples), 6):
        images = [photo(archive, r) for r in samples[i:i+6]]
        sizes.extend(im.size for im in images)
        batch = torch.from_numpy(np.stack([np.asarray(im.resize((768,576), Image.Resampling.BILINEAR),
                                                  dtype=np.float32) for im in images])).permute(0,3,1,2)
        maps = model.features(torch.cat([batch, batch.flip(-1)]))
        grids.append(torch.stack(spatial_features(maps).chunk(2), dim=1))
        base.append(torch.stack(corrected_endpoints(model, maps).chunk(2), dim=1))
        if i % 600 == 0:
            print(split, i, '/', len(samples), flush=True)
    return (torch.cat(grids), torch.cat(base), torch.tensor(np.stack([target(r) for r in samples])),
            np.array(sizes), np.array([r['block']=='blocked' for r in samples]))


def evaluate(data, correction=None, endpoint_margin=None):
    grid, base, truth, sizes, blocked = data
    if correction:
        base = base + (grid-correction['mean']) @ correction['weight'] + correction['bias']
    p = (base[:,0] + mirror_coordinates(base[:,1])) / 2
    if endpoint_margin is not None:
        from endpoint_bounds import constrain_endpoints
        p = torch.from_numpy(constrain_endpoints(p.numpy(), sizes, endpoint_margin))
    return {k:stats(p[m], truth[m], sizes[m]) for k,m in
            [('all',np.ones(len(p),bool)),('blocked',blocked),('not_blocked',~blocked)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    model, _ = load_crosswalk(use_spatial=False)
    with ZipFile(args.dataset) as archive:
        x,base,y,_,blocked = extract(model,archive,'training')
        residual = (torch.stack((y,mirror_coordinates(y)),1)-base).flatten(0,1)
        x = x.flatten(0,1)
        val = extract(model,archive,'validation')
        previous = evaluate(val)
        best_score = previous['blocked']['mean_endpoint_px']
        best = None
        settings = None
        trials = []
        for emphasis in (1.,2.,4.):
            weights = torch.from_numpy(np.where(blocked,emphasis,1.)).float().repeat_interleave(2)
            weights /= weights.sum()
            mean = weights @ x
            bias = weights @ residual
            centered = x - mean
            weighted = centered.T * weights
            gram = weighted @ centered
            rhs = weighted @ (residual-bias)
            for strength in (.01,.1,1.):
                ridge = gram.diag().mean() * strength
                coefficient = torch.linalg.solve(gram + torch.eye(len(gram))*ridge, rhs)
                correction = dict(mean=mean,bias=bias,weight=coefficient)
                scores = evaluate(val,correction)
                metrics = {k:s['mean_endpoint_px'] for k,s in scores.items()}
                trials.append(dict(emphasis=emphasis,strength=strength,validation_px=metrics))
                if metrics['all'] <= previous['all']['mean_endpoint_px'] and metrics['blocked'] < best_score:
                    best, best_score, settings = correction, metrics['blocked'], trials[-1]
        print('Validation selection:',settings,flush=True)
        if best:
            torch.save(best,args.output/'correction.pt')
        test = extract(model,archive,'testing')
    report = dict(selection=settings,trials=trials,validation_previous=previous,
                  validation_selected=evaluate(val,best),test_previous=evaluate(test),test_selected=evaluate(test,best))
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:s['mean_endpoint_px'] for k,s in report['test_selected'].items()})


if __name__=='__main__':
    main()
