"""Select an endpoint boundary prior on validation, then evaluate once on testing."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from crosswalk import rows, target
from endpoint_bounds import constrain_endpoints
from fusion import load_crosswalk
from refine import stats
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
        gt = np.stack([target(row)[2:] for row in rows(archive,'training')])
        report['train_near_boundary_fraction'] = float((np.minimum(gt,1-gt).min(1)<.002).mean())
        for split in ('validation','testing'):
            _,base,truth,sizes,blocked = extract(model,archive,split)
            raw = ((base[:,0]+mirror_coordinates(base[:,1]))/2).numpy()
            def assess(margin):
                pts = raw if margin is None else constrain_endpoints(raw,sizes,margin)
                return {name:stats(torch.from_numpy(pts[mask]),truth[mask],sizes[mask])
                        for name,mask in [('all',np.ones(len(raw),bool)),('blocked',blocked),('other',~blocked)]}
            original = assess(None)
            if split == 'validation':
                best, chosen = original,None
                trials = {}
                for m in (0,.02,.05,.10,.20):
                    score = assess(m)
                    trials[m] = {k:v['mean_endpoint_px'] for k,v in score.items()}
                    if (trials[m]['all']<=original['all']['mean_endpoint_px'] and
                            trials[m]['blocked'] < best['blocked']['mean_endpoint_px']):
                        best,chosen=score,m
                report.update(margin=chosen,validation_trials=trials)
                print('Selected on validation:',chosen,trials,flush=True)
            report[split] = dict(previous=original,selected=assess(chosen))
    Path(__file__).with_name('bounds_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v['mean_endpoint_px'] for k,v in report['testing']['selected'].items()})


if __name__=='__main__':
    main()
