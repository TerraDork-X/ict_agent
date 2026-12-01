"""Train endpoint heads on original and mirrored training images."""
import argparse
import copy
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch import nn

from crosswalk import load_model, photo, rows, target
from refine import stats

ROOT = Path(__file__).resolve().parent


def features(archive, split, model):
    samples = rows(archive, split)
    orig, mirrored, points, sizes = [], [], [], []
    with torch.no_grad():
        for start in range(0, len(samples), 8):
            group = samples[start:start + 8]
            images = [photo(archive, row) for row in group]
            sizes.extend(image.size for image in images)
            points.extend(target(row) for row in group)
            arrays = [np.array(image.resize((768, 576), Image.Resampling.BILINEAR),
                               dtype=np.float32) for image in images]
            batch = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()
            orig.append(model.features(batch).mean((2, 3)))
            mirrored.append(model.features(batch.flip(-1)).mean((2, 3)))
            if start % 400 == 0:
                print(f'{split} {start+len(group)}/{len(samples)}', flush=True)
    return torch.cat(orig), torch.cat(mirrored), torch.from_numpy(np.asarray(points)), np.asarray(sizes)


def mirror_coordinates(points):
    result = points.clone()
    result[:, ::2] = 1 - result[:, ::2]
    return result


def predict_head(head, data):
    with torch.no_grad():
        a = head(data[0])
        b = mirror_coordinates(head(data[1]))
    return (a + b) * .5


def distance(pred, data):
    return stats(pred, data[2], data[3])['mean_endpoint_px']


def train(head, train_data, validation, lr, beta, seed, objective):
    torch.manual_seed(seed)
    head = copy.deepcopy(head).eval()
    optim = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=.01)
    images = torch.cat(train_data[:2])
    labels = torch.cat((train_data[2], mirror_coordinates(train_data[2])))
    history = []
    best, best_epoch, best_head = float('inf'), 0, None
    for epoch in range(1, 25):
        for indexes in torch.randperm(len(images)).split(96):
            error = (head(images[indexes]) - labels[indexes]).reshape(-1, 2, 2)
            error = error * error.new_tensor([1., .75])
            if objective == 'endpoint':
                loss = (error.square().sum(dim=-1) + beta**2).sqrt().mean()
            else:
                loss = nn.functional.smooth_l1_loss(error, torch.zeros_like(error), beta=beta)
            optim.zero_grad()
            loss.backward()
            optim.step()
        score = distance(predict_head(head, validation), validation)
        history.append(score)
        if score < best - 1e-4:
            best, best_epoch, best_head = score, epoch, copy.deepcopy(head)
        if epoch - best_epoch >= 6:
            break
    return best_head, {'lr':lr,'beta':beta,'seed':seed,'objective':objective,'best_epoch':best_epoch,
                       'validation_px':best, 'validation_history_px':history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = load_model()
    original = copy.deepcopy(model.regression_direction)
    prior = copy.deepcopy(original)
    prior.load_state_dict(torch.load(ROOT/'selected_head.pt', map_location='cpu', weights_only=True))
    with ZipFile(args.dataset) as archive:
        tr = features(archive, 'training', model)
        va = features(archive, 'validation', model)
        previous = predict_head(prior, va)
        candidates = {'previous': prior}
        runs = []
        for seed, rate, beta, loss, init in [
            (41, .0001, .04, 'smooth', 'previous'), (42, .0003, .025, 'smooth', 'previous'),
            (43, .0007, .02, 'endpoint', 'previous'), (44, .0002, .015, 'endpoint', 'previous'),
            (45, .0005, .05, 'smooth', 'original'), (46, .0002, .03, 'endpoint', 'original'),
        ]:
            head, result = train(prior if init == 'previous' else original,tr,va,rate,beta,seed,loss)
            candidates[str(seed)] = head
            runs.append({'initialization':init,**result})
            print(seed, result['best_epoch'], result['validation_px'], flush=True)
        values = {key:predict_head(head,va) for key,head in candidates.items()}
        ordered = sorted(values,key=lambda key:distance(values[key],va))
        options = [[key] for key in values] + [ordered[:n] for n in (2,3,4)]
        selection = min(options,key=lambda keys:distance(torch.stack([values[k] for k in keys]).mean(0),va))
        print('Selected on validation', selection, flush=True)
        te = features(archive,'testing',model)
    test = torch.stack([predict_head(candidates[k],te) for k in selection]).mean(0)
    report = {'selection':selection, 'runs':runs, 'prior_validation':stats(previous,va[2],va[3]),
              'selected_validation':stats(torch.stack([values[k] for k in selection]).mean(0),va[2],va[3]),
              'prior_test':stats(predict_head(prior,te),te[2],te[3]),'selected_test':stats(test,te[2],te[3])}
    torch.save({'heads':[candidates[k].state_dict() for k in selection]},args.output/'improved_heads.pt')
    (args.output/'improved_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['selected_test'],flush=True)


if __name__ == '__main__':
    main()
