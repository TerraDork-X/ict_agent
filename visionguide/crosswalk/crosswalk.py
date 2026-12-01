import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn

from imvisible_predict import load_model, predict

PREFIX = 'ImVisible_PTL_876x657'
SCALE = np.array([4032, 3024, 4032, 3024], dtype=np.float32)


def rows(archive, split):
    with archive.open(f'{PREFIX}/{split}_file.csv') as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig')))


def photo(archive, row):
    return Image.open(io.BytesIO(archive.read(f'{PREFIX}/images/{row["file"]}'))).convert('RGB')


def target(row):
    return np.array([float(row[k]) for k in ('x1', 'y1', 'x2', 'y2')], dtype=np.float32) / SCALE


def overlay(image, truth, estimate, output):
    draw = ImageDraw.Draw(image)
    scale = np.array(image.size * 2)
    for name, points, color in [('GT', truth, '#43ff71'), ('PRED', estimate, '#ff4b45')]:
        coords = np.clip(np.asarray(points) * scale, 0, scale - 1).round().astype(int).tolist()
        draw.line(coords, fill='#111111', width=9)
        draw.line(coords, fill=color, width=5)
        for x, y in zip(coords[::2], coords[1::2]):
            draw.ellipse((x-6,y-6,x+6,y+6), fill=color, outline='black')
    draw.rectangle((10,10,240,45), fill='#222222')
    draw.text((20,20), 'GT: green     PRED: red', fill='white')
    image.save(output)


def preview(archive, output):
    row = rows(archive, 'testing')[0]
    image = photo(archive, row)
    sample = output / 'alignment-input.jpg'
    image.save(sample, quality=98)
    _, _, points = predict(load_model(), sample)
    scale = np.array(image.size * 2)
    overlay(image, target(row), np.array(points) / scale, output / 'alignment-overlay.png')
    print(row['file'], 'size=', image.size, 'GT=', (target(row)*scale).round(1), 'prediction=', points)


def encode(archive, split, model, device, batch_size=8):
    samples = rows(archive, split)
    features, labels, sizes = [], [], []
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            images = [photo(archive, row) for row in samples[start:start + batch_size]]
            sizes.extend(im.size for im in images)
            x = np.stack([np.asarray(im.resize((768, 576), Image.Resampling.BILINEAR),
                                     dtype=np.float32) for im in images])
            batch = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)
            features.append(model.features(batch).mean((2, 3)).cpu())
            labels.extend(target(row) for row in samples[start:start + batch_size])
            if (start // batch_size) % 25 == 0:
                print(f'{split}: {min(start+len(images),len(samples))}/{len(samples)}', flush=True)
    return torch.cat(features), torch.tensor(np.asarray(labels)), np.asarray(sizes), samples


def measure(predicted, truth, sizes):
    p, t = predicted.numpy().reshape(-1,2,2), truth.numpy().reshape(-1,2,2)
    error = np.linalg.norm((p-t)*sizes[:,None,:],axis=2)
    p_vector, t_vector = (p[:,1]-p[:,0])*sizes, (t[:,1]-t[:,0])*sizes
    norm = np.linalg.norm(p_vector,axis=1)*np.linalg.norm(t_vector,axis=1)
    mask = norm > 1e-8
    cosine = np.sum(p_vector*t_vector,axis=1)[mask]/norm[mask]
    angle = np.degrees(np.arccos(np.clip(cosine,-1,1)))
    return {'images':len(p), 'mean_endpoint_px':float(error.mean()),
            'start_mean_px':float(error[:,0].mean()), 'end_mean_px':float(error[:,1].mean()),
            'mean_angle_deg':float(angle.mean()) if len(angle) else None,
            'angle_images':int(mask.sum())}


def predictions(head, data):
    with torch.no_grad():
        return head.eval()(data[0])


def experiment(archive, output):
    import copy
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print('Feature extraction device:', device, flush=True)
    model = load_model().to(device)
    base = model.regression_direction.cpu()
    test = encode(archive,'testing',model,device)
    baseline = measure(predictions(base,test), test[1],test[2])
    (output/'baseline.json').write_text(json.dumps(baseline,indent=2)+'\n')
    print('Full baseline:',baseline,flush=True)
    train = encode(archive,'training',model,device)
    validation = encode(archive,'validation',model,device)
    # Official splits are checked before updating any parameters.
    names = [{row['file'] for row in split[3]} for split in (train,validation,test)]
    assert not names[0]&names[1] and not names[0]&names[2] and not names[1]&names[2]
    baseline_val = measure(predictions(base,validation), validation[1],validation[2])
    runs = []
    best_head, chosen = copy.deepcopy(base), 'pretrained'
    best_val = baseline_val['mean_endpoint_px']
    for seed, lr in [(11,1e-4),(22,3e-4),(33,1e-3)]:
        torch.manual_seed(seed)
        head = copy.deepcopy(base).eval()
        optimizer = torch.optim.AdamW(head.parameters(),lr=lr)
        epochs = []
        best = float('inf')
        for epoch in range(1,9):
            for idx in torch.randperm(len(train[0])).split(64):
                loss = nn.functional.smooth_l1_loss(head(train[0][idx]),train[1][idx],beta=.05)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            val = measure(predictions(head,validation),validation[1],validation[2])
            score = val['mean_endpoint_px']
            epochs.append({'epoch':epoch,**val})
            if score < best:
                best, best_epoch, candidate = score, epoch, copy.deepcopy(head)
            print(f'seed={seed} lr={lr} epoch={epoch} validation endpoint={score:.2f}px',flush=True)
        runs.append({'seed':seed,'learning_rate':lr,'best_epoch':best_epoch,'epochs':epochs})
        if best < best_val:
            best_head, best_val, chosen = candidate,best,{'seed':seed,'lr':lr,'epoch':best_epoch}
    predicted = predictions(best_head,test)
    selected = measure(predicted,test[1],test[2])
    torch.save(best_head.state_dict(),output/'selected_head.pt')
    metadata = {'feature_device':device, 'baseline_validation':baseline_val,'baseline_test':baseline,
                'runs':runs,'selected':chosen,'selected_test':selected}
    (output/'metrics.json').write_text(json.dumps(metadata,indent=2)+'\n')
    with (output/'test_endpoints.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['image','block','pred_x1','pred_y1','pred_x2','pred_y2','gt_x1','gt_y1','gt_x2','gt_y2'])
        for idx,row in enumerate(test[3]):
            scale = np.tile(test[2][idx],2)
            writer.writerow([row['file'],row['block'],*(predicted[idx].numpy()*scale).round(3),
                             *(test[1][idx].numpy()*scale).round(3)])
    for idx in (0,1,2):
        overlay(photo(archive,test[3][idx]),test[1][idx],predicted[idx],output/f'selected-overlay-{idx}.png')
    print('Selected',chosen,selected,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--image', type=Path, help='Predict endpoints on an entire image')
    parser.add_argument('--improved', action='store_true', help='Use the validated ensemble and flip averaging')
    parser.add_argument('--head', type=Path, help='Use a fine-tuned endpoint head in single-image mode')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.image is not None:
        if args.dataset is not None or args.preview or args.output is not None:
            parser.error('--image is a separate mode')
        if args.improved:
            if args.head is not None:
                parser.error('--improved and --head are mutually exclusive')
            import cv2
            from fusion import load_crosswalk, locate
            frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
            if frame is None:
                parser.error('cannot read image')
            model, weight = load_crosswalk()
            print(json.dumps({'endpoints_px': locate(model, frame, weight)}))
            return
        model = load_model()
        if args.head is not None:
            state = torch.load(args.head, map_location='cpu', weights_only=True)
            model.regression_direction.load_state_dict(state)
        _, _, (x1, y1, x2, y2) = predict(model, args.image)
        print(json.dumps({'endpoints_px': [[x1, y1], [x2, y2]]}))
        return
    if args.dataset is None or args.output is None or args.head is not None or args.improved:
        parser.error('provide --dataset and --output, or --image with optional --head')
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.dataset) as archive:
        if args.preview:
            preview(archive, args.output)
        else:
            experiment(archive, args.output)


if __name__ == '__main__':
    main()
