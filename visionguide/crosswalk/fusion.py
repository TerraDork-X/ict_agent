"""Run crosswalk geometry and VisionGuide directions 02/03 on the same frame."""
import argparse
import copy
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from crosswalk import load_model
from guidance import Guidance, export_speech
from spatial import corrected_endpoints
from endpoint_bounds import constrain_endpoints

ROOT = Path(__file__).resolve().parent


def locate_with_disagreement(model, frame, flip_weight):
    disagreement = None
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    resized = image.resize((768, 576), Image.Resampling.BILINEAR)
    batch = torch.from_numpy(np.array(resized, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        result = corrected_endpoints(model, model.features(batch))
        if flip_weight:
            mirror = corrected_endpoints(model, model.features(batch.flip(-1)))
            mirror[:, ::2] = 1 - mirror[:, ::2]
            height, width = frame.shape[:2]
            delta = (result - mirror)[0].reshape(2, 2).numpy() * [width, height]
            disagreement = float(np.linalg.norm(delta, axis=1).max() / math.hypot(width, height))
            result = result.lerp(mirror, flip_weight)
    height, width = frame.shape[:2]
    points = result.numpy()
    margin = getattr(model, 'endpoint_margin', None)
    if margin is not None:
        points = constrain_endpoints(points, np.array([[width, height]]), margin)
    return (points.reshape(2, 2) * [width, height]).tolist(), disagreement


def locate(model, frame, flip_weight):
    points, _ = locate_with_disagreement(model, frame, flip_weight)
    return points


def corridor(points, shape, far_ratio=.045, near_ratio=.18):
    """Estimate a perspective corridor around the line in image pixels."""
    height, width = shape[:2]
    endpoints = np.asarray(points, dtype=np.float32)
    if endpoints.shape != (2, 2) or not np.isfinite(endpoints).all():
        return None
    far, near = endpoints[np.argsort(endpoints[:, 1])]
    if near[1] - far[1] < .08 * height:
        return None
    if (far[1] < -.1 * height or near[1] > 1.15 * height
            or min(far[0], near[0]) < -.1 * width or max(far[0], near[0]) > 1.1 * width):
        return None
    a, b = width * far_ratio, width * near_ratio
    return np.stack((far - [a, 0], far + [a, 0], near + [b, 0], near - [b, 0])).astype(np.float32)


def crossing_observations(polygon, detections, frame_id, timestamp_ms):
    if polygon is None:
        return []
    events = []
    for index, item in enumerate(detections):
        x1, y1, x2, y2 = item['xyxy']
        if not all(map(math.isfinite, (x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
            continue
        foot_y = y2 - .02 * (y2 - y1)
        far_left, far_right, near_right, near_left = polygon
        if not far_left[1] <= foot_y <= near_left[1]:
            continue
        depth = (foot_y - far_left[1]) / (near_left[1] - far_left[1])
        left = float(far_left[0] + depth * (near_left[0] - far_left[0]))
        right = float(far_right[0] + depth * (near_right[0] - far_right[0]))
        overlap = max(0., min(x2, right) - max(x1, left)) / (x2 - x1)
        center = (x1 + x2) / 2
        inside = left <= center <= right or overlap >= .4
        person = item['class_name'] == 'person'
        events.append({
            'inside': inside, 'foot_y': foot_y, 'foot_span': [x1, x2],
            'center_x': center, 'band_center': (left + right) / 2,
            'relative_x': (2 * center - left - right) / (right - left),
            'source': 'crosswalk_fusion', 'frame_id': frame_id, 'timestamp_ms': timestamp_ms,
            'event_type': 'possible_person_on_crosswalk' if person else 'possible_object_on_crosswalk',
            'status': 'uncertain', 'track_id': item.get('track_id'), 'class_name': item['class_name'],
            'detection_index': index, 'confidence': item['confidence'], 'foot_overlap': round(overlap, 3),
        })
    return events


def occlusion_evidence(polygon, detections, shape):
    """Fraction of visible estimated corridor covered by the union of 03 boxes."""
    if polygon is None:
        return None
    height, width = shape[:2]
    region = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(region, np.rint(polygon).astype(np.int32), 1)
    total = cv2.countNonZero(region)
    if total == 0:
        return None
    covered = np.zeros_like(region)
    classes = set()
    for item in detections:
        box = np.asarray(item['xyxy'])
        if not np.isfinite(box).all():
            continue
        x1,y1 = np.maximum(np.floor(box[:2]), 0).astype(int)
        x2,y2 = np.minimum(np.ceil(box[2:]), [width,height]).astype(int)
        if x2 > x1 and y2 > y1 and region[y1:y2,x1:x2].any():
            covered[y1:y2,x1:x2] = 1
            classes.add(item['class_name'])
    return {'covered_fraction': cv2.countNonZero(covered & region) / total,
            'classes': sorted(classes)}


def crossing_candidates(polygon, detections, frame_id, timestamp_ms):
    return [e for e in crossing_observations(polygon, detections, frame_id, timestamp_ms) if e['inside']]


def analyze(session, model, frame, flip_weight, timestamp_ms, ratios, guidance=None, *, plot=True):
    record, plots = session.process(frame, timestamp_ms, plot=plot)
    # A uniform frame carries no spatial information for endpoint regression.
    uniform = all(channel.min() == channel.max() for channel in cv2.split(frame))
    points, disagreement = (None, None) if uniform else locate_with_disagreement(model, frame, flip_weight)
    polygon = None if points is None else corridor(points, frame.shape, *ratios)
    guidance = guidance or Guidance()
    observations = crossing_observations(polygon, record['obstacle']['detections'], record['frame'], timestamp_ms)
    evidence = occlusion_evidence(polygon, record['obstacle']['detections'], frame.shape)
    limited = guidance.visibility_limited(evidence, timestamp_ms)
    threshold = getattr(model, 'disagreement_threshold', None)
    uncertain = threshold is not None and disagreement is not None and disagreement >= threshold
    unstable = record['scene']['motion_unreliable'] or limited or uncertain
    transitions = guidance.track(observations, frame.shape, timestamp_ms, unstable)
    events = [e for e in observations if e['inside'] or e.get('passage_state') == 'approaching']
    for event in events:
        if not event['inside']:
            event['event_type'] = 'possible_crosswalk_entry'
    record['crosswalk'] = {
        'endpoints_px': points,
        'unknown_reason': ('uniform_frame' if uniform else 'invalid_geometry') if polygon is None else None,
        'region_status': ('limited_visibility' if limited else 'uncertain_geometry' if uncertain else 'estimated') if polygon is not None else 'unknown',
        'occlusion': evidence,
        'flip_disagreement_fraction': disagreement,
        'estimated_region_px': polygon.tolist() if polygon is not None else None,
        'events': events,
        'track_states': transitions,
        'guidance': guidance.update(events, polygon, frame.shape, timestamp_ms, unstable, observations, limited, uncertain),

    }
    if not plot:
        return record, None
    overlay = frame.copy()
    if polygon is not None:
        poly = np.rint(polygon).astype(np.int32)
        tint = overlay.copy()
        cv2.fillPoly(tint, [poly], (175, 115, 30))
        cv2.addWeighted(tint, .25, overlay, .75, 0, overlay)
        cv2.polylines(overlay, [poly], True, (255, 190, 45), 2)
    line = np.asarray(points)
    if uncertain and not limited:
        cv2.putText(overlay, "Uncertain geometry", (12,32), cv2.FONT_HERSHEY_SIMPLEX,.8,(0,120,255),2)
    if limited:
        cv2.putText(overlay, "Limited visibility", (12,32), cv2.FONT_HERSHEY_SIMPLEX,.8,(0,120,255),2)
    if polygon is not None and not limited and not uncertain:
        height, width = frame.shape[:2]
        line = np.rint(np.clip(line, [0,0], [width-1,height-1])).astype(int)
        cv2.line(overlay, tuple(line[0]), tuple(line[1]), (0, 220, 255), 3)
    for entry in events:
        item = record['obstacle']['detections'][entry['detection_index']]
        x1,y1,x2,y2 = map(round,item['xyxy'])
        cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,90,255),2)
        cv2.putText(overlay,item['class_name'],(max(0,x1),max(16,y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX,.55,(0,90,255),2)
    return record, np.concatenate((plots['tactile'], plots['obstacle'], overlay), axis=1)


def load_crosswalk(use_spatial=True):
    model = load_model()
    model.regression_direction.load_state_dict(torch.load(ROOT/'selected_head.pt', map_location='cpu', weights_only=True))
    refinement = ROOT/'refinement.json'
    flip = json.loads(refinement.read_text())['flip_weight'] if refinement.is_file() else 0
    improved = ROOT / 'improved_heads.pt'
    if improved.is_file():
        checkpoint = torch.load(improved, map_location='cpu', weights_only=True)
        heads = []
        for state in checkpoint['heads']:
            head = copy.deepcopy(model.regression_direction).eval()
            head.load_state_dict(state)
            heads.append(head)
        model.fusion_heads = torch.nn.ModuleList(heads)
        flip = .5
        correction = ROOT / 'spatial-training' / 'correction.pt'
        if use_spatial and correction.is_file():
            model.spatial_correction = torch.load(correction, map_location='cpu', weights_only=True)
            bounds = ROOT / 'bounds_metrics.json'
            if bounds.is_file():
                model.endpoint_margin = json.loads(bounds.read_text())['margin']
            calibration = ROOT / 'disagreement_metrics.json'
            if calibration.is_file():
                model.disagreement_threshold = json.loads(calibration.read_text())['threshold_diagonal_fraction']
    return model, flip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--visionguide', type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--image', type=Path)
    inputs.add_argument('--video', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='New results directory')
    parser.add_argument('--tracker', choices=('iou', 'bytetrack'), default='iou')
    parser.add_argument('--far-width', type=float, default=.045, help='Far half-width as image-width fraction')
    parser.add_argument('--near-width', type=float, default=.18, help='Near half-width as image-width fraction')
    parser.add_argument('--forward-camera', action='store_true', help='Enable edge cues for forward-facing, unmirrored video')
    parser.add_argument('--speech', action='store_true', help='Export timestamped Mandarin audio clips on macOS')
    args = parser.parse_args()
    guidance = Guidance(args.forward_camera)
    if not 0 < args.far_width <= args.near_width <= .5:
        parser.error('width fractions must satisfy 0 < far <= near <= .5')
    sys.path.insert(0, str(args.visionguide.resolve()))
    from main import VisionSession

    torch.set_num_threads(4)
    model, flip = load_crosswalk()
    session = VisionSession(args.tracker)
    args.output.mkdir(parents=True, exist_ok=False)
    ratios = (args.far_width, args.near_width)
    with (args.output/'frames.jsonl').open('w', encoding='utf-8') as log:
        if args.image is not None:
            frame = cv2.imread(str(args.image))
            if frame is None:
                parser.error('cannot read image')
            record, annotated = analyze(session, model, frame, flip, None, ratios, guidance)
            if args.speech:
                export_speech(record, args.output)
            log.write(json.dumps(record, ensure_ascii=False)+'\n')
            if not cv2.imwrite(str(args.output/'annotated.png'), annotated):
                raise OSError('cannot write annotated.png')
            return
        capture = cv2.VideoCapture(str(args.video))
        writer = None
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
                parser.error('cannot open video with a valid frame rate')
            ok, frame = capture.read()
            if not ok:
                parser.error('video contains no readable frame')
            height, width = frame.shape[:2]
            writer = cv2.VideoWriter(str(args.output/'annotated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                     fps, (width*3+width%2,height+height%2))
            if not writer.isOpened():
                raise OSError('cannot create annotated.mp4')
            while ok:
                elapsed = round(session.frame_index*1000/fps, 1)
                record, annotated = analyze(session,model,frame,flip,elapsed,ratios,guidance)
                if args.speech:
                    export_speech(record, args.output)
                annotated = cv2.copyMakeBorder(annotated,0,height%2,0,width%2,cv2.BORDER_REPLICATE)
                writer.write(annotated)
                log.write(json.dumps(record, ensure_ascii=False)+'\n')
                ok, frame = capture.read()
        finally:
            capture.release()
            if writer is not None:
                writer.release()


if __name__ == '__main__':
    main()
