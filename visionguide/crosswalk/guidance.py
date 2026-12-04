"""Select and pace spoken cues for offline crosswalk review."""
import re
import subprocess

VEHICLES = {'car', 'bus', 'truck', 'motorcycle'}


def obstacle_cue(event):
    name = event['class_name']
    state = event.get('passage_state')
    if state in ('approaching', 'entering'):
        label = ('机动车' if name in VEHICLES else
                 {'person': '行人', 'bicycle': '自行车'}.get(name, '障碍物'))
        movement = '正在靠近' if state == 'approaching' else '可能正在进入'
        base = 4 if name in VEHICLES else {'bicycle': 3, 'person': 2}.get(name, 1)
        return 5 + base, f'{name}_entry', f'{label}{movement}估计通行带。'
    if name in VEHICLES:
        return 4, 'vehicle', '估计通行带内可能有机动车。'
    if name == 'bicycle':
        return 3, 'bicycle', '估计通行带内可能有自行车。'
    if name == 'person':
        return 2, 'person', '估计通行带内可能有行人。'
    return 1, 'object', '估计通行带内可能有障碍物。'


def camera_edge(polygon, shape):
    """Compare image centre with estimated boundaries at 90% image height."""
    if polygon is None:
        return None
    height, width = shape[:2]
    far_left, far_right, near_right, near_left = polygon
    y = .9 * height
    if not far_left[1] <= y <= near_left[1]:
        return None
    ratio = (y - far_left[1]) / (near_left[1] - far_left[1])
    left = far_left[0] + ratio * (near_left[0] - far_left[0])
    right = far_right[0] + ratio * (near_right[0] - far_right[0])
    offset = (width - left - right) / (right - left)
    if .7 <= abs(offset) <= 1.15:
        return 'left' if offset < 0 else 'right'
    return None


class Guidance:
    def __init__(self, forward_camera=False):
        self.last_occlusion_ms = None
        self.tracks = {}
        self.occupancy = {}
        self.forward_camera = forward_camera
        self.edge = None
        self.edge_since = 0
        self.last_key = None
        self.last_rank = -1
        self.last_conflict = False
        self.last_ms = float('-inf')
        self.last_blocker_ms = None

    def track(self, observations, shape, now, unstable):
        """Require consecutive observations of the same class and positive tracking ID."""
        # Retain confirmed occupancy briefly across missed detections. Motion
        # still requires uninterrupted observations; never infer from a gap.
        if unstable or now is None:
            self.tracks.clear()
            self.occupancy.clear()
            return []
        self.occupancy = {key: value for key, value in self.occupancy.items()
                          if 0 < now - value[1] <= 500}
        current = {}
        states = []
        for obj in observations:
            track = obj['track_id']
            if track is None or track <= 0:
                continue
            key = (track, obj['class_name'])
            history = self.tracks.get(key, [])
            if history and not 0 < now - history[-1][0] <= 500:
                history = []
            history = (history + [(now, obj)])[-3:]
            current[key] = history
            confirmed = self.occupancy.get(key, (obj['inside'], now))[0]
            changed = obj['inside'] != confirmed
            state = 'inside' if confirmed else 'beside'
            if changed and len(history) >= 2:
                previous = history[-2][1]
                displacement = abs(obj['center_x'] - previous['center_x'])
                clear_crossing = (displacement >= .02 * shape[1] and
                                  abs(obj['relative_x'] - previous['relative_x']) >= .15)
                if previous['inside'] == obj['inside'] or clear_crossing:
                    confirmed = obj['inside']
                    state = 'entering' if confirmed else 'leaving'
            self.occupancy[key] = (confirmed, now)
            if state == 'beside' and len(history) == 3 and not any(item['inside'] for _, item in history):
                samples = [item for _, item in history]
                offsets = [item['relative_x'] for item in samples]
                side = 1 if offsets[-1] > 0 else -1
                inward = [(first - second) * side for first, second in zip(offsets, offsets[1:])]
                displacement = (samples[0]['center_x'] - obj['center_x']) * side
                if (all(value * side > 0 for value in offsets) and min(inward) > .02
                        and sum(inward) >= .15 and abs(offsets[-1]) <= 1.5
                        and displacement >= .008 * shape[1]):
                    state = 'approaching'
            obj['passage_state'] = state
            states.append({'track_id': track, 'class_name': key[1], 'state': state})
        self.tracks = current
        return states

    def visibility_limited(self, evidence, now):
        if evidence is not None and evidence['covered_fraction'] >= .5:
            self.last_occlusion_ms = now
            return True
        return (evidence is not None and now is not None and self.last_occlusion_ms is not None
                and 0 <= now - self.last_occlusion_ms < 500)

    def update(self, events, polygon, shape, timestamp_ms, unstable=False, observations=(), limited=False, uncertain=False):
        ordered = sorted(events, key=lambda e: (-obstacle_cue(e)[0], -e['foot_overlap'], e['detection_index']))
        for order, event in enumerate(ordered, 1):
            event['announcement_order'] = order
        edge = None
        if self.forward_camera and not limited and not uncertain and not unstable and timestamp_ms is not None:
            edge = camera_edge(polygon, shape)
        if edge != self.edge:
            self.edge = edge
            self.edge_since = timestamp_ms
        stable_edge = edge and timestamp_ms - self.edge_since >= 500
        blockers = []
        if stable_edge:
            # Check the horizontal strip between camera axis and corridor centre
            # at each object's contact height, limited to the near foreground.
            for obj in observations:
                if obj['foot_y'] < .75 * shape[0]:
                    continue
                axis = shape[1] / 2
                target = obj['band_center']
                if (target - axis) * (1 if edge == 'left' else -1) <= 0:
                    continue
                left, right = sorted((axis, target))
                x1, x2 = obj['foot_span']
                if min(right, x2) > max(left, x1):
                    blockers.append(obj)
        if blockers:
            self.last_blocker_ms = timestamp_ms
        recent_blocker = (self.last_blocker_ms is not None and timestamp_ms is not None
                          and 0 <= timestamp_ms - self.last_blocker_ms <= 500)
        cue = None
        if ordered:
            cue = obstacle_cue(ordered[0])
        elif stable_edge and not recent_blocker:
            side, inward = ('左', '右') if edge == 'left' else ('右', '左')
            cue = 0, edge, f'画面接近估计{side}边界，通行带中心在{inward}侧。'
        if blockers:
            side, inward = ('左', '右') if edge == 'left' else ('右', '左')
            prefix = obstacle_cue(ordered[0])[2] if ordered else ''
            rank = obstacle_cue(ordered[0])[0] if ordered else 1
            key = obstacle_cue(ordered[0])[1] if ordered else 'object'
            cue = rank, f'{key}_{edge}_blocked', (
                f'{prefix}画面接近估计{side}边界，{inward}侧回中区域可能有障碍。')
        if limited:
            rank, key, prefix = obstacle_cue(ordered[0]) if ordered else (0, 'visibility', '')
            cue = rank, key + '_occluded', prefix + '斑马线区域疑似被遮挡，方向暂时无法确认。'
        if uncertain and not limited:
            rank, key, _ = obstacle_cue(ordered[0]) if ordered else (0, 'visibility', '')
            prefix = '画面中检测到障碍物。' if ordered else ''
            cue = rank, key + '_uncertain', prefix + '斑马线定位不稳定，方向暂时无法确认。'
        result = {'camera_edge': edge, 'inward_blocker_indices': [b['detection_index'] for b in blockers],
                  'announcement': None}
        if cue is None:
            return result
        rank, key, message = cue
        now = 0 if timestamp_ms is None else timestamp_ms
        delay = 4000 if key == self.last_key else 1500
        if ((limited or uncertain) and not (self.last_key or '').endswith(('_occluded', '_uncertain'))) or rank > self.last_rank or (blockers and not self.last_conflict) or now - self.last_ms >= delay:
            self.last_conflict = bool(blockers)
            self.last_key, self.last_rank, self.last_ms = key, rank, now
            result['announcement'] = {'kind': key, 'text': message, 'timestamp_ms': timestamp_ms}
            if ordered:
                result['announcement']['detection_index'] = ordered[0]['detection_index']
        return result


def export_speech(record, output):
    cue = record['crosswalk']['guidance']['announcement']
    if cue:
        name = f"cue-{record['frame']:06d}.aiff"
        subprocess.run(['say', '-v', 'Tingting', '-o', str(output / name), cue['text']], check=True)
        info = subprocess.check_output(['afinfo', str(output / name)], text=True)
        duration = re.search(r'estimated duration:\s*([0-9.]+)', info)
        if duration is None or float(duration.group(1)) <= 0:
            (output / name).unlink()
            raise RuntimeError('普通话音频为空，请在可访问 macOS 系统语音的终端运行。')
        cue['audio_file'] = name
