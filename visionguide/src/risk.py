from datetime import datetime
from uuid import uuid4

import cv2
import numpy as np

from src.direction import centerline, direction
from src.occupancy_fusion import classify_occupancy
from src.tactile_state import TactileState, tactile_state


class SceneAnalyzer:
    def __init__(self, confirmation_frames=3):
        self.confirmation_frames = confirmation_frames
        self.state = TactileState(confirmation_frames)
        self.history = {}
        self.sequence_id = uuid4().hex
        self.frame = 0

    def analyze(self, mask, obstacles, *, timestamp_ms=None, confidence=None, motion_unreliable=False):
        height, width = mask.shape
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        points = centerline(mask)
        heading = direction(points, width)
        events = []
        current = {}
        occupied = False
        frame_id = f"frame_{self.frame:06d}"
        observed_at = datetime.now().astimezone().isoformat()
        for item in obstacles:
            x1, y1, x2, y2 = item["xyxy"]
            track_id = item["track_id"]
            relation, coverage = classify_occupancy(mask, item["xyxy"])
            sample = {"center": [(x1 + x2) / 2, (y1 + y2) / 2],
                      "area": max(0, x2 - x1) * max(0, y2 - y1), "timestamp_ms": timestamp_ms}
            previous, history, streak = self.history.get(track_id, ("unknown", [], 0))
            history = [*history[-4:], sample]
            is_occupied = relation in {"possible_partial_occupation", "possible_blockage"}
            was_occupied = previous in {"possible_partial_occupation", "possible_blockage"}
            streak = streak + 1 if is_occupied and was_occupied else int(is_occupied)
            if track_id > 0:
                current[track_id] = (relation, history, streak)
            occupied |= is_occupied
            motion = "unknown"
            if len(history) >= 3 and not motion_unreliable:
                areas = [entry["area"] for entry in history[-3:]]
                if 0 < areas[0] < areas[1] < areas[2] and areas[2] >= 1.25 * areas[0]:
                    motion = "possible_approach"
                elif len(history) >= 2 and is_occupied and not was_occupied:
                    motion = "entered_tactile_region"
                else:
                    motion = "no_clear_trend"
            priority = item["class_name"] in {"bicycle", "car", "motorcycle", "bus", "truck"}
            confirmed = track_id > 0 and is_occupied and streak >= self.confirmation_frames
            if confirmed:
                risk = "R3" if relation == "possible_blockage" and (priority or streak > self.confirmation_frames) else "R2"
                kind = "possible_tactile_occupation"
                message = "可见盲道疑似严重阻断" if risk == "R3" else "可见盲道疑似被占用"
            elif is_occupied or motion == "possible_approach":
                risk, kind, message = "R1", "potential_obstacle", "画面中有潜在相关障碍"
            elif relation == "unknown":
                risk, kind, message = "UNKNOWN", "obstacle_relation_unknown", "障碍物与盲道关系无法确认"
            else:
                risk, kind, message = "R0", None, None
            item.update(occupancy=relation, tactile_width_overlap=coverage, risk_level=risk,
                        motion_trend=motion, history=history, occupied_frames=streak)
            if kind:
                events.append(self.event(frame_id, observed_at, kind, risk, message, "occupancy",
                                         item["confidence"], track_id=track_id, object_type=item["class_name"],
                                         occupancy=relation, motion_trend=motion, timestamp_ms=timestamp_ms))
        self.history = current
        candidate = tactile_state(points, heading, occupied)
        if candidate == "visible" and self.branch_candidate(mask):
            candidate = "branching"
        state, changed = self.state.update(candidate)
        if state == "possible_gap":
            events.append(self.event(frame_id, observed_at, "possible_tactile_gap", "R2",
                                     "可见盲道疑似中断", "tactile", confidence, timestamp_ms=timestamp_ms))
        elif not points:
            events.append(self.event(frame_id, observed_at, "tactile_visibility_unknown", "UNKNOWN",
                                     "当前无法确认盲道是否在视野内", "tactile", None,
                                     timestamp_ms=timestamp_ms))
        self.frame += 1
        names = {"visible": "normal", "turn": "turning", "possible_gap": "interrupted",
                 "possible_occlusion": "occluded"}
        return {"direction": heading, "tactile_state": state, "centerline": points, "events": events,
                "components": sorted(int(area) for area in stats[1:, cv2.CC_STAT_AREA]),
                "contour_count": len(contours), "motion_unreliable": motion_unreliable,
                "tactile": {"tactile_detected": bool(points), "tactile_state": names.get(state, state),
                            "visible_direction": heading, "confidence": confidence,
                            "requires_confirmation": state != "visible" or motion_unreliable,
                            "state_changed": changed}}

    @staticmethod
    def branch_candidate(mask):
        # Require separate upper runs and a joined lower run over several rows.
        padded = np.pad(mask.astype(np.int8), ((0, 0), (1, 1)))
        runs = np.count_nonzero(np.diff(padded, axis=1) == 1, axis=1)
        rows = np.flatnonzero(runs)
        if len(rows) < 12:
            return False
        top, bottom = np.array_split(runs[rows[0]:rows[-1] + 1], 2)
        return bool(np.mean(top >= 2) >= .6 and np.mean(bottom == 1) >= .6)

    def event(self, frame_id, observed_at, kind, risk, message, source, confidence, **details):
        track_id = details.get("track_id")
        event = {"schema_version": "0.1", "event_id": f"{self.sequence_id}:{frame_id}:{kind}:{track_id}",
                 "frame_id": frame_id, "source": source, "event_type": kind, "observed_at": observed_at,
                 "risk_level": risk, "confidence": confidence, "status": "uncertain", "message": message,
                 "details": details, "type": kind, "level": risk}
        if track_id is not None:
            event["track_id"] = track_id
        return event


def analyze_scene(mask, obstacles):
    return SceneAnalyzer(confirmation_frames=1).analyze(mask, obstacles)


class EventTimeline:
    def __init__(self):
        self.active = {}
        self.finished = []

    def update(self, frame, timestamp_ms, events):
        current = {}
        for event in events:
            key = (event["type"], event.get("track_id"), event["level"])
            interval = self.active.pop(key, None)
            if interval is None:
                interval = {**event, "start_frame": frame, "start_ms": timestamp_ms}
            interval.update(end_frame=frame, end_ms=timestamp_ms)
            current[key] = interval
        self.finished.extend(self.active.values())
        self.active = current

    def intervals(self):
        return sorted(
            [*self.finished, *self.active.values()],
            key=lambda event: (event["start_frame"], event["type"], event.get("track_id", 0)),
        )
