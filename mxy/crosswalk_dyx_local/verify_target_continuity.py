"""Offline continuity check using annotated lamp locations from a real scene."""
import json
from dataclasses import dataclass

from crosswalk_signal_candidates import same_lamp
from verify_neighbor_only import SOURCE, load, score


@dataclass
class TargetContinuity:
    anchor: list
    visible_frames: int = 0
    last_state: str | None = None

    def observe(self, candidate):
        if candidate is None or not same_lamp(self.anchor, candidate["box"]):
            lost = self.last_state is not None
            self.visible_frames = 0
            self.last_state = None
            return "cancel_and_report_unknown" if lost else None
        state = candidate["state"]
        self.visible_frames += 1
        if self.visible_frames >= 2 and state != self.last_state:
            self.last_state = state
            return state
        return None


def main():
    case = next(row for row in load(SOURCE / "mixed_holdout.json") if row["file"] == "john_IMG_1024.jpg")
    target_box, neighbor_box = case["manual_box_comparison"]["lamp_boxes"]
    far, near = sorted(case["crosswalk"], key=lambda p: p[1])
    shifted = [[far[0]+72,far[1]],near]
    target = dict(box=target_box,state="red",role="target")
    neighbor = dict(box=neighbor_box,state="green",role="neighbor")
    guard = TargetContinuity(target_box)
    sequence = [[target,neighbor]]*2 + [[neighbor]]*6 + [[target,neighbor]]*2
    rows = []
    for index, lights in enumerate(sequence):
        _, pick, _ = score(shifted, [item["box"] for item in lights], .15)
        candidate = lights[pick] if pick is not None else None
        rows.append(dict(frame=index, geometry_role=candidate["role"] if candidate else None,
                         event=guard.observe(candidate)))
    assert all(row["geometry_role"]=="neighbor" for row in rows[2:8])
    assert [row["event"] for row in rows if row["event"]] == [
        "red", "cancel_and_report_unknown", "red",
    ]
    (SOURCE/"target_continuity_replay.json").write_text(
        json.dumps(dict(image=case["file"], simulated_sequence=True, audio_played=False,
                        preconfirmed_target=True, rows=rows),indent=2),encoding="utf-8")
    print("PASS: initial red, one loss event, no neighbor cue for 6 frames, red resumed")
    

if __name__=="__main__":
    main()
