"""Check how human-marked crossing evidence constrains offline matching."""
import json

from verify_neighbor_only import SOURCE, load, score


def outcome(points, lights, far_span=None):
    if far_span is None:
        return "unconfirmed_boundary"
    left, right = far_span
    eligible = [
        (role, box) for role, box in lights
        if left <= (box[0] + box[2]) / 2 <= right
    ]
    if not eligible:
        return "unconfirmed_no_eligible_lamp"
    status, index, _ = score(points, [box for _, box in eligible])
    return status if index is None else eligible[index][0]


def main():
    labeled = load(SOURCE / "mixed_0839_auto_v2.json")
    target, neighbor = labeled["lamp_boxes"]
    lights = [("target_red", target), ("other_green", neighbor)]
    cases = [
        ("heon_IMG_0839.JPG", "both", labeled["endpoints_px"], lights, (234, 466), "target_red"),
        ("heon_IMG_0839.JPG", "target_missing", labeled["endpoints_px"], lights[1:], (234, 466),
         "unconfirmed_no_eligible_lamp"),
    ]
    holdout = {r["file"]: r for r in load(SOURCE / "mixed_holdout.json")}
    for name in ("john_IMG_1024.jpg", "heon_IMG_0971.JPG"):
        record = holdout[name]
        red, green = record["manual_box_comparison"]["lamp_boxes"]
        pool = [("red_candidate", red), ("green_candidate", green)]
        cases.append((name, "boundary_uncertain", record["crosswalk"], pool, None, "unconfirmed_boundary"))
        if name == "john_IMG_1024.jpg":
            cases.append((name, "target_missing_boundary_uncertain", record["crosswalk"],
                          pool[1:], None, "unconfirmed_boundary"))
    rows = []
    for name, scenario, points, pool, span, expected in cases:
        actual = outcome(points, pool, span)
        assert actual == expected
        rows.append(dict(image=name, scenario=scenario, manual_far_span_x=span, expected=expected, actual=actual))
    (SOURCE/"manual_crosswalk_boundary_replay.json").write_text(
        json.dumps(dict(manual_boundary=True, automatic_boundary_tested=False, audio_played=False,
                        results=rows),indent=2),encoding="utf-8")
    print(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()
