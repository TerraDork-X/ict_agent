"""Replay reviewed real geometry with the target observation removed."""
import json
from pathlib import Path

from crosswalk_signal_review import review

ROOT = Path(__file__).resolve().parent / "results"
SOURCE = ROOT / "real_data_search"
SHAPE = (657, 876, 3)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(points, boxes, single_limit=None):
    status, index, distances = review(points, boxes, SHAPE)
    if single_limit is not None and len(boxes) == 1 and index is not None:
        if distances[index] > single_limit:
            return "single_lamp_too_far", None, distances
    return status, index, distances


def main():
    auto = load(SOURCE / "mixed_0839_auto_v2.json")
    cases = [("heon_IMG_0839.JPG", "automatic", auto["endpoints_px"], auto["lamp_boxes"])]
    for row in load(SOURCE / "mixed_holdout.json"):
        manual = row.get("manual_box_comparison")
        if manual:
            cases.append((row["file"], "manual", row["crosswalk"], manual["lamp_boxes"]))

    results = []
    for name, origin, points, boxes in cases:
        for scenario, indexes in (("both", [0, 1]), ("target_only", [0]), ("neighbor_only", [1])):
            pool = [boxes[i] for i in indexes]
            row = dict(image=name, boxes_source=origin, scenario=scenario)
            for label, limit in (("current", None), ("trial", .15)):
                status, pick, distances = score(points, pool, limit)
                row[label] = dict(status=status, distance=distances,
                                  role=None if pick is None else ("target", "neighbor")[indexes[pick]])
            results.append(row)

    regression = load(ROOT / "red_sign_validation" / "evaluation.json")
    single = load(ROOT / "red_sign_validation" / "single_lamp_geometry_evaluation.json")
    locations = {r["image"]: r["endpoints"] for r in regression["rows"]}
    retained = []
    for row in single["rows"]:
        selected = row["selected"]
        if selected:
            _, index, distances = score(locations[row["image"]], [selected["box"]], .15)
            retained.append(dict(image=row["image"], retained=index is not None, distance=distances[0]))
    payload = dict(single_limit_trial=.15, target_removed_from_candidate_list=True, audio_tested=False,
                   cases=results, earlier_regression=retained)
    (SOURCE / "neighbor_only_validation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for row in results:
        print(row["image"], row["scenario"], row["current"]["role"], row["trial"]["role"])
    print("Earlier true matches retained:", sum(r["retained"] for r in retained), "/", len(retained))


if __name__ == "__main__":
    main()
