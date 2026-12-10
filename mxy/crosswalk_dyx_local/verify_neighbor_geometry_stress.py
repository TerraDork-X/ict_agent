"""Stress-test single-lamp geometry against far-endpoint localization error."""
import json

from verify_neighbor_only import SOURCE, SHAPE, load, score


def main():
    source = load(SOURCE / "mixed_holdout.json")
    case = next(row for row in source if row["file"] == "john_IMG_1024.jpg")
    target, neighbor = case["manual_box_comparison"]["lamp_boxes"]
    far, near = sorted(case["crosswalk"], key=lambda point: point[1])
    side = 1 if (neighbor[0]+neighbor[2])/2 > far[0] else -1
    rows = []
    for shift in (0, 24, 48, 72, 96):
        points = [[far[0]+shift*side,far[1]],near]
        pair_status, pair_pick, _ = score(points,[target,neighbor],.15)
        single_status, single_pick, distance = score(points,[neighbor],.15)
        rows.append(dict(shift_px=shift, both_status=pair_status,
                         both_pick={0:"target",1:"neighbor",None:None}[pair_pick],
                         neighbor_only_status=single_status,
                         neighbor_only_selected=single_pick is not None,
                         neighbor_only_distance=distance[0]))
    assert not rows[0]["neighbor_only_selected"]
    assert any(row["neighbor_only_selected"] for row in rows[1:])
    output = dict(image=case["file"], actual_lamp_boxes=True, simulated_far_endpoint_shift=True,
                  trial_single_limit=.15, width=SHAPE[1], rows=rows)
    (SOURCE/"neighbor_geometry_stress.json").write_text(json.dumps(output,indent=2),encoding="utf8")
    for row in rows:
        print(row)


if __name__=="__main__":
    main()
