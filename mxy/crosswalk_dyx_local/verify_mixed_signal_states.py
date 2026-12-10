"""Check signal-state routing with real geometry and injected red/green labels."""
import json
from pathlib import Path

from crosswalk_signal_review import review
from crosswalk_signal_video import same_lamp

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/video_multi/frames.jsonl"
SHAPE = (1920, 1080, 3)
TEXT = {"red": "检测到候选行人红灯。", "green": "检测到候选行人绿灯。"}


def replay(frames, far_state, nearby_state):
    """Re-run geometry and the two-observation guard before routing the state."""
    previous_box = None
    previous_state = None
    observations = 0
    announced = None
    output = []
    for row in frames:
        lights = []
        for light in row["lights"]:
            x,y,right,bottom = light["box"]
            # The reviewer identified the far-pole label from the source frames.
            # Its vertical image position is used only to inject test labels.
            role = "far" if (y+bottom)/2 > 680 else "near"
            state = far_state if role == "far" else nearby_state
            lights.append({"box":[x,y,right,bottom],"state":state,"role":role})
        reason,index,_ = review(row["endpoints_px"],[x["box"] for x in lights],SHAPE)
        if len(lights)<2:
            reason,index="insufficient_evidence",None
        picked=lights[index] if index is not None else None
        if picked is None:
            previous_box,previous_state,observations=None,None,0
        else:
            box,state=picked["box"],picked["state"]
            observations=observations+1 if previous_box is not None and same_lamp(previous_box,box) and state==previous_state else 1
            previous_box,previous_state=box,state
        cue=None
        if picked and observations>=2 and picked["state"]!=announced:
            announced=picked["state"]
            cue=TEXT[announced]
        output.append({"frame":row["frame"],"time_s":row["time_s"],"reason":reason,
                       "candidate_role":picked["role"] if picked else None,
                       "candidate_state":picked["state"] if picked else None,
                       "stable":bool(picked and observations>=2),"test_cue":cue})
    return output


def main():
    source=[json.loads(line) for line in SOURCE.read_text(encoding="utf8").splitlines()]
    result={}
    for name,far,near in (("far_red_near_green","red","green"),("far_green_near_red","green","red")):
        records=replay(source,far,near)
        cues=[r for r in records if r["test_cue"]]
        stable=[r for r in records if r["stable"]]
        assert len(stable)==9 and all(r["candidate_role"]=="far" and r["candidate_state"]==far for r in stable)
        assert len(cues)==1 and cues[0]["test_cue"]==TEXT[far]
        assert all(r["test_cue"] is None for r in records if r["reason"]=="insufficient_evidence")
        result[name]=records
    ties=[{"frame":i,"time_s":i*.25,"endpoints_px":[[500,1100],[500,1700]],
           "lights":[{"box":[435,510,465,550]},{"box":[535,750,565,790]}]} for i in range(3)]
    tie_result=replay(ties,"red","green")
    assert all(r["reason"]=="ambiguous" and r["test_cue"] is None for r in tie_result)
    result["ambiguous_no_cue"]=tie_result
    payload={"source":str(SOURCE.relative_to(ROOT)),"physical_light_states":"injected; both original lights were green",
             "audio_played":False,"cases":result}
    path=ROOT/"results/mixed_state_controlled.json"
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
    print("PASS: far red, far green, and ambiguous no-cue cases")


if __name__=="__main__":
    main()
