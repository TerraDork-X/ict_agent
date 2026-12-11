import json
import sys
from pathlib import Path
import cv2
import voice_video_demo as demo

cv2.setNumThreads(2)
source=Path("source_10097869.mp4").resolve()
capture=cv2.VideoCapture
blank_capture=capture(str(source))
blank_capture.set(cv2.CAP_PROP_POS_FRAMES,566)
ok,blank_frame=blank_capture.read()
assert ok
blank_capture.release()

class Scenario:
    def __init__(self,path,case):
        self.capture=capture(path)
        self.n=int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.i=-1
        self.case=case
    def get(self,key):
        return self.i*40 if key==cv2.CAP_PROP_POS_MSEC else self.capture.get(key)
    def release(self):
        self.capture.release()
    def read(self):
        self.i+=1
        frame_no=self.i
        if frame_no==self.n and self.case=="repeat":
            self.capture.set(cv2.CAP_PROP_POS_FRAMES,0)
        ok,frame=self.capture.read()
        if not ok:
            return ok,frame
        if self.case=="brief_blank" and 500<=frame_no<510:
            frame[680:1215,340:695]=blank_frame[680:1215,340:695]
        if self.case=="covered" and frame_no>=500:
            frame[680:1215,340:695]=0
        if self.case=="lost" and 256<=frame_no<290:
            frame[:]=0
        if self.case=="lost_after_one" and frame_no>=500:
            frame[:]=0
        return ok,frame

for case in ("brief_blank","covered","lost","lost_after_one","repeat"):
    cv2.VideoCapture=lambda path:Scenario(path,case)
    output=Path(f"speech_checked_{case}.jsonl")
    sys.argv=["verify",str(source),str(output),"--anchor","660","360","780","600",
              "--lamp","345","240","555","580","--timer","340","680","695","1215",
              "--seven-segment-slope","0.14"]
    demo.main()
    rows=[json.loads(line) for line in output.read_text(encoding="utf8").splitlines()]
    spoken=[(x["timestamp_ms"],x["event_id"]) for x in rows if x.get("action")=="started"]
    milestones=[key.split(":")[-1] for _,key in spoken if key.startswith(("countdown:", "countdown_end:"))]
    expected={"brief_blank":["10","5","end"],"covered":["10","5"],"lost":["10","5","end"],
              "lost_after_one":["10","5"],"repeat":["10","5","end","10","5","end"]}[case]
    print(case,spoken,flush=True)
    assert milestones==expected,(case,milestones)
    if case=="lost":
        assert any(x.get("action")=="interrupted" and x["event_id"].endswith(":5") and x["timestamp_ms"]==10240 for x in rows)
    if case=="lost_after_one":
        assert any("无法确认" in x.get("text","") and x["timestamp_ms"]==20000 for x in rows)
