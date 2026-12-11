import argparse
import json
from pathlib import Path
import cv2,numpy as np
from verify_red_sign_scenes import CASES, IMAGES, OUT, role, overlaps
from small_red_experiment import WEIGHTS, small_red_candidates
from crosswalk_signal_candidates import same_lamp
from crosswalk_signal_review import review

parser=argparse.ArgumentParser()
parser.add_argument("--require-red-core",action="store_true")
parser.add_argument("--allow-single",action="store_true")
args=parser.parse_args()
weights=np.load(WEIGHTS,allow_pickle=False)
prior=json.loads((OUT/'evaluation.json').read_text(encoding='utf8'))
vehicle_signals = {
    "heon_IMG_1399.JPG": [(251,43,280,103),(294,60,321,111)],
    "sam_IMG_0951.jpg": [(144,115,170,169)],
}
results=[]
for row in prior['rows']:
 frame=cv2.imread(str(IMAGES/row['image']))
 hits=small_red_candidates(frame,weights,require_red_core=args.require_red_core)
 extra=[h for h in hits if not any(overlaps(h['box'], old['box']) for old in row['lights'])]
 for hit in extra:
  hit['role']=role(hit,row['target'],row['sign'])
  if any(overlaps(hit['box'],box) for box in vehicle_signals.get(row['image'], [])):
   hit['role']='vehicle_signal'
 # Larger support wins when two small components describe the same fixture.
 combined = list(row['lights'])
 for hit in sorted(extra,key=lambda h: -(h['box'][2]-h['box'][0])*(h['box'][3]-h['box'][1])):
  if not any(same_lamp(hit['box'], prior['box']) or same_lamp(prior['box'],hit['box'])
             for prior in combined):
   combined.append(hit)
 if len(combined)<2 and not args.allow_single:
  state,selected='insufficient_evidence',None
 else:
  state,index,_=review(row['endpoints'],[h['box'] for h in combined],frame.shape)
  selected=combined[index] if index is not None and combined[index]['state']!='unknown' else None
 if args.allow_single and not combined:
  state="no_lamp_candidate"
 elif args.allow_single and selected is not None and len(combined)==1:
  state="single_lamp_geometry_candidate"
 results.append(dict(image=row['image'],added=extra,selected=selected,status=state,
                     red_found=any(h['role']=='target' and h['state']=='red' for h in combined)))
control=cv2.imread(str(IMAGES/'sam_IMG_2094.JPG'))
control_hits=small_red_candidates(control,weights,require_red_core=args.require_red_core)
payload=dict(rows=results,hard_sign_control_hits=control_hits,
             baseline_red_found=prior['target_red_found'],
             experiment_red_found=sum(row['red_found'] for row in results),
             added_vehicle_signals=sum(h['role']=='vehicle_signal' for row in results for h in row['added']),
             added_sign_candidates=sum(h['role']=='sign' for row in results for h in row['added']),
             hard_sign_control_misdetected=any(overlaps(h['box'],(299,36,328,69)) for h in control_hits))
payload["require_red_core"] = args.require_red_core
payload["correct_target_selections"] = sum(
    bool(row["selected"] and row["selected"]["role"] == "target" and row["selected"]["state"] == "red")
    for row in results
)
payload["reviewed_true_targets_retained"] = [row["image"] for row in results if row["red_found"]]
output = "small_red_core_experiment.json" if args.require_red_core else "small_red_experiment.json"
if args.allow_single:
 output = "single_lamp_geometry_evaluation.json"
(OUT/output).write_text(json.dumps(payload,indent=2),encoding='utf8')
for row in results:print(row)
print('hard sign',payload['hard_sign_control_misdetected'])


