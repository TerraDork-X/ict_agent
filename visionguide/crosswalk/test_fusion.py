import unittest

from fusion import corridor, crossing_candidates


class FusionTest(unittest.TestCase):
    def test_pedestrian_vehicle_and_person_outside(self):
        polygon = corridor([[120, 50], [120, 210]], (240, 240, 3))
        boxes = [
            {'class_name':'person','track_id':1,'confidence':.9,'xyxy':[108,80,128,160]},
            {'class_name':'bicycle','track_id':2,'confidence':.9,'xyxy':[115,120,155,185]},
            {'class_name':'person','track_id':3,'confidence':.9,'xyxy':[0,60,30,130]},
        ]
        events = crossing_candidates(polygon, boxes, 7, 280)
        self.assertEqual(
            [(item['track_id'], item['event_type']) for item in events],
            [(1, 'possible_person_on_crosswalk'), (2, 'possible_object_on_crosswalk')],
        )
        self.assertTrue(all(item['frame_id']==7 and item['status']=='uncertain' for item in events))

    def test_invalid_line_gives_no_geometric_candidates(self):
        self.assertIsNone(corridor([[20,40],[21,41]], (240,240,3)))
        self.assertEqual(crossing_candidates(None, [], 0, 0), [])

    def test_exact_overlap_for_box_at_edge(self):
        polygon = corridor([[100, 20], [100, 180]], (200,200), .1, .1)
        boxes = [
            {'class_name':'person','confidence':.8,'xyxy':[104.4,50,144.4,100]},
            {'class_name':'person','confidence':.8,'xyxy':[103.6,50,143.6,100]},
        ]
        events = crossing_candidates(polygon, boxes, 0, None)
        self.assertEqual([(e['detection_index'], e['foot_overlap']) for e in events], [(1, .41)])

    def test_priority_and_cooldown(self):
        from guidance import Guidance
        g = Guidance()
        events = [{'class_name': name, 'foot_overlap': .8, 'detection_index': i}
                  for i, name in enumerate(['person', 'car'])]
        def cue(items, ms):
            return g.update(items,None,(100,100),ms)['announcement']
        self.assertEqual(cue(events[:1], 0)['kind'], 'person')
        self.assertEqual(cue(events, 100)['kind'], 'vehicle')
        self.assertEqual([e['announcement_order'] for e in events], [2,1])
        self.assertIsNone(cue(events, 300))
        self.assertEqual(cue(events, 4100)['kind'], 'vehicle')

    def test_edge_direction_stability_and_suppression(self):
        from guidance import Guidance
        for x, side, inward in [(58,'left','右'), (42,'right','左')]:
            g = Guidance(True)
            poly = corridor([[x,10],[x,95]], (100,100), .1,.1)
            def update(ms, unstable=False):
                return g.update([],poly,(100,100),ms,unstable)['announcement']
            self.assertIsNone(update(0))
            self.assertIsNone(update(400,True))
            self.assertIsNone(update(500))
            cue = update(1000)
            self.assertEqual(cue['kind'],side)
            self.assertIn(f'中心在{inward}侧',cue['text'])
            self.assertIsNone(Guidance().update([],poly,(100,100),1000)['camera_edge'])
            self.assertIsNone(g.update([],None,(100,100),1100)['announcement'])

    def test_bicycle_approaches_before_entry_and_preempts_car(self):
        from guidance import Guidance
        from fusion import crossing_observations
        shape = (100,100)
        polygon = corridor([[50,10],[50,95]], shape, .2,.2)
        guidance = Guidance()
        states = []
        cues = []
        for frame, x in enumerate([84,80,75,69,60,80]):
            boxes = [{'class_name':name, 'track_id':i, 'confidence':.9,
                      'xyxy':[cx-2,40,cx+2,80]} for i,(name,cx) in
                     enumerate([('car',50),('bicycle',x)], 1)]
            ms = frame * 100
            obs = crossing_observations(polygon,boxes,frame,ms)
            guidance.track(obs,shape,ms,False)
            events = [o for o in obs if o['inside'] or o['passage_state']=='approaching']
            cues.append(guidance.update(events,polygon,shape,ms,False,obs)['announcement'])
            states.append(obs[1]['passage_state'])
        self.assertEqual(states,['beside','beside','approaching','entering','inside','leaving'])
        self.assertEqual(cues[0]['kind'],'vehicle')
        self.assertEqual(cues[2]['kind'],'bicycle_entry')
        self.assertEqual(cues[2]['timestamp_ms'],200)
        guidance.track([],shape,600,True)
        self.assertEqual(guidance.tracks,{})

    def test_obstacle_in_inward_strip_overrides_edge_direction(self):
        from guidance import Guidance
        from fusion import crossing_observations
        for x, side in [(58,'右'),(42,'左')]:
            polygon = corridor([[x,10],[x,95]], (100,100), .1,.1)
            g = Guidance(True)
            box = {'class_name':'bicycle','confidence':.9,'track_id':1,
                   'xyxy':[min(x,50)+1,30,max(x,50)-1,88]}
            obs = crossing_observations(polygon,[box],0,0)
            g.update(obs,polygon,(100,100),0,False,obs)
            result = g.update(obs,polygon,(100,100),500,False,obs)
            self.assertEqual(result['inward_blocker_indices'],[0])
            self.assertIn(f'{side}侧回中区域可能有障碍',result['announcement']['text'])
            result = g.update(obs,polygon,(100,100),600,True,obs)
            self.assertEqual(result['inward_blocker_indices'],[])

    def test_jitter_does_not_claim_repeated_entries(self):
        from guidance import Guidance
        from fusion import crossing_observations
        g = Guidance()
        polygon = corridor([[50,10],[50,95]], (100,100), .2,.2)
        for frame, x in enumerate([70.6,70.2] * 25):
            box = dict(track_id=1,class_name='bicycle',confidence=.9,xyxy=[x-2,40,x+2,80])
            obs = crossing_observations(polygon,[box],frame,frame*100)
            self.assertEqual(g.track(obs,(100,100),frame*100,False)[0]['state'],'beside')

    def test_brief_dropout_needs_fresh_confirmation(self):
        from guidance import Guidance
        from fusion import crossing_observations
        g = Guidance()
        states = []
        for frame,x in enumerate([80,80,None,69,68]):
            polygon = corridor([[50,10],[50,95]], (100,100), .2,.2)
            boxes = [] if x is None else [dict(track_id=1,class_name='bicycle',confidence=.9,
                                               xyxy=[x-2,40,x+2,80])]
            obs = crossing_observations(polygon,boxes,frame,frame*100)
            states.append([e['state'] for e in g.track(obs,(100,100),frame*100,False)])
        self.assertEqual(states,[['beside'],['beside'],[],['beside'],['entering']])
        g.track([], (100,100),1000,False)
        self.assertEqual(g.occupancy,{})

    def test_recent_blocker_delays_direction_even_if_cooldown_elapsed(self):
        from guidance import Guidance
        g = Guidance(True)
        p = corridor([[58,10],[58,95]], (100,100), .1,.1)
        blocker = dict(foot_y=85,band_center=58,foot_span=[52,56],detection_index=0)
        for ms in [0,500,2000]:
            g.update([],p,(100,100),ms,False,[blocker])
        self.assertIsNone(g.update([],p,(100,100),2200)['announcement'])
        self.assertEqual(g.update([],p,(100,100),2600)['announcement']['kind'],'left')

    def test_occlusion_union_and_release_delay(self):
        from guidance import Guidance
        from fusion import occlusion_evidence
        p = corridor([[50,10],[50,95]], (100,100), .2,.2)
        box = dict(xyxy=[0,0,99,99], class_name='bus')
        evidence = occlusion_evidence(p,[box,box],(100,100))
        self.assertEqual(evidence, dict(covered_fraction=1.,classes=['bus']))
        g = Guidance(True)
        self.assertTrue(g.visibility_limited(evidence,0))
        self.assertTrue(g.visibility_limited(dict(covered_fraction=0),200))
        self.assertFalse(g.visibility_limited(dict(covered_fraction=0),500))

    def test_uncertain_geometry_blocks_edge_cue(self):
        from guidance import Guidance
        p = corridor([[58,10],[58,95]], (100,100), .1,.1)
        g = Guidance(True)
        g.update([],p,(100,100),0)
        self.assertEqual(g.update([],p,(100,100),600)['announcement']['kind'],'left')
        result = g.update([],p,(100,100),700,uncertain=True)
        self.assertIsNone(result['camera_edge'])
        self.assertIn('不稳定',result['announcement']['text'])
