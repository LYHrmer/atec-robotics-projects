"""NumPy integration tests for optional learned P1 timing. No Isaac import."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .d1g2_taska_depth import K_TASK_A
from .d1g2_taska_lift import Actor, TaskALift
from .d1g2_taska_sequence import SequenceLift
from .d1g2_taska_timing import FEATURES, SCHEMA, TimedLift, TimingPolicy
from .test_d1g2_taska_edges import render


class TimingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'timing.npz'
        # Freeze P1 at gain one so all differences come from timing.
        actor = self.path.with_name('actor.npz')
        np.savez(actor,schema='D1-P1-gains-v1',
                 w0=np.zeros((32,24),dtype='f'),b0=np.zeros(32,dtype='f'),
                 w1=np.zeros((32,32),dtype='f'),b1=np.zeros(32,dtype='f'),
                 w2=np.zeros((6,32),dtype='f'),b2=np.ones(6,dtype='f'))
        self.actor = Actor(actor)
        self.proprio = np.zeros(81,dtype='f')
        self.proprio[0],self.proprio[11] = .7,-1.
        self.action = np.linspace(-.35,.35,23,dtype='f')
        self.cmd = [.7,0.,0.]

    def make(self, mode='assist', gain=1.):
        weights = np.zeros((2,FEATURES))
        weights[:,1] = gain
        np.savez(self.path,schema=SCHEMA,weight=weights,bias=np.zeros(2))
        driver = TaskALift(K_TASK_A,30.,self.actor,mode,sequence=True,terrain_timing=self.path)
        self.assertIsInstance(driver.sequence,TimedLift)
        return driver

    def approach(self, driver, count=130):
        # One confirmation pair. The treads disappear into the camera blind zone.
        records = []
        for i in range(count):
            z = None
            if i in (0,5):
                z,_ = render([(1.30+.30*j-.014*i,.05) for j in range(3)])
            out,state = driver.step(i,self.proprio,self.cmd,self.action,z)
            json.dumps(state,allow_nan=False)
            keep = [0,3,6,9,*range(16,23)]
            np.testing.assert_array_equal(out[keep],self.action[keep])
            self.assertEqual(state['applied'],not np.array_equal(out,self.action))
            records.append(state)
        return records

    def test_timing_changes_front_and_rear_retraction(self):
        early = self.approach(self.make())
        late = self.approach(self.make(gain=-1.))
        self.assertTrue(any(r['applied'] for r in early))
        for calf in (1,4):
            def first(records):
                return next(r['tick'] for r in records if r['proposed_delta'][calf]<-.05)
            self.assertLess(first(early),first(late))
        plans = [r['timing_plans'][0] for r in early if r['timing_plans']]
        self.assertTrue(plans)
        np.testing.assert_allclose([p['retract_m'] for p in plans],
                                   .16+.08*np.tanh(1.),atol=.0001)

    def test_shadow_does_not_apply_and_veto_clears_plans(self):
        for mode in ('assist','shadow'):
            for stop in ('veto','zero','turn'):
                with self.subTest(mode=mode,stop=stop):
                    driver = self.make(mode)
                    records = self.approach(driver,68)
                    self.assertEqual(any(r['applied'] for r in records),mode=='assist')
                    self.assertTrue(any(records[-1]['proposed_delta']))
                    self.assertTrue(driver.sequence.plans)
                    cmd = [0. if stop=='zero' else .7,0.,.4 if stop=='turn' else 0.]
                    out,state = driver.step(68,self.proprio,cmd,self.action,enabled=stop!='veto')
                    self.assertFalse(state['applied'])
                    np.testing.assert_array_equal(out,self.action)
                    self.assertEqual(driver.sequence.plans,[])
                    self.assertFalse(np.any(driver.sequence.last))
                    _,state = driver.step(69,self.proprio,self.cmd,self.action)
                    self.assertFalse(state['confirmed'])
                    self.assertEqual(state['timing_plans'],[])

    def test_legacy_mode_and_invalid_policy(self):
        driver = TaskALift(K_TASK_A,30.,self.actor,'assist',sequence=True)
        self.assertIsInstance(driver.sequence,SequenceLift)
        with self.assertRaises(ValueError):
            TaskALift(K_TASK_A,30.,self.actor,'shadow',terrain_timing=self.path)
        for schema,shape,value in [('wrong',(2,FEATURES),0.),(SCHEMA,(1,FEATURES),0.),
                                   (SCHEMA,(2,FEATURES),np.nan)]:
            np.savez(self.path,schema=schema,weight=np.full(shape,value),bias=np.zeros(2))
            with self.assertRaises(ValueError):
                TimingPolicy(self.path)


if __name__=='__main__':
    unittest.main()
