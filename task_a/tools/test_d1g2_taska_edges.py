"""Independent pinhole tests for the local D1 edge map. NumPy is sufficient."""
import unittest

import numpy as np

from .d1g2_taska_depth import US, VS
from .d1g2_taska_edges import EdgeMap


def render(edges, pitch=0., roll=0., slope=0.):
    """Cast pinhole rays against test tread planes and vertical risers."""
    u,v = np.meshgrid((US-319.5)/732.999267578125,(VS-239.5)/732.999267578125)
    cp,sp = np.cos(pitch),np.sin(pitch)
    cr,sr = np.cos(roll),np.sin(roll)
    body = np.array([[cp,sp*sr,sp*cr],[0.,cr,-sr],[-sp,cp*sr,cp*cr]])
    x0,_,z0 = body @ [.4075,0.,.10]
    z0 += .45
    c = np.cos(np.pi/6)
    dx,_,dz = np.einsum('ij,jkl->ikl',body,np.stack([c-.5*v,-u,-.5-c*v]))
    depth = np.full_like(u,np.inf)
    start,level = 0.,0.
    for end,rise in [*edges,(6.,0.)]:
        # Test both the tread and the vertical face in optical Z units.
        plane = (z0-level+slope*(start-x0))/(slope*dx-dz)
        x = x0+dx*plane
        depth = np.where((start<=x)&(x<end),np.minimum(depth,plane),depth)
        if rise>0.:
            edge = (end-x0)/dx
            z = z0+edge*dz
            depth = np.where((z>=level)&(z<=level+rise),np.minimum(depth,edge),depth)
        start,level = end,level+rise
    return depth.astype('f'),-body[2]


class EdgeTests(unittest.TestCase):
    def test_visibility_and_pose(self):
        tracker = EdgeMap()
        edges = [(1.10,.040),(1.37,.050),(1.71,.045)]
        for pitch,roll in ((0.,0.),(-.04,.08),(.035,-.02)):
            z,g = render(edges,pitch,roll)
            np.testing.assert_allclose(tracker.measure(z,g),edges,atol=.001)
            frame = np.zeros((480,640),np.float32)
            frame[np.ix_(VS,US)] = z
            np.testing.assert_allclose(tracker.measure(frame,g),edges,atol=.001)

    def test_no_fabricated_edges(self):
        tracker = EdgeMap()
        for grade in (0.,.07,-.07,.17):
            self.assertEqual(tracker.measure(*render([],slope=grade)),[])
        for rise in (.018,-.05,.085):
            self.assertEqual(tracker.measure(*render([(1.2,rise)])),[])
        z,g = render([(1.2,.04)])
        z[:,4:] = np.nan
        self.assertEqual(tracker.measure(z,g),[])

    def test_delay_confirmation_tracking_and_blind_zone(self):
        tracker = EdgeMap()
        for tick in range(181):
            ground_truth = [(1.28+.30*i-.01*tick,.05) for i in range(4)]
            z,g = render(ground_truth) if tick<=45 else (None,[0.,0.,-1.])
            sensed = tracker.update(tick,.50,g,z if tick%5==0 else None)
            if tick<7:
                self.assertEqual(sensed,[])
            elif tick==7:
                np.testing.assert_allclose(sensed,ground_truth[:3],atol=.001)
            elif 40<=tick<166:
                np.testing.assert_allclose(sensed,ground_truth,atol=.001)
            elif tick==180:
                np.testing.assert_allclose(sensed,ground_truth[1:],atol=.001)

    def test_expiry_and_reset(self):
        tracker = EdgeMap()
        z,g = render([(1.25,.04)])
        for tick in range(310):
            sensed = tracker.update(tick,0.,g,z if tick in (0,20,25) else None)
            self.assertEqual(len(sensed),int(27<=tick<=325))
        for tick in range(310,327):
            sensed = tracker.update(tick,0.,g)
        self.assertEqual(sensed,[])
        tracker.update(327,0.,g)
        tracker.clear()
        with self.assertRaises(ValueError):
            tracker.update(329,0.,g)


class SequenceTests(unittest.TestCase):
    def test_sequence_mode_and_veto(self):
        import json
        from .d1g2_taska_depth import K_TASK_A
        from .d1g2_taska_lift import TaskALift
        p = np.zeros(81,dtype='f')
        p[0],p[11] = .7,-1.
        action = np.linspace(-.5,.5,23,dtype='f')
        cmd = [.7,0.,0.]
        keep = [0,3,6,9,*range(16,23)]
        for mode in ('shadow','assist'):
            driver = TaskALift(K_TASK_A,30.,lambda x: np.ones(6),mode,sequence=True)
            both = False
            for i in range(96):
                frame = None
                if i%5==0:
                    frame,_ = render([(1.3+.30*k-.014*i,.05) for k in range(4)])
                out,state = driver.step(i,p,cmd,action,frame)
                json.dumps(state,allow_nan=False)
                if mode=='shadow':
                    np.testing.assert_array_equal(out,action)
                np.testing.assert_array_equal(out[keep],action[keep])
                delta = state['proposed_delta']
                if delta[2] and delta[5]:
                    both = True
                    self.assertEqual(state['applied'],mode=='assist')
                    if mode=='assist':
                        self.assertFalse(np.array_equal(out,action))
            self.assertTrue(both)
            out,state = driver.step(96,p,cmd,action,enabled=False)
            np.testing.assert_array_equal(out,action)
            self.assertEqual(state['edges'],[])
            self.assertFalse(state['applied'])
            _,state = driver.step(97,p,cmd,action)
            self.assertFalse(state['confirmed'])


if __name__ == '__main__':
    unittest.main()
