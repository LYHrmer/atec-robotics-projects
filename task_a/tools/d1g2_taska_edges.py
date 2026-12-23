"""Camera-derived ascending edges for short, straight D1 approaches.

All distances are measured along the gravity-levelled body heading. This
local map assumes straight travel. Clear it after a reset or heading change.
No known step count, step spacing, terrain labels or world pose are used.
"""
import math
import numpy as np

from .d1g2_taska_depth import DepthProfile, DT, K_TASK_A


class EdgeMap:
    """Keep visible risers in a local odometry frame through the optical blind zone."""
    def __init__(self, K=K_TASK_A, pitch=30.):
        self.profile = DepthProfile(K, pitch)
        self.last_tick = -1
        self.last_v = self.travel = 0.
        self.clear()

    def clear(self):
        self.tracks = []
        self.pending = None

    def measure(self, depth, gravity):
        """Find vertical faces and estimate each rise from its two flat neighbours."""
        x,h,valid = self.profile._cloud(depth, gravity)
        valid &= (x>.52) & (x<2.65) & (h>-.86) & (h<-.13)
        # Going up the image means moving from near to far. A riser gives
        # multiple heights with almost constant forward distance.
        face = (valid[1:] & valid[:-1] & (np.abs(np.diff(x,axis=0))<.003)
                & (np.diff(h,axis=0)<-.002))
        row,col = np.nonzero(face)
        if len(row)<5:
            return []
        pos = (x[row,col]+x[row+1,col])*.5
        order = np.argsort(pos)
        detections = []
        for group in np.split(order, np.flatnonzero(np.diff(pos[order])>.024)+1):
            if np.unique(col[group]).size<5 or np.ptp(pos[group])>.034:
                continue
            edge = float(np.median(pos[group]))
            dx = x-edge
            low = valid & (dx<-.009) & (dx>-.17)
            high = valid & (dx>.009) & (dx<.17)
            both = (low.sum(0)>=2) & (high.sum(0)>=2)
            if both.sum()<5:
                continue
            before, after = h[low & both],h[high & both]
            bottom, top = np.median(before), np.median(after)
            if not .031 <= top-bottom <= .059:
                continue
            if max(np.ptp(before), np.ptp(after))>.008:
                continue
            inside = valid & (abs(dx)<.018) & (h>bottom+.003) & (h<top-.003)
            if (inside.sum(0)>=2).sum()>=5:
                detections.append((edge,float(top-bottom)))
        return detections

    def state(self):
        valid = sorted(t for t in self.tracks if t[3]>=2)
        edges = [(float(t[0]-self.travel),float(t[1])) for t in valid]
        return dict(confirmed=bool(edges),edges=edges,
                    distance=edges[0][0] if edges else None,
                    height=edges[0][1] if edges else None,
                    age_ms=(self.last_tick-valid[0][2])*20 if valid else None)

    def update(self, tick, velocity, gravity, depth=None):
        """One call per 20 ms tick. New optical-Z frames at 10 Hz, delayed 40 ms."""
        if tick!=self.last_tick+1 or not math.isfinite(velocity):
            raise ValueError('Expected consecutive control ticks and finite speed')
        if tick:
            self.travel += (velocity+self.last_v)*(.5*DT)
        self.last_v,self.last_tick = velocity,tick
        self.tracks = [t for t in self.tracks if
                       -.38 <= t[0]-self.travel <= 2.75 and
                       tick-t[2] <= (300 if t[3]>=2 else 12)]
        if self.pending is not None and tick>=self.pending[0]+2:
            at, hits = self.pending
            self.pending = None
            for pos,rise in hits:
                matches = [t for t in self.tracks if t[2]!=at and
                           abs(t[0]-pos)<.085 and abs(t[1]-rise)<.01]
                if not matches:
                    self.tracks.append([pos,rise,at,1])
                else:
                    track = min(matches,key=lambda t: abs(t[0]-pos))
                    track[:] = [.35*track[0]+.65*pos, .5*(rise+track[1]),at,track[3]+1]
        if depth is not None:
            if tick%5:
                raise ValueError('Expected a new 10 Hz depth frame')
            self.pending = tick, [(self.travel+x,h) for x,h in self.measure(depth,gravity)]
        return sorted((float(pos-self.travel),float(rise)) for pos,rise,_,n in self.tracks if n>=2)
