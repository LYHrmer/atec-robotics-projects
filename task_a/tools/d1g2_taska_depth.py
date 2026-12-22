"""Task A and Mac D1 shared, simulator-only RGB-D depth geometry.

No dependence on Isaac, MuJoCo or OpenCV. K is in OpenCV pixel centres.
All ranges here are optical-axis depth in metres, never distance along a ray.
"""
from __future__ import annotations
import math
import numpy as np

R_BODY_CAMERA = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
T_BODY_CAMERA = np.array([0.4075, 0., 0.10])


def body_camera_rotation(mount_pitch_deg=0.):
    """Fixed camera-to-body rotation; positive pitch points the camera down.

    The zero-pitch optical +Z axis is body +X. Left-multiplying by body
    R_y(+pitch) changes it to [cos(pitch), 0, -sin(pitch)]. This is the mount
    setting only; it does not measure or correct the robot's attitude.
    """
    pitch = float(mount_pitch_deg)
    if not math.isfinite(pitch):
        raise ValueError("mount_pitch_deg must be finite")
    angle = math.radians(pitch)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]]) @ R_BODY_CAMERA


# Captured intrinsics from Task A full_course_02 and speed_070_050_02.
# The live runner always passes its current matrix, already centre-corrected.
K_TASK_A = np.array([[732.999267578125, 0.,319.5], [0.,732.999267578125,239.5], [0.,0.,1.]])
US = np.arange(96, 545, 56)
VS = np.arange(3, 480, 4)
DT = .02


def pixels(K):
    k = np.asarray(K, float)
    if (k.shape != (3,3) or not np.isfinite(k).all() or min(k[0,0], k[1,1]) <= 0
            or not np.allclose(k[2], [0.,0.,1.]) or k[0,1]!=0 or k[1,0]!=0):
        raise ValueError("Expected a finite rectified pinhole K")
    u,v = np.meshgrid(US, VS)
    return np.stack(((u-k[0,2])/k[0,0], (v-k[1,2])/k[1,1], np.ones_like(u)), -1)


def level_axes(gravity):
    g = np.asarray(gravity, float)
    if g.shape != (3,) or not np.isfinite(g).all() or np.linalg.norm(g) < .5:
        raise ValueError("Invalid projected gravity")
    up = -g / np.linalg.norm(g)
    forward = np.array([1.,0.,0.]) - up[0]*up
    if np.linalg.norm(forward) < .5:
        raise ValueError("Heading is undefined at high tilt")
    forward /= np.linalg.norm(forward)
    return np.stack((forward,np.cross(up,forward),up),axis=1)


class DepthProfile:
    """Look for a small, straight, upward step supported by multiple image columns."""
    def __init__(self, K=K_TASK_A, pitch=30.):
        self.xyz_per_z = pixels(K) @ body_camera_rotation(pitch).T

    def _cloud(self, depth, gravity):
        z = np.asarray(depth)
        if z.shape == (480,640):
            z = z[np.ix_(VS,US)]
        if z.shape != self.xyz_per_z.shape[:2]:
            raise ValueError("Expected 480x640 camera-Z depth or the configured sample grid")
        valid = np.isfinite(z) & (z > .15) & (z < 3.0)
        xyz = (T_BODY_CAMERA + self.xyz_per_z*np.where(valid,z,0.)[:,:,None]) @ level_axes(gravity)
        x,h = xyz[:,:,0],xyz[:,:,2]
        return x,h,valid

    def survey(self, depth, gravity):
        """Diagnostic only. Count successive visible horizontal treads, near to far.

        A descending riser can be hidden. Never infer a tread width or a free
        path from missing depth. The return value is not a control target.
        """
        x,h,valid = self._cloud(depth,gravity)
        valid &= (x>.52) & (x<2.7)
        rows = np.flatnonzero(valid.sum(axis=1)>=5)[::-1]
        if len(rows)<9:
            return None
        def median_rows(a):
            return np.nanmedian(np.where(valid[rows],a[rows],np.nan),axis=1)
        px,pz = median_rows(x),median_rows(h)
        split = np.flatnonzero((np.diff(rows)!=-1) | (abs(np.diff(pz))>.0025)) + 1
        levels = [float(np.median(pz[s])) for s in np.split(np.arange(len(rows)),split)
                  if len(s)>=3 and np.ptp(px[s])>.035 and np.ptp(pz[s])<.006]
        if len(levels)<3:
            return None
        dif = np.diff(levels)
        rise = float(np.median(dif))
        if .043 <= abs(rise) <= .215 and np.max(abs(dif-rise)) < .012:
            return dict(direction='up' if rise>0 else 'down', rise_m=rise,
                        visible_levels=len(levels))
        return None

    def measure(self, depth, gravity):
        x,h,valid = self._cloud(depth,gravity)
        valid &= (x>.52) & (x<2.45) & (h<-.22) & (h>-.85)
        if valid.sum() < 60:
            return None
        # Horizontal plateaus must agree across columns. Reject single-plane
        # slopes, drop-offs, occlusions and discontinuities without a riser.
        bottom,top = np.percentile(h[valid], [8,92])
        if not .025 < top-bottom < .065:
            return None
        low = valid & (abs(h-bottom)<.003)
        high = valid & (abs(h-top)<.003)
        face = valid & (h>bottom+.003) & (h<top-.003)
        cols = (low.sum(0)>=4) & (high.sum(0)>=4) & (face.sum(0)>=2)
        if cols.sum()<5 or (low | high).sum()<.76*valid.sum():
            return None
        riser = x[face & cols]
        edge = float(np.median(riser))
        if (np.percentile(abs(riser-edge),90)>.015 or
                np.percentile(x[low & cols],98)>edge+.009 or
                np.percentile(x[high & cols],2)<edge-.009):
            return None
        return edge, float(np.median(h[high])-np.median(h[low]))


class StepTracker:
    """Single edge in the local forward direction. One call per 50 Hz tick."""
    def __init__(self, K=K_TASK_A, pitch=30.):
        self.profile = DepthProfile(K,pitch)
        self.travel = self.last_v = 0.
        self.last_tick = -1
        self.clear()

    def clear(self):
        self.fixes = []
        self.stairs = None
        self.anchor = self.sample = self.pending = None
        self.height = 0.

    @property
    def distance(self):
        return self.anchor-self.travel if self.anchor is not None else None

    def update(self, tick, velocity, gravity, depth=None):
        if tick != self.last_tick+1 or not math.isfinite(velocity):
            raise ValueError("Expected consecutive control ticks and finite speed")
        if tick:
            self.travel += (velocity+self.last_v)*(.5*DT)
        self.last_v, self.last_tick = velocity,tick
        self.stairs = None
        dx = self.distance
        if self.anchor is not None and (dx<-.32 or tick-self.sample>160 or dx>2.6):
            self.clear()
        if self.pending is not None and tick >= self.pending[0]+2:
            t,pos,h = self.pending
            self.pending = None
            if self.fixes and (t-self.fixes[-1][0]>10 or abs(pos-self.fixes[-1][1])>.04
                               or abs(h-self.fixes[-1][2])>.009):
                self.fixes.clear()
            self.fixes = (self.fixes+[(t,pos,h)])[-4:]
            if len(self.fixes)>=2:
                self.anchor,self.height = np.median(self.fixes,axis=0)[1:]
                self.sample = t
        # Ignore new edges while crossing this one. A single stale observation
        # cannot start a new approach or keep a track alive indefinitely.
        if depth is not None:
            if tick%5:
                raise ValueError("Expected a new 10 Hz depth frame")
            survey = self.profile.survey(depth,gravity)
            if survey is not None:
                self.clear()
                self.stairs = survey
                return None
        if depth is not None and (self.distance is None or self.distance>.80):
            hit = self.profile.measure(depth,gravity)
            if hit is not None:
                self.pending = (tick,self.travel+hit[0],hit[1])
        return self.distance

    def state(self):
        return dict(distance=self.distance, height=self.height if self.anchor is not None else None,
                    age_ms=None if self.sample is None else 20*(self.last_tick-self.sample),
                    confirmed=self.anchor is not None, stairs=self.stairs)
