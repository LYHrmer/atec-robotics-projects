"""Optional D1 perceptive residual for simulated Task A. No Isaac/CUDA dependency."""
import numpy as np
from .d1g2_taska_depth import StepTracker, level_axes
from .d1g2_taska_env import ACTION_SCALES

# These directions reproduce the 4 cm P1 preparation, swing and return prior.
OFFSETS = np.array([.17,-.205])
BREAKS = np.array([[.190,.145,-.020,-.095],[.250,.150,.065,.005]])
TARGETS = np.array([[[-.10,.20,3.25],[0.,-.24,3.25],[.03,-.06,3.25]],
                    [[-.10,.20,1.9],[.14,-.32,1.9],[.05,-.10,1.9]]])
NORM = np.array([.10,.24,3.25,.14,.32,1.9])


def prior(distance,speed,low_speed=True):
    if distance is None or speed<=0:
        return np.zeros(6)
    s = distance - OFFSETS - .018 - .10*(speed-.95)
    # Task A's rough-ground speeds are below the original P1 training range.
    # Advance only front preparation. Never alter the navigation command.
    if low_speed:
        s[0] -= .013*np.clip((.60-speed)/.10,0.,1.)
    a = np.clip(.5 + (BREAKS-s[:,None])/.025,0.,1.)
    return np.einsum('ij,ijk->ik',a[:,:-1]-a[:,1:],TARGETS).ravel()


def encode(body, wheel, status, last, low_speed=True):
    d = status['distance']
    ref = prior(d,body[0],low_speed)
    obs = np.concatenate((body,[wheel,1. if d is None else np.clip(d*2,-1.,1.),
                                  (status['height'] or 0.)*25.,float(d is not None)],
                          ref/NORM, last/NORM)).astype('f')
    if obs.shape != (24,) or not np.isfinite(obs).all():
        raise ValueError('Expected finite P1 state')
    return obs,ref


class Actor:
    """Load only the six-gain deterministic P1 MLP. No pickle or training state."""
    def __init__(self, path):
        self.layers = []
        with np.load(path,allow_pickle=False) as f:
            if f['schema'].item()!='D1-P1-gains-v1':
                raise ValueError('Unknown P1 observation/action contract')
            for i,shape in enumerate(((32,24),(32,32),(6,32))):
                w,b = f[f'w{i}'], f[f'b{i}']
                if w.shape!=shape or b.shape!=(shape[0],) or not np.isfinite(w).all() or not np.isfinite(b).all():
                    raise ValueError('Invalid P1 parameters')
                self.layers.append((w,b))

    def __call__(self, x):
        for i,(w,b) in enumerate(self.layers):
            x = w @ x + b
            if i<2:
                x = np.tanh(x)
        return np.clip(x,-1.,1.)


def combine(action,delta):
    """Physical rad / rad / rad/s per axle to ATEC order. Preserve hips and arm."""
    a = np.asarray(action).copy()
    delta = np.asarray(delta)
    if (a.shape!=(23,) or a.dtype.kind!='f' or delta.shape!=(6,) or
            not np.isfinite(delta).all() or not np.isfinite(a).all()):
        raise ValueError('Invalid action or delta')
    ids = np.array([1,2,4,5,7,8,10,11,12,13,14,15])
    a[ids] += delta[[0,1,0,1,3,4,3,4,2,2,5,5]] / np.asarray(ACTION_SCALES)[ids]
    return a


class TaskALift:
    """Keep the 331D actor unchanged. Apply a separate optional, simulated correction."""
    def __init__(self, K, pitch, actor, mode, sequence=False, terrain_timing=None):
        if mode not in ('shadow','assist'):
            raise ValueError(mode)
        if terrain_timing is not None and not sequence:
            raise ValueError('A timing policy requires successive-edge tracking')
        self.mode,self.actor = mode,actor
        self.timed = terrain_timing is not None
        self.sequence = None
        if sequence:
            from .d1g2_taska_edges import EdgeMap
            self.tracker = EdgeMap(K,pitch)
            if self.timed:
                from .d1g2_taska_timing import TimedLift, TimingPolicy
                self.sequence = TimedLift(actor, TimingPolicy(terrain_timing))
            else:
                from .d1g2_taska_sequence import SequenceLift
                self.sequence = SequenceLift(actor)
        else:
            self.tracker = StepTracker(K,pitch)
        self.last = np.zeros(6)
        self.previous = np.zeros(2)

    def step(self, tick, proprio, command, action, depth=None, enabled=True):
        p = np.asarray(proprio)
        if p.shape!=(81,) or not np.isfinite(p).all():
            raise ValueError('Expected Task A 81D proprioception')
        gravity = p[9:12]
        tr = self.tracker
        reason = None
        if not enabled:
            reason = 'navigation_veto'
        elif command[0] <= 0. or abs(command[2]) > .25:
            reason = 'stop_or_turn'
        elif np.linalg.norm(gravity) < .5 or -gravity[2] < .5*np.linalg.norm(gravity):
            reason = 'tilt'
        if reason is not None:
            tr.clear()
            tr.update(tick,0.,gravity)
            self.last.fill(0.)
            self.previous.fill(0.)
            if self.timed:
                self.sequence.reset()
            elif self.sequence is not None:
                self.sequence.last.fill(0.)
            return np.asarray(action).copy(), dict(**tr.state(), tick=tick, mode=self.mode,
                    proposed_delta=self.last.tolist(), applied=False, disabled=reason)
        v = float(p[:3] @ level_axes(gravity)[:,0])
        tr.update(tick,v,gravity,depth)
        status = tr.state()
        # Mean wheel target of the running ATEC base+1999 substitutes for P0.
        # Convert ATEC's wheel action units through rad/s to P0 normalized units.
        wheels = np.asarray(action)[12:16].reshape(2,2).mean(1)*5./20.
        pitch = np.arctan2(gravity[0],np.hypot(gravity[1],gravity[2]))
        body = np.array([command[0],v,command[0]-v,pitch*10.,p[4]*.3,
                         p[47:51].mean()/15.,*self.previous])
        if self.sequence is not None:
            delta = self.sequence.step(body,float(wheels.mean()),status['edges'])
            if self.timed:
                status['timing_plans'] = [
                    dict(distance_m=d, height_m=h, retract_m=trigger.tolist())
                    for d,h,trigger in self.sequence.plans]
        else:
            obs,ref = encode(body,float(wheels.mean()),status,self.last)
            if not .034<=tr.height<=.046:
                ref.fill(0.)
            delta = ref*self.actor(obs)
        result = combine(action,delta) if self.mode=='assist' else np.asarray(action).copy()
        self.last = delta
        self.previous = result[12:16].reshape(2,2).mean(1)*5./20.
        status.update(tick=tick, mode=self.mode, proposed_delta=delta.tolist(),
                      applied=bool(self.mode=='assist' and np.any(delta)))
        return result,status
