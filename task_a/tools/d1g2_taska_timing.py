"""Once-per-observed-riser timing decisions for the frozen six-gain P1 actor."""
import numpy as np
from .d1g2_taska_lift import OFFSETS, TARGETS, NORM, BREAKS

SCHEMA = 'D1-timing-ppo-v1'
# The old phase *shape* around the retract transition, with the trigger subtracted.
SHAPE = BREAKS - BREAKS[:,1:2]
FEATURES = 6


def features(body,edges,i):
    d,rise = edges[i]
    # Neighbour geometry comes only from confirmed depth returns.
    before = min(.60, d-edges[i-1][0]) if i else .60
    after = min(.60, edges[i+1][0]-d) if i+1<len(edges) else .60
    return np.array([(body[0]-.625)*5., (rise-.045)*200.,
                     (.60-before)/.30, (.60-after)/.30,
                     np.clip(body[2]*3.,-1.,1.), np.clip(body[3],-1.,1.)],float)


class TimingPolicy:
    """The deterministic mean of a Gaussian high-level policy."""
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as data:
            if data['schema'].item()!=SCHEMA:
                raise ValueError('Unexpected timing policy')
            self.weight,self.bias = data['weight'],data['bias']
        if self.weight.shape!=(2,FEATURES) or self.bias.shape!=(2,) or not (
                np.isfinite(self.weight).all() and np.isfinite(self.bias).all()):
            raise ValueError('Invalid timing policy')

    def __call__(self,obs):
        return self.weight @ obs+self.bias


class TimedLift:
    """Learn absolute retract distances, retaining only the lower-level swing shape."""
    def __init__(self,actor,policy):
        self.actor,self.policy = actor,policy
        self.reset()

    def reset(self):
        self.last = np.zeros(6)
        self.plans = []

    def step(self,body,wheel,edges):
        if body[0] <= 0.:
            self.reset()
            return self.last
        planned = []
        for i,(d,rise) in enumerate(edges):
            # Horizon is outside all possible motor windows. Once made, a
            # decision follows the measured edge, even in the near blind zone.
            if d>.62 or not .034<=rise<=.055:
                continue
            match = next((m for m in self.plans if abs(m[0]-d)<.085),None)
            if match is None:
                raw = self.policy(features(body,edges,i))
                trigger = .16+.08*np.tanh(raw)
            else:
                trigger = match[2]
            planned.append((d,rise,trigger))
        self.plans = planned
        delta = np.zeros(6)
        used = [False,False]
        for d,rise,trigger in planned:
            phase = d-OFFSETS-trigger
            a = np.clip(.5+(SHAPE-phase[:,None])/.025,0.,1.)
            ref = np.einsum('ij,ijk->ik',a[:,:-1]-a[:,1:],TARGETS).ravel()
            if not np.any(ref):
                continue
            obs = np.concatenate((body,[wheel,np.clip(2*d,-1.,1.),25.*rise,1.],
                                  ref/NORM,self.last/NORM)).astype('f')
            action = ref*self.actor(obs)
            for axle in (0,1):
                sl = slice(3*axle,3*axle+3)
                if not used[axle] and np.any(ref[sl]):
                    delta[sl] = action[sl]
                    used[axle] = True
        self.last = delta
        return delta
