"""Select a separate visible or remembered riser per axle. Simulation only."""
import numpy as np


class SequenceLift:
    """Schedule the shared P1 actor while successive front/rear phases overlap.

    No course identifier, edge count, starting pose or tread pitch is needed.
    The 5 cm timing offsets were calibrated in the lightweight D1 simulator.
    """
    def __init__(self, actor):
        self.actor = actor
        self.last = np.zeros(6)

    def step(self, body, wheel, edges):
        from .d1g2_taska_lift import encode
        delta = np.zeros(6)
        active = [False,False]
        climbing = any(d < .145 for d,h in edges if .046 < h <= .055)
        lead = .040 if climbing else .018*np.clip((.75-body[0])/.10,0.,1.)
        for distance,rise in edges:
            if not .034 <= rise <= .055 or distance > .54 or distance < -.31:
                continue
            for axle in (0,1):
                if active[axle]:
                    continue
                # First in-range edge along the forward heading owns this axle.
                # Shift the original single-step phase as the body pitches up.
                shift = (lead,.064)[axle] if rise>.046 else 0.
                state = dict(distance=distance-shift,height=rise)
                obs,ref = encode(body,wheel,state,self.last)
                sl = slice(3*axle,3*axle+3)
                if np.any(ref[sl]):
                    delta[sl] = self.actor(obs)[sl]*ref[sl]
                    active[axle] = True
            if all(active):
                break
        self.last = delta
        return delta
