"""Replayable simulation of binary expert labels, uncertainty and abstentions."""
from numbers import Integral
import numpy as np
from .feedback import FeedbackEvent, Prediction

class SimulatedExpert:
    """Index by online observation ID. Keep evaluation truth outside the session.

    `observed` may come from the original educational stream. A simulated
    response is only delivered on request; all potential noise and abstentions
    are generated ex ante so policies can be compared on the same realization.
    """
    def __init__(self, observed, uncertainty=None, *, abstain=None):
        a = np.asarray(observed)
        if a.ndim != 1 or not len(a) or not np.issubdtype(a.dtype,np.integer) or not np.isin(a,[0,1]).all():
            raise ValueError('observed must be a nonempty binary integer vector')
        u = np.zeros(len(a)) if uncertainty is None else np.asarray(uncertainty,float)
        b = np.zeros(len(a),bool) if abstain is None else np.asarray(abstain)
        if u.shape != a.shape or not np.isfinite(u).all() or np.any((u<0)|(u>.5)) or b.shape != a.shape or b.dtype != bool:
            raise ValueError('invalid uncertainty or abstention vector')
        self._observed = a.copy(); self._uncertainty = u.copy(); self._abstain = b.copy(); self._served = set()

    @classmethod
    def from_truth(cls, truth, uncertainty, *, abstention_rate=0., seed=42):
        y = np.asarray(truth); u = np.asarray(uncertainty,float)
        if u.ndim==0: u=np.full(y.shape,float(u))
        if y.ndim != 1 or not np.issubdtype(y.dtype,np.integer) or not np.isin(y,[0,1]).all() or u.shape != y.shape or not np.isfinite(u).all() or np.any((u<0)|(u>.5)) or not 0<=abstention_rate<=1:
            raise ValueError('invalid simulation settings')
        rng = np.random.default_rng(seed)
        return cls(y ^ (rng.random(len(y)) < u).astype(int), u, abstain=rng.random(len(y)) < abstention_rate)

    @property
    def requests(self): return len(self._served)

    def respond(self, prediction: Prediction, *, include_uncertainty=True):
        if not isinstance(prediction, Prediction): raise TypeError('expected Prediction')
        i = prediction.observation_id
        if not isinstance(i, Integral) or not 0<=i<len(self._observed) or i in self._served:
            raise ValueError('invalid or duplicate request to simulated expert')
        self._served.add(i)
        if self._abstain[i]: return FeedbackEvent(i, None, source='simulated')
        return FeedbackEvent(i, int(self._observed[i]), float(self._uncertainty[i]) if include_uncertainty else None, source='simulated')
