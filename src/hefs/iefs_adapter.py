"""Optional explicit IEFS plugin adapter. No IEFS code is copied into HEFS.

Preserves product/probabilistic-sum for Gen/U versus the distinct lattice
min/max operator of Exp. A scalar signed score s is represented as [-s,+s].
This is not a probability. The native decision uses the frozen dot product,
including the native zero-score tie convention. No model is held by callbacks.
"""
from functools import partial
import numpy as np
from iefs import FuzzyRule, RuleBase, AdapterPlugin, AdapterRegistry
from .models import EFNNGen, EFNCU, EFNCExp
from .models.core import neuron
from .feedback import capabilities


def lattice(a, impact, connector):
    # Identical calculation to EFNCExp.activation, with memberships precomputed.
    w=1-impact; e=1. if connector=='AND' else 0.
    b=np.minimum(np.minimum(np.maximum(w,a),np.maximum(1-w,e)),np.maximum(a,e))
    return float(b.min() if connector=='AND' else b.max())


def _decision(z,scores,coef):
    return int(np.r_[1.,z]@coef > 0)


class HEFSSnapshotAdapter:
    def __init__(self,model):self.model=model;self.capabilities=capabilities(model)
    def snapshot(self):
        m=self.model
        if m.rls.v is None:raise RuntimeError('fit model before taking a snapshot')
        rows=m.snapshot();v=np.array(m.rls.v,float,copy=True);v.setflags(write=False)
        if m.rls.ids!=['bias']+[r['id'] for r in rows] or len(rows)+1!=len(v):raise RuntimeError('rule / consequent alignment failure')
        rules=[]
        for row in rows:
            op=partial(lattice,connector=row['mode']) if type(m) is EFNCExp else partial(neuron,mode=row['mode'])
            c=row['coefficient'];detail=('lattice min/max' if type(m) is EFNCExp else 'product / probabilistic sum')+'; source='+row['source']
            rules.append(FuzzyRule(row['id'],row['center'],row['sigma'],row['weights'],row['mode'],np.array([-c,c]),op,row['support'],detail))
        return RuleBase(tuple(rules),(0,1),np.array([-v[0],v[0]]),normalize=False,name=self.capabilities.model,
                        score_semantics='signed additive score s encoded as [-s,+s]; not calibrated probabilities',native_decision=partial(_decision,coef=v),
                        identity_semantics='native IDs; EFNC-Exp SODA plane IDs may reappear, no uninterrupted lineage implied')


gen_plugin=AdapterPlugin(EFNNGen,HEFSSnapshotAdapter,description='HEFS automatic generalist preservation')
u_plugin=AdapterPlugin(EFNCU,HEFSSnapshotAdapter,description='HEFS uncertain annotations')
exp_plugin=AdapterPlugin(EFNCExp,HEFSSnapshotAdapter,description='HEFS expert rules and uncertain annotations')


def register_iefs_adapters(registry=None):
    """Explicitly register the three audited exact model types, returning registry."""
    r=AdapterRegistry() if registry is None else registry
    for spec in (gen_plugin,u_plugin,exp_plugin):r.register(spec)
    return r
