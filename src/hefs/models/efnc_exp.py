"""EFNC-Exp: immutable expert priors and uncertainty-aware weighted SODA."""
import numpy as np
from .core import Base, Rule
from .weighted_soda import WeightedSODA

class EFNCExp(Base):
    def __init__(self,n_features,gamma=3.,respect_uncertainty=True,**kwargs):
        super().__init__(n_features,weighting='lofo',**kwargs); self.soda=WeightedSODA(gamma,True,self.floor); self.respect=respect_uncertainty; self.prior_id=1; self.retired=set()
    def activation(self,x,r):
        """Eq. 6, 10-11, crisp endpoints Table 3: min/max. The Eq.11
        input is 1-impact so high reported relevance means high influence.
        """
        a=np.exp(-.5*((x-r.center)/r.sigma)**2); w=1-r.weights; e=1. if r.mode=='AND' else 0.
        b=np.minimum(np.minimum(np.maximum(w,a),np.maximum(1-w,e)),np.maximum(a,e))
        return float(b.min() if r.mode=='AND' else b.max())
    def add_expert_rule(self,center,sigma,weights,label,connector='AND'):
        c=self._x(center); s=self._x(sigma); w=self._x(weights); label,_=self._feedback(label,0.)
        if np.any(s<=0) or np.any((w<0)|(w>1)) or not np.any(w>0) or connector not in ('AND','OR'):raise ValueError('invalid expert rule')
        rid=f'E{self.prior_id:03d}'; self.prior_id+=1
        self.priors.append(Rule(rid,c.copy(),s.copy(),w.copy(),connector,0,np.zeros(2),source='expert',m2=np.zeros(self.d)))
        self.fixed[rid]=2*label-1
        if self.rls.v is not None:self.rls.resize([r.id for r in self.all_rules],self.fixed)
        return rid
    def _sync(self):
        old={r.id:r for r in self.rules}; rules=[]
        for i,c,s,n in zip(self.soda.ids,self.soda.centers,self.soda.sigmas,self.soda.support):
            rid=f'R{i:04d}'; r=old.get(rid)
            if r is None:
                r=self._new(c,s,n,np.zeros(2),id=rid); r.mode=self._mode(i); self.events.append((self.t,'birth',rid))
            r.center=c.copy(); r.sigma=s.copy(); r.support=int(n); r.weights=self.sep.w.copy(); rules.append(r)
        self.rules=rules; self._trim()
        # SODA focal plane IDs can return after disappearing; coefficients are
        # initialized anew on reappearance rather than reusing stale state.
        for rid in old.keys()-{r.id for r in self.rules}:self.events.append((self.t,'retire',rid))
    def fit(self,X,y,uncertainty=None):
        X,y,u=self._fit(X,y,uncertainty,weighted=self.respect); self.soda.fit(X,self.sep.w); self._sync(); self._rlsfit(X,y); return self
    def learn_one(self,x,y,uncertainty=0.):
        x=self._x(x); y,u=self._feedback(y,uncertainty); self.t+=1; p=u if self.respect else 0.
        self.sep.update(x,y,1-p); self.sep.compute(); self.soda.update(x,self.sep.w); self._sync()
        return dict(self._learn(x,y,p),event='update')
    def snapshot(self):
        rows=super().snapshot()
        # SODA modes may aggregate/reassign DA planes; the current labels and
        # uncertainty averages are not tracked at this level in this demo.
        for r in rows:r['cloud_impurity']=None;r['average_uncertainty']=None
        return rows
