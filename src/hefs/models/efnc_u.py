"""EFNC-U: class-aware cloud allocation plus uncertainty-scaled RLS."""
import numpy as np
from .core import Base
from .weighted_soda import WeightedSODA, distances

class EFNCU(Base):
    def __init__(self,n_features,gamma=3.,birth_uncertainty=.20,respect_uncertainty=True,**kwargs):
        if gamma<=0 or not 0<=birth_uncertainty<=.5:raise ValueError('invalid SSODA-U configuration')
        super().__init__(n_features,weighting='single',**kwargs); self.gamma=gamma; self.birth_uncertainty=birth_uncertainty; self.respect=respect_uncertainty
    def fit(self,X,y,uncertainty=None):
        X,y,U=self._fit(X,y,uncertainty); self.unit_sum=np.sum(self._unit(X),axis=0); ones=np.ones(self.d)
        soda=WeightedSODA(self.gamma,False,self.floor).fit(X,ones); idx=soda.labels(X)
        for j in range(len(soda.ids)):
            mask=idx==j; g=X[mask]
            if not len(g):continue
            c=g.mean(0); m2=((g-c)**2).sum(0); s=np.sqrt(m2/len(g)) if len(g)>1 else np.maximum(X.std(0),self.floor)
            self.rules.append(self._new(c,s,len(g),np.bincount(y[mask],minlength=2),m2,float(U[mask].sum())))
        self._trim(); self._rlsfit(X,y); return self
    @staticmethod
    def _unit(X):
        X=np.atleast_2d(X); n=np.linalg.norm(X,axis=1,keepdims=True);return np.divide(X,n,out=np.zeros_like(X),where=n>1e-12)
    def _radii(self):
        return max(np.sqrt(2*self.m2.sum()/self.n)/self.gamma,1e-8),max(np.sqrt(max(0,1-np.sum((self.unit_sum/self.n)**2)))/self.gamma,1e-8)
    def allocate(self,x,y,u):
        """Use SODA proximity, majority class and Eq. 35. Exact ties at zero
        admitted explicitly so pure clouds can receive certain samples.
        """
        x=self._x(x); y,u=self._feedback(y,u); rm,ra=self._radii(); C=np.stack([r.center for r in self.rules]); M,A=distances(x,C,np.ones(self.d)); M,A=M[0]/rm,A[0]/ra
        near=np.argsort(M+A,kind='stable'); eligible=[i for i in near if M[i]<1 and A[i]<1 and self.rules[i].majority==y]
        valid=[i for i in eligible if not self.respect or u<self.rules[i].impurity or (u==0 and self.rules[i].impurity==0)]
        if valid:return 'assign',int(valid[0]),[self.rules[i].id for i in eligible]
        return ('reject' if self.respect and u>self.birth_uncertainty else 'birth'),None,[self.rules[i].id for i in eligible]
    def learn_one(self,x,y,uncertainty=0.):
        x=self._x(x); y,u=self._feedback(y,uncertainty); self.t+=1; action,i,eligible=self.allocate(x,y,u); rid=None
        # Excluded uncertain clouds do not change unsupervised density moments.
        if action!='reject':
            self._global(x); self.unit_sum+=self._unit(x)[0]
            if action=='assign':r=self.rules[i]; r.update(x,y,u,self.floor)
            else:
                r=self._new(x,np.maximum(np.sqrt(self.m2/self.n),self.floor),1,np.eye(2)[y],u=u); self.rules.append(r); self._trim()
            rid=r.id
        self.sep.update(x,y); self._weights(); self.events.append((self.t,action,rid))
        return dict(self._learn(x,y,u if self.respect else 0.),event=action,rule_id=rid,candidates=eligible)
