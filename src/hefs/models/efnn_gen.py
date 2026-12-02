"""EFNN-Gen (EAIS 2022), equation-guided binary demonstration."""
from copy import deepcopy
import numpy as np
from .core import Base
from .partitioning import adpa_initial
from .specificity import gaussian_specificity

class EFNNGen(Base):
    def __init__(self,n_features,eta=2,alpha=.5,purity=.8,prior_clip=True,rcond=1e-3,constrained=True,**kwargs):
        if eta<0 or int(eta)!=eta or not 0<alpha<1 or not 0<purity<=1 or not 0<rcond<1:raise ValueError('invalid generalist parameters')
        super().__init__(n_features,**kwargs); self.eta=int(eta); self.alpha=alpha; self.purity=purity; self.ranking=[]; self.prior_clip=prior_clip; self.rcond=rcond; self.rls.constrained=bool(constrained)
    def fit(self,X,y):
        X,y,_=self._fit(X,y); C,idx=adpa_initial(X)
        for i in range(len(C)):
            G=X[idx==i]
            if not len(G):continue
            c=G.mean(0); m2=((G-c)**2).sum(0); s=np.sqrt(m2/len(G)) if len(G)>1 else np.maximum(X.std(0),self.floor)
            self.rules.append(self._new(c,s,len(G),np.bincount(y[idx==i],minlength=2),m2))
        self._trim(); self._rlsfit(X,y)
        Z=np.stack([self._z(x) for x in X]); self.rls.v=np.linalg.pinv(Z,rcond=self.rcond)@(2*y-1)
        self.ranking=sorted([(r.id,gaussian_specificity(r.sigma,self.width,self.alpha),float(v)) for r,v in zip(self.rules,self.rls.v[1:])],key=lambda q:(q[1],q[0]))
        for k,(rid,sp,coef) in enumerate(self.ranking[:self.eta],1):
            r=deepcopy(next(r for r in self.rules if r.id==rid)); r.parent=rid; r.id=f'G{k:03d}'; r.source='generalist'; self.priors.append(r); self.fixed[r.id]=float(np.clip(coef,-1,1)) if self.prior_clip else coef
        # Explicit implementation choice: retain frozen copies, fit remaining
        # coefficients on the residual so identical initial columns do not
        # artificially double the initial output. Initial predictions match.
        self.rls.resize([r.id for r in self.all_rules],self.fixed)
        Z=np.stack([self._z(x) for x in X]); p=1+len(self.rules)
        target=2*y-1-Z[:,p:]@self.rls.v[p:]; self.rls.v[:p]=np.linalg.pinv(Z[:,:p],rcond=self.rcond)@target
        return self
    def learn_one(self,x,y):
        x=self._x(x); y,_=self._feedback(y,0); self.t+=1; self._global(x); self.sep.update(x,y); self._weights()
        C=np.stack([r.center for r in self.rules]); d=np.linalg.norm(C-x,axis=1); i=int(d.argmin()); r=self.rules[i]
        var=max(self.m2.sum()/self.n,1e-12); D=lambda A:1/(1+np.sum((A-self.mean)**2,axis=-1)/var); dc=D(C); dx=D(x)
        pair=np.linalg.norm(C[:,None]-C[None,:],axis=2); ds=pair[np.triu_indices(len(C),1)]; rad=max(float(ds.mean()/2) if len(ds) else np.sqrt(var/2),self.floor)
        birth=dx>dc.max()+1e-12 or dx<dc.min()-1e-12 or d[i]>rad or r.majority!=y or 1-r.impurity<self.purity
        if birth:
            r=self._new(x,np.maximum(np.sqrt(self.m2/self.n),self.floor),1,np.eye(2)[y]); self.rules.append(r); self.events.append((self.t,'birth',r.id)); self._trim()
        else:r.update(x,y,0,self.floor)
        return dict(self._learn(x,y,0),event='birth' if birth else 'update',rule_id=r.id)
    def snapshot(self):
        rows=super().snapshot()
        for row in rows:row['specificity']=gaussian_specificity(row['sigma'],self.width,self.alpha)
        return rows
