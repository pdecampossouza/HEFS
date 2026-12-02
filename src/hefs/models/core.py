"""Shared educational components for the thesis HITL classifiers.
Independent equation-guided implementations; not original experiment code.
"""
from dataclasses import dataclass
import numpy as np
from .partitioning import adpa_initial
from .weighted_soda import WeightedSODA, distances
from .specificity import gaussian_specificity

@dataclass
class Rule:
    id: str
    center: np.ndarray
    sigma: np.ndarray
    weights: np.ndarray
    mode: str
    support: int
    counts: np.ndarray
    uncertainty_sum: float = 0.
    source: str = 'data'
    m2: np.ndarray = None
    parent: str = ''
    @property
    def majority(self): return int(np.argmax(self.counts))
    @property
    def impurity(self): return 1-float(self.counts.max()/max(self.counts.sum(),1))
    @property
    def uncertainty(self): return self.uncertainty_sum/max(self.support,1)
    def update(self,x,y,u,floor):
        n=self.support+1; delta=x-self.center; self.center=self.center+delta/n
        self.m2=self.m2+delta*(x-self.center); self.support=n
        self.sigma=np.maximum(np.sqrt(np.maximum(self.m2/n,0)),floor)
        self.counts[y]+=1; self.uncertainty_sum+=u


def neuron(a,w,mode):
    """Product/probabilistic-sum endpoint cases of the uni-nullneuron."""
    if mode=='AND': return float(np.prod(1-w*(1-a)))
    if mode=='OR': return float(1-np.prod(1-w*a))
    raise ValueError('mode must be AND or OR')

class WeightedSeparability:
    """Recursive class moments; label certainty weights for EFNC-Exp.
    Overall mean is unweighted, as in EFNC-Exp Sec. 3.1.1.
    Uses population covariance and ridge regularization for singular scatters.
    """
    def __init__(self,d,kind='lofo'):
        self.d=d; self.kind=kind; self.n=0; self.mean=np.zeros(d); self.stats={}; self.w=np.ones(d)
    def update(self,x,y,certainty=1.):
        self.n+=1; self.mean+=(x-self.mean)/self.n
        if certainty==0:return
        n,m,M=self.stats.get(y,(0.,np.zeros(self.d),np.zeros((self.d,self.d))))
        delta=x-m; q=n+certainty; new=m+certainty*delta/q
        self.stats[y]=(q,new,M+certainty*np.outer(delta,x-new))
    def compute(self):
        if len(self.stats)<2 or self.d==1:return self.w.copy()
        SW=sum(M/max(n,1e-12) for n,m,M in self.stats.values())
        SB=sum(n*np.outer(m-self.mean,m-self.mean) for n,m,M in self.stats.values())
        if self.kind=='single':
            J=np.maximum(0,np.diag(SB)/(np.diag(SW)+1e-8)); w=J/J.max() if J.max()>1e-12 else np.ones(self.d)
        else:
            vals=[]
            for k in range(self.d):
                mask=np.arange(self.d)!=k; A=SW[np.ix_(mask,mask)]; B=SB[np.ix_(mask,mask)]
                vals.append(max(0,float(np.trace(np.linalg.solve(A+1e-8*np.eye(len(A)),B)))))
            J=np.array(vals); w=1-(J-J.min())/J.max() if J.max()>1e-12 else np.ones(self.d)
        self.w=np.clip(w,0,1); return self.w.copy()

class RLS:
    """Scalar signed consequents; stable full information update with frozen rows.
    Uncertainty scales the innovation, NOT the covariance update. When prior
    rules are fixed, use the unmasked covariance gain and mask only coefficients.
    """
    def __init__(self,forgetting=1.,q0=1000.):
        if not 0<forgetting<=1 or q0<=0:raise ValueError('invalid RLS settings')
        self.ff=forgetting; self.q0=q0; self.ids=[]; self.v=None; self.P=None; self.constrained=False
    def fit(self,Z,y,ids,fixed=None):
        self.ids=['bias',*ids]; self.v=np.linalg.pinv(Z,rcond=1e-7)@y; self.P=self.q0*np.eye(len(self.ids))
        for k,v in (fixed or {}).items():self.v[self.ids.index(k)]=v
    def resize(self,ids,fixed=None):
        new=['bias',*ids]; old={i:k for k,i in enumerate(self.ids)}; v=np.zeros(len(new)); P=self.q0*np.eye(len(new))
        a=[i for i,k in enumerate(new) if k in old]; b=[old[new[i]] for i in a]
        v[a]=self.v[b]; P[np.ix_(a,a)]=self.P[np.ix_(b,b)]
        for k,val in (fixed or {}).items():v[new.index(k)]=val
        self.ids=new; self.v=v; self.P=P
    def update(self,z,y,u=0.,fixed=None):
        zz=z.copy()
        if self.constrained:
            for k in (fixed or {}):zz[self.ids.index(k)]=0.
        pz=self.P@zz; denom=self.ff+zz@pz
        if denom<=0 or not np.isfinite(denom):raise FloatingPointError('invalid RLS denominator')
        gain=pz/denom; err=float(y-z@self.v); masked=gain.copy()
        for k in (fixed or {}):masked[self.ids.index(k)]=0.
        self.v+=masked*err*(1-u)
        P=(self.P-np.outer(pz,pz)/denom)/self.ff; self.P=(P+P.T)/2
        for k,val in (fixed or {}).items():self.v[self.ids.index(k)]=val
        if not np.isfinite(self.v).all() or not np.isfinite(self.P).all():raise FloatingPointError('nonfinite RLS state')
        return {'innovation':err,'update_norm':float(np.linalg.norm(masked*err*(1-u))),'certainty':1-u}

class Base:
    def __init__(self,d,seed=42,sigma_floor=.045,forgetting=.99,max_rules=20,connector='alternating',weighting='lofo'):
        if d<1 or sigma_floor<=0 or max_rules<1 or connector not in ('AND','OR','alternating'):raise ValueError('invalid settings')
        self.d=d; self.floor=sigma_floor; self.budget=max_rules; self.connector=connector
        self.rng=np.random.default_rng(seed); self.rules=[]; self.priors=[]; self.fixed={}; self.next_id=1; self.sep=WeightedSeparability(d,weighting); self.rls=RLS(forgetting); self.events=[]; self.t=0; self.width=np.ones(d); self.initial_n=0
    def _mode(self,i): return ('AND' if i%2 else 'OR') if self.connector=='alternating' else self.connector
    def _x(self,x):
        x=np.asarray(x,float)
        if x.shape!=(self.d,) or not np.isfinite(x).all():raise ValueError('invalid sample')
        return x
    def _feedback(self,y,u):
        if y not in (0,1) or not np.isfinite(u) or not 0<=u<=.5:raise ValueError('binary labels, uncertainty in [0,.5] required')
        return int(y),float(u)
    def _new(self,c,s,n,counts,m2=None,u=0.,id=None):
        k=self.next_id; self.next_id+=1
        return Rule(id or f'R{k:04d}',np.asarray(c,float).copy(),np.maximum(s,self.floor).copy(),self.sep.w.copy(),self._mode(k),int(n),np.asarray(counts,float).copy(),float(u),'data',np.zeros(self.d) if m2 is None else np.asarray(m2,float).copy())
    @property
    def all_rules(self):return self.rules+self.priors
    def activation(self,x,r):
        return neuron(np.exp(-.5*((x-r.center)/r.sigma)**2),r.weights,r.mode)
    def _z(self,x):
        return np.r_[1.,[self.activation(x,r) for r in self.all_rules]]
    def score(self,x):return float(self._z(self._x(x))@self.rls.v)
    def predict_one(self,x):return int(self.score(x)>0)
    def predict(self,X):return np.array([self.predict_one(x) for x in X])
    def _fit(self,X,y,u=None,weighted=False):
        X=np.asarray(X,float); y=np.asarray(y); u=np.zeros(len(X)) if u is None else np.asarray(u,float)
        if self.t or X.ndim!=2 or X.shape[1]!=self.d or len(X)<2 or len(y)!=len(X) or u.shape!=(len(X),) or not np.isfinite(X).all():raise ValueError('invalid warm-up')
        for x,t,p in zip(X,y,u):
            t,p=self._feedback(t,p); self.sep.update(x,t,1-p if weighted else 1.)
        self.sep.compute(); self.t=self.initial_n=len(X); self.mean=X.mean(0); self.m2=np.sum((X-self.mean)**2,axis=0); self.n=len(X)
        return X,y.astype(int),u
    def _rlsfit(self,X,y):self.rls.fit(np.stack([self._z(x) for x in X]),2*y-1,[r.id for r in self.all_rules],self.fixed)
    def _global(self,x):
        self.n+=1; delta=x-self.mean; self.mean+=delta/self.n; self.m2+=delta*(x-self.mean)
    def _weights(self):
        self.sep.compute()
        for r in self.rules:r.weights=self.sep.w.copy()
    def _trim(self):
        while len(self.rules)>self.budget:
            j=min(range(len(self.rules)),key=lambda i:(self.rules[i].support,self.rules[i].id)); self.events.append((self.t,'retire',self.rules[j].id)); self.rules.pop(j)
    def _learn(self,x,y,u):
        self.rls.resize([r.id for r in self.all_rules],self.fixed)
        return self.rls.update(self._z(x),2*y-1,u,self.fixed)
    def explain(self,x):
        z=self._z(self._x(x)); con=z*self.rls.v
        return {'prediction':int(con.sum()>0),'score':float(con.sum()),'bias':float(con[0]),'rules':[{'id':r.id,'source':r.source,'activation':float(a),'coefficient':float(v),'contribution':float(c)} for r,a,v,c in zip(self.all_rules,z[1:],self.rls.v[1:],con[1:])]}
    def snapshot(self):
        return [{'id':r.id,'source':r.source,'parent':r.parent,'center':r.center.copy(),'sigma':r.sigma.copy(),'weights':r.weights.copy(),'mode':r.mode,'support':r.support,'cloud_impurity':r.impurity if r.support else None,'average_uncertainty':r.uncertainty if r.support else None,'specificity':gaussian_specificity(r.sigma,self.width),'coefficient':float(v)} for r,v in zip(self.all_rules,self.rls.v[1:])]
    def show_rules(self,names=None,min_impact=.2):
        names=names or [f'x{i+1}' for i in range(self.d)]; out=[]
        for r in self.snapshot():
            terms=[f'{name} is Gaussian(c={c:.3f}, sigma={s:.3f}, impact={w:.3f})' for name,c,s,w in zip(names,r['center'],r['sigma'],r['weights']) if w>=min_impact]
            out.append(f"{r['id']} [{r['source']}] IF "+(' '+r['mode']+' ').join(terms or ['[all terms omitted for display]'])+f" THEN signed coefficient={r['coefficient']:+.4f}; support={r['support']}; mean annotation uncertainty={r['average_uncertainty']}; specificity={r['specificity']:.4f}")
        return out
