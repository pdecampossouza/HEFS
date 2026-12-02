"""Equation-guided weighted SODA reconstruction; see docs/METHOD.md.
No original MATLAB source is embedded. The algorithm retains DA-plane moments,
not the full sample history. Current weighted angular spread is approximated
from plane representatives when feature weights evolve.
"""
from dataclasses import dataclass
import numpy as np

EPS=1e-12

def distances(X,Y,w):
    X,Y=np.atleast_2d(X),np.atleast_2d(Y)
    A,B=X*np.sqrt(w),Y*np.sqrt(w)
    aa=np.sum(A*A,axis=1); bb=np.sum(B*B,axis=1)
    dot=A@B.T
    M=np.sqrt(np.maximum(aa[:,None]+bb[None,:]-2*dot,0))
    den=np.sqrt(aa[:,None]*bb[None,:])
    cos=np.divide(dot,den,out=np.zeros_like(dot),where=den>EPS)
    cos[(aa[:,None]<=EPS)&(bb[None,:]<=EPS)]=1
    return M,np.sqrt(np.clip(1-cos,0,2))

@dataclass
class Plane:
    id:int
    n:int
    center:np.ndarray
    m2:np.ndarray
    density:float=0.

    def combine(self, other):
        n=self.n+other.n; delta=other.center-self.center
        self.m2=self.m2+other.m2+delta**2*self.n*other.n/n
        self.center=self.center+delta*other.n/n
        self.n=n; self.density+=other.density

class WeightedSODA:
    def __init__(self,gamma=3.,weighted=True,sigma_floor=0.08):
        if gamma<=0 or sigma_floor<=0: raise ValueError('positive gamma and sigma_floor required')
        self.gamma,self.weighted,self.sigma_floor=gamma,weighted,sigma_floor
        self.planes=[]; self.next_id=1; self.n=0; self.events=[]

    def _weight(self,w): return np.maximum(w,0.) if self.weighted else np.ones_like(w)
    def _new(self,x,n=1,density=0.):
        p=Plane(self.next_id,int(n),x.copy(),np.zeros_like(x),density); self.next_id+=1; return p
    def _centers(self): return np.array([p.center for p in self.planes])
    def _stats(self,x):
        self.n+=1; delta=x-self.mean; self.mean+=delta/self.n; self.m2+=delta*(x-self.mean)
    def _radii(self,w, X=None):
        if X is None:
            X=self._centers(); counts=np.array([p.n for p in self.planes])
        else: counts=np.ones(len(X))
        U=X*np.sqrt(w); norms=np.linalg.norm(U,axis=1)
        unit=np.divide(U,norms[:,None],out=np.zeros_like(U),where=norms[:,None]>EPS)
        avg=np.average(unit,axis=0,weights=counts)
        nonzero=np.average(norms>EPS,weights=counts)
        # Zero vectors: distance to nonzero=1, zero to zero=0.
        angular=max(0.,1-np.dot(avg,avg)-(1-nonzero)**2)
        return max(np.sqrt(max(0.,2*np.dot(w,self.m2/max(self.n,1))))/self.gamma,1e-6),max(np.sqrt(angular)/self.gamma,1e-6)
    def _assign(self,x,w,radii,n=1,density=0.):
        if self.planes:
            M,A=distances(x,self._centers(),w); M,A=M[0]/radii[0],A[0]/radii[1]
            eligible=np.flatnonzero((M<1)&(A<1))
            if len(eligible):
                k=eligible[np.argmin((M+A)[eligible])]; p=self.planes[k]
                p.combine(Plane(p.id,int(n),x.copy(),np.zeros_like(x),density)); return
        self.planes.append(self._new(x,n,density))
    def _merge(self,w,radii):
        while len(self.planes)>1:
            M,A=distances(self._centers(),self._centers(),w); M/=radii[0]; A/=radii[1]
            mask=np.triu((M<.5)&(A<.5),1)
            if not mask.any(): break
            i,j=np.unravel_index(np.argmin(np.where(mask,M+A,np.inf)),mask.shape)
            if self.planes[j].n>self.planes[i].n: i,j=j,i
            self.planes[i].combine(self.planes[j]); self.events.append(('plane_merge',self.planes[i].id,self.planes[j].id)); self.planes.pop(j)
    @staticmethod
    def _density(M,A,counts):
        result=np.zeros(len(counts)); N=counts.sum()
        for D in (M,A):
            proximity=(D**2)@counts
            numerator=counts@proximity
            result+=np.divide(numerator,2*N*proximity,out=np.ones_like(proximity),where=proximity>EPS)
        return counts*result
    def _modes(self,w,radii,offline=False,X=None):
        C=self._centers(); n=np.array([p.n for p in self.planes],float)
        M,A=distances(C,C,w); density=np.array([p.density for p in self.planes]) if offline else self._density(M,A,n)
        near=(M/radii[0]<=2)&(A/radii[1]<=2)
        # deterministic tie resolution, keep locally maximal planes
        order=np.lexsort((np.array([p.id for p in self.planes]),-density)); rank=np.empty(len(order),int); rank[order]=np.arange(len(order))
        peaks=np.array([i for i in order if not np.any(near[i] & (rank<rank[i]))],int)
        membership=np.argmin(M[:,peaks]/radii[0]+A[:,peaks]/radii[1],axis=1)
        self.centers=C[peaks].copy(); self.ids=[self.planes[i].id for i in peaks]
        self.support=[]; self.sigmas=[]
        if X is not None:
            dm,da=distances(X,self.centers,w); lab=np.argmin(dm/radii[0]+da/radii[1],axis=1)
        for j,i in enumerate(peaks):
            ix=np.flatnonzero(membership==j)
            if X is not None and np.any(lab==j):
                rows=X[lab==j]; total=len(rows); var=np.var(rows,axis=0,ddof=1 if total>1 else 0)
            else:
                total=n[ix].sum(); mean=np.average(C[ix],axis=0,weights=n[ix]); var=sum(self.planes[k].m2+self.planes[k].n*(C[k]-mean)**2 for k in ix)/max(total-1,1)
            self.support.append(int(total)); self.sigmas.append(np.maximum(np.sqrt(np.maximum(var,0)),self.sigma_floor))
        self.sigmas=np.array(self.sigmas); self.support=np.array(self.support); self.radii=radii; self.weights=w.copy()
    def fit(self,X,w):
        X=np.asarray(X,float); w=self._weight(np.asarray(w,float))
        self.planes=[]; self.next_id=1; self.n=len(X); self.events=[]; self.mean=X.mean(0); self.m2=np.sum((X-self.mean)**2,axis=0)
        radii=self._radii(w,X); unique,counts=np.unique(X,axis=0,return_counts=True)
        M,A=distances(unique,unique,w); density=self._density(M,A,counts)
        for i in np.argsort(-density,kind='stable'): self._assign(unique[i],w,radii,counts[i],density[i])
        self._modes(w,radii,offline=True,X=X); return self
    def update(self,x,w):
        x=np.asarray(x,float); w=self._weight(np.asarray(w,float)); self.events=[]; self._stats(x)
        radii=self._radii(w); self._assign(x,w,radii); self._merge(w,radii); self._modes(w,radii); return self
    def labels(self,X):
        M,A=distances(X,self.centers,self.weights); return np.argmin(M/self.radii[0]+A/self.radii[1],axis=1)
