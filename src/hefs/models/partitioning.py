"""ADPA-style batch initialization and incremental LOFO, reused from the independent ENFS-Uni0 educational revision."""
import numpy as np

class Separability:
    """Dy-Brodley single-feature or LOFO, full class Welford moments."""
    def __init__(self,d,mode='lofo'):
        self.d=d; self.mode=mode; self.stats={}; self.weights=np.ones(d)
    def update(self,x,y):
        n,m,M=self.stats.get(y,(0,np.zeros(self.d),np.zeros((self.d,self.d))))
        delta=x-m; m=m+delta/(n+1)
        self.stats[y]=(n+1,m,M+np.outer(delta,x-m))
    def compute(self):
        if len(self.stats)<2 or self.d==1: return self.weights.copy()
        N=sum(n for n,_,_ in self.stats.values())
        mean=sum(n*m for n,m,_ in self.stats.values())/N
        Sw=sum(M/max(n-1,1) for n,_,M in self.stats.values())/len(self.stats)
        Sb=sum(n*np.outer(m-mean,m-mean) for n,m,_ in self.stats.values())/N
        if self.mode=='single':
            J=np.maximum(0,np.diag(Sb)/(np.diag(Sw)+1e-8)); self.weights=J/J.max() if J.max()>1e-12 else np.ones(self.d)
        else:
            J=[]
            for k in range(self.d):
                mask=np.arange(self.d)!=k; A=Sw[np.ix_(mask,mask)]; B=Sb[np.ix_(mask,mask)]
                J.append(max(0,float(np.trace(np.linalg.solve(A+1e-8*np.eye(len(A)),B)))))
            J=np.asarray(J); self.weights=1-(J-J.min())/J.max() if J.max()>1e-12 else np.ones(self.d)
        return np.clip(self.weights,0,1).copy()


def adpa_initial(X):
    """Density ranking, nearest-neighbor chain, local peaks, cloud filtering.
    Euclidean distance throughout; deterministic tie handling, singleton guard.
    """
    U,counts=np.unique(X,axis=0,return_counts=True)
    if len(U)==1: return U.copy(),np.zeros(len(X),int)
    D=np.linalg.norm(U[:,None]-U[None,:],axis=2)
    density=counts/np.maximum((D**2)@counts,1e-12)
    pos=int(np.argmax(density)); order=[pos]; remaining=np.ones(len(U),bool); remaining[pos]=False
    for _ in range(len(U)-1):
        pos=int(np.argmin(np.where(remaining,D[pos],np.inf))); order.append(pos); remaining[pos]=False
    peaks=[order[0]]
    for i in range(1,len(order)-1):
        if density[order[i]]>density[order[i-1]] and density[order[i]]>=density[order[i+1]]: peaks.append(order[i])
    if density[order[-1]]>density[order[-2]]: peaks.append(order[-1])
    centers=U[peaks]
    def assign(C): return np.argmin(np.linalg.norm(X[:,None]-C[None,:],axis=2),axis=1)
    for _ in range(len(centers)+1):
        labels=assign(centers); groups=[X[labels==i] for i in range(len(centers))]
        kept=[g for g in groups if len(g)>=2] or [max(groups,key=len)]
        C=np.stack([g.mean(0) for g in kept]); n=np.array([len(g) for g in kept]);
        if len(C)<=2: centers=C; break
        dist=np.linalg.norm(C[:,None]-C[None,:],axis=2); ds=dist[np.triu_indices(len(C),1)]
        for _ in range(2): ds=ds[ds<=ds.mean()+1e-12]
        radius=float(ds.mean()/2) if len(ds) else 0.
        dens=n/np.maximum((dist**2)@n,1e-12)
        ids=[i for i in range(len(C)) if not any((dist[i,j]<radius and (dens[j]>dens[i] or (dens[j]==dens[i] and j<i))) for j in range(len(C)) if i!=j)]
        centers=C[ids or [int(np.argmax(dens))]]
        if len(centers)==len(groups): break
    return centers,assign(centers)


