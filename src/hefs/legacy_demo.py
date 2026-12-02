"""Deterministic, prequential educational experiments; never train on true online labels in noisy runs."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES=['Sensor A','Sensor B','Noise']
WARM=160
COLORS=['#7891a9','#138a80','#c98b43','#8555a5','#344e80']

def stream(model,seed,n=700,warm=WARM):
    rng=np.random.default_rng(seed); y=rng.integers(0,2,n); X=np.empty((n,3));
    # Sparse positive subclass in initial batch. Independent expert specification.
    if model=='gen':
        y[:warm]=rng.binomial(1,.17,warm); y[:2]=[0,1]
        # Broad negative distribution and a rare, compact positive region.
        X[:,0]=np.where(y==1,.75,.28)+rng.normal(0,.12,n)
        X[:,1]=np.where(y==1,.67,.40)+rng.normal(0,.15,n)
        X[:,2]=rng.uniform(.05,.95,n)
        # Input distribution changes gradually; class mapping remains similar.
        phase=np.clip((np.arange(n)-warm-100)/150,0,1)
        X[:,0]+=.10*phase; X[:,1]-=.12*phase
    elif model=='u':
        # Two class distributions with moderate overlap and gradual displacement.
        X[:,0]=np.where(y==1,.72,.28)+rng.normal(0,.14,n)
        X[:,1]=np.where(y==1,.63,.36)+rng.normal(0,.14,n)
        X[:,2]=rng.uniform(.05,.95,n)
        phase=np.clip((np.arange(n)-warm-110)/150,0,1); X[:,0]+=.12*phase
    elif model=='exp':
        # Two positive regions. Rare expert region becomes common in stream.
        # Expert knows the generative center (.80,.18) beforehand.
        rare=(y==1)&(rng.random(n)<np.where(np.arange(n)<warm,.00,.65))
        X[:,0]=np.where(y==1,.72,.29)+rng.normal(0,.09,n)
        X[:,1]=np.where(y==1,.78,.28)+rng.normal(0,.09,n)
        X[rare,0]=rng.normal(.80,.06,rare.sum()); X[rare,1]=rng.normal(.18,.06,rare.sum()); X[:,2]=rng.uniform(.05,.95,n)
    else:raise ValueError('unknown model')
    X=np.clip(X,0,1)
    u=np.zeros(n); observed=y.copy()
    if model!='gen':
        # Heterogeneous annotator uncertainty; conditionally simulated label noise.
        u[warm:]=rng.choice([0.,.05,.15,.30,.45],n-warm,p=[.35,.20,.15,.15,.15]); observed[warm:]=y[warm:]^(rng.random(n-warm)<u[warm:]).astype(int)
    return X,y,observed,u

def variants(model):
    if model=='gen':return [('eta=0',dict(eta=0)),('eta=1',dict(eta=1)),('eta=2',dict(eta=2)),('eta=4',dict(eta=4))]
    if model=='u':return [('Blind labels',dict(respect_uncertainty=False)),('EFNC-U',dict(respect_uncertainty=True)),('Clean labels (reference)',dict(respect_uncertainty=True,clean=True))]
    return [('No expert / blind',dict(respect_uncertainty=False,expert=False)),('Uncertainty only',dict(respect_uncertainty=True,expert=False)),('Expert + uncertainty',dict(respect_uncertainty=True,expert=True)),('Expert / blind',dict(respect_uncertainty=False,expert=True))]

def run(model,seed,options,n=700,warm=WARM,connector='alternating'):
    if n<=warm or warm<20:raise ValueError('require n>warmup>=20')
    X,y,obs,u=stream(model,seed,n,warm); opt=options.copy(); clean=opt.pop('clean',False); expert=opt.pop('expert',False)
    if clean:obs=y.copy();u=np.zeros(n)
    if model=='gen':
        from .models.efnn_gen import EFNNGen as cls
    elif model=='u':
        from .models.efnc_u import EFNCU as cls
    else:
        from .models.efnc_exp import EFNCExp as cls
    m=cls(3,seed=seed,connector=connector,**opt)
    if expert:m.add_expert_rule([.80,.18,.5],[.13,.13,.3],[1,1,0],1,'AND')
    if model=='gen':m.fit(X[:warm],obs[:warm])
    else:m.fit(X[:warm],obs[:warm],u[:warm])
    initial=m.snapshot(); log=[]; weights=[]; snapshots=[]; example=None; exp=None
    for t in range(warm,n):
        pred=m.predict_one(X[t]); e=m.explain(X[t]); last_explanation=e; last_snapshot=m.snapshot() if t==n-1 else None;
        if model=='exp' and expert and X[t,0]>.72 and X[t,1]<.28 and example is None:example=(t,X[t].copy(),e,m.snapshot())
        out=m.learn_one(X[t],int(obs[t])) if model=='gen' else m.learn_one(X[t],int(obs[t]),float(u[t]))
        log.append(dict(t=t,prediction=pred,truth=int(y[t]),observed=int(obs[t]),uncertainty=float(u[t]),correct=int(pred==y[t]),n_data=len(m.rules),n_prior=len(m.priors),**{k:v for k,v in out.items() if k!='candidates'})); weights.append(m.sep.w.copy()); snapshots.append(m.snapshot())
    if example is None:example=(n-1,X[-1],last_explanation,last_snapshot)
    return dict(model=m,initial=initial,log=log,weights=np.asarray(weights),snapshots=snapshots,example=example,X=X,y=y,observed=obs,u=u,warm=warm)

def rolling(a,k=60):return np.array([a[max(0,i-k+1):i+1].mean() for i in range(len(a))])
def savefig(fig,p):fig.tight_layout();fig.savefig(p,dpi=150,bbox_inches='tight');plt.close(fig)
def summarize(r):
    l=r['log']; ok=np.array([v['correct'] for v in l]); return dict(accuracy=float(ok.mean()),last60=float(ok[-60:].mean()),initial_data=sum(v['source']=='data' for v in r['initial']),final_data=l[-1]['n_data'],prior=l[-1]['n_prior'],births=sum(v['event']=='birth' for v in l),rejected=sum(v['event']=='reject' for v in l),label_error=float(np.mean(r['observed'][r['warm']:]!=r['y'][r['warm']:])))

def plots(model,runs,out):
    fig,ax=plt.subplots(figsize=(9,4));
    for i,(name,r) in enumerate(runs.items()):
        a=np.array([v['correct'] for v in r['log']]); ax.plot(np.arange(len(a))+r['warm'],rolling(a),label=name,color=COLORS[i],lw=1.8)
    ax.set(title='Prequential accuracy (rolling 60 observations)',xlabel='Stream observation',ylabel='Accuracy',ylim=(0,1.04));ax.legend(loc='lower right',fontsize=8);ax.grid(alpha=.2);savefig(fig,out/'accuracy.png')
    key={'gen':'eta=2','u':'EFNC-U','exp':'Expert + uncertainty'}[model]; r=runs[key]; m=r['model']; l=r['log']; t=np.array([x['t'] for x in l]);
    fig,ax=plt.subplots(figsize=(8,3.8));
    for j,name in enumerate(NAMES):ax.plot(t,r['weights'][:,j],label=name,color=COLORS[j],lw=1.6)
    ax.set(title='Incremental feature relevance',xlabel='Stream observation',ylabel='Impact',ylim=(-.03,1.03));ax.legend();ax.grid(alpha=.2);savefig(fig,out/'feature_relevance.png')
    fig,ax=plt.subplots(figsize=(8,3.8));
    ax.step(t,[z['n_data'] for z in l],where='post',label='Data-driven rules',color=COLORS[1]);ax.step(t,[z['n_prior'] for z in l],where='post',label='Prior rules',color=COLORS[2]);ax.legend();ax.set(title='Evolving rule base',xlabel='Stream observation',ylabel='Count');ax.grid(alpha=.2);savefig(fig,out/'rule_evolution.png')
    # Memberships for initial and final models. Prior Gaussian lines dashed.
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),sharey=True); grid=np.linspace(0,1,301)
    for ax,rows,title in zip(axes,[r['initial'],m.snapshot()],['Initial','Final']):
        for q in rows:
            ax.plot(grid,np.exp(-.5*((grid-q['center'][0])/q['sigma'][0])**2),color='#c98b43' if q['source']!='data' else '#138a80',ls='--' if q['source']!='data' else '-',alpha=.8 if q['source']!='data' else .35)
        ax.set(title=title,xlabel='Sensor A',ylim=(0,1.04));ax.grid(alpha=.15)
    axes[0].set_ylabel('Membership');fig.suptitle('Gaussian premises: data rules (teal) vs fixed priors (amber)');savefig(fig,out/'memberships.png')
    # Exact local contributions. Example pre-update for expert; final-state for others.
    step,x,e,rows=r['example']; vals=sorted(e['rules'],key=lambda q:abs(q['contribution']),reverse=True); top=vals[:8]; remaining=sum(q['contribution'] for q in vals[8:]); names=['Bias']+[q['id']+' ('+q['source']+')' for q in top]+(['Other rules'] if len(vals)>8 else []); v=[e['bias']]+[q['contribution'] for q in top]+([remaining] if len(vals)>8 else [])
    fig,ax=plt.subplots(figsize=(8,4.2));ax.barh(names,v,color=['#7891a9']+['#c98b43' if q['source']!='data' else '#138a80' for q in top]+(['#7891a9'] if len(vals)>8 else []));ax.invert_yaxis();ax.axvline(0,color='black',lw=.8);ax.set(title=f"Local additive explanation | score={e['score']:.3f}, class={e['prediction']}",xlabel='Signed contribution');savefig(fig,out/'local_explanation.png')
    (out/'local_explanation.json').write_text(json.dumps({'t':int(step),'x':x.tolist(),**e},indent=2))
    (out/'rules_full.txt').write_text('\n\n'.join(m.show_rules(NAMES,0))+'\n');(out/'rules_compact.txt').write_text('\n\n'.join(m.show_rules(NAMES,.2))+'\n')
    # A visual IF-THEN rule card from real parameters, never fabricated.
    q=next((v for v in m.snapshot() if v['source']!='data'),max(m.snapshot(),key=lambda v:v['support'])); fig,axes=plt.subplots(1,3,figsize=(10,3.5),sharey=True)
    for j,ax in enumerate(axes):
        ax.plot(grid,np.exp(-.5*((grid-q['center'][j])/q['sigma'][j])**2),color=COLORS[1] if q['source']=='data' else COLORS[2],lw=2);ax.fill_between(grid,0,np.exp(-.5*((grid-q['center'][j])/q['sigma'][j])**2),alpha=.12); ax.set(title=f"{NAMES[j]}\nimpact={q['weights'][j]:.3f}",xlabel=f"c={q['center'][j]:.3f}, sigma={q['sigma'][j]:.3f}",ylim=(0,1.05)); ax.grid(alpha=.15)
    axes[0].set_ylabel('Membership');fig.suptitle(f"{q['id']} | {q['source'].upper()} | {q['mode']} | THEN signed coefficient={q['coefficient']:+.3f}");savefig(fig,out/'rule_card.png')
    if model=='gen':
        ranking=m.ranking; picked={p.parent for p in m.priors}; fig,ax=plt.subplots(figsize=(8,max(3,len(ranking)*.35)));ax.barh([v[0] for v in ranking],[v[1] for v in ranking],color=[COLORS[2] if v[0] in picked else COLORS[0] for v in ranking]);ax.invert_yaxis();ax.axvline(0,color='black',lw=.7);ax.set(title='Initial specificity ranking (amber = selected generalist)',xlabel='Raw specificity at alpha=0.5');savefig(fig,out/'generalist_selection.png')
    if model=='u':
        fig,ax=plt.subplots(figsize=(8,3.8)); events=['assign','birth','reject']; vals=[sum(q['event']==ev for q in l) for ev in events];ax.bar(events,vals,color=[COLORS[1],COLORS[2],COLORS[0]]);ax.set(title='SSODA-U allocation decisions',ylabel='Online observations');
        for i,v in enumerate(vals):ax.text(i,v+3,str(v),ha='center');
        savefig(fig,out/'allocation.png')
        rs=sorted(m.snapshot(),key=lambda q:q['average_uncertainty'] or 0); fig,ax=plt.subplots(figsize=(9,4));ax.bar([q['id'] for q in rs],[q['average_uncertainty'] for q in rs],label='Mean expert uncertainty',color=COLORS[1]);ax.scatter(range(len(rs)),[q['cloud_impurity'] for q in rs],label='Majority-class impurity',color=COLORS[2]);ax.tick_params(axis='x',rotation=70,labelsize=7);ax.legend();ax.set(title='Two distinct notions of rule uncertainty',ylabel='Uncertainty / impurity');savefig(fig,out/'rule_uncertainty.png')
    if model=='exp':
        fig,ax=plt.subplots(figsize=(8,4));ids=[q['id'] for q in m.snapshot() if q['source']=='expert'];
        for rid in ids:
            coeff=[next(q['coefficient'] for q in snap if q['id']==rid) for snap in r['snapshots']];ax.plot(t,coeff,label=rid+' fixed',lw=2,color=COLORS[2]);
        data_ids=set.intersection(*[set(q['id'] for q in snap if q['source']=='data') for snap in r['snapshots']]);
        for i,rid in enumerate(sorted(data_ids)[:4]):ax.plot(t,[next(q['coefficient'] for q in snap if q['id']==rid) for snap in r['snapshots']],label=rid+' adaptive',alpha=.7)
        ax.legend();ax.set(title='Expert consequent stays fixed; data consequents evolve',xlabel='Stream observation',ylabel='Signed coefficient');ax.grid(alpha=.2);savefig(fig,out/'expert_invariance.png')
        fig,ax=plt.subplots(figsize=(6,5));ax.scatter(r['X'][:r['warm'],0],r['X'][:r['warm'],1],c=r['y'][:r['warm']],cmap='coolwarm',s=12,alpha=.45);ax.scatter(r['X'][r['warm']:,0],r['X'][r['warm']:,1],c=r['y'][r['warm']:],cmap='coolwarm',s=9,alpha=.2);from matplotlib.patches import Ellipse
        for q in r['initial']:
            if q['source']=='expert':ax.add_patch(Ellipse(q['center'][:2],4*q['sigma'][0],4*q['sigma'][1],fill=False,lw=2.5,color='#c98b43',label='Expert prior (±2 sigma)'))
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Sensor A',ylabel='Sensor B',title='Prior knowledge for unseen positive region');ax.legend();savefig(fig,out/'expert_geometry.png')
    # Persistent rule trajectory: only IDs that really exist at every step.
    common=set.intersection(*[set(q['id'] for q in snap if q['source']=='data') for snap in r['snapshots']]);
    if common:
        rid=max(sorted(common),key=lambda rid:abs(next(q['coefficient'] for q in r['snapshots'][-1] if q['id']==rid)-next(q['coefficient'] for q in r['snapshots'][0] if q['id']==rid)))
        rows=[next(q for q in snap if q['id']==rid) for snap in r['snapshots']];fig,axs=plt.subplots(2,1,figsize=(8,5.4),sharex=True)
        axs[0].plot(t,[q['center'][0] for q in rows],label='Center A',color=COLORS[1]);axs[0].plot(t,[q['sigma'][0] for q in rows],label='Sigma A',color=COLORS[2]);axs[0].legend();axs[0].set_ylabel('Premise parameter');axs[1].plot(t,[q['coefficient'] for q in rows],color=COLORS[0]);axs[1].axhline(0,color='black',lw=.6);axs[1].set(xlabel='Stream observation',ylabel='Signed consequent');fig.suptitle(rid+' | Persistent data rule');savefig(fig,out/'persistent_rule.png')
    # Persist event audit and results.
    fields=list(l[0]); fields=list(dict.fromkeys(k for row in l for k in row));
    with (out/'stream_log.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(l)
    (out/'initial_rules.json').write_text(json.dumps(r['initial'],default=lambda v:v.tolist(),indent=2));(out/'final_rules.json').write_text(json.dumps(m.snapshot(),default=lambda v:v.tolist(),indent=2))

DEFAULT_MODEL='exp'
MODELS=['gen','u','exp']
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,default=DEFAULT_MODEL);p.add_argument('--seeds',type=int,nargs='+',default=[42,0,1]);p.add_argument('--n',type=int,default=700);p.add_argument('--warmup',type=int,default=WARM);p.add_argument('--output',default='example_output');p.add_argument('--diagnostic',action='store_true',help='EFNN-Gen only: unbounded prior and full covariance gain');a=p.parse_args();
    if a.diagnostic and a.model!='gen':p.error('--diagnostic applies to EFNN-Gen only')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);summary=[];first={}
    for seed in a.seeds:
        for name,opt in variants(a.model):
            if a.diagnostic:opt={**opt,'prior_clip':False,'rcond':1e-7,'constrained':False}
            r=run(a.model,seed,opt,a.n,a.warmup); row=dict(model=a.model,seed=seed,variant=name,**summarize(r));summary.append(row);print(row,flush=True)
            if seed==a.seeds[0]:first[name]=r
    plots(a.model,first,out)
    with (out/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print('Saved',out)
if __name__=='__main__':main()
