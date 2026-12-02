"""Reproducible research-alpha educational benchmarks, not original paper reproduction.

The three native scenarios use the archived stream generators and variant settings.
The extra query-budget study holds the model and annotation realization fixed.
Evaluation truth is never supplied to HITLSession unless the explicitly privileged
clean-label reference is selected. Bootstrap labels are clean in all scenarios.
"""
from pathlib import Path
import argparse, csv, json, math, sys, platform
import importlib.metadata as md
import numpy as np
from . import __version__, EFNNGen, EFNCU, EFNCExp, HITLSession, ExpertRule, SimulatedExpert, AllLabels, RandomBudget, MarginBudget
from .legacy_demo import stream, variants, rolling


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        fields=list(dict.fromkeys(k for row in rows for k in row));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def metric(y,p):
    y=np.asarray(y);p=np.asarray(p); recalls=[];f1=[]
    for c in (0,1):
        tp=int(((y==c)&(p==c)).sum());fn=int(((y==c)&(p!=c)).sum());fp=int(((y!=c)&(p==c)).sum())
        if tp+fn==0:raise ValueError('both evaluation classes required')
        recalls.append(tp/(tp+fn));f1.append(2*tp/(2*tp+fn+fp))
    return dict(accuracy=float((y==p).mean()),balanced_accuracy=float(np.mean(recalls)),macro_f1=float(np.mean(f1)),last60_accuracy=float((y[-60:]==p[-60:]).mean()))


def run_one(scenario,variant,options,seed,n,warmup, *, policy_name='full',budget=None, margin=.25):
    X,truth,observed,u=stream(scenario,seed,n,warmup); options=options.copy();clean=options.pop('clean',False);prior=options.pop('expert',False)
    if clean:observed=truth.copy();u=np.zeros(n)
    cls={'gen':EFNNGen,'u':EFNCU,'exp':EFNCExp}[scenario];s=HITLSession(cls(3,seed=seed,**options),max_queries=budget)
    if prior:s.add_expert_rule(ExpertRule([.8,.18,.5],[.13,.13,.3],[1,1,0],1,source='simulated'))
    s.fit(X[:warmup],observed[:warmup],u[:warmup]);expert=SimulatedExpert(observed[warmup:],u[warmup:])
    policy={'full':lambda:AllLabels(),'random':lambda:RandomBudget(n-warmup,budget,seed+10000),'margin':lambda:MarginBudget(margin)}[policy_name]()
    logs=[];local=None;prior_trace=[];prev=s.model.snapshot();refs={r['id']:r for r in prev if r['source']!='data'}
    for i,x in enumerate(X[warmup:]):
        p=s.predict(x);e=s.explanation();err=abs(p.score-(e['bias']+sum(r['contribution'] for r in e['rules'])))
        if not math.isclose(p.score,e['score'],rel_tol=1e-10,abs_tol=1e-10):raise RuntimeError('explanation fidelity failure')
        if policy.should_query(p,s.budget):
            fb=expert.respond(p,include_uncertainty=scenario!='gen');row=s.update(fb)
        else:fb=None;row=s.skip(p.observation_id,reason='budget_exhausted' if not s.budget.available else 'policy_not_selected')
        result=row['result'] or {};correct=int(p.label==truth[warmup+i]);
        logs.append(dict(observation_id=i,stream_index=warmup+i,truth=int(truth[warmup+i]),prediction=p.label,score=p.score,correct=correct,queried=int(fb is not None),observed=None if fb is None else fb.label,uncertainty=None if fb is None else fb.uncertainty,kind=row['kind'],allocation=result.get('event','none'),update_norm=result.get('update_norm'),data_rules=row['after']['data_rules'],prior_rules=row['after']['prior_rules'],native_t=row['after']['native_t'],explanation_error=err,prior_invariant=row['before']['prior_sha256']==row['after']['prior_sha256']))
        if local is None and (i>=10 and (scenario!='exp' or not prior or (x[0]>.72 and x[1]<.28))):
            local=dict(observation_id=i,x=x.tolist(),truth=int(truth[warmup+i]),observed=None if fb is None else fb.label,pre_update=e,post_update=s.model.explain(x))
        for r in s.model.priors:
            j=s.model.rls.ids.index(r.id);prior_trace.append(dict(observation_id=i,id=r.id,source=r.source,coefficient=float(s.model.rls.v[j])))
    assert expert.requests==s.budget.used
    if local is None:local=dict(observation_id=len(logs)-1,x=X[-1].tolist(),truth=int(truth[-1]),pre_update=s.explanation(),post_update=s.model.explain(X[-1]))
    predictions=np.array([r['prediction'] for r in logs]);met=metric(truth[warmup:],predictions)
    summary=s.summary();summary.update(met);summary.update(scenario=scenario,variant=variant,seed=seed,policy=policy_name,online=n-warmup,budget_limit=budget,annotation_error_realized=float(np.mean(observed[warmup:]!=truth[warmup:])),queried_annotation_error=(float(np.mean([r['observed']!=r['truth'] for r in logs if r['kind']=='label'])) if summary['answered'] else None),max_explanation_error=max(r['explanation_error'] for r in logs),prior_invariance_checks=sum(r['prior_rules']>0 for r in logs),protected_state_violations=sum(not r['prior_invariant'] for r in logs))
    return summary,logs,s,local,prior_trace


def safe(s):return ''.join(c if c.isalnum() else '_' for c in s).strip('_')


def plot_results(out,rows,first,seed0):
    import matplotlib.pyplot as plt
    from .legacy_demo import savefig
    # Separate graphs for each of the three distinct scientific questions.
    for scenario,title in [('gen','Generalist preservation'),('u','Uncertain annotations'),('exp','Expert knowledge and uncertainty')]:
        subset=[r for r in rows if r['scenario']==scenario and r['study']=='native'];names=list(dict.fromkeys(r['variant'] for r in subset));
        fig,ax=plt.subplots(figsize=(9,4.4));
        for name in names:
            log=first[(scenario,name)]['logs'];ax.plot([r['stream_index'] for r in log],rolling(np.array([r['correct'] for r in log])),label=name)
        ax.set(title=f'{title} | seed {seed0}',xlabel='Stream observation (after clean warm-up)',ylabel='Rolling accuracy (60)',ylim=(0,1.04));ax.grid(alpha=.22);ax.legend(fontsize=8);savefig(fig,out/f'{scenario}_stream.png')
        fig,ax=plt.subplots(figsize=(9,4)); means=[np.mean([r['balanced_accuracy'] for r in subset if r['variant']==name]) for name in names];mins=[min(r['balanced_accuracy'] for r in subset if r['variant']==name) for name in names];maxs=[max(r['balanced_accuracy'] for r in subset if r['variant']==name) for name in names]
        bars=ax.barh(names,means,xerr=[np.array(means)-mins,np.array(maxs)-means],capsize=3,color='#237d83');ax.set(xlim=(0,1.05),xlabel='Balanced accuracy (mean; seed min/max)',title=title+' | paired seeds');ax.bar_label(bars,fmt='%.3f',padding=3);ax.invert_yaxis();savefig(fig,out/f'{scenario}_comparison.png')
    fig,ax=plt.subplots(figsize=(8,4.5));subset=[r for r in rows if r['study']=='budget'];
    for j,name in enumerate(dict.fromkeys(r['variant'] for r in subset)):
        a=[r for r in subset if r['variant']==name];x=[100*r['online_requests']/r['online'] for r in a];y=[r['balanced_accuracy'] for r in a];color=f'C{j}';ax.scatter(x,y,alpha=.5,color=color);ax.scatter(np.mean(x),np.mean(y),s=85,label=name,marker='D',color=color)
    ax.set(title='EFNC-U: predictive quality versus human requests',xlabel='Online observations queried (%)',ylabel='Balanced accuracy');ax.grid(alpha=.22);ax.legend(fontsize=8);savefig(fig,out/'feedback_efficiency.png')
    # Actual protected-coefficient histories, from both prior-bearing models.
    for scenario,name in [('gen','eta=2'),('exp','Expert + uncertainty')]:
        tr=first[(scenario,name)]['prior_trace'];fig,ax=plt.subplots(figsize=(8,3.8))
        for rid in dict.fromkeys(r['id'] for r in tr):
            a=[r for r in tr if r['id']==rid];ax.plot([r['observation_id'] for r in a],[r['coefficient'] for r in a],label=rid+' ('+a[0]['source']+')')
        ax.set(title=f'{name} | protected consequent history',xlabel='Online observation ID',ylabel='Signed coefficient (not probability)');ax.grid(alpha=.2);ax.legend();savefig(fig,out/f'{scenario}_protected.png')
    log=first[('u','EFNC-U')]['logs'];fig,ax=plt.subplots(figsize=(7,4));bins=[0,.05,.15,.3,.45];bottom=np.zeros(len(bins))
    for event in ('assign','birth','reject'):
        counts=np.array([sum(r['allocation']==event and r['uncertainty']==u for r in log) for u in bins]);ax.bar([str(u) for u in bins],counts,bottom=bottom,label=event);bottom+=counts
    ax.set(title='EFNC-U | cloud allocation by declared uncertainty',xlabel='Declared annotation uncertainty',ylabel='Observations');ax.legend();savefig(fig,out/'u_allocation.png')
    e=first[('exp','Expert + uncertainty')]['local'];fig,axs=plt.subplots(1,2,figsize=(11,4.8),sharex=True)
    for ax,key in zip(axs,('pre_update','post_update')):
        q=e[key];rules=sorted(q['rules'],key=lambda r:abs(r['contribution']),reverse=True);top=rules[:6]; names=['Bias']+[r['id']+' '+r['source'] for r in top];vals=[q['bias']]+[r['contribution'] for r in top];
        if len(rules)>6:names+=['Other rules'];vals+=[sum(r['contribution'] for r in rules[6:])]
        ax.barh(names,vals,color=['#7891a9']+['#c98b43' if r['source']!='data' else '#237d83' for r in top]+(['#7891a9'] if len(rules)>6 else []));ax.axvline(0,color='black',lw=.8);ax.invert_yaxis();ax.set(title=key.replace('_',' ').title()+f' | score {q["score"]:+.3f}',xlabel='Signed additive contribution')
    fig.suptitle(f'EFNC-Exp | one audited sample {e["observation_id"]} (only pre-update is evaluated)');savefig(fig,out/'exp_local_feedback.png')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--n',type=int,default=700);p.add_argument('--warmup',type=int,default=160);p.add_argument('--seeds',type=int,nargs='+',default=[42,0,1]);p.add_argument('--budget-fraction',type=float,default=.4);p.add_argument('--margin',type=float,default=.25);p.add_argument('--no-plots',action='store_true');a=p.parse_args(argv)
    if not 20<=a.warmup<a.n or not 0<=a.budget_fraction<=1 or len(set(a.seeds))!=len(a.seeds):p.error('invalid experiment configuration')
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'audit').mkdir();rows=[];first={};predictions=0;limit=int((a.n-a.warmup)*a.budget_fraction)
    settings=dict(hefs=__version__,python=sys.version,platform=platform.platform(),numpy=np.__version__,matplotlib=md.version('matplotlib'),n=a.n,warmup=a.warmup,seeds=a.seeds,budget_fraction=a.budget_fraction,margin_threshold=a.margin,scope='synthetic descriptive; no cross-scenario ranking',expert_prior='known synthetic generator, not fitted to test labels')
    (a.out/'protocol.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    scenarios=[(mode,name,opts,'native','full',None) for mode in ('gen','u','exp') for name,opts in variants(mode)]
    scenarios += [('u',name,dict(respect_uncertainty=True),'budget',policy,budget) for name,policy,budget in [('Full labels','full',None),('No online labels','full',0),('Random fixed quota','random',limit),('Score margin (cap)','margin',limit)]]
    for seed in a.seeds:
        for mode,name,opt,study,policy,budget in scenarios:
            row,log,session,local,tr=run_one(mode,name,opt,seed,a.n,a.warmup,policy_name=policy,budget=budget,margin=a.margin);row['study']=study;rows.append(row);predictions+=len(log)
            if seed==a.seeds[0]:
                target=a.out/'audit'/f'{study}_{mode}_{safe(name)}';session.export_report(target);write_csv(target/'evaluation.csv',log);(target/'local_before_after.json').write_text(json.dumps(local,indent=2),encoding='utf-8');
                if tr:write_csv(target/'protected_trace.csv',tr)
                if study=='native':first[(mode,name)]={'logs':log,'local':local,'prior_trace':tr}
            print('PASS',study,mode,seed,name,'BA',round(row['balanced_accuracy'],4),'queries',row['online_requests'],flush=True)
            write_csv(a.out/'summary.csv',rows)
    means=[]
    for mode,name,_,study,_,_ in scenarios:
        subset=[r for r in rows if r['scenario']==mode and r['variant']==name and r['study']==study]
        means.append(dict(study=study,scenario=mode,variant=name,seeds=len(subset),balanced_accuracy_mean=float(np.mean([r['balanced_accuracy'] for r in subset])),accuracy_mean=float(np.mean([r['accuracy'] for r in subset])),macro_f1_mean=float(np.mean([r['macro_f1'] for r in subset])),mean_online_requests=float(np.mean([r['online_requests'] for r in subset])),mean_prior_rules=float(np.mean([r['prior_rules'] for r in subset])),mean_final_data_rules=float(np.mean([r['data_rules'] for r in subset])),max_explanation_error=max(r['max_explanation_error'] for r in subset),protected_state_violations=sum(r['protected_state_violations'] for r in subset)))
    write_csv(a.out/'means.csv',means)
    if not a.no_plots:plot_results(a.out,rows,first,a.seeds[0])
    report=dict(status='PASS',runs=len(rows),online_predictions=predictions,max_explanation_error=max(r['max_explanation_error'] for r in rows),protected_state_violations=sum(r['protected_state_violations'] for r in rows),protected_state_checks=sum(r['prior_invariance_checks'] for r in rows),scope=settings['scope'])
    (a.out/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
