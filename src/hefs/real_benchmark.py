"""Real observations, simulated humans: paired post-aggregation admission benchmark.

The dataset truth belongs to the evaluator and response simulator; the learner
receives only bootstrap truth, requested simulated annotations and preselected
reference audits. References affect reliability/admission evidence, not learning.
"""
from __future__ import annotations
import argparse, csv, hashlib, heapq, json, platform, sys
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
import importlib.metadata as md
import numpy as np
from . import (__version__, EFNCU, PanelSession, VoteAggregator, ExpertProfile,
               SimulatedPanel, FeedbackRejected, FeedbackAdmission)
from .feedback import _digest
from .benchmark import metric, write_csv
from .panel_benchmark import quota, profiles
from .legacy_demo import savefig

MODES=('always','never','uncertainty','audited','conditional')
DATASETS=('digits_3_8','wisconsin','lisbon_cp1000')
SCENARIOS=('reliable','competence_shift')


def load_dataset(name,seed,lisbon_csv=None):
    """Fixed feature choices; scaling from bootstrap only; no future selection."""
    if name=='digits_3_8':
        from sklearn.datasets import load_digits
        a=load_digits(); idx=np.flatnonzero(np.isin(a.target,[3,8]));
        # 2x2 block means on 8x8 images; fixed transform, no fitted projection.
        X=a.images[idx].reshape(-1,4,2,4,2).mean(axis=(2,4)).reshape(-1,16)
        y=(a.target[idx]==8).astype(int); ids=idx.astype(str)
        names=[f'pixel_block_{i}_{j}' for i in range(4) for j in range(4)]
        source='scikit-learn load_digits; UCI Optical Recognition of Handwritten Digits'
    elif name=='wisconsin':
        from sklearn.datasets import load_breast_cancer
        a=load_breast_cancer(); X=a.data[:,:10].copy();y=(a.target==0).astype(int);ids=np.arange(len(y)).astype(str)
        names=list(a.feature_names[:10]);source='scikit-learn load_breast_cancer; Wisconsin Diagnostic Breast Cancer; benchmark only, not medical use'
    elif name=='lisbon_cp1000':
        if lisbon_csv is None:raise ValueError('provide --lisbon-csv for Lisbon')
        path=Path(lisbon_csv); raw=list(csv.DictReader(path.open(encoding='utf-8-sig',newline='')))
        dt=[datetime.fromisoformat(r['block_start_utc']) for r in raw]
        if len(raw)<200 or any(d.utcoffset()!=timedelta(0) for d in dt) or any(b-a!=timedelta(hours=6) for a,b in zip(dt,dt[1:])):raise ValueError('expected complete sorted six-hour UTC grid')
        def number(s):return float(s) if s.strip() else np.nan
        energy=np.array([number(r['energy_mwh']) for r in raw]); weather=np.array([[number(r[k]) for k in ('heating_degree_hours_18','cooling_degree_hours_22','humidity_pct','radiation_w_m2')] for r in raw]);
        if np.any(energy[np.isfinite(energy)]<0) or np.any(weather[np.isfinite(weather)]<0):raise ValueError('negative energy or weather')
        grid=np.arange(1,len(raw)); X=np.c_[weather[:-1],[d.hour for d in dt[1:]],[int(d.weekday()>=5) for d in dt[1:]]]
        good=np.isfinite(X).all(1)&np.isfinite(energy[1:]); X=X[good];grid=grid[good]
        warmup=int((grid<len(raw)//2).sum());threshold=float(np.quantile(energy[grid[:warmup]],.7));y=(energy[grid]>=threshold).astype(int);ids=np.array([dt[i].isoformat() for i in grid]);
        names=['HDH18_prev','CDH22_prev','humidity_prev','radiation_prev','target_hour_UTC','weekend'];source='E-REDES CP4 1000 and Open-Meteo historical data, archived IEFS teaching pilot'
        data_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    else:raise ValueError(name)
    if name!='lisbon_cp1000':
        data_hash=_digest(dict(X=X.tolist(),y=y.tolist(),ids=ids.tolist())); order=np.random.default_rng(seed+101).permutation(len(y)); X,y,ids=X[order],y[order],ids[order]; warmup=int(.4*len(y));threshold=None
    if warmup<50 or len(set(y[:warmup]))!=2 or len(set(y[warmup:]))!=2:raise ValueError('both classes and adequate bootstrap required')
    lo=X[:warmup].min(0);hi=X[:warmup].max(0);span=np.where(hi>lo,hi-lo,1.);rawscaled=(X-lo)/span; X=np.clip(rawscaled,0.,1.)
    info=dict(dataset=name,source=source,source_sha256=data_hash,order='chronological original grid' if name=='lisbon_cp1000' else 'fixed seeded permutation of static real observations; not natural drift',
              n=len(y),warmup=warmup,online=len(y)-warmup,features=names,positive_class={'digits_3_8':'8','wisconsin':'malignant','lisbon_cp1000':'high electricity demand'}[name],
              energy_threshold_mwh=threshold,scaling='bootstrap min-max; constant bootstrap feature uses denominator 1; clip [0,1]',minima=lo.tolist(),maxima=hi.tolist(),online_clipped_values=int(((rawscaled[warmup:]<0)|(rawscaled[warmup:]>1)).sum()),
              bootstrap_positive=int(y[:warmup].sum()),online_positive=int(y[warmup:].sum()),first_online_id=ids[warmup],last_online_id=ids[-1],stream_sha256=_digest(dict(X=X.tolist(),y=y.tolist(),ids=ids.tolist())))
    return X,y,ids,warmup,info


def roster_for(scenario,horizon):
    if scenario=='competence_shift':return profiles('competence_shift',horizon)
    return [ExpertProfile('A',.96,.08,.22,.03,0,3,7.),ExpertProfile('B',.90,.12,.30,.03,0,2,5.),ExpertProfile('C',.92,.14,.27,.05,1,5,9.)]


def run_one(data,scenario,mode,seed,*,with_iefs=False,keep=False):
    X,truth,ids,warmup,info=data;x=X[warmup:];y=truth[warmup:];horizon=len(y);d=X.shape[1]
    roster=roster_for(scenario,horizon);names=[p.annotator_id for p in roster]
    selected,_,audits=quota(horizon,seed,.9,.5);deadline=3
    gate=FeedbackAdmission(mode)
    session=PanelSession(EFNCU(d,seed=seed,max_rules=12),names,aggregator=VoteAggregator('reliability'),max_requests=3*len(selected),max_reference_audits=len(audits),max_pending=deadline+2,admission=gate).fit(X[:warmup],truth[:warmup])
    expert=SimulatedPanel(y,roster,seed=seed+34567);queue=[];release={i+deadline+2:i for i in audits};pred=[];fidelity=0;max_fidelity=0.;metrics=[]
    if with_iefs:
        from iefs import ModelAdapter, InterpretabilityMonitor, check_fidelity
        from .iefs_adapter import register_iefs_adapters
        adapter=ModelAdapter(session.model,registry=register_iefs_adapters());Xref=X[:16].copy()
        monitor=InterpretabilityMonitor(domain=[[0]*d,[1]*d],literature=True)
        def snapshot(t):
            nonlocal fidelity,max_fidelity
            base=adapter.snapshot();rep=check_fidelity(base,Xref,native_predict=session.model.predict_one,native_scores=lambda z:np.array([-session.model.score(z),session.model.score(z)]))
            if not rep.passed:raise RuntimeError('IEFS fidelity failure')
            fidelity+=rep.n_samples;max_fidelity=max(max_fidelity,float(rep.max_absolute_error or 0.))
            metrics.append(dict(monitor.observe(t,base,Xref),revision=session.revision))
    def deliver(t):
        while queue and queue[0][0]<=t:
            at,rid,r=heapq.heappop(queue);assert at==t
            try:session.receive(rid,r.feedback)
            except FeedbackRejected as exc:
                if exc.reason!='expired':raise
    def start(t):
        session.advance_to(t);deliver(t)
        if t in release:
            oid=release[t];session.audit_reference(oid,int(y[oid]),source='simulated_audit',cost_seconds=12.)
    for i,xi in enumerate(x):
        start(i)
        if with_iefs and i in (0,horizon//2):snapshot(i)
        p=session.predict(xi);e=session.explanation(p.observation_id);err=abs(p.score-(e['bias']+sum(r['contribution'] for r in e['rules'])))
        if err>1e-10:raise RuntimeError('native explanation failure')
        pred.append(dict(observation_id=i,source_id=ids[warmup+i],truth=int(y[i]),prediction=p.label,score=p.score,revision=p.model_revision,explanation_error=err))
        if i in selected:
            for req in session.request(i,names,timeout=deadline):
                r=expert.schedule(req);heapq.heappush(queue,(r.arrival_step,r.request_id,r))
            deliver(i)
        else:session.skip(i)
    for t in range(horizon,horizon+8):start(t)
    if with_iefs:snapshot(horizon+7)
    assert not queue and session.pending_count==0
    s=session.summary();ledger=session.ledger;final=[r for r in ledger if r['kind']=='finalize']; candidates=[r for r in final if r['decision']['label'] is not None];learned=[r for r in candidates if r['model_update']];rejected=[r for r in candidates if not r['model_update']]
    assert s['reference_audits']==len(audits) and s['requests']==expert.requests==3*len(selected)
    assert s['requests']==s['responses']+s['timeouts'] and len(final)==horizon and s['model_updates']==session.model.t-warmup
    assert all(r['prediction']['score']==pred[r['observation_id']]['score'] for r in final)
    assert all(r['before']['protected_sha256']==r['after']['protected_sha256'] for r in final)
    assert all(r['before']==r['after'] for r in final if not r['model_update'])
    assert all(r['after']['updates']==r['before']['updates']+1 for r in learned)
    # All gates get the same requests, accepted responses, timeouts, audit labels and timing.
    # Request weights depend only on individual expert audits, not on model decisions.
    hashes=dict(request_hash=_digest([r['request'] for r in ledger if r['kind']=='request']),response_hash=_digest([(r['request_id'],r['feedback'],r['step']) for r in ledger if r['kind']=='response']),reference_hash=_digest([(r['observation_id'],r['label'],r['step']) for r in ledger if r['kind']=='reference_audit']))
    # Even though candidate labels may coincide across policies, disagreement with
    # the model is endogenous. Never treat it as an externally matched stratum.
    def acc(rows):return float(np.mean([r['decision']['label']==y[r['observation_id']] for r in rows])) if rows else None
    summary=dict(dataset=info['dataset'],scenario=scenario,seed=seed,admission=mode,warmup=warmup,online=horizon,**metric(y,[p['prediction'] for p in pred]),requests=s['requests'],references=s['reference_audits'],responses=s['responses'],timeouts=s['timeouts'],resolved=len(candidates),updates=len(learned),rejected=len(rejected),wrong_updates=int(sum(r['decision']['label']!=y[r['observation_id']] for r in learned)),admitted_label_accuracy=acc(learned),rejected_label_accuracy=acc(rejected),proposed_label_accuracy=acc(candidates),final_rules=len(session.model.rules),native_explanation_max_error=max(p['explanation_error'] for p in pred),iefs_fidelity_comparisons=fidelity,iefs_fidelity_max_error=max_fidelity,**hashes)
    if metrics:
        for k in ('geometric_completeness','native_completeness','distinguishability','activation_distinguishability','consistency'):
            v=metrics[-1].get(k);summary['final_'+k]=float(v) if v is not None and np.isfinite(v) else None
    if keep:
        for r in final:
            z=pred[r['observation_id']];z.update(candidate=r['decision']['label'],aggregate_uncertainty=r['decision']['uncertainty'],admitted=r['model_update'],admission_reason=r['admission']['reason'],admission_audits=r['admission']['audits'],admission_score=r['admission']['lower_score'],closed_at=r['step'],age=r['age'])
    return summary,session,pred,metrics


def aggregate(rows):
    keys=('balanced_accuracy','accuracy','macro_f1','requests','references','resolved','updates','rejected','wrong_updates','admitted_label_accuracy','rejected_label_accuracy','proposed_label_accuracy','final_rules','final_geometric_completeness','final_native_completeness','final_distinguishability','final_activation_distinguishability','final_consistency')
    out=[]
    for ds in dict.fromkeys(r['dataset'] for r in rows):
        for sc in dict.fromkeys(r['scenario'] for r in rows):
            for mode in MODES:
                a=[r for r in rows if (r['dataset'],r['scenario'],r['admission'])==(ds,sc,mode)]
                if not a:continue
                rr=dict(dataset=ds,scenario=sc,admission=mode,seeds=len(a))
                for k in keys:
                    v=[r[k] for r in a if r.get(k) is not None];rr[k+'_mean']=float(np.mean(v)) if v else None
                for base in ('always','never'):
                    b={(r['seed']):r['balanced_accuracy'] for r in rows if (r['dataset'],r['scenario'],r['admission'])==(ds,sc,base)};diff=np.array([r['balanced_accuracy']-b[r['seed']] for r in a]);rr['delta_vs_'+base+'_mean']=float(diff.mean());rr['wins_vs_'+base]=int((diff>1e-12).sum());rr['ties_vs_'+base]=int((np.abs(diff)<=1e-12).sum())
                out.append(rr)
    return out


def plots(out,avg,first):
    import matplotlib.pyplot as plt
    labels={'always':'Always admit','never':'Never admit','uncertainty':'Uncertainty filter','audited':'Audited quality','conditional':'Conditional audit'}
    colors={'always':'#8396a8','never':'#b8a27a','uncertainty':'#55a3a0','audited':'#27778c','conditional':'#795ca3'}
    for sc in dict.fromkeys(r['scenario'] for r in avg):
        a=[r for r in avg if r['scenario']==sc];ds=list(dict.fromkeys(r['dataset'] for r in a));fig,ax=plt.subplots(figsize=(11,4.7));x=np.arange(len(ds));w=.15
        for i,m in enumerate(MODES):
            bars=ax.bar(x+(i-2)*w,[100*next(r['balanced_accuracy_mean'] for r in a if (r['dataset'],r['admission'])==(d,m)) for d in ds],w,label=labels[m],color=colors[m]);ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
        ax.set(xticks=x,xticklabels=[d.replace('_',' ') for d in ds],ylabel='Balanced accuracy (%)',ylim=(0,111),title=f'Real observations, simulated experts | {sc.replace("_"," ")}');ax.legend(loc='lower center',bbox_to_anchor=(.5,-.26),ncol=3,fontsize=9);ax.grid(axis='y',alpha=.2);savefig(fig,out/f'{sc}_balanced_accuracy.png')
        # Separate datasets and retain the frozen matched-evidence control.
        fig,axes=plt.subplots(1,len(ds),figsize=(4*len(ds),4.4),sharey=True,squeeze=False)
        for j,(d,ax) in enumerate(zip(ds,axes[0])):
            for m in MODES:
                r=next(r for r in a if (r['dataset'],r['admission'])==(d,m))
                rate=100*r['updates_mean']/max(1,r['resolved_mean'])
                ax.scatter(rate,100*r['balanced_accuracy_mean'],color=colors[m],marker={'always':'o','never':'D','uncertainty':'s','audited':'^','conditional':'P'}[m],s=80,label=labels[m])
            ax.set(xlim=(-6,106),ylim=(0,105),title=d.replace('_',' '),xlabel='Resolved proposals admitted (%)');ax.grid(alpha=.2)
            if j==0:ax.set_ylabel('Balanced accuracy (%)')
        handles,leg=axes[0,0].get_legend_handles_labels();fig.legend(handles,leg,loc='lower center',bbox_to_anchor=(.5,-.16),ncol=3,fontsize=8)
        fig.suptitle('Admission rate vs prediction quality | '+sc.replace('_',' '));savefig(fig,out/f'{sc}_admission_tradeoff.png')
    ds='lisbon_cp1000' if any(k[0]=='lisbon_cp1000' for k in first) else next(iter(first))[0];sc='competence_shift' if any(k[1]=='competence_shift' for k in first) else next(iter(first))[1]
    fig,ax=plt.subplots(figsize=(10,4.8))
    for m in MODES:
        if (ds,sc,m) not in first:continue
        p=first[(ds,sc,m)];z=np.array([int(r['prediction']==r['truth']) for r in p]);window=min(50,len(z));v=np.convolve(z,np.ones(window)/window,mode='valid');ax.plot(np.arange(window-1,len(z)),100*v,label=labels[m],color=colors[m],lw=1.6)
    if sc=='competence_shift':ax.axvline(len(p)//2,ls='--',color='black',alpha=.5,label='Expert competence shift')
    ax.set(xlabel='Online observation',ylabel='Rolling accuracy (%)',ylim=(0,105),title=f'{ds.replace("_"," ")} | pre-update rolling accuracy');ax.legend(ncol=2,fontsize=9);ax.grid(alpha=.2);savefig(fig,out/'temporal_accuracy.png')
    p=first[(ds,sc,'audited')];fig,ax=plt.subplots(figsize=(10,4.5));q=[r for r in p if r['candidate'] is not None];q.sort(key=lambda r:r['closed_at']);
    for admitted,marker,color in [(True,'o','#27778c'),(False,'x','#c98b43')]:
        a=[r for r in q if r['admitted']==admitted and r['admission_score'] is not None];ax.scatter([r['closed_at'] for r in a],[r['admission_score'] for r in a],marker=marker,color=color,label='Admitted' if admitted else 'Rejected',s=22,alpha=.8)
    ax.axhline(.55,color='black',ls='--',lw=1,label='Predefined score threshold');ax.set(xlabel='Panel completion step',ylabel='Wilson-form audit score',ylim=(0,1.02),title=f'{ds.replace("_"," ")} | decision evidence at completion');ax.legend();ax.grid(alpha=.2);savefig(fig,out/'audit_admission_trace.png')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--datasets',nargs='+',choices=DATASETS,default=['digits_3_8','wisconsin']);p.add_argument('--lisbon-csv',type=Path);p.add_argument('--seeds',type=int,nargs='+',default=[42,0,1]);p.add_argument('--scenarios',nargs='+',choices=SCENARIOS,default=list(SCENARIOS));p.add_argument('--iefs',action='store_true');p.add_argument('--no-plots',action='store_true');a=p.parse_args(argv)
    if 'lisbon_cp1000' in a.datasets and not a.lisbon_csv:p.error('--lisbon-csv required')
    if any(len(v)!=len(set(v)) for v in (a.datasets,a.seeds,a.scenarios)):p.error('duplicate experimental condition')
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'audit').mkdir();rows=[];first={};dataset_info=[];paired=0
    protocol=dict(hefs=__version__,python=sys.version,platform=platform.platform(),numpy=np.__version__,sklearn=md.version('scikit-learn'),iefs=md.version('interpretable-evolving-fuzzy-systems') if a.iefs else None,seeds=a.seeds,datasets=a.datasets,scenarios=a.scenarios,admission=[asdict(FeedbackAdmission(m)) for m in MODES],model='EFNC-U, default gamma/birth uncertainty, max_rules=12',query='fixed random subset floor(0.9*horizon/3); 3 requests per selected observation',references='fixed random half of selected observations; release at observation+5',deadline=3,aggregation='audited individual reliability, lifetime Beta(1,1)',scope='real observations, synthetic experts, clean bootstrap; descriptive prequential experiment; no human study or clinical/operational claim',event_order='expire then deliver then release audits then predict then issue queries then deliver immediate',
        profiles={sc:[asdict(x) for x in roster_for(sc,100)] for sc in a.scenarios},profile_note='competence change at floor(horizon/2); illustrative schedules in profiles at horizon=100')
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    for ds in a.datasets:
        for seed in a.seeds:
            data=load_dataset(ds,seed,a.lisbon_csv);dataset_info.append(dict(seed=seed,**data[-1]));(a.out/'datasets.json').write_text(json.dumps(dataset_info,indent=2),encoding='utf-8')
            protocol.setdefault('actual_profiles_by_dataset',{})[ds]={sc:[asdict(x) for x in roster_for(sc,data[-1]['online'])] for sc in a.scenarios}
            (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
            for sc in a.scenarios:
                hashes=[]
                for mode in MODES:
                    keep=seed==a.seeds[0];r,s,pred,metrics=run_one(data,sc,mode,seed,with_iefs=a.iefs,keep=keep);rows.append(r);hashes.append(tuple(r[k] for k in ('request_hash','response_hash','reference_hash')))
                    if keep:
                        dest=a.out/'audit'/f'{ds}_{sc}_{mode}';s.export_report(dest);write_csv(dest/'evaluation.csv',pred)
                        if metrics:write_csv(dest/'iefs_metrics.csv',metrics)
                        first[(ds,sc,mode)]=pred
                    print(f"PASS {ds:15} {sc:17} seed={seed:2} {mode:12} BA={r['balanced_accuracy']:.4f} updates={r['updates']}/{r['resolved']} wrong={r['wrong_updates']}",flush=True);write_csv(a.out/'summary.csv',rows)
                assert len(set(hashes))==1,'admission strategies did not receive identical evidence';paired+=1
    avg=aggregate(rows);write_csv(a.out/'means.csv',avg)
    if not a.no_plots:plots(a.out,avg,first)
    report=dict(status='PASS',runs=len(rows),paired_groups=paired,policies_per_group=len(MODES),online_predictions=sum(r['online'] for r in rows),requests=sum(r['requests'] for r in rows),reference_audits=sum(r['references'] for r in rows),resolved_proposals=sum(r['resolved'] for r in rows),native_updates=sum(r['updates'] for r in rows),rejected_proposals=sum(r['rejected'] for r in rows),wrong_updates=sum(r['wrong_updates'] for r in rows),max_native_explanation_error=max(r['native_explanation_max_error'] for r in rows),iefs_fidelity_comparisons=sum(r['iefs_fidelity_comparisons'] for r in rows),iefs_fidelity_max_error=max(r['iefs_fidelity_max_error'] for r in rows))
    (a.out/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
