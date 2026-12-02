"""Paired controlled multi-expert experiments. Synthetic evidence, not human study.

Five panel strategies share EXACT query, returned-response and reference traces.
Single-expert controls share the annotation-slot cap, not number of observations
or reference audits. Arrival-order learning; never score post-update predictions.
"""
from __future__ import annotations
import argparse, heapq, json, math, sys, platform
from dataclasses import asdict
from pathlib import Path
import importlib.metadata as md
import numpy as np
from . import __version__, EFNCU, PanelSession, VoteAggregator, ExpertProfile, SimulatedPanel, FeedbackRejected
from .feedback import _digest
from .benchmark import metric, write_csv
from .legacy_demo import stream, rolling, savefig

SCENARIOS=('immediate','delayed','competence_shift')
STRATEGIES=('frozen','single_A','single_B','majority','confidence','reliability','recent_reliability','hybrid')
PANEL=STRATEGIES[3:]


def profiles(scenario,horizon):
    delayed=scenario!='immediate'; shift=scenario=='competence_shift'; h=horizon//2
    return [ExpertProfile('A',.92,.32,.40,.05,0,3 if delayed else 0,7.,((h,.55),) if shift else ()),
            ExpertProfile('B',.62,.01,.02,.03,0,2 if delayed else 0,5.),
            ExpertProfile('C',.85,.25,.33,.10,1 if delayed else 0,5 if delayed else 0,9.,((h,.95),) if shift else ())]


def quota(horizon,seed,fraction,audit_fraction):
    n_panel=int(horizon*fraction)//3
    if n_panel<1:raise ValueError('horizon and budget too small for panel')
    perm=np.random.default_rng(seed+12345).permutation(horizon)
    panel=set(int(i) for i in perm[:n_panel]);single=set(int(i) for i in perm[:3*n_panel])
    n_audit=int(n_panel*audit_fraction)
    audit=set(int(i) for i in np.random.default_rng(seed+23456).choice(sorted(panel),size=n_audit,replace=False))
    return panel,single,audit


def run_one(scenario,strategy,seed,horizon,warmup,*,fraction=.8,audit_fraction=.3,with_iefs=False,keep=False):
    X,truth,_,_=stream('u',seed,warmup+horizon,warmup);y=truth[warmup:];x=X[warmup:]
    roster=profiles(scenario,horizon);names=[p.annotator_id for p in roster]
    panel,single,audits=quota(horizon,seed,fraction,audit_fraction)
    selected=panel if strategy in PANEL else single if strategy.startswith('single') else set()
    asked=names if strategy in PANEL else [strategy[-1]] if strategy.startswith('single') else []
    audit_ids=audits if strategy in PANEL else set()
    deadline=0 if scenario=='immediate' else 3
    mode='reliability' if strategy=='recent_reliability' else strategy if strategy in PANEL else 'majority'
    session=PanelSession(EFNCU(3,seed=seed),names,aggregator=VoteAggregator(mode),max_requests=len(selected)*len(asked),
                         max_reference_audits=len(audit_ids),reliability_window=6 if strategy=='recent_reliability' else None,
                         max_pending=deadline+2,record_inputs=keep).fit(X[:warmup],truth[:warmup])
    expert=SimulatedPanel(y,roster,seed=seed+34567);queue=[];audit_release={i+deadline+2:i for i in audit_ids}
    predictions=[];trace=[];fidelity=0;max_fidelity_error=0.;metrics=[]
    if with_iefs:
        from iefs import ModelAdapter, InterpretabilityMonitor, check_fidelity
        from .iefs_adapter import register_iefs_adapters
        adapter=ModelAdapter(session.model,registry=register_iefs_adapters())
        monitor=InterpretabilityMonitor(domain=[[0]*3,[1]*3],literature=True)
        Xref=X[:30].copy()  # fixed bootstrap reference, never future online samples
        def snapshot(t):
            nonlocal fidelity,max_fidelity_error
            base=adapter.snapshot();rep=check_fidelity(base,Xref,native_predict=session.model.predict_one,
                 native_scores=lambda z:np.array([-session.model.score(z),session.model.score(z)]))
            if not rep.passed:raise RuntimeError('IEFS fidelity failure')
            fidelity+=rep.n_samples;max_fidelity_error=max(max_fidelity_error,float(rep.max_absolute_error or 0.))
            metrics.append(dict(monitor.observe(t,base,Xref),revision=session.revision))
    def deliver(t):
        while queue and queue[0][0]<=t:
            at,rid,r=heapq.heappop(queue)
            assert at==t, 'event loop skipped a scheduled response'
            try:session.receive(rid,r.feedback)
            except FeedbackRejected as exc:
                if exc.reason!='expired':raise
    def start_step(t):
        session.advance_to(t);deliver(t)
        if t in audit_release:
            oid=audit_release[t]
            # Privileged reference becomes available ONLY for this preselected audit.
            session.audit_reference(oid,int(y[oid]),source='simulated_audit',cost_seconds=12.)
    for i,xi in enumerate(x):
        start_step(i)
        if with_iefs and i%60==0:snapshot(i)
        p=session.predict(xi);e=session.explanation(p.observation_id)
        err=abs(p.score-(e['bias']+sum(r['contribution'] for r in e['rules'])))
        if err>1e-10:raise RuntimeError('pre-update explanation fidelity failure')
        predictions.append(dict(observation_id=i,truth=int(y[i]),prediction=p.label,score=p.score,
                                prediction_revision=p.model_revision,correct=int(p.label==y[i]),explanation_error=err))
        if i in selected:
            for req in session.request(i,asked,timeout=deadline):
                r=expert.schedule(req);heapq.heappush(queue,(r.arrival_step,r.request_id,r))
            deliver(i)
        else:session.skip(i)
        trace.append(dict(step=i,revision=session.revision,pending=session.pending_count,**{k:v['estimate'] for k,v in session.reliability().items()}))
    # Drain all delayed responses and explicit reference releases. No extra predictions.
    for t in range(horizon,horizon+max(8,deadline+3)):start_step(t)
    if with_iefs:snapshot(horizon+max(8,deadline+3)-1)
    assert not queue and session.pending_count==0
    s=session.summary(); ledger=session.ledger
    assert expert.requests==s['requests']==len(selected)*len(asked)
    assert s['reference_audits']==len(audit_ids) and s['requests']==s['responses']+s['timeouts']
    assert s['closed']==s['predictions']==horizon
    assert s['model_updates']==session.model.t-warmup
    final=[r for r in ledger if r['kind']=='finalize']; learned=[r for r in final if r['model_update']]
    assert len({r['observation_id'] for r in final})==horizon
    assert all(r['prediction']==next_p for r in final for next_p in [dict(observation_id=r['observation_id'],label=predictions[r['observation_id']]['prediction'],score=predictions[r['observation_id']]['score'],model_revision=predictions[r['observation_id']]['prediction_revision'])])
    assert all(r['after']['protected_sha256']==r['before']['protected_sha256'] for r in learned)
    assert all(r['after']['updates']==r['before']['updates']+1 for r in learned)
    audit_trace=[(r['observation_id'],r['label'],r['step']) for r in ledger if r['kind']=='reference_audit']
    request_trace=[{k:v for k,v in r['request'].items() if k!='reliability_at_request'} for r in ledger if r['kind']=='request']
    response_trace=[(r['request_id'],r['step'],r['feedback']) for r in ledger if r['kind']=='response']
    hashes=dict(request_hash=_digest(request_trace),response_hash=_digest(response_trace),reference_hash=_digest(audit_trace))
    cost=(s['reported_response_seconds'] or 0)+(s['reported_late_seconds'] or 0)
    row=dict(scenario=scenario,strategy=strategy,seed=seed,online=horizon,warmup=warmup,
             **metric(y,[r['prediction'] for r in predictions]),requests=s['requests'],queried_observations=len(selected),
             responses=s['responses'],labels=s['labels'],abstentions=s['abstentions'],timeouts=s['timeouts'],
             late_responses=s['late_responses'],references=s['reference_audits'],model_updates=s['model_updates'],
             conflicts=s['conflicts'],ties=s['ties'],peak_pending=s['peak_pending'],
             mean_update_age=float(np.mean([r['age'] for r in learned])) if learned else None,
             aggregate_annotation_accuracy=float(np.mean([r['decision']['label']==y[r['observation_id']] for r in learned])) if learned else None,
             wrong_aggregate_labels=sum(r['decision']['label']!=y[r['observation_id']] for r in learned),
             simulated_response_seconds=cost,simulated_reference_seconds=s['reported_reference_seconds'] or 0,
             final_rules=len(session.model.rules),native_explanation_max_error=max(r['explanation_error'] for r in predictions),
             iefs_fidelity_comparisons=fidelity,iefs_fidelity_max_error=max_fidelity_error,
             **hashes)
    if with_iefs:
        for k in ('geometric_completeness','native_completeness','distinguishability','activation_distinguishability','consistency'):
            v=metrics[-1].get(k);row['final_'+k]=float(v) if v is not None and np.isfinite(v) else None
    return row,session,predictions,trace,metrics


def means(rows):
    result=[]
    for sc in dict.fromkeys(r['scenario'] for r in rows):
        for strategy in dict.fromkeys(r['strategy'] for r in rows):
            a=[r for r in rows if r['scenario']==sc and r['strategy']==strategy]
            if not a:continue
            row=dict(scenario=sc,strategy=strategy,seeds=len(a))
            keys=['balanced_accuracy','accuracy','macro_f1','requests','queried_observations','references','responses','timeouts','abstentions','model_updates','conflicts','ties','peak_pending','aggregate_annotation_accuracy','mean_update_age','wrong_aggregate_labels','simulated_response_seconds','simulated_reference_seconds','final_rules','final_geometric_completeness','final_native_completeness','final_distinguishability','final_activation_distinguishability','final_consistency']
            for k in keys:
                vals=[r.get(k) for r in a if r.get(k) is not None]
                row[k+'_mean']=float(np.mean(vals)) if vals else None
            ba=[r['balanced_accuracy'] for r in a];row.update(ba_min=min(ba),ba_max=max(ba));result.append(row)
    return result


def plots(out,rows,avg,seed0,first):
    import matplotlib.pyplot as plt
    for sc in dict.fromkeys(r['scenario'] for r in avg):
        a=[r for r in avg if r['scenario']==sc];names=[r['strategy'].replace('_',' ') for r in a]
        v=np.array([r['balanced_accuracy_mean'] for r in a]);low=v-np.array([r['ba_min'] for r in a]);hi=np.array([r['ba_max'] for r in a])-v
        fig,ax=plt.subplots(figsize=(9,4.7));bars=ax.barh(names,100*v,xerr=100*np.array([low,hi]),capsize=3,color=['#8193a6' if r['strategy'] not in PANEL else '#258b86' for r in a]);ax.bar_label(bars,fmt='%.1f',padding=3);ax.invert_yaxis();ax.set(xlim=(0,105),xlabel='Balanced accuracy (%) | mean and seed range',title=f'{sc.replace("_"," ").title()} | panel strategies share evidence');ax.grid(axis='x',alpha=.2);savefig(fig,out/f'{sc}_accuracy.png')
    sc='competence_shift' if 'competence_shift' in {r['scenario'] for r in avg} else rows[0]['scenario']
    if (sc,'reliability') in first and (sc,'recent_reliability') in first:
        fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True)
        for ax,st in zip(axs,('reliability','recent_reliability')):
            tr=first[(sc,st)][1]
            for e in ('A','B','C'):ax.step([r['step'] for r in tr],[r[e] for r in tr],where='post',label='Expert '+e)
            if sc=='competence_shift':ax.axvline(len(tr)//2,color='black',ls='--',lw=1,label='Competence change')
            ax.set(ylim=(0,1.02),ylabel='Audited Beta mean',title=st.replace('_',' ').title());ax.grid(alpha=.2);ax.legend(loc='lower left',ncol=4,fontsize=8)
        axs[-1].set_xlabel('Online observation / logical step');fig.suptitle(f'Reliability is estimated only from independent references | seed {seed0}');savefig(fig,out/'reliability_over_time.png')
    if (sc,'majority') in first:
        log,tr,_,ledger=first[(sc,'majority')];req=[r['request'] for r in ledger if r['kind']=='request'];resp={r['request_id']:r['step'] for r in ledger if r['kind']=='response'};late={r['request_id']:r['step'] for r in ledger if r['kind']=='late_response'}
        obs=sorted({r['observation_id'] for r in req})[:12];fig,ax=plt.subplots(figsize=(10,5.1));colors={'A':'#258b86','B':'#c98b43','C':'#7564a7'}
        for j,r in enumerate(q for q in req if q['observation_id'] in obs):
            rid=r['request_id'];y=j;end=resp.get(rid,late.get(rid,r['deadline']+1));ax.plot([r['issued_at'],end],[y,y],color=colors[r['annotator_id']],lw=2);ax.scatter(r['issued_at'],y,marker='o',color=colors[r['annotator_id']],s=14);ax.scatter(end,y,marker='x' if rid not in resp else '|',color=colors[r['annotator_id']],s=36);ax.scatter(r['deadline'],y,marker='|',color='black',alpha=.5,s=24)
        ax.set(yticks=[j*3+1 for j in range(len(obs))],yticklabels=[f'Obs {i}' for i in obs],xlabel='Logical stream step',title='Request-to-response timeline | x: expired/late, black tick: inclusive deadline');ax.invert_yaxis();ax.grid(axis='x',alpha=.18);savefig(fig,out/'delayed_request_timeline.png')
    a=[r for r in avg if r['scenario']==sc and r['strategy'] in PANEL]
    if a:
        fig,ax=plt.subplots(figsize=(8,4.5));names=[r['strategy'].replace('_',' ') for r in a];idx=np.arange(len(a));ax.bar(idx-.18,[r['model_updates_mean'] for r in a],.36,label='Resolved updates',color='#258b86');ax.bar(idx+.18,[r['wrong_aggregate_labels_mean'] for r in a],.36,label='Wrong aggregated labels (subset)',color='#c98b43');ax.set(xticks=idx,xticklabels=names,ylabel='Mean count',title='Same annotation budget, different training decisions');ax.tick_params(axis='x',rotation=18);ax.legend();savefig(fig,out/'aggregation_outcomes.png')
        if all(r.get('final_activation_distinguishability_mean') is not None for r in a):
            fig,ax=plt.subplots(figsize=(8,4.5));ax.bar(idx-.18,[r['final_activation_distinguishability_mean'] for r in a],.36,label='Activation distinguishability',color='#258b86');ax.bar(idx+.18,[r['final_consistency_mean'] for r in a],.36,label='Consistency',color='#8193a6');ax.set(xticks=idx,xticklabels=names,ylim=(0,1.05),ylabel='Mean final metric',title='IEFS | same bootstrap reference, different human aggregation');ax.tick_params(axis='x',rotation=18);ax.legend();savefig(fig,out/'knowledge_metrics.png')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--horizon',type=int,default=300);p.add_argument('--warmup',type=int,default=100);p.add_argument('--seeds',type=int,nargs='+',default=[42,0,1,7,19]);p.add_argument('--scenarios',nargs='+',choices=SCENARIOS,default=list(SCENARIOS));p.add_argument('--budget-fraction',type=float,default=.8);p.add_argument('--audit-fraction',type=float,default=.3);p.add_argument('--iefs',action='store_true');p.add_argument('--no-plots',action='store_true');a=p.parse_args(argv)
    if a.horizon<30 or a.warmup<20 or not 0<a.budget_fraction<=1 or not 0<=a.audit_fraction<=1 or len(a.seeds)!=len(set(a.seeds)) or len(a.scenarios)!=len(set(a.scenarios)):p.error('invalid experiment settings')
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'audit').mkdir();rows=[];first={};paired=0
    protocol=dict(hefs=__version__,python=sys.version,platform=platform.platform(),numpy=np.__version__,
        iefs=md.version('interpretable-evolving-fuzzy-systems') if a.iefs else None,
        warmup=a.warmup,horizon=a.horizon,seeds=a.seeds,scenarios=a.scenarios,strategies=STRATEGIES,
        budget_fraction=a.budget_fraction,audit_fraction=a.audit_fraction,
        scope='synthetic descriptive; fixed ex ante parameters; not human validation',
        profiles={sc:[asdict(x) for x in profiles(sc,a.horizon)] for sc in a.scenarios},
        reference_release='observation+deadline+2; only preselected panel observations; audit never trains model',
        event_order='advance/expire, deliver queued responses, release audits, predict, issue new requests, deliver immediate responses',
        comparisons='all five panel strategies share traces and total annotation/reference quotas; single expert controls share annotation slots only')
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    for sc in a.scenarios:
        for seed in a.seeds:
            same=[]
            for st in STRATEGIES:
                keep=seed==a.seeds[0]
                row,s,log,trace,metrics=run_one(sc,st,seed,a.horizon,a.warmup,fraction=a.budget_fraction,audit_fraction=a.audit_fraction,with_iefs=a.iefs,keep=keep);rows.append(row)
                if st in PANEL:same.append((row['request_hash'],row['response_hash'],row['reference_hash']))
                if keep:
                    dest=a.out/'audit'/f'{sc}_{st}';s.export_report(dest);write_csv(dest/'evaluation.csv',log);write_csv(dest/'reliability_trace.csv',trace)
                    if metrics:write_csv(dest/'iefs_metrics.csv',metrics)
                    first[(sc,st)]=(log,trace,metrics,s.ledger)
                print(f"PASS {sc:17} seed={seed:2} {st:20} BA={row['balanced_accuracy']:.4f} requests={row['requests']} updates={row['model_updates']} audits={row['references']}",flush=True)
                write_csv(a.out/'summary.csv',rows)
            assert len(set(same))==1,'panel strategies received different external evidence'
            paired+=1
    avg=means(rows);write_csv(a.out/'means.csv',avg)
    if not a.no_plots:plots(a.out,rows,avg,a.seeds[0],first)
    report=dict(status='PASS',runs=len(rows),online_predictions=sum(r['online'] for r in rows),requests=sum(r['requests'] for r in rows),model_updates=sum(r['model_updates'] for r in rows),reference_audits=sum(r['references'] for r in rows),timeouts=sum(r['timeouts'] for r in rows),paired_trace_groups=paired,paired_strategies_per_group=len(PANEL),native_explanation_max_error=max(r['native_explanation_max_error'] for r in rows),iefs_fidelity_comparisons=sum(r['iefs_fidelity_comparisons'] for r in rows),iefs_fidelity_max_error=max(r['iefs_fidelity_max_error'] for r in rows))
    (a.out/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
