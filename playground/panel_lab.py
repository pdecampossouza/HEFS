"""Optional event-time panel laboratory. Synthetic data only; no real-human study.
Launch with RUN_HEFS_PANEL.bat or python -m streamlit run playground/panel_lab.py.
"""
from dataclasses import asdict
import heapq
import json
import numpy as np
import streamlit as st
from hefs import (EFNNGen, EFNCU, EFNCExp, PanelSession, VoteAggregator,
                  ExpertRule, FeedbackEvent, FeedbackRejected, SimulatedPanel, FeedbackAdmission)
from hefs.panel_benchmark import profiles
from hefs.legacy_demo import stream

st.set_page_config(page_title='HEFS | Multi-expert lab',layout='wide')
st.title('HEFS — Multi-expert feedback laboratory')
st.caption('Logical-time research sandbox. Multiple requests, deadlines, abstentions, conflicting labels and independent reference audits. Only predictions made before feedback are evaluated. Synthetic data; not a real-human study.')
with st.sidebar:
    st.header('New panel session')
    model_name=st.selectbox('Learner',['EFNC-U','EFNC-Exp','EFNN-Gen'])
    interaction=st.radio('Feedback mode',['Simulated panel','Manual role-play'])
    scenario=st.selectbox('Simulated expert scenario',['delayed','immediate','competence_shift'])
    mode=st.selectbox('Aggregation',['majority','confidence','reliability','hybrid'])
    admission_mode=st.selectbox('Feedback admission',['always','never','uncertainty','audited','conditional'])
    admission_u=st.slider('Maximum aggregate uncertainty',0.,.5,.30,.05,disabled=admission_mode!='uncertainty')
    audit_window=st.number_input('Admission audit window',min_value=1,max_value=60,value=24,disabled=admission_mode not in ('audited','conditional'))
    min_audits=st.number_input('Minimum admission audits',min_value=1,max_value=int(audit_window),value=min(6,int(audit_window)),disabled=admission_mode not in ('audited','conditional'))
    min_score=st.slider('Minimum audit quality score',0.,1.,.55,.05,disabled=admission_mode not in ('audited','conditional'))
    st.caption('Admission is separate from aggregation. Rejected proposals still consume annotation slots and may be audited later. The audit score is a heuristic, not a guarantee of improved prediction.')
    recent=st.checkbox('Estimate reliability from recent audited labels',value=False)
    window=st.number_input('Recent audited labels per expert',min_value=1,max_value=40,value=6,disabled=not recent)
    horizon=st.slider('Online observations',20,200,60,10)
    budget=st.slider('Annotation request slots',0,3*horizon,min(90,3*horizon))
    references=st.slider('Independent reference audit slots',0,horizon,min(12,horizon))
    timeout=st.slider('Inclusive deadline (logical steps)',0,8,3)
    seed=st.number_input('Seed',min_value=0,value=42,step=1)
    known=st.checkbox('Insert known simulated expert prior',value=False,disabled=model_name!='EFNC-Exp')
    reset=st.button('Start / reset panel',type='primary')
if reset or 'hefs_panel_lab' not in st.session_state:
    warm=60; m={'EFNC-U':'u','EFNC-Exp':'exp','EFNN-Gen':'gen'}[model_name]
    X,y,_,_=stream(m,int(seed),warm+horizon,warm)
    model={'u':EFNCU,'exp':EFNCExp,'gen':EFNNGen}[m](3,seed=int(seed))
    ps=profiles(scenario,horizon);names=[p.annotator_id for p in ps]
    s=PanelSession(model,names,aggregator=VoteAggregator(mode),max_requests=budget,max_reference_audits=references,
                   reliability_window=int(window) if recent else None,max_pending=timeout+3,
                   admission=FeedbackAdmission(admission_mode,max_uncertainty=admission_u,window=int(audit_window),min_audits=int(min_audits),min_lower_score=min_score))
    if m=='exp' and known:s.add_expert_rule(ExpertRule([.8,.18,.5],[.13,.13,.3],[1,1,0],1,source='simulated',annotator_id='A'))
    s.fit(X[:warm],y[:warm]);st.session_state.hefs_panel_lab=dict(session=s,X=X[warm:],truth=y[warm:],ref=X[:30].copy(),
           simulator=SimulatedPanel(y[warm:],ps,seed=int(seed)+34567),profiles=ps,queue=[],evaluation=[],current=None,
           interaction=interaction,timeout=timeout,scenario=scenario,seed=int(seed),budget=budget,references=references)
z=st.session_state.hefs_panel_lab;s=z['session'];i=len(z['evaluation']);n=len(z['X'])
st.caption(f"Current session: {s.adapter.model_name} | {s.aggregator.mode} | admission: {s.admission.mode} | {z['interaction']} | seed {z['seed']} | deadline {z['timeout']} | {z['scenario']}")


def deliver():
    while z['queue'] and z['queue'][0][0]<=s.clock:
        t,rid,r=heapq.heappop(z['queue'])
        if t!=s.clock:raise RuntimeError('scheduled response step was skipped')
        try:s.receive(rid,r.feedback)
        except FeedbackRejected as exc:
            if exc.reason!='expired':raise


def advance():
    s.advance_to(s.clock+1);deliver()


def observe():
    if z['evaluation']:advance()
    j=len(z['evaluation']);p=s.predict(z['X'][j]);e=s.explanation(p.observation_id)
    z['current']={'prediction':p,'explanation':e}
    # Evaluator-only truth is never exposed in the annotation widget.
    z['evaluation'].append(dict(observation_id=j,prediction=p.label,score=p.score,revision=p.model_revision,truth=int(z['truth'][j]),correct=int(p.label==z['truth'][j])))

m=s.summary();cols=st.columns(6)
for c,name,val in zip(cols,['Logical step','Predictions','Open observations','Request slots','Reference audits','Native updates'],[s.clock,f'{i}/{n}',m['pending'],f"{m['requests']}/{z['budget']}",f"{m['reference_audits']}/{z['references']}",m['model_updates']]):c.metric(name,val)
st.caption(f"Resolved proposals: {m['resolved_proposals']} | rejected by admission: {m['rejected_proposals']} | native updates: {m['model_updates']}")
if s.failed:st.error('Learner failed. Do not retry an uncertain update. Export the audit and reset.')
if z['interaction']=='Simulated panel':
    with st.expander('Simulation configuration (not inferred real competence)'):
        st.dataframe([asdict(p) for p in z['profiles']],use_container_width=True)
        st.caption('Declared uncertainty and actual simulated correctness are distinct parameters; delay is logical, not wall-clock seconds.')
if not s.failed and z['current'] is None:
    a,b=st.columns(2)
    if a.button('Predict next observation',type='primary',disabled=i>=n):
        try:observe();st.rerun()
        except (ValueError,RuntimeError,FloatingPointError) as exc:st.error(str(exc))
    if b.button('Advance clock only',disabled=not(s.pending_count or z['queue'])):
        try:advance();st.rerun()
        except (ValueError,RuntimeError,FloatingPointError) as exc:st.error(str(exc))
    if s.adapter.supports_expert_rules:
        with st.expander('Insert a fixed expert rule (separate authoring intervention)'):
            with st.form('panel_insert_rule'):
                name=st.selectbox('Rule author',s.experts);center=[];sigma=[];weights=[]
                for j,col in enumerate(st.columns(3)):
                    with col:
                        st.write(f'Feature {j+1}');center.append(st.slider('Center',0.,1.,.5,.01,key=f'panel_c{j}'));sigma.append(st.slider('Width',.01,.5,.13,.01,key=f'panel_s{j}'));weights.append(st.slider('Impact',0.,1.,1. if j<2 else 0.,.05,key=f'panel_w{j}'))
                label=st.radio('Preferred class',[0,1],horizontal=True);connector=st.radio('Connector',['AND','OR'],horizontal=True);submit=st.form_submit_button('Insert rule')
            if submit:
                try:s.add_expert_rule(ExpertRule(center,sigma,weights,label,connector,annotator_id=name));st.rerun()
                except (ValueError,RuntimeError,FloatingPointError) as exc:st.error(str(exc))
if z['current'] is not None and not s.failed:
    p=z['current']['prediction'];st.subheader(f'Observation {p.observation_id} — pre-feedback decision')
    st.write({f'Feature {j+1}':float(v) for j,v in enumerate(z['X'][p.observation_id])})
    st.write(f"Predicted class **{p.label}** | native signed score **{p.score:+.5f}** | revision {p.model_revision}")
    st.dataframe(z['current']['explanation']['rules'],use_container_width=True)
    names=st.multiselect('Experts to request',s.experts,default=list(s.experts),key=f'panel_experts_{p.observation_id}')
    a,b=st.columns(2)
    if a.button('Issue annotation requests',disabled=not names or (s.remaining_requests is not None and len(names)>s.remaining_requests)):
        try:
            req=s.request(p.observation_id,names,timeout=z['timeout']);z['current']=None
            if z['interaction']=='Simulated panel':
                for q in req:
                    r=z['simulator'].schedule(q);heapq.heappush(z['queue'],(r.arrival_step,r.request_id,r))
                deliver()
            st.rerun()
        except (ValueError,RuntimeError,FloatingPointError) as exc:st.error(str(exc))
    if b.button('Skip without querying'):
        s.skip(p.observation_id);z['current']=None;st.rerun()

st.subheader('Outstanding requests')
req=s.pending_requests
if req:
    st.dataframe([asdict(r) for r in req],use_container_width=True)
    if z['interaction']=='Manual role-play' and z['current'] is None and not s.failed:
        by_id={r.request_id:r for r in req}
        rid=st.selectbox('Request',list(by_id),format_func=lambda k:f"#{k} | observation {by_id[k].observation_id} | expert {by_id[k].annotator_id}")
        r=by_id[rid]
        st.write({f'Feature {j+1}':float(v) for j,v in enumerate(z['X'][r.observation_id])})
        with st.form(f'panel_manual_response_{rid}'):
            choice=st.radio('Response',['Class 0','Class 1','Abstain'],horizontal=True)
            known_u=st.checkbox('Supply declared uncertainty',value=True);unc=st.slider('Declared binary uncertainty',0.,.5,.15,.05)
            cost=st.number_input('Optional reported response duration (seconds; 0 means omitted)',min_value=0.,value=0.)
            submitted=st.form_submit_button('Return response')
        if submitted:
            try:s.receive(r.request_id,FeedbackEvent(r.observation_id,None if choice=='Abstain' else int(choice[-1]),unc if known_u and choice!='Abstain' else None,annotator_id=r.annotator_id,cost_seconds=cost if cost>0 else None));st.rerun()
            except (ValueError,RuntimeError,FloatingPointError) as exc:st.error(str(exc))
else:st.caption('No outstanding requests.')
ledger=s.ledger;closed=[r for r in ledger if r['kind']=='finalize'];audited={r['observation_id'] for r in ledger if r['kind']=='reference_audit'}
st.subheader('Expert reliability — independent references only')
st.dataframe([dict(expert=k,**v) for k,v in s.reliability().items()],use_container_width=True)
st.caption('Beta prior mean starts at 0.5. Agreement is not ground truth. Reference audits do not train the model, and outstanding request weights are frozen.')
options=[r['observation_id'] for r in closed if r['request_ids'] and r['observation_id'] not in audited]
if options and z['current'] is None and m['reference_audits']<z['references'] and not s.failed:
    with st.expander('Evaluator: release an independent synthetic reference'):
        oid=st.selectbox('Closed queried observation',options)
        if st.button('Spend one reference audit slot'):
            try:s.audit_reference(oid,int(z['truth'][oid]),source='simulated_audit');st.rerun()
            except (ValueError,RuntimeError) as exc:st.error(str(exc))
if closed:
    st.subheader('Finalized panel decisions')
    st.dataframe([dict(observation=r['observation_id'],finalized_at=r['step'],age=r['age'],label=r['decision']['label'],
              uncertainty=r['decision']['uncertainty'],decision=r['decision']['reason'],conflict=r['decision']['disagreement'],
              admission=r['admission']['reason'],audit_count=r['admission']['audits'],quality_score=r['admission']['lower_score'],
              update=r['model_update'],timeouts=r['timed_out'],prediction_revision=r['prediction']['model_revision'],
              learning_revision=r['learning_revision_before']) for r in closed],use_container_width=True)
    with st.expander('Inspect votes and applied learning (last finalized panel)'):
        queried=[r for r in closed if r['request_ids']]
        if queried:st.json(queried[-1])
        else:st.caption('No queried panels finalized yet.')
with st.expander('Evaluator view — only closed observations; not an annotation source'):
    ids={r['observation_id'] for r in closed};evaluated=[r for r in z['evaluation'] if r['observation_id'] in ids]
    if evaluated:
        st.metric('Closed-observation prequential accuracy',f"{np.mean([r['correct'] for r in evaluated]):.1%}")
        st.dataframe(evaluated,use_container_width=True)
    st.caption('Evaluation truth shown here is separate from the learner. Avoid opening this view during manual role-play.')
with st.expander('Current interpretable rule base'):
    st.code('\n\n'.join(s.model.show_rules(min_impact=.2)))
    if st.button('Calculate IEFS metrics now',disabled=s.failed):
        try:
            from iefs import ModelAdapter, InterpretabilityMonitor, check_fidelity
            from hefs.iefs_adapter import register_iefs_adapters
            base=ModelAdapter(s.model,registry=register_iefs_adapters()).snapshot()
            metrics=InterpretabilityMonitor(domain=[[0]*3,[1]*3],literature=True).observe(s.clock,base,z['ref'])
            fidelity=check_fidelity(base,z['ref'],native_predict=s.model.predict_one,native_scores=lambda x:np.array([-s.model.score(x),s.model.score(x)]))
            st.write({k:metrics[k] for k in ('native_completeness','geometric_completeness','distinguishability','activation_distinguishability','consistency')});st.write(f'Fidelity: {fidelity.passed} ({fidelity.n_samples} reference samples)')
        except ImportError:st.info('Install the optional HEFS[iefs] dependency for this view.')
if i==n and not s.pending_count and not z['queue']:st.success('Stream and feedback queue complete.')
if (not s.pending_count and not z['queue']) or s.failed:
    export=dict(protocol=dict(seed=z['seed'],scope='synthetic local demonstration',scenario=z['scenario'],profiles=[asdict(p) for p in z['profiles']],admission=asdict(s.admission),aggregator=asdict(s.aggregator)),summary=m,events=ledger,evaluator_only=z['evaluation'])
    st.download_button('Download JSON audit',json.dumps(export,indent=2,ensure_ascii=False,allow_nan=False),file_name='HEFS_panel_session.json',mime='application/json')
else:st.caption('Finish the open panels and drain any late responses before exporting the completed audit.')
