"""Optional Streamlit laboratory with real sequential model updates.
Launch: python -m streamlit run playground/live.py
Synthetic observations; manual or simulated feedback, not a human-subject study.
"""
import json
from copy import deepcopy
import numpy as np
import streamlit as st
from hefs import EFNNGen, EFNCU, EFNCExp, HITLSession, FeedbackEvent, ExpertRule, SimulatedExpert
from hefs.legacy_demo import stream

st.set_page_config(page_title='HEFS | Human Feedback Lab',layout='wide')
st.title('HEFS — Human Feedback Lab')
st.caption('Local research alpha. Actual native model updates on a synthetic stream. A raw score is not a calibrated probability. The ground truth is disclosed only after closing the observation.')
with st.sidebar:
    st.header('New session')
    mode=st.selectbox('Model',['u','exp','gen'],format_func=lambda x:{'gen':'EFNN-Gen','u':'EFNC-U','exp':'EFNC-Exp'}[x])
    seed=st.number_input('Seed',min_value=0,value=42,step=1)
    horizon=st.slider('Online observations',20,200,60,10)
    limit=st.slider('Maximum online label requests',0,horizon,min(30,horizon))
    eta=st.slider('Automatically protected generalist rules',0,4,2) if mode=='gen' else None
    known_prior=st.checkbox('Insert the known simulated expert prior before warm-up',value=False) if mode=='exp' else False
    record_inputs=st.checkbox('Include input values in audit export',value=False)
    new=st.button('Start / reset session',type='primary')
if new or 'hefs_live' not in st.session_state:
    warm=60; X,y,o,u=stream(mode,int(seed),warm+horizon,warm)
    model=EFNNGen(3,eta=eta,seed=int(seed)) if mode=='gen' else (EFNCU(3,seed=int(seed)) if mode=='u' else EFNCExp(3,seed=int(seed)))
    s=HITLSession(model,max_queries=int(limit),record_inputs=record_inputs)
    if known_prior:s.add_expert_rule(ExpertRule([.8,.18,.5],[.13,.13,.3],[1,1,0],1,source='simulated'))
    s.fit(X[:warm],o[:warm],u[:warm]);st.session_state.hefs_live=dict(session=s,X=X[warm:],truth=y[warm:],expert=SimulatedExpert(o[warm:],u[warm:]),mode=mode,evaluation=[],last=None,seed=int(seed))
z=st.session_state.hefs_live;s=z['session'];i=len(z['evaluation']);n=len(z['X']);st.caption(f"Running session: {s.capabilities.model} | seed {z['seed']} | {n} online observations")

def close(kind,label=None,uncertainty=None):
    p=s.pending; x=z['X'][p.observation_id]
    if kind=='skip':row=s.skip(p.observation_id,reason='user_skip')
    elif kind=='simulated':row=s.update(z['expert'].respond(p,include_uncertainty=s.capabilities.declared_uncertainty))
    else:row=s.update(FeedbackEvent(p.observation_id,label,uncertainty,source='human'))
    truth=int(z['truth'][p.observation_id]);z['evaluation'].append(dict(observation_id=p.observation_id,truth=truth,prediction=p.label,correct=int(p.label==truth),score=p.score,action=row['kind'],queries=s.budget.used,data_rules=row['after']['data_rules'],prior_rules=row['after']['prior_rules']));z['last']=dict(row=row,truth=truth,post_score=s.model.score(x));st.rerun()

m=s.summary();a,b,c,d=st.columns(4);a.metric('Closed observations',f'{i}/{n}');b.metric('Requests',f"{m['online_requests']}/{s.budget.limit}");c.metric('Data / prior rules',f"{m['data_rules']} / {m['prior_rules']}");d.metric('Prequential accuracy',f"{np.mean([r['correct'] for r in z['evaluation']]):.1%}" if i else '—')
if s.failed:st.error('The native learner failed. Export its audit and start a new session; do not retry an uncertain update.')
if not s.failed and s.pending is None:
    if i<n and st.button('Predict next observation',type='primary'):
        s.predict(z['X'][i]);st.rerun()
    elif i==n:st.success('Stream complete. Export the audit and evaluation log below.')
    if s.capabilities.expert_rule_insertion and i<n:
        with st.expander('Insert a human-authored rule between observations'):
            with st.form('new_expert_rule'):
                c0,c1,c2=st.columns(3);cols=[c0,c1,c2];center=[];sigma=[];weights=[]
                for j,col in enumerate(cols):
                    with col:
                        st.write(f'Feature {j+1}');center.append(st.slider('Center',0.,1.,.5,.01,key=f'c{j}'));sigma.append(st.slider('Sigma',.01,.5,.13,.01,key=f's{j}'));weights.append(st.slider('Impact',0.,1.,1. if j<2 else 0.,.05,key=f'w{j}'))
                connector=st.radio('Connector',['AND','OR'],horizontal=True);label=st.radio('Preferred class',[0,1],horizontal=True)
                submit=st.form_submit_button('Insert fixed expert rule')
            if submit:
                try:rid=s.add_expert_rule(ExpertRule(center,sigma,weights,label,connector));st.success('Inserted '+rid);st.rerun()
                except ValueError as exc:st.error(str(exc))
if s.pending is not None and not s.failed:
    p=s.pending;st.subheader(f'Observation {p.observation_id+1}: prediction before feedback');st.write({f'Feature {j+1}':float(v) for j,v in enumerate(z['X'][p.observation_id])});st.write(f'Predicted class: **{p.label}** | signed score: **{p.score:+.5f}**');st.dataframe(s.explanation()['rules'],use_container_width=True)
    with st.form('response'):
        choice=st.radio('Your response',['Class 0','Class 1','Abstain'],horizontal=True)
        u=st.slider('Declared binary uncertainty',0.,.5,0.,.05) if s.capabilities.declared_uncertainty else None
        send=st.form_submit_button('Apply human feedback',disabled=not s.budget.available)
    if send:
        try:close('human',None if choice=='Abstain' else int(choice[-1]),None if choice=='Abstain' else u)
        except (ValueError,RuntimeError,FloatingPointError) as exc:st.error(str(exc))
    a,b=st.columns(2)
    if a.button('Use simulated expert',disabled=not s.budget.available):
        try:close('simulated')
        except (ValueError,RuntimeError,FloatingPointError) as exc:st.error(str(exc))
    if b.button('Skip without requesting a label'):close('skip')
if z['last'] is not None:
    with st.expander('Last completed observation — evaluator only',expanded=True):
        r=z['last']['row'];st.write(f"True synthetic class: {z['last']['truth']} | previous prediction: {r['prediction']['label']} | action: {r['kind']}");st.write(f"Pre-update score: {r['prediction']['score']:+.5f} | post-intervention score: {z['last']['post_score']:+.5f}");st.caption('Only the pre-update prediction counts toward performance. The post-update score is a descriptive immediate response, not held-out accuracy.');st.json(r)
with st.expander('Current knowledge and evaluation'):
    st.code('\n\n'.join(s.model.show_rules(min_impact=.2)));st.caption('Display threshold hides terms only in text.')
    if z['evaluation']:
        acc=np.cumsum([r['correct'] for r in z['evaluation']])/np.arange(1,i+1);st.line_chart({'Prequential cumulative accuracy':acc});st.line_chart({'Data rules':[r['data_rules'] for r in z['evaluation']],'Prior rules':[r['prior_rules'] for r in z['evaluation']]});st.dataframe(z['evaluation'])
if s.pending is None or s.failed:
    export=dict(protocol=dict(seed=z['seed'],model=s.capabilities.model,scope='synthetic local demonstration'),summary=s.summary(),feedback_audit=s.ledger,evaluator_only=z['evaluation'])
    st.download_button('Download JSON audit',json.dumps(export,indent=2,ensure_ascii=False),file_name='HEFS_session.json',mime='application/json')
else:st.caption('Close the pending observation before exporting the audit.')
