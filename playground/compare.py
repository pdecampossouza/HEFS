"""Optional Streamlit playground. Run: streamlit run app.py."""
from copy import deepcopy
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from hefs.legacy_demo import run,variants,rolling,DEFAULT_MODEL,MODELS,NAMES
st.set_page_config(page_title='Human-in-the-loop fuzzy learning',layout='wide')
model=st.sidebar.selectbox('Model',MODELS,index=MODELS.index(DEFAULT_MODEL),format_func=lambda x:{'gen':'EFNN-Gen','u':'EFNC-U','exp':'EFNC-Exp'}[x])
st.title({'gen':'EFNN-Gen | Generalist rules','u':'EFNC-U | Expert uncertainty','exp':'EFNC-Exp | Expert rules and uncertainty'}[model])
st.caption('Educational reconstruction, not original experiment replication. All explanations use the actual model state.')
seed=st.sidebar.number_input('Random seed',value=42,min_value=0,step=1)
name=st.sidebar.selectbox('Learning strategy',[k for k,_ in variants(model)])
opt=dict(variants(model))[name].copy()
if model=='gen':opt['eta']=st.sidebar.slider('Number of generalist rules',0,8,int(opt['eta']))
if model=='u':opt['birth_uncertainty']=st.sidebar.slider('Uncertainty cutoff for new clouds (demo)',0.,.5,.20,.05)
if model in ('exp','u'):opt['gamma']=st.sidebar.slider('SODA granularity',2.,6.,3.,.5)
threshold=st.sidebar.slider('Minimum displayed feature impact',0.,1.,.2,.05)
connector=st.sidebar.selectbox('Data neuron connector',['alternating','AND','OR'])
if st.sidebar.button('Run stream',type='primary') or 'simulation' not in st.session_state:
    with st.spinner('Executing predict-then-learn stream'):
        st.session_state.simulation=(model,name,run(model,int(seed),opt,connector=connector))
model,name,r=st.session_state.simulation; m=r['model']; l=r['log']; ok=np.array([v['correct'] for v in l]);ts=np.array([v['t'] for v in l]); st.caption(f'Showing last executed run: {model.upper()} | {name}')
a,b,c=st.columns(3);a.metric('Prequential accuracy',f'{ok.mean():.2%}');b.metric('Data rules',len(m.rules));c.metric('Prior rules',len(m.priors))
perf,rules,member,impact,feedback,local=st.tabs(['Performance','Fuzzy rules','Memberships','Feature relevance','Human feedback','Local explanation'])
with perf:
    st.line_chart({'Rolling accuracy':rolling(ok),'Cumulative accuracy':np.cumsum(ok)/np.arange(1,len(ok)+1)})
    st.line_chart({'Data rules':[v['n_data'] for v in l],'Prior rules':[v['n_prior'] for v in l]})
with rules:
    st.markdown('Full inference is unchanged by the display threshold. Consequents are signed coefficients, not probabilities.')
    t=st.slider('Post-update stream step',0,len(l)-1,len(l)-1);snap=r['snapshots'][t]
    for q in snap:
        with st.expander(f"{q['id']} | {q['source']} | {q['mode']} | {q['coefficient']:+.3f}"):
            terms=[f'{f}: c={c:.3f}, sigma={s:.3f}, impact={w:.3f}' for f,c,s,w in zip(NAMES,q['center'],q['sigma'],q['weights']) if w>=threshold]
            st.write('IF '+(' '+q['mode']+' ').join(terms or ['[all terms hidden]'])+f" THEN {q['coefficient']:+.4f}");st.write(f"Support: {q['support']} · Specificity: {q['specificity']:.4f} · Mean annotation uncertainty: {q['average_uncertainty']}")
with member:
    f=st.selectbox('Feature',list(range(3)),format_func=lambda j:NAMES[j]);fig,ax=plt.subplots(figsize=(8,3.8));g=np.linspace(0,1,250)
    for q in snap:ax.plot(g,np.exp(-.5*((g-q['center'][f])/q['sigma'][f])**2),label=q['id'],alpha=.8,ls='--' if q['source']!='data' else '-')
    ax.set(xlabel=NAMES[f],ylabel='Membership',ylim=(0,1.05));ax.legend(ncol=3,fontsize=7);st.pyplot(fig);plt.close(fig)
with impact:st.line_chart({name:r['weights'][:,j] for j,name in enumerate(NAMES)})
with feedback:
    if model=='gen':st.dataframe([dict(rule=a,specificity=b,initial_coefficient=c,selected=any(p.parent==a for p in m.priors)) for a,b,c in m.ranking])
    elif model=='u':st.bar_chart({k:sum(v['event']==k for v in l) for k in ('assign','birth','reject')});st.dataframe([{'rule':q['id'],'average_uncertainty':q['average_uncertainty'],'impurity':q['cloud_impurity']} for q in m.snapshot()])
    else:
        st.write('Frozen expert rules:',m.fixed);st.line_chart({'Annotation uncertainty':[v['uncertainty'] for v in l],'Update norm':[v['update_norm'] for v in l]})
with local:
    t,x,e,rows=r['example'];st.write(f'Pre-update explanation at sample {t}: class {e["prediction"]}, raw score {e["score"]:.4f}, bias {e["bias"]:.4f}');st.dataframe(e['rules'])
    st.write('Exact additive check:',e['bias']+sum(q['contribution'] for q in e['rules']))

if model in ('u','exp'):
    st.divider()
    st.subheader('Try human feedback yourself')
    st.caption('Independent copy of the final model. This does not change the recorded prequential experiment.')
    with st.form('human_feedback'):
        x=np.array([st.slider(f'Input: {name}',0.,1.,.5,.01,key=f'input_{j}') for j,name in enumerate(NAMES)])
        y=st.selectbox('Expert class label',[0,1]); u=st.slider('Declared label uncertainty',0.,.5,.1,.01)
        if model=='exp':
            action=st.radio('Feedback type',['Annotate sample','Insert an expert rule']);mode=st.selectbox('New rule connector',['AND','OR']);
            widths=np.array([st.slider(f'Rule sigma: {name}',.01,.5,.13,.01,key=f'width_{j}') for j,name in enumerate(NAMES)])
            impacts=np.array([st.slider(f'Rule impact: {name}',0.,1.,1. if j<2 else 0.,.05,key=f'impact_{j}') for j,name in enumerate(NAMES)])
        submitted=st.form_submit_button('Apply feedback to copy')
    if submitted:
        copy=deepcopy(m);before=copy.score(x)
        try:
            if model=='exp' and action=='Insert an expert rule':
                rid=copy.add_expert_rule(x,widths,impacts,int(y),mode);st.success(f'Inserted fixed expert rule {rid}.')
            else:st.json(copy.learn_one(x,int(y),u))
            st.write(f'Raw score before: {before:+.4f}; after: {copy.score(x):+.4f}');st.dataframe(copy.explain(x)['rules']);st.code('\n\n'.join(copy.show_rules(NAMES,threshold)),language=None)
        except ValueError as exc:st.error(str(exc))
