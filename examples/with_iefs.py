"""Optional interoperability example: install .[validation,iefs] first."""
import numpy as np
from hefs import EFNCExp, HITLSession, ExpertRule, FeedbackEvent
from hefs.legacy_demo import stream
from hefs.iefs_adapter import register_iefs_adapters
from iefs import ModelAdapter, InterpretabilityMonitor, LinguisticScale, check_fidelity

X,y,o,u=stream('exp',42,100,40)
s=HITLSession(EFNCExp(3));s.add_expert_rule(ExpertRule([.8,.18,.5],[.13,.13,.3],[1,1,0],1,source='simulated'));s.fit(X[:40],o[:40],u[:40])
ad=ModelAdapter(s.model,registry=register_iefs_adapters());monitor=InterpretabilityMonitor(domain=[[0]*3,[1]*3],literature=True)
for i in range(40,100):
    p=s.predict(X[i]);s.update(FeedbackEvent(p.observation_id,int(o[i]),float(u[i]),source='simulated'))
    if i%20==0:monitor.observe(i,ad.snapshot(),X[:30])
base=ad.snapshot();report=check_fidelity(base,X[:30],native_predict=s.model.predict_one,native_scores=lambda x:np.array([-s.model.score(x),s.model.score(x)]));assert report.passed,report
print(report);print('\n'.join(LinguisticScale.fit(X[:40]).render(base)))
