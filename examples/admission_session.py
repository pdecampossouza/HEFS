"""A deterministic audit-gate demonstration, no external dataset needed."""
import numpy as np
from hefs import EFNCU, PanelSession, FeedbackAdmission, FeedbackEvent, VoteAggregator

rng=np.random.default_rng(42)
X=rng.random((55,3)); y=(X[:,0]+X[:,1]>1).astype(int)
s=PanelSession(EFNCU(3),['A'],aggregator=VoteAggregator('majority'),
               admission=FeedbackAdmission('audited',min_audits=2),
               max_requests=5,max_reference_audits=3).fit(X[:50],y[:50])
for i in range(5):
    p=s.predict(X[50+i]);req=s.request(p.observation_id,['A'])[0]
    # Synthetic demonstration; the simulator returns a correct label, not a human study.
    result=s.receive(req.request_id,FeedbackEvent(i,int(y[50+i]),.1,source='simulated',annotator_id='A'))
    print(i,result['admission'], 'learned=',result['model_update'])
    if i<3:s.audit_reference(i,int(y[50+i]),source='simulated_audit')
print(s.summary())
