"""Executable event-time example using two outstanding panels and three specialists."""
import numpy as np
from hefs import EFNCU, PanelSession, VoteAggregator, FeedbackEvent, FeedbackRejected

rng=np.random.default_rng(42);X=rng.random((64,3));y=(X[:,0]+X[:,1]>1).astype(int)
s=PanelSession(EFNCU(3),['A','B','C'],aggregator=VoteAggregator('reliability'),max_requests=6,max_reference_audits=1).fit(X[:60],y[:60])

# First panel waits for responses. The next observation can still be predicted.
p0=s.predict(X[60]);q0=s.request(p0.observation_id,['A','B','C'],timeout=3)
s.receive(q0[0].request_id,FeedbackEvent(0,1,.1,annotator_id='A'))
s.advance_to(1)
p1=s.predict(X[61]);q1=s.request(p1.observation_id,['A','B','C'],timeout=2)
for req,label in zip(q1,[0,0,1]):
    r=s.receive(req.request_id,FeedbackEvent(1,label,.1,annotator_id=req.annotator_id))
print('Observation 1 closed first:',r['decision'], 'update',r['model_update'])
# A distinct, explicitly verified synthetic reference only updates future trust.
s.audit_reference(1,int(y[61]),source='simulated_audit')
s.advance_to(2);s.receive(q0[1].request_id,FeedbackEvent(0,0,.2,annotator_id='B'))
s.advance_to(4) # C misses the inclusive deadline; majority is tied, no learning.
try:s.receive(q0[2].request_id,FeedbackEvent(0,1,.05,annotator_id='C',cost_seconds=3.))
except FeedbackRejected as exc:print('Late annotation rejected:',exc.reason)
print('Original prediction revisions:',p0.model_revision,p1.model_revision)
print('Summary:',s.summary())
