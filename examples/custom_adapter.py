"""Minimal non-fuzzy extension example. This is a toy perceptron, not a benchmark."""
import numpy as np
from hefs import LearnerAdapter, PanelSession, FeedbackEvent

class PerceptronPort(LearnerAdapter):
    model_name='Demonstration perceptron'; n_features=2
    def __init__(self):self.weights=np.zeros(2);self.bias=0.;self.updates=0
    def fit(self,X,y,uncertainty):
        for x,label in zip(X,y):self.learn(x,int(label),None)
    def predict(self,x):
        score=float(x@self.weights+self.bias);return int(score>0),score
    def learn(self,x,label,uncertainty):
        assert uncertainty is None
        p,_=self.predict(x);delta=.1*(label-p);self.weights+=delta*x;self.bias+=delta;self.updates+=1
    def state(self):return {'updates':self.updates,'weights':self.weights.tolist(),'bias':self.bias}

X=np.array([[.1,.2],[.8,.9],[.1,.7],[.9,.2]]);y=np.array([0,1,0,1]);port=PerceptronPort()
s=PanelSession(port,['expert'],max_requests=1).fit(X[:3],y[:3]);p=s.predict(X[3]);q=s.request(p.observation_id,['expert'])[0]
row=s.receive(q.request_id,FeedbackEvent(p.observation_id,1,.2,annotator_id='expert'))
assert row['model_update'] and row['applied_uncertainty'] is None
print('Custom learner received the aggregated label; uncertainty recorded but not applied.')
print(s.summary())
