"""Run a tiny reproducible interactive-learning example without Streamlit."""
from datetime import datetime
from pathlib import Path
import numpy as np
from hefs import EFNCU, HITLSession, SimulatedExpert, RandomBudget
from hefs.legacy_demo import stream

X,truth,observed,u=stream('u',42,n=100,warm=40)
s=HITLSession(EFNCU(3),max_queries=20).fit(X[:40],observed[:40],u[:40])
expert=SimulatedExpert(observed[40:],u[40:]);policy=RandomBudget(60,20,seed=42)
correct=[]
for j,x in enumerate(X[40:]):
    p=s.predict(x)
    if policy.should_query(p,s.budget):s.update(expert.respond(p))
    else:s.skip(p.observation_id)
    # Only the evaluator sees clean truth; no feedback unless selected.
    correct.append(p.label==truth[40+j])
print('Prequential accuracy:',np.mean(correct));print(s.summary())
s.export_report(Path('results_run_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
