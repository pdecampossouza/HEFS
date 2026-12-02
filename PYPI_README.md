# HEFS — Human-guided Evolving Fuzzy Systems

**Learn together. Preserve knowledge.**

Research alpha 0.1.0a3: a Python platform for human feedback, knowledge preservation, and reproducible evaluation of evolving fuzzy systems.

- **EFNN-Gen**: automatically selects and preserves generalist fuzzy knowledge.
- **EFNC-U**: incorporates declared label uncertainty into evolving learning.
- **EFNC-Exp**: integrates explicit expert-authored rules and uncertain labels.
- Synchronous and multi-expert feedback sessions, budgets, abstention, delayed responses, audited reliability, voting and admission policies.
- Optional IEFS adapters for inspecting the learned knowledge and testing explanation fidelity.

The learners are educational reconstructions, not the original experimental implementations. The current native scope is normalized tabular binary classification. EFNN-Act integration is intentionally deferred. Archived benchmarks use simulated experts, including the real-observation datasets. No real-human efficacy or general superiority is claimed.

## Installation

```sh
python -m pip install human-guided-evolving-fuzzy-systems==0.1.0a3
python -m pip install 'human-guided-evolving-fuzzy-systems[validation,iefs]==0.1.0a3'
```

```python
import numpy as np
from hefs import EFNCU

X = np.array([[.1,.2],[.2,.1],[.8,.9],[.9,.8]])
y = np.array([0,0,1,1])
model = EFNCU(n_features=2)
model.fit(X, y, np.zeros(len(y)))
x = np.array([.7,.8])
print(model.predict_one(x))  # predict before feedback
model.learn_one(x, 1, 0.15)
```

[Repository and complete examples](https://github.com/pdecampossouza/HEFS) · [Documentation](https://pdecampossouza.github.io/HEFS/) · [IEFS](https://github.com/pdecampossouza/IEFS)

Original model papers: [EFNN-Gen](https://doi.org/10.1109/EAIS51927.2022.9787690), [EFNC-U](https://doi.org/10.1007/s12530-022-09455-z), [EFNC-Exp](https://doi.org/10.1016/j.fss.2022.11.009). Cite the exact software version, the relevant papers, and data sources. Software license: GPL-3.0-only. Data and dependencies retain their own terms (see notices distributed with the package). Research and education only.
