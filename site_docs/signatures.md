# API signature reference

Signatures generated from the local **HEFS 0.1.0a3** source. This is a callable reference, not a guarantee of support for every input or a replacement for the protocol contracts. See [API guide](api.html), [panel](panel.html) and [admission](admission.html).

## Native models

### `EFNNGen`

```python
EFNNGen(n_features, eta=2, alpha=0.5, purity=0.8, prior_clip=True, rcond=0.001, constrained=True, **kwargs)
```

```python
EFNNGen.activation(self, x, r)
EFNNGen.explain(self, x)
EFNNGen.fit(self, X, y)
EFNNGen.learn_one(self, x, y)
EFNNGen.predict(self, X)
EFNNGen.predict_one(self, x)
EFNNGen.score(self, x)
EFNNGen.show_rules(self, names=None, min_impact=0.2)
EFNNGen.snapshot(self)
```

### `EFNCU`

```python
EFNCU(n_features, gamma=3.0, birth_uncertainty=0.2, respect_uncertainty=True, **kwargs)
```

```python
EFNCU.activation(self, x, r)
EFNCU.allocate(self, x, y, u)
EFNCU.explain(self, x)
EFNCU.fit(self, X, y, uncertainty=None)
EFNCU.learn_one(self, x, y, uncertainty=0.0)
EFNCU.predict(self, X)
EFNCU.predict_one(self, x)
EFNCU.score(self, x)
EFNCU.show_rules(self, names=None, min_impact=0.2)
EFNCU.snapshot(self)
```

### `EFNCExp`

```python
EFNCExp(n_features, gamma=3.0, respect_uncertainty=True, **kwargs)
```

```python
EFNCExp.activation(self, x, r)
EFNCExp.add_expert_rule(self, center, sigma, weights, label, connector='AND')
EFNCExp.explain(self, x)
EFNCExp.fit(self, X, y, uncertainty=None)
EFNCExp.learn_one(self, x, y, uncertainty=0.0)
EFNCExp.predict(self, X)
EFNCExp.predict_one(self, x)
EFNCExp.score(self, x)
EFNCExp.show_rules(self, names=None, min_impact=0.2)
EFNCExp.snapshot(self)
```

## Synchronous feedback

### `FeedbackEvent`

```python
FeedbackEvent(observation_id: 'int', label: 'Optional[int]', uncertainty: 'Optional[float]' = None, source: 'str' = 'human', annotator_id: 'Optional[str]' = None, cost_seconds: 'Optional[float]' = None) -> None
```

One response to a pending observation. None label means abstention.

### `ExpertRule`

```python
ExpertRule(center: 'tuple[float, ...]', sigma: 'tuple[float, ...]', weights: 'tuple[float, ...]', label: 'int', connector: 'str' = 'AND', source: 'str' = 'human', annotator_id: 'Optional[str]' = None, cost_seconds: 'Optional[float]' = None) -> None
```

### `Prediction`

```python
Prediction(observation_id: 'int', label: 'int', score: 'float', model_revision: 'int') -> None
```

### `HITLSession`

```python
HITLSession(model, *, max_queries=None, record_inputs=False)
```

```python
HITLSession.add_expert_rule(self, spec: 'ExpertRule')
HITLSession.explanation(self)
HITLSession.export_report(self, out)
HITLSession.fit(self, X, y, uncertainty=None)
HITLSession.predict(self, x)
HITLSession.skip(self, observation_id, *, reason='policy_not_selected')
HITLSession.summary(self)
HITLSession.update(self, feedback: 'FeedbackEvent')
```

A session owns a fresh model. Do not mutate it externally or use concurrently.

### `capabilities`

```python
capabilities(model)
```

### `SimulatedExpert`

```python
SimulatedExpert(observed, uncertainty=None, *, abstain=None)
```

```python
SimulatedExpert.from_truth(truth, uncertainty, *, abstention_rate=0.0, seed=42)
SimulatedExpert.respond(self, prediction: hefs.feedback.Prediction, *, include_uncertainty=True)
```

Index by online observation ID. Keep evaluation truth outside the session.

### `QueryBudget`

```python
QueryBudget(limit: int | None = None, used: int = 0) -> None
```

```python
QueryBudget.charge(self)
```

### `AllLabels`

```python
AllLabels()
```

```python
AllLabels.should_query(self, prediction, budget)
```

### `RandomBudget`

```python
RandomBudget(horizon, queries, seed=42)
```

```python
RandomBudget.should_query(self, prediction, budget)
```

Fixed, ex ante random subset of online observation IDs; no target access.

### `MarginBudget`

```python
MarginBudget(threshold=0.25)
```

```python
MarginBudget.should_query(self, prediction, budget)
```

Ask when |native signed score| <= threshold and budget remains.

## Panel feedback

### `PanelSession`

```python
PanelSession(model, experts, *, aggregator=None, max_requests=None, max_reference_audits=0, max_pending=128, record_inputs=False, reliability_prior=(1.0, 1.0), reliability_window=None, admission=None)
```

```python
PanelSession.add_expert_rule(self, spec)
PanelSession.advance_to(self, step)
PanelSession.audit_reference(self, observation_id, label, *, source, cost_seconds=None)
PanelSession.explanation(self, observation_id)
PanelSession.export_report(self, out)
PanelSession.fit(self, X, y, uncertainty=None)
PanelSession.predict(self, x)
PanelSession.receive(self, request_id, feedback)
PanelSession.reliability(self)
PanelSession.request(self, observation_id, experts, *, timeout=0)
PanelSession.skip(self, observation_id, *, reason='policy_not_selected')
PanelSession.summary(self)
```

Asynchronous logical-time feedback around an online learner.

### `AnnotationRequest`

```python
AnnotationRequest(request_id: 'int', observation_id: 'int', annotator_id: 'str', issued_at: 'int', deadline: 'int', reliability_at_request: 'float') -> None
```

### `AggregationDecision`

```python
AggregationDecision(label: 'int | None', uncertainty: 'float | None', reason: 'str', scores: 'tuple[float, float]', margin: 'float | None', mean_declared_uncertainty: 'float | None', disagreement: 'bool', votes: 'tuple[dict, ...]') -> None
```

### `VoteAggregator`

```python
VoteAggregator(mode: 'str' = 'majority', missing_uncertainty: 'float' = 0.25) -> None
```

```python
VoteAggregator.resolve(self, responses)
```

Transparent evidence rules, not calibrated posterior probabilities.

### `FeedbackRejected`

```python
FeedbackRejected(reason)
```

```python
FeedbackRejected.add_note(self, object, /)
FeedbackRejected.with_traceback(self, object, /)
```

A response was not applied; inspect its reason and the event ledger.

### `ExpertProfile`

```python
ExpertProfile(annotator_id: 'str', accuracy: 'float' = 0.9, uncertainty_correct: 'float | None' = 0.1, uncertainty_incorrect: 'float | None' = 0.1, abstention_rate: 'float' = 0.0, min_delay: 'int' = 0, max_delay: 'int' = 0, cost_seconds: 'float | None' = None, accuracy_schedule: 'tuple[tuple[int, float], ...]' = ()) -> None
```

### `SimulatedPanel`

```python
SimulatedPanel(truth, profiles, *, seed=42)
```

```python
SimulatedPanel.schedule(self, request: 'AnnotationRequest')
```

### `ScheduledResponse`

```python
ScheduledResponse(request_id: 'int', arrival_step: 'int', feedback: 'FeedbackEvent') -> None
```

## Admission and extension

### `FeedbackAdmission`

```python
FeedbackAdmission(mode: 'str' = 'always', max_uncertainty: 'float' = 0.3, min_audits: 'int' = 6, min_lower_score: 'float' = 0.55, window: 'int' = 24, z: 'float' = 1.28) -> None
```

```python
FeedbackAdmission.decide(self, candidate, prediction, evidence)
```

Fixed ex-ante admission policy; no change to declared uncertainty.

### `AdmissionDecision`

```python
AdmissionDecision(accepted: 'bool', reason: 'str', stratum: 'str', audits: 'int' = 0, correct: 'int' = 0, observed_accuracy: 'float | None' = None, lower_score: 'float | None' = None) -> None
```

### `LearnerAdapter`

```python
LearnerAdapter()
```

```python
LearnerAdapter.add_expert_rule(self, spec)
LearnerAdapter.explain(self, x)
LearnerAdapter.fit(self, X, y, uncertainty)
LearnerAdapter.learn(self, x, label, uncertainty)
LearnerAdapter.predict(self, x) -> 'tuple[int, float]'
LearnerAdapter.snapshot(self)
LearnerAdapter.state(self) -> 'dict'
```

Explicit extension contract for binary online learners.

### `NativePanelAdapter`

```python
NativePanelAdapter(model)
```

```python
NativePanelAdapter.add_expert_rule(self, spec)
NativePanelAdapter.explain(self, x)
NativePanelAdapter.fit(self, X, y, uncertainty)
NativePanelAdapter.learn(self, x, label, uncertainty)
NativePanelAdapter.predict(self, x)
NativePanelAdapter.snapshot(self)
NativePanelAdapter.state(self)
```

Adapter for the three exact HEFS native classes; no equation changes.
