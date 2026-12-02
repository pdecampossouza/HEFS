# Generalized human-feedback protocol (0.1.0a2)

This is a new orchestration layer, not a modification of EFNN-Gen, EFNC-U or EFNC-Exp, and not a reproduction of their published benchmarks. The original synchronous `HITLSession` remains available with its original semantics. `PanelSession` supports multiple outstanding observations and a fixed batch of requests per observation.

**A3 note:** by default all resolved candidates still learn. The optional [feedback admission layer](ADMISSION_PROTOCOL.md) may reject a resolved label before learning, without refunding annotation slots. All earlier a2 results use default admission.

## Event sequence and contracts

1. `fit(X,y,uncertainty=None)` initializes a fresh learner from explicit bootstrap labels. Features are finite and normalized to [0,1] with integer binary labels; no future scaling information is introduced.
2. `predict(x)` assigns an observation ID and immutable pre-feedback prediction with a model revision. `explanation(id)` can inspect this prediction at its original revision before requesting or skipping.
3. `request(id, experts, timeout=k)` issues an atomic batch of requests to distinct registered pseudonymous experts. **Each issued request spends one slot**, even if nobody answers. It records the current reliability estimate, issued step, inclusive deadline and request ID. `skip(id)` spends no slot. No new prediction or clock advance is allowed before choosing one of these actions.
4. `advance_to(t)` moves the logical clock monotonically. Deadlines less than t expire in deterministic order (deadline, observation ID); a panel closes on expiration or after all its responses arrive. A response at exactly the deadline is accepted. A response after it is rejected and its first supplied cost is recorded separately; repeated late responses are not charged twice. When supplying events at the same tick, the caller controls their order; document that ordering. The benchmark expires old panels, delivers earlier queued responses, releases references, predicts, issues requests, then delivers immediate responses.
5. `receive(request_id, FeedbackEvent(...))` validates the request, observation and annotator identities; unmatched, duplicate, and late responses cannot learn. `label=None` means abstention, not negative class. A panel combines returned nonabstaining responses. Ties/no effective votes skip supervised learning. By default, or when the optional admission gate accepts the resolved candidate, the **original pending input** receives exactly one native update with the aggregated label. Delayed learning is in completion order, not original observation order. The deployed state may have changed since that prediction; both revision numbers are audited. No attempt is made to rewind learning or infer a historical counterfactual. Raw pending samples are removed at closure. `max_pending` bounds the outstanding sample count; the audit, metadata and returned labels still grow with the stream.
6. `audit_reference(id,label,source=...)` is a separate, optional release of independently verified labels for **closed, queried** observations. The default reference budget is zero. It updates reliability estimates, never native learner parameters or previous decisions. Source is a caller assertion, not automated evidence verification. Do not treat agreement, confidence, a model prediction or unrestricted access to held-out truth as a verified reference. The reference label is sensitive and recorded explicitly. Abstained/expired responses are not counted as correct or incorrect.
7. `add_expert_rule(ExpertRule(...))` is available only through the supported EFNC-Exp adapter, before warm-up or between prediction/request decisions; pending observations retain their original predictions. Existing protected rules cannot be altered. A rule insertion is distinct from a label update and its authoring cost is separate. EFNN-Gen protects automatically selected generalist rules; human review, correction, and arbitration of conflicting expert rules are **not implemented**.
8. `export_report(new_directory)` writes the session protocol, summary, ordered events and snapshots. Close all open panels and deliver or account for late responses before export; the session cannot see an external queue. A failed session can export a partial audit. No overwrite, concurrent access, restart/checkpoint replay, tamper-proof storage or production user authentication is claimed. Native exceptions fail closed, not transactional rollback.

## Expert identity, confidence and reliability

For expert i, r_i is the posterior mean under a Beta(a,b) prior given the explicit reference audits: (a+c_i)/(a+b+c_i+w_i). Defaults a=b=1. Here c_i and w_i are correct and incorrect **accepted nonabstaining audited responses**, not consensus votes. Without audits the estimate remains 0.5. `reliability_window=W` estimates using the last W audited nonabstaining labels per expert in reference-release order; lifetime correct/incorrect counters remain in the audit. Sparse or selectively audited labels can bias the estimate; it is not a calibrated model of human expertise, a measure of domain competence in all regions, or a guarantee of trust. The weight is frozen at request issuance, preventing later reference releases from silently changing already issued requests.

The declared binary uncertainty u is in [0,0.5]. Missing u is explicitly replaced by the configured `VoteAggregator.missing_uncertainty` (default 0.25), not automatically treated as certainty. In the original synchronous session missing uncertainty continues to mean zero. For exact single-expert synchronous behavior, set `missing_uncertainty=0.0` and use majority voting with no delay. Model margins are not expert uncertainty.

| Aggregation | Weight for label vote i |
| --- | --- |
| `majority` | 1 |
| `confidence` | 1 - 2 u_i |
| `reliability` | r_i |
| `hybrid` | r_i (1 - 2 u_i) |

Votes for each class are summed, S_0 and S_1. A tie (numerical tolerance 1e-12 relative / 1e-15 absolute) or zero effective total produces no update. Otherwise take argmax(S_0,S_1), normalized vote margin m=|S_1-S_0|/(S_1+S_0), and weighted mean declared uncertainty u_bar. The learner receives the **heuristic** aggregate uncertainty

`u* = 0.5 - (0.5 - u_bar) * m`.

It stays in [0,0.5], preserves uncertainty under unanimity, and increases it with disagreement. This is not a posterior error probability or a validated model of human cognition. No negative reliability weights or adversary inversion are used. EFNC-U and EFNC-Exp consume this uncertainty in their native learning mechanisms. EFNN-Gen records it but passes only the aggregated label because its native learner does not accept uncertainty. With two conflicting equally weighted votes there is no update. A 0.5-uncertainty response can still have a vote in majority/reliability modes; confidence-based modes assign it zero weight. No active-learning query method is added in this release.

## Cost and reporting

Annotation slots are counted at issue, not response. Separate totals track actual responses, abstentions, timeouts, first late responses, rejected attempts, ties, conflicting labels, resolved native updates, skips, peak pending inputs and reference audits. Durations are caller-supplied or simulated, never inferred from logical time. Report accepted-response, first-late-response, independent-reference and rule-authoring durations separately; missing costs stay missing in the session summary. Unreturned requests may also cost real human time; a request count is not total elapsed time. The benchmark assigns deterministic hypothetical response/audit durations solely for teaching.

`SimulatedPanel` uses pre-generated potential binary labels, correctness-dependent declared uncertainty, abstentions and integer delays per expert and observation. `ExpertProfile.accuracy_schedule` allows prespecified shifts in correctness. Draws are independent across simulated experts and observations conditional on configured probabilities. A potential response is delivered only when requested. This is a controlled simulator, not a validated description of humans, and does not model correlated expertise, malicious behavior, class-conditional competence, or continuous uncertainty calibration. The evaluator may hold clean truth outside the learner. In simulations only a predeclared reference release can alter future reliability.

## Quick API

```python
from hefs import EFNCU, PanelSession, VoteAggregator, FeedbackEvent

session = PanelSession(EFNCU(3), ['A', 'B'],
                       aggregator=VoteAggregator('reliability'),
                       max_requests=100, max_reference_audits=10,
                       reliability_window=6)
session.fit(X_initial, y_initial)
p = session.predict(x)
requests = session.request(p.observation_id, ['A','B'], timeout=3)
session.receive(requests[0].request_id,
    FeedbackEvent(p.observation_id, 1, .2, annotator_id='A'))
session.advance_to(1)
p2 = session.predict(next_x)
session.skip(p2.observation_id)
session.receive(requests[1].request_id,
    FeedbackEvent(p.observation_id, 1, .1, annotator_id='B'))
# Only when independently verified, and not from the consensus itself:
session.audit_reference(p.observation_id, verified_label,
                        source='verified_reference')
session.export_report('new_panel_run')
```

See the complete executable [panel session](../examples/panel_session.py), [custom adapter](../examples/custom_adapter.py), and [extending HEFS](EXTENDING_HEFS.md). For IEFS snapshots use the existing plugin registry with the native model; see [API](API.md). `RUN_HEFS_PANEL.bat` launches the new logical-time laboratory. Manual role-play is a local demonstration on synthetic data, not a multi-user annotation platform. The prior lab and tests are preserved.
