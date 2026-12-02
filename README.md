# HEFS — Human-guided Evolving Fuzzy Systems

**Learn together. Adapt continuously. Preserve knowledge.**

> Research alpha **0.1.0a3** | GPL-3.0-only | [Documentation](https://pdecampossouza.github.io/HEFS/) | [PyPI](https://pypi.org/project/human-guided-evolving-fuzzy-systems/)

HEFS unifies three existing educational Python implementations of evolving fuzzy classifiers and adds a common experimental layer for human feedback. The goal is to investigate **when feedback is useful, how it changes the model, and whether important knowledge survives continuous learning**. HEFS and [IEFS](https://github.com/pdecampossouza/IEFS) are complementary: HEFS records the intervention; IEFS measures the resulting knowledge structure.

| Model | Mechanism | Original publication |
| --- | --- | --- |
| EFNN-Gen | Automatically selects and protects broad, low-specificity generalist rules | [IEEE EAIS 2022](https://doi.org/10.1109/EAIS51927.2022.9787690) |
| EFNC-U | Class-aware cloud assignment and uncertainty-scaled RLS innovation | [Evolving Systems](https://doi.org/10.1007/s12530-022-09455-z) |
| EFNC-Exp | Human-authored immutable fuzzy rules, weighted SODA and uncertainty-aware learning | [Fuzzy Sets and Systems 2023](https://doi.org/10.1016/j.fss.2022.11.009) |

These are independent educational reconstructions, not the original paper implementations or reproductions of their published benchmarks. Gen and U use product/probabilistic-sum endpoint operators; Exp uses distinct lattice min/max endpoints. The integration preserves those differences. Generalist preservation is automatic in EFNN-Gen; it is not itself a human annotation. EFNN-Act remains available through IEFS and is a future HEFS integration.

## Evidence from the original integrated candidate (a1)

| Check | Result |
| --- | ---: |
| Unique automated tests | 29 passed (including 2 optional IEFS tests using matching API modules) |
| Source-to-session equivalence | 33 paired runs; 5,280 exact pre-update predictions/scores and post-update state matches |
| New educational experiments | 45 runs; 13,500 online predictions |
| Protected prior checks | 4,500; zero violations |
| Maximum additive explanation discrepancy | 3.55e-15 |
| Optional IEFS snapshot checks | 1,080 score/decision/decomposition comparisons; all passed |

The IEFS bridge was tested against the locally recovered 0.3.0a1 wheel API; seven relevant modules have identical Git blob hashes at IEFS tag v0.3.0a2. The maintainer subsequently reported successful a1 Windows tests and the original Streamlit laboratory. The a2 tests used the locally reconstructed IEFS 0.3.0a2 release source. The maintainer subsequently reported updating to a2; a3 requires its own independent Windows/browser validation. No statistical superiority or human-subject validation is claimed. See [validation evidence](docs/VALIDATION.md).

## 1. Preserve knowledge without hiding its cost

![EFNN-Gen initial specificity ranking from its original educational demonstration](reference/EFNN-Gen/example_output/generalist_selection.png)

![Protected generalist coefficients from the new integrated experiment](example_output/gen_protected.png)

The native algorithm ranks initial Gaussian rules by specificity, copies selected generalists, and protects their premises, impacts and signed coefficients. The new session verifies these parameters after every supervised update. Preserved rules cost additional inference capacity; they do not count against the adaptive data-rule cap. In the new 3-seed example the mean balanced accuracy is about 95.85% with either zero or two generalist rules. Protection is verified; predictive improvement is not demonstrated in this setting.

## 2. Learn from uncertain human feedback

![EFNC-U cloud allocation by declared uncertainty](example_output/u_allocation.png)

![EFNC-U balanced accuracy across conditions](example_output/u_comparison.png)

EFNC-U can reject an observation for cloud allocation while still adapting supervised feature relevance and consequent state. A cloud rejection therefore must not be interpreted as a complete learning skip. On the new synthetic stream, mean balanced accuracy was 77.14% with blind noisy labels, 82.85% with the uncertainty mechanism and 89.50% in the privileged clean-label reference. This contrast changes the use of uncertainty, not the annotation realization; the clean reference has different information. See [per-run results](example_output/summary.csv).

## 3. Incorporate explicit specialist knowledge

![Fixed expert consequent during online updates](example_output/exp_protected.png)

![Local explanation before and after the same feedback event](example_output/exp_local_feedback.png)

The expert rule is supplied from the known synthetic generating mechanism, not fitted on held-out labels. Its coefficient stays fixed while the data rules adapt. In the illustrated sample the signed score moves from approximately +0.934 to +1.123, with the expert-rule contribution unchanged. The post-update score is a descriptive immediate response; only the pre-update prediction is evaluated. In this experiment, expert plus uncertainty (95.62% mean balanced accuracy) did not outperform the blind/no-expert variant (96.04%). No gain is guaranteed by adding knowledge. Historical examples and unfavorable cases are retained.

## 4. Study the value of annotation effort

![Predictive quality versus actual query count for four EFNC-U policies](example_output/feedback_efficiency.png)

**Human feedback is not automatically beneficial.** The extra query study uses the same EFNC-U model, synthetic data and realized noisy labels within each seed. The new raw-score-margin policy is illustrative, not calibrated uncertainty and not EFNN-Act. All policies start from the same 100 clean warm-up labels.

| Policy | Mean online requests / 300 | Mean balanced accuracy |
| --- | ---: | ---: |
| All noisy online labels | 300 | 82.85% |
| No online labels | 0 | 88.23% |
| Random fixed 40% quota | 120 | 80.36% |
| Raw-score margin, 40% cap | 17.33 | 89.70% |

Circles are individual seed values; diamonds are means. The margin policy uses fewer than the allowed 120 queries; it is not a matched-count comparison with random sampling. These are three descriptive seeds with fixed settings, not a tuned or independently validated strategy. Compare with a frozen-model control and avoid post-hoc claims. See [all means](example_output/means.csv), [configuration](example_output/protocol.json) and [seed-42 audit logs](example_output/audit/).

## 5. Generalized multi-expert protocol (a2)

**A request is not a response. Agreement is not ground truth. Declared confidence is not independently observed reliability.** `PanelSession` separates these concepts from the native learner. Multiple observations can wait for answers at once; each individual expert request spends one budget slot at issue, including abstentions and timeouts. Feedback is matched to the request, annotator and observation. A panel finalizes once, at completion or expiry, then updates its original input in arrival/completion order. Explicit verified-reference releases affect only future reliability weights, not previous predictions or the learner. Existing `HITLSession` and all native model modules are unchanged. EFNN-Act remains deferred for a possible MSc extension.

| New validation | Result |
| --- | ---: |
| Total automated tests | 52 passed |
| Controlled panel experiments | 120 runs / 5 paired seeds |
| Prequential predictions | 36,000 |
| Issued individual requests | 25,200 |
| Resolved native updates / timeouts | 12,617 / 1,480 |
| Independent reference audits | 1,800 |
| IEFS fidelity comparisons | 21,600 passed |

The five panel strategies (majority, confidence, lifetime reliability, recent reliability with a six-audited-label window, and hybrid weighting) share exactly the same external evidence within each of 15 seed/scenario groups. Each receives 240 annotation slots and 24 reference audits. The frozen model has no online labels; the two single-expert controls have 240 individual requests, not the same queried-observation count or independent audit cost. Results are controlled synthetic examples, not human-subject experiments or evidence of statistical superiority.

![Actual asynchronous annotation request and response timelines](panel_output/delayed_request_timeline.png)

### Declared confidence can be misleading

![Balanced accuracy with delayed expert responses and stable competence](panel_output/delayed_accuracy.png)

| EFNC-U strategy | Immediate | Delayed | Changing competence + delay |
| --- | ---: | ---: | ---: |
| Frozen (no online feedback) | 90.00% | 90.00% | 90.00% |
| Single A | 90.26% | 90.20% | 89.38% |
| Single B | 56.44% | 55.72% | 55.72% |
| Majority | 85.32% | 81.83% | 80.77% |
| Declared confidence | 75.63% | 73.27% | 68.47% |
| Lifetime audited reliability | 88.94% | 87.11% | 85.37% |
| Recent audited reliability | 87.10% | 86.21% | 82.32% |
| Hybrid | 79.56% | 76.98% | 73.17% |

Mean balanced accuracy across the five paired seeds. Expert B is deliberately overconfident in this simulator. Audited reliability weighting has higher descriptive mean balanced accuracy than confidence weighting in each of these scenarios, but **the frozen control outperforms all panel strategies**. More feedback and more complex aggregation are not inherently helpful. The same evidence produces different learning counts and error rates, because some strategies abstain on ties. The single-A control receives many more distinct observations than the three-expert panel. These results do not isolate the causal effect of the number of annotators or establish a universally preferable aggregator.

![Reliability estimates from independent reference audits before and after a simulated competence change](panel_output/reliability_over_time.png)

The rolling six-audit estimate reacts more sharply than the lifetime estimate in this seed, but can be noisier. It did not improve mean predictive quality in this experiment. Simulated competence changes at online observation 150; only independently released references update the estimate. The reliability trajectories are estimates on the available audited responses, not known competence or ground truth.

![Resolved learning updates and the subset of incorrect aggregate annotations](panel_output/aggregation_outcomes.png)

![Final interpretability metrics on a fixed bootstrap reference](panel_output/knowledge_metrics.png)

The optional IEFS bridge monitors knowledge changes under identical feedback traces. Final-snapshot metrics are evaluated after pending feedback has drained; only earlier pre-feedback predictions contribute to online performance. A faithful explanation is not proof of correct prediction or human comprehensibility. See [the full panel protocol](docs/PANEL_PROTOCOL.md), [experiment settings](panel_output/protocol.json), [summary](panel_output/summary.csv), [means](panel_output/means.csv), [validation](panel_output/validation.json) and [seed-42 audit logs](panel_output/audit/).

### Start a multi-expert session

```python
from hefs import EFNCU, PanelSession, VoteAggregator, FeedbackEvent
session = PanelSession(EFNCU(3), ['A','B'],
    aggregator=VoteAggregator('reliability'),
    max_requests=100, max_reference_audits=10)
session.fit(X_initial, y_initial)
p = session.predict(x)
a, b = session.request(p.observation_id, ['A','B'], timeout=3)
session.receive(a.request_id, FeedbackEvent(p.observation_id, 1, .2, annotator_id='A'))
session.advance_to(1)
p2 = session.predict(next_x)
session.skip(p2.observation_id)
session.receive(b.request_id, FeedbackEvent(p.observation_id, 1, .1, annotator_id='B'))
```

The arrays are supplied by the user. Run the [complete executable example](examples/panel_session.py) for an out-of-order panel and a late response. `LearnerAdapter` supports explicit future adapters; the [non-fuzzy perceptron example](examples/custom_adapter.py) demonstrates the contract without claiming a new benchmark. [Suggested EFNN-Act MSc task](docs/EXTENDING_HEFS.md) documents the deferred integration.

Launch **`RUN_HEFS_PANEL.bat`** for the new simulated-panel/manual role-play laboratory. The original `RUN_HEFS_LAB.bat` remains the synchronous experience. A2 browser validation is pending. Reproduce the full panel experiment with:

```powershell
.venv/Scripts/python.exe -m hefs.panel_benchmark --out panel_results_run --horizon 300 --warmup 100 --seeds 42 0 1 7 19 --iefs
```

## Install and run locally

Python 3.10+; Python 3.12 recommended for the Windows test launcher. Extract the complete ZIP first. In PowerShell, from the `HEFS` root:

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install ".[validation,iefs]"
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m hefs.benchmark --out results_run --n 400 --warmup 100 --seeds 42 0 1
```

Or double-click `RUN_HEFS_TEST.bat`. It creates an isolated environment, installs the local package and the optional public IEFS dependency, checks tests, runs shorter original, panel and real-data benchmarks into a new directory, and exports logs and environment metadata. Internet is required for the initial installation. Once the first PyPI release is available, install `python -m pip install human-guided-evolving-fuzzy-systems==0.1.0a3`. To use only the model APIs, `python -m pip install .` installs NumPy and HEFS.

## Common session API

```python
from hefs import EFNCU, HITLSession, FeedbackEvent

session = HITLSession(EFNCU(3), max_queries=20)
session.fit(X_initial, y_initial)  # scaled [0,1], integer 0/1 labels
p = session.predict(x)              # predict without seeing the label
print(session.explanation())       # pre-update signed contributions
session.update(FeedbackEvent(p.observation_id, label=1, uncertainty=0.25))

p = session.predict(next_x)
session.update(FeedbackEvent(p.observation_id, label=None))  # abstention costs one request
p = session.predict(another_x)
session.skip(p.observation_id)      # no request or learner update
session.export_report('my_new_audit')
```

The arrays above are supplied by the user. For a complete executable example, see [examples/feedback_session.py](examples/feedback_session.py). One pending observation at a time; stale/duplicate feedback is rejected. Unknown uncertainty is logged as missing and interpreted as zero by the native learner. EFNN-Gen rejects nonzero uncertainty. Budget tracks synchronous responses including abstentions; warm-up labels and explicit expert-rule authoring costs are separate. No feedback means no native model update. The session does not consume evaluation truth. Audit is in memory and grows with the stream; it is not a tamper-proof database or a concurrent production service.

## Optional IEFS interoperability

```python
from iefs import ModelAdapter
from hefs.iefs_adapter import register_iefs_adapters

adapter = ModelAdapter(session.model, registry=register_iefs_adapters())
base = adapter.snapshot()
print(base.explain(x))
```

The bridge uses the exact native activations and signed score represented as `[-s, +s]`. The native tie rule is preserved. No model is retrained. The underlying representation is read-only and old snapshots remain stable after new interventions. Explicit plugin registration or the three `iefs.adapters` entry points can be used. The optional bridge does not install the external regressors and does not require the external regression compatibility patch. See [API guide](docs/API.md) and [examples/with_iefs.py](examples/with_iefs.py).

## Interactive laboratory

```powershell
.venv/Scripts/python.exe -m pip install ".[playground,iefs]"
.venv/Scripts/python.exe -m streamlit run playground/live.py
```

Use `RUN_HEFS_LAB.bat` to launch a sequential interaction session. Predict, label with uncertainty, abstain, skip, request a simulated response, insert an explicit expert rule between observations, and inspect the resulting audit. The original unified comparative playground is also available: `python -m streamlit run playground/compare.py`. The maintainer reported that the original Streamlit lab works on Windows. The updated a3 panel interface is syntax-checked locally and requires independent browser validation.

## 6. NEW: feedback admission on real observations (a3)

**A resolved human opinion is not automatically a learning instruction.** The new optional `FeedbackAdmission` layer decides whether a candidate label is incorporated, after the panel has aggregated the received evidence. Five fixed policies: `always` (default, original behavior), `never` (matched-evidence frozen control), `uncertainty` (aggregate uncertainty limit), `audited` (historical audited quality), and `conditional` (separate quality evidence for agreement/disagreement with the original prediction). Rejected proposals can still be audited later. Audits never train the native learner or alter a past decision. The audit score is a Wilson-form heuristic, not a calibrated probability or guarantee of a useful update. See [policy equations and experimental protocol](docs/ADMISSION_PROTOCOL.md).

| Current validation | Result |
| --- | ---: |
| Automated tests | 67 passed |
| Historical a2 runs reproduced with default admission | 24/24 |
| Real-observation benchmark | 90 runs / 18 matched-evidence groups |
| Prequential predictions | 36,720 |
| Individual simulated expert requests | 32,940 |
| Independent simulated reference audits | 5,490 |
| Resolved proposals / admitted updates / rejected proposals | 10,890 / 6,714 / 4,176 |
| IEFS fidelity comparisons | 4,320 passed |

### Real data, controlled simulated annotators

Three seeds, two expert scenarios and five admission policies for each dataset, using EFNC-U with a 12-rule adaptive cap. The Digits (3 versus 8) and Wisconsin Diagnostic Breast Cancer datasets are static public datasets arranged in seeded simulated streams. The Lisbon CP4 1000 pilot is a genuinely chronological energy/weather sequence; the learner predicts a high-demand binary label based on completed-block weather and current calendar. No genuine human annotations, clinical application, or operational electricity forecasting claim is made. Labels and scaling for model initialization are based on the bootstrap interval. Each matched group receives identical requests, responses, and independent reference releases. The `never` control receives the same requests and audits, but never learns; it is **not** a zero-cost strategy.

![Real-observation results under the reliable simulated expert scenario](real_output/reliable_balanced_accuracy.png)

![Real-observation results under changing simulated expert competence](real_output/competence_shift_balanced_accuracy.png)

| Dataset / expert scenario | Always | Never | Uncertainty | Audited | Conditional |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits / reliable | 88.96% | 94.57% | 88.68% | 90.55% | 92.27% |
| Digits / competence shift | 80.24% | 94.57% | 79.52% | 85.63% | 93.81% |
| Wisconsin / reliable | 68.46% | 87.78% | 76.94% | 72.48% | 83.45% |
| Wisconsin / competence shift | 74.68% | 87.78% | 73.42% | 75.74% | 75.56% |
| Lisbon / reliable | 65.22% | 54.54% | 69.74% | 77.15% | 76.12% |
| Lisbon / competence shift | 79.91% | 54.54% | 74.98% | 80.71% | 65.66% |

Mean balanced accuracy across three paired seeds (same chronological Lisbon data and different expert/query simulations). No policy was tuned using these outcomes. In the static datasets, freezing the model is better on average than any updating policy under both expert scenarios. The conditional gate reduces the digit degradation under competence shift (13.58 percentage points above always; still 0.76 points below the frozen control). In the Lisbon reliable scenario, the audited policy is 11.94 points above always and 22.62 above never. In the Lisbon competence-shift scenario, the conditional policy is 14.25 points below always. A higher-quality admitted label subset is not sufficient for beneficial future model adaptation. We cannot conclude that chronological ordering caused these differences, since the datasets differ in many other ways.

![Admission rate and prediction quality for each real dataset, reliable expert scenario](real_output/reliable_admission_tradeoff.png)

The horizontal axis measures admitted proposals, not label-acquisition savings. Audits and requests have already been spent. An admission strategy may reduce the number of native updates without reducing consultation costs.

![Rolling accuracy in the Lisbon chronological stream](real_output/temporal_accuracy.png)

![Audit-quality evidence and admission decisions in the same example](real_output/audit_admission_trace.png)

The temporal plots use a single illustrative seed, not a pooled inference. A dashed vertical line indicates a **simulated change in annotator competence**, not detected data drift. The audited gate sees only reference labels already released when each panel closes. Early rejection due to insufficient evidence is expected. All runs, including unfavorable outcomes, are kept: [full results](real_output/summary.csv), [paired descriptive means](real_output/means.csv), [data metadata and hashes](real_output/datasets.json), [protocol](real_output/protocol.json), [validation](real_output/validation.json), and [seed-42 audit logs](real_output/audit/).

### Try the admission layer

```python
from hefs import EFNCU, PanelSession, VoteAggregator, FeedbackAdmission
session = PanelSession(EFNCU(3), ['A', 'B', 'C'],
    aggregator=VoteAggregator('reliability'),
    admission=FeedbackAdmission('conditional'),
    max_requests=90, max_reference_audits=15)
```

Run the complete [admission example](examples/admission_session.py). `RUN_HEFS_PANEL.bat` now exposes admission policy and its parameters, together with the reason and prior evidence for each decision. New controls are applied at session reset. `RUN_HEFS_TEST.bat` runs the 67-test suite and shorter original, panel and real-data benchmarks. `RUN_HEFS_REAL_BENCHMARK.bat` runs the full three-seed, two-dataset benchmark; pass the Lisbon CSV as its first command-line argument to include that dataset. The Lisbon input is not duplicated inside this distribution; it is already in the IEFS Energy Lab repository. All commands create new output directories.

## Documentation and reproducibility

**Documentation preview:** open `site/index.html` from the documentation archive or run `OPEN_HEFS_DOCS.bat`. The static site can be rebuilt with `BUILD_HEFS_DOCS.bat`; see [Documentation setup](DOCUMENTATION_SETUP.md). See the publication workflow for deployment; URLs do not imply that a release has already been uploaded.

- [Architecture and mathematical boundaries](docs/ARCHITECTURE.md)
- [Generalized panel feedback](docs/PANEL_PROTOCOL.md)
- [Feedback admission and real-observation experiments](docs/ADMISSION_PROTOCOL.md)
- [Extending the protocol and deferred MSc project](docs/EXTENDING_HEFS.md)
- [API and experiment design](docs/API.md)
- [Validation protocol, results and limitations](docs/VALIDATION.md)
- [Portuguese Windows quick start](docs/QUICKSTART_PT_BR.md)
- Original method notes: [EFNN-Gen](docs/EFNN_GEN_METHOD.md), [EFNC-U](docs/EFNC_U_METHOD.md), [EFNC-Exp](docs/EFNC_EXP_METHOD.md)
- [Original source hashes and transformations](reference/SOURCE_MANIFEST.json), [historical outputs](reference/)
- [Citation](CITATION.cff), [license status](LICENSE_STATUS.md), [changelog](CHANGELOG.md)

Current scope: normalized tabular binary classification; synchronous and generalized logical-time panel feedback; optional post-aggregation admission; real-observation benchmarks with simulated experts; exact reference-code equivalence on tested synthetic scenarios; optional IEFS adapter. Remaining work: independent a3 Windows/browser validation, additional real datasets and model families, real-human ethics/evaluation, EFNN-Act student integration, rule revision/approval, external validation and public documentation deployment. The project is for research and education, not for clinical or other high-stakes operational decisions.

## Licensing and citation

Software: [GPL-3.0-only](LICENSE); [scope](LICENSE_SCOPE.md), [scientific credit and dependencies](THIRD_PARTY_NOTICES.md), [data attribution](DATA_ATTRIBUTION.md). Please cite the relevant papers and the exact software release. No HEFS DOI is claimed until Zenodo assigns one. Historical experimental artifacts retain their original release labels.
