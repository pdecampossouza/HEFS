# Feedback admission and real-observation validation (0.1.0a3)

The library now separates **query acquisition**, **vote aggregation**, and **admission to learning**. A resolved panel label is a candidate, not an instruction to update the model. The new optional `FeedbackAdmission` configuration in `PanelSession` does not change the native learners or the existing synchronous session. `always` is the default and preserves a2 learning semantics.

## Policy contract

| Mode | Admission rule |
| --- | --- |
| `always` | Admit every resolved candidate, the original a2 behavior. |
| `never` | Keep the bootstrap learner frozen while issuing exactly the same requests/audits; this is a matched-evidence control, not a zero-cost strategy. |
| `uncertainty` | Admit when aggregate uncertainty is at most 0.30 (configurable). |
| `audited` | Admit when enough previous resolved proposals were independently audited and their Wilson-form lower score exceeds a configured threshold. |
| `conditional` | Apply that audited criterion separately to agreement and disagreement with the original pre-feedback prediction. |

For audited modes let h be the last W resolved-proposal reference audits **in reference-release order**, k correct, n available audits. Conditional mode filters that same window to proposals agreeing or disagreeing with their original model predictions. With p=k/n, the descriptive quality score is

`L = [p + z²/(2n) - z sqrt(p(1-p)/n + z²/(4n²))] / (1 + z²/n)`.

Default W=24, minimum n=6, z=1.28, threshold L>=0.55. Until sufficient evidence exists, reject. These are fixed exploratory defaults, not hyperparameters selected for best test results. The expression is a Wilson-form score used as a **heuristic**; adaptive, dependent and selectively audited observations do not establish nominal frequentist coverage. It is not a calibrated probability that a future model update will help. In binary disagreement, candidate correctness implies the original prediction was wrong on that observation; it still does not establish a beneficial change to future predictions. Agreement evidence cannot substitute for disagreement evidence in conditional mode. The disagreement stratum is endogenous to each learner, and comparing strata across policies is descriptive.

At closure, the policy sees only the aggregate candidate, the original prediction, and audits released before that closure. Every resolved proposal gets an admission reason. Only admitted proposals receive exactly one native learning call, using its original input and aggregate uncertainty. Rejection changes neither native state nor model revision. The reference label is **never** passed to the learner. A rejected proposal can be audited after closure (avoids selecting audit evidence only from admitted labels). Ties and abstentions contribute no candidate-quality evidence. Audits update individual reliability and candidate-quality history for future decisions, not past decisions or the model. The bounded history is separate from the growing audit ledger. All queries spend their original slots even when a proposal is rejected. Rule insertion is a distinct event and is not filtered by this policy.

```python
from hefs import EFNCU, PanelSession, VoteAggregator, FeedbackAdmission
s = PanelSession(EFNCU(3), ['A', 'B', 'C'],
                 aggregator=VoteAggregator('reliability'),
                 admission=FeedbackAdmission('conditional'),
                 max_requests=90, max_reference_audits=15)
# Fit, predict, request, receive and audit exactly as in PANEL_PROTOCOL.md.
```

The panel lab now exposes all five policies, the uncertainty limit and audited-policy parameters, counts of rejected resolved proposals, and per-panel evidence and reasons. Changes to sidebar settings take effect on session reset. The original panel protocol remains documented in [PANEL_PROTOCOL.md](PANEL_PROTOCOL.md).

## Real-observation benchmark

`python -m hefs.real_benchmark --out new_real_results --iefs` evaluates two static public scikit-learn datasets, which are streamed in seeded shuffled order. A third, naturally chronological input is optional:

```powershell
.venv/Scripts/python.exe -m hefs.real_benchmark --out new_real_results --datasets digits_3_8 wisconsin lisbon_cp1000 --lisbon-csv "C:/path/to/Lisboa_CP1000_6h.csv" --iefs
```

- **Digits 3 versus 8:** scikit-learn `load_digits`, UCI optical recognition dataset; a fixed 2x2 block-mean transform reduces each 8x8 image to 16 features. Label 8 is positive. See [dataset description](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
- **Wisconsin Diagnostic Breast Cancer:** scikit-learn `load_breast_cancer`, first ten mean features (fixed before evaluation), malignant positive. Public classification benchmark only; not a medical model or diagnostic tool. See [dataset description](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html).
- **Lisbon CP4 1000:** reuse the frozen 6-hour data from the [IEFS Portugal Energy Explainability Lab](https://github.com/pdecampossouza/IEFS-Portugal-Energy-Explainability-Lab). E-REDES energy and Open-Meteo reanalysis. The first half of the original UTC grid is bootstrap; the 70th percentile of eligible bootstrap consumption defines high demand. Inputs: previous-block weather, current known UTC hour and weekend. No energy or weather from the target block enters the learner. Retain the grid when constructing lags; then drop incomplete examples. This is a retrospective classification stream, not operational energy forecasting. No additional copy of the energy dataset is included; use the existing teaching lab and its provenance record. The benchmark logs the exact input hash. This experiment uses HEFS/EFNC-U and a different split; it does not replace or reproduce the IEFS teaching benchmark.

For the static datasets, the first 40% of each seeded order are clean labeled bootstrap; the remaining 60% are online. All features use bootstrap-only min/max scaling with clipping to [0,1]; clip counts and full split metadata are recorded. Static shuffled streams do not establish natural concept drift. Lisbon uses actual chronological weather/energy order, but human competence shifts are simulated. No genuine human annotations are claimed.

All strategies use the same EFNC-U configuration, cap 12 data rules, fixed random selection of queried observations and a fixed random audit subset (half of queried observations). Three expert requests per selected observation, deadlines at 3 logical steps, independent reference at observation+5. Same expert simulation and audit traces across all five policies. The `reliable` and `competence_shift` profiles have different competence/confidence parameters and delays; see protocol JSON. Predictions are scored before the feedback for that observation is provided. No test-score selection of admission policy. References and annotation costs are distinct. Models may continue learning while other responses are pending. Late feedback remains rejected. IEFS fidelity and metrics are computed on a fixed bootstrap reference at start, midpoint and after draining all responses; the final snapshot is not the model at all earlier test times.

The purpose is to study conditions under which feedback is useful or harmful. Correctly labeled feedback may still degrade a learner by modifying its structure or recursively adapting consequents; low annotation error is not equivalent to predictive improvement. The matched `never` strategy consumes identical consultation costs and deliberately does not train. Real human-subject validation, larger datasets, additional learners, independent development/test data for policy selection and inferential analysis remain necessary.
