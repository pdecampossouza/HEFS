# HEFS 0.1.0a1 validation report

> Historical implementation/validation record: statements about original candidate licensing and publication status refer to that time. See the current [license status](../LICENSE_STATUS.md).

## Executed locally

Linux Python 3.13.5, NumPy 2.3.5, Matplotlib 3.10.8. The 11 distinct original test methods were consolidated into a suite exercising all three modes. Added 16 session/feedback tests and 2 optional IEFS test methods, covering 9 model/connector configurations. The source/API run executed 29 tests without skips, failures or errors (see `validation/unit_tests_iefs_api.log`). The optional bridge was tested with an extracted local IEFS v0.3.0a1 wheel, not a new download of the a2 distribution. The seven relevant API files have matching Git blob SHA-1 hashes in the tag v0.3.0a2; see `validation/iefs_api_provenance.json`. This verifies the tested interfaces, not the exact complete a2 install.

- `validation/equivalence.json`: 33 paired runs (11 native variants x 3 seeds, 60 bootstrap and 160 online). The original supplied ZIP source was run independently in separate processes. Exact comparisons for all 5,280 online predictions, signed scores, explanations, native returned updates, complete rule snapshots, rule IDs, feature weights, RLS coefficients and covariance matrices, and native events. Initial state compared for each run. No claim of equivalence to original MATLAB or publications.
- `example_output/`: 45 executed runs, including 33 native scenarios (11 variants x 3 seeds), 12 new policy runs (4 policies x 3 seeds), 100 clean bootstrap and 300 online observations per run, seeds 42/0/1. All 13,500 prequential predictions were checked against additive explanation; maximum absolute discrepancy 3.552713678800501e-15. All 4,500 observed protected-prior state checks passed. `summary.csv` and `means.csv` contain all runs; seed-42 audit logs and actual figures are retained. Data and annotation simulation come from the supplied educational generators, not real expert studies. The prior for EFNC-Exp is known from the generator. The benchmark does not establish superiority.
- Optional IEFS fidelity: 3 models x 3 connector settings x 4 snapshots x 30 reference points = 1,080 score/decision/decomposition comparisons; monitors and linguistic rendering also exercised. Frozen snapshots checked after online updates.

## Reproduce

```bash
python -m pip install '.[validation,iefs]'
python -m unittest discover -s tests -v
python -m hefs.benchmark --out reproduced --n 400 --warmup 100 --seeds 42 0 1
python tools/check_equivalence.py --archive /path/to/HITL_Thesis_Models_GitHub_v0.1.0.zip --out equivalence_reproduced.json --n 220 --warmup 60
```

The archive is the maintainer's original collection; it is not duplicated inside this candidate. The `reference/` figures and output files are historical outputs, not the new unified experiment. `example_output/` is the new experiment. Numerical results may vary across environments.

## Outstanding validation

Full fresh Windows install with the actual public IEFS 0.3.0a2 wheel and current NumPy; browser interaction in Streamlit; real datasets; real-human study and metrics of subjective understandability; stress and delayed-feedback protocols; EFNN-Act integration. No original code license was assigned; approve before any public release. The simulated margin policy is uncalibrated and was not tuned on independent validation. A frozen model exceeded full noisy online supervision in the selected uncertainty scenario; this is a useful negative result but not general evidence that human feedback is harmful.

# 0.1.0a2 — generalized protocol validation

The historical a1 results above are preserved. The maintainer subsequently reported successful Windows testing, including the original Streamlit laboratory. New local evidence (Linux Python 3.13.5, NumPy 2.3.5) is under `validation/panel_a2/` and `panel_output/`; the relevant IEFS 0.3.0a2 installation is the locally reconstructed release source, not a separately downloaded public wheel. The 52 test methods include the previous 29 and 23 new protocol tests, including a non-fuzzy test port, same-state synchronous checks for all three native learners, out-of-order input routing, immutable priors, reference-only reliability, frozen request weights, bounded outstanding samples, duplicate and late response rejection, and fail-closed behavior. Native model modules and the original synchronous session remain byte-for-byte unchanged.

The full controlled simulation uses EFNC-U, five paired seeds, three expert scenarios (immediate, delayed, competence shift), eight strategies, 100 clean bootstrap and 300 online observations per run. Each panel strategy uses 80 queried observations, 240 individual requests and 24 independent reference audits. Single-A and single-B controls use 240 requests on 240 observations and no reference audits; frozen control uses no online feedback. Comparisons among panel aggregators match the entire issued-request, accepted-response and independent-reference traces, including timing (15 groups x five policies). The query and audit subsets are generated independently of the truth. Reference release occurs after the deadline, never before the original prediction; the reference updates only reliability. The simulator varies declared uncertainty independently of competence, and delays are sampled ex ante. See [protocol JSON](../panel_output/protocol.json) and [all runs](../panel_output/summary.csv).

| Executed check | Result |
| --- | ---: |
| Runs | 120 |
| Prequential predictions | 36,000 |
| Annotation request slots | 25,200 |
| Resolved native updates | 12,617 |
| Independent reference audits | 1,800 |
| Timeouts | 1,480 |
| Paired trace groups | 15 |
| Maximum native additive discrepancy | 5.11e-15 |
| IEFS score/decision/decomposition reference comparisons | 21,600 |
| Maximum IEFS discrepancy | 6.89e-15 |

IEFS metrics use a fixed 30-point bootstrap reference at five online checkpoints and one after draining all feedback. The last snapshot includes learning from labels arriving after the last evaluated prediction; it must not be interpreted as the model that generated every earlier prediction. The seed-42 full audit is retained for each scenario and strategy; hashes and summaries for all seeds are retained. The plots and averages are descriptive (seed range, not a statistical confidence interval). Reference and authoring costs are separate. See [means](../panel_output/means.csv) and [validation report](../panel_output/validation.json).

Reproduce: `python -m hefs.panel_benchmark --out new_panel_results --horizon 300 --warmup 100 --seeds 42 0 1 7 19 --iefs`. The Windows launcher runs a smaller two-seed version and preserves the full archived results. `RUN_HEFS_PANEL.bat` launches the new panel lab; its syntax is checked locally, but the new browser interaction and a2 public-dependency installation require Windows validation. No real-human experiment, model drift theorem, statistically superior strategy, or original-paper reproduction is claimed. EFNN-Act is intentionally deferred. The software license remains pending approval.

The local wheel `0.1.0a2` was built, installed into an isolated import directory and tested from outside the source tree: all 52 tests passed again, and a 24-run installed-wheel smoke benchmark completed with 1,440 predictions and 1,440 IEFS fidelity comparisons. See `validation/panel_a2/unit_tests_installed_wheel.log`, `wheel_panel_smoke.log`, `installed_paths.log` and `wheel_sha256.json`. The 138 original model/shared-source and historical-output files checked in `preserved_files.json` are byte-identical to a1. The new README/documentation relative links and Python syntax were checked; the new Streamlit UI itself was not runtime-tested here.


# 0.1.0a3 — feedback admission and real-observation benchmarks

The full a2 archive remains available and its historical results were not overwritten. The three model modules, shared math, original synchronous session, adapters and historical outputs (395 verified files) are byte-identical to a2. The new policy is opt-in. Default admission reproduced 24 archived seed-42 a2 runs across the three expert scenarios and eight strategies: 384 matched result/hash fields. See `validation/admission_a3/preserved_files.json` and `default_compatibility.json`.

The current suite contains 67 tests (52 prior, 11 admission, 4 real-data/causal-protocol checks). All passed in Linux Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0 with the locally reconstructed installed IEFS 0.3.0a2. No actual a3 Windows or browser testing is claimed. The 90-run benchmark (18 matched-evidence groups x five policies) completed with 36,720 pre-update predictions, 32,940 simulated requests, 5,490 simulated independent reference audits, 10,890 resolved proposals, 6,714 admitted updates and 4,176 rejections. Native additive discrepancy <= 3.34e-15, IEFS 4,320 comparisons passed with maximum absolute discrepancy 3.56e-15. All cases checked exact request/response/reference hashes across policies, exactly-once updates and no native state/revision change on rejection. Historical and new results are in separate output directories. See [benchmark validation](../real_output/validation.json), [protocol](ADMISSION_PROTOCOL.md), [dataset metadata](../real_output/datasets.json) and [full runs](../real_output/summary.csv).

No inference about superiority, causal effect of natural chronology, or human cognition is justified by these three-seed descriptive runs. Use additional datasets, stronger controls (including clean-label and zero-cost frozen baselines), independent policy development, and real-human validation before publishing such claims. No license approval or public upload has been made.

The a3 local wheel was also built and installed outside its source directory; the 67-test suite passed again. A separate 10-run installed-wheel benchmark (two static datasets, reliable simulated experts, seed 42, five policies) completed with 2,785 online predictions, two matched-evidence groups and 480 IEFS fidelity comparisons. Installed paths and logs are under `validation/admission_a3/`. The public IEFS wheel itself was not freshly downloaded in this environment. The Streamlit changes were syntax-checked, not rendered in a browser.
