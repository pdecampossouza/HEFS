# EFNN-Gen — Interpretability Playground

**ADPA-based evolving neuro-fuzzy classification with generalist rules selected by low Gaussian specificity.**

> Recover broad knowledge. Preserve it as the stream evolves.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB) ![Release](https://img.shields.io/badge/release-v0.1.0-138a80) ![Educational](https://img.shields.io/badge/scope-educational-blue)

## 📄 Published paper

Paulo Vitor de Campos Souza and Edwin Lughofer. **EFNN-Gen: a uni-nullneuron-based evolving fuzzy neural network with generalist rules**. *2022 IEEE International Conference on Evolving and Adaptive Intelligent Systems (EAIS)*, 2022.

**[Read the original paper](https://doi.org/10.1109/EAIS51927.2022.9787690)** · [Mathematical notes](docs/METHOD.md)

This repository provides a transparent Python demonstration of the published scientific concept, with executable toy streams and inspectable fuzzy IF–THEN rules. It is not the original experimental code.

## 🚀 Quick start

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

Optional interactive playground:

```bash
python -m pip install -r requirements-playground.txt
python -m streamlit run app.py
```

## 🧩 Architecture

```mermaid
flowchart TD
    A["ADPA and supervised cloud assignment"] --> B
    B["Gaussian rules"] --> C
    C["rank specificity"] --> D
    D["freeze selected generalist snapshots"] --> E
    E["constrained recursive adaptation"]
```

## 📊 Educational example

![Prequential accuracy](example_output/accuracy.png)

Three independent seeds, identical streams across strategies, 160 labeled warm-up observations and 540 prequential predictions per seed. Results are means from the executed demo, not the paper's reported results.

| Strategy | Mean accuracy | Mean last-60 accuracy |
|---|---:|---:|
| eta=0 | 95.80% | 97.22% |
| eta=1 | 95.99% | 97.22% |
| eta=2 | 95.99% | 97.22% |
| eta=4 | 96.23% | 97.22% |

[Per-seed results](example_output/summary.csv) · [Audited stream log](example_output/stream_log.csv)

## 🔎 Distinctive scientific mechanism

![Ranking of the warm-up rules by the raw specificity at alpha = 0.5. Amber indicates the selected two generalist rules.](example_output/generalist_selection.png)

Ranking of the warm-up rules by the raw specificity at alpha = 0.5. Amber indicates the selected two generalist rules.

Run the unstable alternative for a reproducible diagnostic:

```bash
python demo.py --diagnostic --output diagnostic_run
```

This intentionally changes three implementation settings (clipping, singular-value cutoff, and gain masking), so it is a joint diagnostic rather than a single-factor ablation. The constrained revision recovers useful behavior; its small mean improvement should not be read as proof of the published accuracy claims.

## 🌱 Interpretability in evolution

### Fuzzy IF–THEN rules

![Actual extracted rule](example_output/rule_card.png)

The full Gaussian parameters and feature impacts are extracted directly from the model. The compact view omits low-impact terms only for display. See [full rules](example_output/rules_full.txt) and [compact rules](example_output/rules_compact.txt).

### Premises and persistent rules

![Membership functions](example_output/memberships.png)

![Persistent rule trajectory](example_output/persistent_rule.png)

### Feature relevance and structural evolution

![Relevance](example_output/feature_relevance.png)

![Rule counts](example_output/rule_evolution.png)

### Local additive explanation

![Local contributions](example_output/local_explanation.png)

The bias plus all signed rule contributions reconstruct the raw score exactly. The example is a pre-update prediction. [Machine-readable explanation](example_output/local_explanation.json)

## 💻 Python API

```python
from efnn_gen import EFNNGen
from demo import stream
X, y, _, _ = stream("gen", 42)
model = EFNNGen(3, eta=2).fit(X[:160], y[:160])
for x, label in zip(X[160:], y[160:]):
    prediction = model.predict_one(x)
    model.learn_one(x, int(label))
print("\n".join(model.show_rules(min_impact=0.2)))
```

## 📂 Repository structure

```text
EFNN-Gen/
├── efnn_gen.py              # Model-specific learning mechanism
├── core.py                     # Rule objects, RLS and recursive separability
├── partitioning.py             # ADPA-style initial cloud discovery
├── weighted_soda.py            # Direction-aware partitioning
├── specificity.py              # Gaussian specificity
├── demo.py                     # Reproducible prequential experiments and plots
├── app.py                      # Optional Streamlit interpretability playground
├── docs/METHOD.md              # Equations, reconstruction choices and limitations
├── tests/test_core.py          # Automated checks
├── example_output/             # Actual figures, rules, logs, metrics
├── diagnostics/                # Unstable generalist integration diagnostic
├── requirements.txt
├── requirements-playground.txt
├── CITATION.cff
└── README.md
```

## 🖥️ Playground

Six tabs: Performance, Fuzzy rules, Memberships, Feature relevance, Human feedback and Local explanation. Inspect historical post-update rules with persistent identifiers, control the number of generalist rules or cloud granularity where relevant, and change the display threshold. Compare different numbers of low-specificity prior rules.

## 🧪 Reproducibility

```bash
python demo.py --seeds 42 0 1 --n 700 --warmup 160 --output reproduced_output
```

All generated plots and numerical tables are committed as example artifacts. The synthetic generator is included; no data download is required. The model variants share the same inputs and seed. Small floating-point differences may occur across numerical library versions.

## Scientific scope

This is an independently reconstructed educational Python implementation guided by the cited publication and the previously reconstructed neuro-fuzzy components. It is **not the original MATLAB code or a numerical reproduction of the published experiments**. The synthetic examples, seeds and code are provided so the *demonstration* can be rerun. No claim of statistical superiority is made. The present release supports binary classification, inputs in `[0, 1]`, and crisp AND/OR operator endpoints. Labels are integers 0/1; the output layer uses signed targets -1/+1. Raw singleton coefficients and raw additive scores are not calibrated probabilities. The minimum impact threshold changes only the display, not inference. Linguistic descriptors are not arbitrarily inferred: the exact Gaussian centers and widths are shown.

Every reported online prediction is made before the corresponding label is learned. Synthetic clean ground truth is available to the evaluator; the learner receives only the noisy observed annotation and (when relevant) the declared uncertainty. All methods use the same stream and initialization split per seed. The test scripts use fixed seeds 42, 0 and 1 and 700 observations (160 warm-up, 540 online); illustrative hyperparameters were not selected through independent cross-validation. A data-rule budget of 20, sigma floor 0.045, RLS initial inverse Hessian 1000 I and forgetting factor 0.99 are educational choices, not claims about the original experimental defaults. Data-rule IDs survive while their cloud survives; SODA focal plane IDs can disappear and reappear, at which point the coefficient is reinitialized. No old training observations are replayed during incremental updates; the demo collects snapshots and logs only for visualization/audit. This implementation uses only code from our independent educational reconstructions, not copied MATLAB or third-party source. No software license has been assigned pending the author's decision.

## Validation and known limitations

The shared and model-specific unit tests verify dimensions, relevance, update algebra, immutable priors where applicable, and additive local explanations. These tests are not proof of equivalence to the original implementation. The optional Streamlit application was syntax-checked, but Streamlit was unavailable in the execution environment, so interactive rendering was not tested. See [METHOD.md](docs/METHOD.md) for precise implementation conventions, approximations and open validation work.


## 📚 Citation

```bibtex
@inproceedings{souza2022gen,
  author = {de Campos Souza, Paulo Vitor and Lughofer, Edwin},
  title = {EFNN-Gen: a uni-nullneuron-based evolving fuzzy neural network with generalist rules},
  booktitle = {2022 IEEE International Conference on Evolving and Adaptive Intelligent Systems (EAIS)},
  year = {2022},
  doi = {10.1109/EAIS51927.2022.9787690}
}
```

*Recover broad knowledge. Preserve it as the stream evolves.*
