# Interpret human-guided knowledge with IEFS

HEFS owns the interaction and learning protocol. [IEFS](https://github.com/pdecampossouza/IEFS) owns the common rule representation and interpretation metrics. The optional bridge uses three explicit model adapters; it does not retrain the learner, copy IEFS source or replace native fuzzy activations.

```powershell
.venv/Scripts/python.exe -m pip install ".[validation,iefs]"
.venv/Scripts/python.exe examples/with_iefs.py
```

## Audit the native score

The binary native score `s` is represented by the vector `[-s, +s]`. Native activation, class ties and signed contributions are preserved. A rule snapshot is independent of later learning updates. The bridge supports explicit `register_iefs_adapters()` and the package's three opt-in `iefs.adapters` entry points. Use an actual native prediction/score comparator in `check_fidelity`.

[Download with_iefs.py](../examples/with_iefs.py)

<!-- EXAMPLE:with_iefs.py -->

## Separate the dimensions of evaluation

| Dimension | What to investigate |
| --- | --- |
| Linguistic | Full and compact IF-THEN descriptions; exact premise geometry and impact |
| Structural | Rule count and effective antecedent terms; protected versus adaptive rules |
| Functional | Native activation similarity, score contributions and decision fidelity |
| Temporal | Premise/consequent evolution, coverage and distinguishability over time |

A compact rendering is a display decision; it does not prune the underlying model. A geometrically broad rule may overlap others and still have a distinct function. A repeated SODA plane ID need not represent uninterrupted lineage. Fidelity measures agreement with the model, not human understanding or causal importance.

![Final interpretability metrics in the archived multi-expert experiments.](../panel_output/knowledge_metrics.png)

The metrics above are evaluated on a fixed bootstrap reference after pending feedback has drained. They do not reconstruct every earlier state. The 21,600 a2 and 4,320 a3 fidelity comparisons all passed in the archived validation using a locally reconstructed IEFS 0.3.0a2. The public IEFS wheel was not freshly downloaded for these local runs. See [full validation](validation.html).
