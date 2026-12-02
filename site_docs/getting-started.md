# Start with a local installation

Install HEFS from the extracted **0.1.0a3** research archive. After the first release appears on PyPI, install `python -m pip install human-guided-evolving-fuzzy-systems==0.1.0a3`. The source installation remains supported. The documentation preview works without Python or internet; running the models requires Python 3.10+ and their dependencies.

## Windows in three steps

1. Extract the full archive into a new directory and open `HEFS/`.
2. Install Python 3.12 (64 bit) if needed. Double-click `RUN_HEFS_TEST.bat`. It creates or uses a local virtual environment and installs the code and optional validation dependencies. Internet is required for downloading dependencies.
3. Inspect the new `results_run_...` directory and logs. Historical `example_output/`, `panel_output/` and `real_output/` remain unchanged.

For the interactive lab, double-click `RUN_HEFS_LAB.bat`. For multiple specialists and feedback admission, use `RUN_HEFS_PANEL.bat`.

## Manual installation

Run in the HEFS root (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install ".[validation,iefs]"
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe examples/feedback_session.py
```

On Linux/macOS, substitute `.venv/bin/python` for `.venv/Scripts/python.exe` and create the environment with `python3 -m venv .venv`.

| Install choice | Includes |
| --- | --- |
| `python -m pip install .` | Native models and feedback protocols; NumPy |
| `python -m pip install ".[validation]"` | Matplotlib and scikit-learn for benchmarks and tests |
| `python -m pip install ".[playground,iefs]"` | Streamlit, figures and optional IEFS 0.3.0a2 |
| `python -m pip install ".[validation,iefs]"` | Scientific validation and interpretation bridge |

Use a new virtual environment for independent validation. HEFS does not need the external regression compatibility mechanism from IEFS.

## Pick a path

| If you want to... | Start here |
| --- | --- |
| Learn how to submit a label | [Synchronous interaction](synchronous.html) |
| Simulate disagreement and delayed responses | [Panel protocol](panel.html) |
| Decide whether to learn from a resolved opinion | [Feedback admission](admission.html) |
| Examine how rules change | [IEFS bridge](interpretability.html) |
| Reproduce reported experiments | [Experimental gallery](synthetic-results.html) and [real observations](real-results.html) |
| Build a new learner | [Extension contract](extend.html) |

The [executable tutorials](tutorials.html) contain the actual scripts provided in the archive. For instructions in Portuguese, see [Primeiros passos](pt-br.html).

## Working with your own data

Start with finite numeric tabular features in `[0,1]`, binary integer labels `0` and `1`, and a separate bootstrap interval. Fit any preprocessing using bootstrap information only. For a stream, predict before observing the current label. An abstention is `None`, not class zero. Avoid comparing a model after its update on a sample to another model before its update. Keep clean evaluation truth outside the annotation and admission decisions.
