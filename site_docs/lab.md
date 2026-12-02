# Interactive laboratories

The Streamlit applications run locally, not inside this static website. They use the actual HEFS native learners and simulated streams. The two main laboratories expose different session contracts; there is also a comparative playground inherited from the educational implementations.

## Launch

| Windows launcher | Python application | Purpose |
| --- | --- | --- |
| `RUN_HEFS_LAB.bat` | `playground/live.py` | One human response at a time |
| `RUN_HEFS_PANEL.bat` | `playground/panel_lab.py` | Multiple experts, delays, admission and audits |
| Manual | `playground/compare.py` | Compare native model mechanisms |

```powershell
.venv/Scripts/python.exe -m pip install ".[playground,iefs]"
.venv/Scripts/python.exe -m streamlit run playground/panel_lab.py
```

## Laboratory 1: the individual expert

Choose a model and reset the session. Predict an observation first. Provide a label with declared uncertainty if the model supports it, request a simulated response, abstain or skip. Observe the prior and adaptive rules, the model revision and the audit. On EFNC-Exp, insert a rule at a closed boundary. Check whether the prior coefficient changes during learning.

![Protected expert rule coefficients in the archived integrated experiment.](../example_output/exp_protected.png)

## Laboratory 2: the panel

Configure aggregation, deadlines, reliability memory, annotation budget and the optional admission rule. Reset after changing settings. Request responses, advance the logical clock and deliver manual or simulated feedback. A panel can remain pending while another observation is predicted. Inspect resolved labels, expired requests, abstentions, admission reasons, prior audit evidence and the native updates. A reference audit is a distinct event, not an automatic revelation of truth.

![Archived logical-time timeline showing queries, arrivals and deadlines.](../panel_output/delayed_request_timeline.png)

Compare `always` with `never` under the same evidence, then try `audited` and `conditional`. For a final report, close panels and account for queued late responses. No web server or real multi-user collaboration is implied.

## Questions for a class or research session

- Can high self-reported confidence coexist with low observed correctness?
- Does an audit estimate recover after a change in expert competence?
- Does rejecting a resolved candidate improve future predictions, or only reduce native update count?
- Does preserving a rule preserve its contribution or guarantee better decisions?
- What is the distinction between fidelity to the model and usefulness to a human?

The maintainer reported that the original a1 laboratory ran on Windows. The a3 panel controls were syntax-checked locally; this documentation build does not assert an independent browser test of Streamlit. The figures here are experimental artifacts, not mock application screenshots.
