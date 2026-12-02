# Executable tutorials

Every script below is copied byte-for-byte from the 0.1.0a3 examples directory and can be downloaded independently. Install HEFS locally first. Run commands from the extracted project root. Only the optional IEFS tutorial needs the interpretation extra. The examples use synthetic data and do not require downloading a dataset.

## 1. Synchronous session

Learn from a simulated label with a fixed annotation budget. See [single-observation feedback](synchronous.html) for the precise contract.

[Download feedback_session.py](../examples/feedback_session.py)

<!-- EXAMPLE:feedback_session.py -->

## 2. Multiple outstanding panels

Two observations can remain pending. In this example the second panel closes before the first; a late response is rejected. An independently supplied synthetic reference affects future reliability only.

[Download panel_session.py](../examples/panel_session.py)

<!-- EXAMPLE:panel_session.py -->

## 3. Admit feedback only when prior evidence is sufficient

With the audited policy, early proposals are rejected until sufficient prior audits become available. The example uses a synthetic correct-label simulator; it is not a human study. Rejection still consumes annotation slots.

[Download admission_session.py](../examples/admission_session.py)

<!-- EXAMPLE:admission_session.py -->

## 4. Interpret the model with IEFS

Install `.[validation,iefs]`. The example validates decision and score fidelity and renders linguistic rules.

[Download with_iefs.py](../examples/with_iefs.py)

<!-- EXAMPLE:with_iefs.py -->

## 5. Add a non-fuzzy learner

A minimal perceptron adapter demonstrates the extension contract. It receives aggregated labels but not unsupported uncertainty values. This is a toy integration check, not a benchmark of perceptron performance.

[Download custom_adapter.py](../examples/custom_adapter.py)

<!-- EXAMPLE:custom_adapter.py -->

For further research, see [Extending HEFS](extend.html). The original EFNN-Act active-learning behavior must be audited before introducing asynchronous variants.
