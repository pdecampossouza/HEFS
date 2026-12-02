# Single-observation human feedback

Use `HITLSession` when a response is available before the next prediction. It deliberately supports one open observation at a time. `FeedbackEvent` is the record of a label or an abstention; `ExpertRule` is a separate explicit intervention. Query accounting is different from the generalized panel protocol: a submitted response or abstention spends one slot.

## The causal order

```text
fit bootstrap -> predict -> inspect pre-update explanation
                         -> update with a label or abstention
                         -> or skip without a consultation
                         -> predict next observation
```

- `predict` returns an immutable observation ID, label, signed score and model revision.
- `update` validates the matching observation ID and feedback. A real label calls the native learner; an abstention closes the observation without supervised learning.
- `skip` closes without spending a query. Repeated or stale feedback is rejected.
- Missing uncertainty is recorded as missing but interpreted as zero by the native synchronous learner. EFNN-Gen does not accept nonzero uncertainty.
- `add_expert_rule` is supported only by EFNC-Exp, at a closed observation boundary or before fitting. It cannot change a protected rule.

## Run the complete example

The script below pre-generates a noisy annotation stream. The clean synthetic truth is available only to the evaluator; the model sees the simulated response only if the random policy selects the observation. The budget is 20 out of 60 online observations.

[Download feedback_session.py](../examples/feedback_session.py)

<!-- EXAMPLE:feedback_session.py -->

Run from the root using `.venv/Scripts/python.exe examples/feedback_session.py`. The exported directory has a unique name. The result is a reproducible toy, not an estimate of human performance.

## Inspect a real archived feedback event

![Archived immediate before/after score contribution comparison for EFNC-Exp.](../example_output/exp_local_feedback.png)

The pre-update score is the prediction used in evaluation. The post-update score is an illustration of the learning response on that same sample, not a second test prediction. See [the experimental gallery](synthetic-results.html) and the [API contract](api.html).
