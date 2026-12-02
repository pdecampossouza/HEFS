# Architecture

```mermaid
flowchart TD
  D[Observation] --> P[Native pre-update prediction]
  P --> Q{Query policy and budget}
  Q -- No --> S[Skip / close]
  Q -- Yes --> H[Human or simulated expert]
  H -- Abstain --> S
  H -- Label and optional uncertainty --> M[Native learn_one]
  E[Explicit expert rule at a closed boundary] --> M2[Native rule insertion - EFNC-Exp only]
  M --> A[Audit: prediction, feedback, actual state change]
  M2 --> A
  S --> A
  A --> R[Optional frozen IEFS snapshot]
  A --> D
```

The four identical mathematical components are under `hefs.models`; the model-specific sources differ from the supplied original archive only in relative imports. The original demonstrations are in `hefs.legacy_demo` with three selectable modes. No equation was intentionally changed. `feedback.py` is a new orchestration layer, `experts.py` is an annotation simulator, `policies.py` is a policy/budget layer, `benchmark.py` performs paired experiments, and `iefs_adapter.py` bridges to the optional IEFS library.

### Native and new capabilities

| Feature | Gen | U | Exp |
| --- | --- | --- | --- |
| Binary label update | Native | Native | Native |
| Declared uncertainty | No | Native | Native |
| Generalist copies, automatic | Native | No | No |
| Explicit expert rule | No | No | Native educational API |
| Abstention / skip / query budget | New session wrapper | New session wrapper | New session wrapper |

Gen ranks low-specificity generalist rules automatically. It does not elicit an expert's approval. Exp has a different fuzzy operator, so no attempt is made to unify the operator mathematics. U rejects some uncertain samples for geometric allocation, but still updates feature relevance and RLS (as in the supplied code). Prior rules are outside the data-rule cap. A native model's step counter counts learning updates; the session's observation counter counts all online inputs.

### Original synchronous scope (a1)

Local research, synchronous label responses, normalized features in [0,1], binary labels. No automatic human rule revision, no online delayed labels, no multiclass or regression API, no combined algorithm. Session checks protected state exactly; event ledger is descriptive and not cryptographic proof of provenance. If a native update fails after partial mutation, the session refuses further training. It does not claim rollback. Do not externally modify or share a live model across concurrent sessions. New experimental extensions must be separate from original paper semantics.

## Event-time extension (a2)

`panel.py` introduces a distinct session using a `LearnerAdapter`, one request batch per observation, an inclusive deadline and completion-order model updates. `panel_experts.py` generates ex ante heterogeneous potential responses. The synchronous API remains unchanged. `panel_benchmark.py` isolates aggregation strategies by hashing their common request, response and reference traces. Independent reference audits estimate expert reliability for future requests only. See [protocol](PANEL_PROTOCOL.md) and [extension contract](EXTENDING_HEFS.md).

```mermaid
flowchart TD
    P[Pre-feedback prediction and revision] --> Q{Request or skip}
    Q -- Skip --> A[Audit without learning]
    Q -- Request --> B[Issue request IDs and spend slots]
    B --> E[Expert response events / expiry]
    E --> F{Panel complete?}
    F -- Waiting --> E
    F -- Complete --> V[Aggregate votes]
    V -- Tie / no evidence --> A
    V -- Resolved --> L[Exactly one update on retained input]
    L --> A
    R[Independent verified reference] --> T[Reliability for future requests]
    T --> B
    A --> I[Optional IEFS snapshot]
```

Logical timestamps and application-level event ordering are not wall-clock concurrency. No delayed rollback, automatic rule arbitration, real multi-user service or EFNN-Act integration is implied.
