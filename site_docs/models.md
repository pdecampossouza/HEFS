# Native models and preserved mathematics

HEFS consolidates three educational implementations and their shared numerical utilities without changing the model-specific equations. All three expose their binary predictions and signed additive scores. The generalist and expert-rule models retain protected prior rules outside the adaptive data-rule cap. Native model APIs remain available independently of either feedback session.

| Mechanism | EFNN-Gen | EFNC-U | EFNC-Exp |
| --- | --- | --- | --- |
| Native binary label | Yes | Yes | Yes |
| Native declared uncertainty | No | Yes | Yes |
| Automatic generalist protection | Yes | No | No |
| Explicit expert rule insertion | No | No | Yes |
| Fuzzy endpoint operators | Product / probabilistic sum | Product / probabilistic sum | Lattice min / max |
| Optional IEFS snapshot | Yes | Yes | Yes |

## A shared abstraction, not a shared equation

For Gen and U, the reconstructed endpoint transformations are `1 - w*(1-a)` for AND and `w*a` for OR, followed by product and probabilistic sum, respectively. Exp uses the distinct 2-uni-nullnorm reconstruction with min/max and a reversed parameter convention. The full interior operator family is not reproduced. See the model-specific notes for equation numbers and reconstruction choices.

<div class="card-grid"><a class="feature-card" href="gen.html"><span class="kicker">Automatic preservation</span><h3>EFNN-Gen</h3><p>ADPA-style clouds, Gaussian specificity, frozen generalist copies, constrained trainable RLS subspace.</p></a><a class="feature-card" href="uncertainty.html"><span class="kicker">Uncertain labels</span><h3>EFNC-U</h3><p>Class-aware assignment, uncertainty-dependent allocation and a scaled RLS innovation.</p></a><a class="feature-card" href="expert.html"><span class="kicker">Explicit knowledge</span><h3>EFNC-Exp</h3><p>Weighted SODA, masked consequent updates and immutable expert-authored rules.</p></a><a class="feature-card" href="extend.html"><span class="kicker">Future extension</span><h3>EFNN-Act</h3><p>Available separately in IEFS; its protocol-facing integration is deferred to a possible MSc project.</p></a></div>

## Inspect, do not assume

The figures in the model pages are archived educational outputs. The original paper citations, approximations and known limitations are retained. The integrated session matched the supplied Python implementations in 33 paired runs with 5,280 observations. This establishes equivalence on those tested cases, not mathematical equivalence to every equation or the authors' original experimental implementations.
