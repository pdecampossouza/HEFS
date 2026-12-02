<div class="hero"><div class="eyebrow">Research software / human-in-the-loop</div><h1>Learn together.<br>Preserve knowledge.</h1><p class="lead">Human-guided Evolving Fuzzy Systems (HEFS) is a Python research platform for studying how human expertise, uncertainty and feedback shape evolving models.</p><div class="actions"><a class="btn" href="getting-started.html">Start learning</a><a class="btn secondary" href="real-results.html">Explore the evidence</a></div></div>

<div class="status-note"><strong>0.1.0a3 &middot; research alpha.</strong> See the <a href="release.html">release status</a> for distribution, licensing and validation details.</div>

<div class="stat-grid"><div class="stat"><strong>3</strong><span>Native fuzzy learners</span></div><div class="stat"><strong>67/67</strong><span>Archived automated tests</span></div><div class="stat"><strong>255</strong><span>Archived experimental runs (a1+a2+a3)</span></div><div class="stat"><strong>86,220</strong><span>Pre-update predictions in these runs</span></div></div>

## A common research platform

The library separates the decision to request knowledge, the information returned by a human and the decision to learn. Three native educational reconstructions provide different ways to preserve or incorporate knowledge; the independent panel protocol generalizes the interaction process. [IEFS](https://github.com/pdecampossouza/IEFS) supplies an optional complementary interpretation layer.

![The HEFS lifecycle: predict, request, collect, aggregate, admit, learn or preserve. Independent audits inform future decisions.](assets/loop.svg)

<div class="card-grid"><a class="feature-card" href="gen.html"><span class="kicker">01 / Preserve</span><h3>EFNN-Gen</h3><p>Automatically select and protect broad generalist knowledge. This is not a human annotation.</p><span class="more">Model and mathematics &rarr;</span></a><a class="feature-card" href="uncertainty.html"><span class="kicker">02 / Weight</span><h3>EFNC-U</h3><p>Learn from uncertain labels with class-aware clouds and uncertainty-scaled innovation.</p><span class="more">Model and mathematics &rarr;</span></a><a class="feature-card" href="expert.html"><span class="kicker">03 / Incorporate</span><h3>EFNC-Exp</h3><p>Insert explicit expert-authored fuzzy rules while preserving them during adaptation.</p><span class="more">Model and mathematics &rarr;</span></a><a class="feature-card" href="panel.html"><span class="kicker">04 / Interact</span><h3>Generalized protocol</h3><p>Combine multiple experts, deadlines, costs, abstention, audit evidence and admission.</p><span class="more">Panel protocol &rarr;</span></a></div>

## Investigate the value of feedback

![Archived EFNC-U experiment: predictive performance versus the actual number of human queries.](../example_output/feedback_efficiency.png)

The synthetic study demonstrates why annotation count alone is not a measure of benefit. More consultations can degrade accuracy; a frozen model is an essential control. The real-observation study with simulated experts extends this question to three datasets. These are descriptive experiments, not evidence that a policy always wins.

<div class="card-grid"><a class="feature-card" href="tutorials.html"><span class="kicker">Hands-on</span><h3>Executable tutorials</h3><p>Start with one annotation, then build a panel, audit its decisions and export an experiment.</p></a><a class="feature-card" href="extend.html"><span class="kicker">Research</span><h3>Extend HEFS</h3><p>Use the learner contract and discover the deferred EFNN-Act MSc research opportunity.</p></a></div>

## Scope and scientific integrity

HEFS currently supports normalized binary tabular classification. The native models are independent educational reconstructions, not the original papers' experimental code. All archived expert profiles are simulated, and the documentation distinguishes predictions, annotations, independent references and model updates. It is not a clinical or operational decision system. Consult [validation](validation.html), [citation](citation.html) and the [release status](release.html) before reuse.
