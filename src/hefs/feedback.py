"""Synchronous, auditable research session around the unchanged native models.

The caller owns evaluation labels. A pending observation must be closed before
another prediction or rule insertion. The native learner is updated at most once
per answered observation. An abstention or unqueried observation performs no
native update (including unsupervised updates). A failing native update marks the
session unusable rather than retrying a possibly partially changed state.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from copy import deepcopy
from numbers import Integral, Real
from pathlib import Path
from typing import Optional
import hashlib
import json
import math
import numpy as np
from .models import EFNNGen, EFNCU, EFNCExp
from .policies import QueryBudget


def _json_default(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    raise TypeError(f'not JSON serializable: {type(v).__name__}')


def _json(v):
    return json.dumps(v, default=_json_default, sort_keys=True, allow_nan=False, ensure_ascii=False)


def _digest(v):
    return hashlib.sha256(_json(v).encode('utf-8')).hexdigest()


def _number(v, name, low=None, high=None):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or not math.isfinite(float(v)):
        raise ValueError(f'{name} must be a finite number')
    v = float(v)
    if low is not None and v < low or high is not None and v > high:
        raise ValueError(f'{name} out of range')
    return v


def _label(v):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or v not in (0, 1):
        raise ValueError('label must be integer 0 or 1')
    return int(v)


def _id(v):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or v < 0:
        raise ValueError('observation_id must be a nonnegative integer')
    return int(v)


def _source(v):
    if v not in ('human', 'simulated', 'dataset'):
        raise ValueError('source must be human, simulated or dataset')
    return v


def _actor(v):
    if v is not None and (not isinstance(v, str) or not v.strip() or len(v) > 80):
        raise ValueError('use a short pseudonymous annotator_id or None')
    return v


def _vector(v, name, low=None, high=None):
    try:
        a = np.asarray(v, float)
    except (ValueError, TypeError) as e:
        raise ValueError(f'invalid {name}') from e
    if a.ndim != 1 or len(a) < 1 or not np.isfinite(a).all() or (low is not None and np.any(a < low)) or (high is not None and np.any(a > high)):
        raise ValueError(f'invalid {name}')
    return tuple(float(x) for x in a)


@dataclass(frozen=True)
class FeedbackEvent:
    """One response to a pending observation. None label means abstention.

    Uncertainty is the declared binary uncertainty in [0, .5], not model score.
    Omitted uncertainty becomes 0 for native learners; omission is kept in audit.
    An abstention cannot carry an uncertainty value. cost_seconds is optional
    caller-supplied duration, never silently estimated. No true evaluation label.
    """
    observation_id: int
    label: Optional[int]
    uncertainty: Optional[float] = None
    source: str = 'human'
    annotator_id: Optional[str] = None
    cost_seconds: Optional[float] = None

    def __post_init__(self):
        object.__setattr__(self, 'observation_id', _id(self.observation_id))
        _source(self.source); _actor(self.annotator_id)
        if self.label is not None:
            object.__setattr__(self, 'label', _label(self.label))
        elif self.uncertainty is not None:
            raise ValueError('abstention cannot have declared label uncertainty')
        if self.uncertainty is not None:
            object.__setattr__(self, 'uncertainty', _number(self.uncertainty, 'uncertainty', 0., .5))
        if self.cost_seconds is not None:
            object.__setattr__(self, 'cost_seconds', _number(self.cost_seconds, 'cost_seconds', 0.))


@dataclass(frozen=True)
class ExpertRule:
    center: tuple[float, ...]
    sigma: tuple[float, ...]
    weights: tuple[float, ...]
    label: int
    connector: str = 'AND'
    source: str = 'human'
    annotator_id: Optional[str] = None
    cost_seconds: Optional[float] = None

    def __post_init__(self):
        c = _vector(self.center, 'center', 0., 1.)
        s = _vector(self.sigma, 'sigma', 0.)
        w = _vector(self.weights, 'weights', 0., 1.)
        if not len(c) == len(s) == len(w) or min(s) <= 0 or not any(w) or self.connector not in ('AND','OR'):
            raise ValueError('positive widths, at least one active feature and AND/OR required')
        object.__setattr__(self, 'center', c); object.__setattr__(self, 'sigma', s); object.__setattr__(self, 'weights', w)
        object.__setattr__(self, 'label', _label(self.label)); _source(self.source); _actor(self.annotator_id)
        if self.cost_seconds is not None:
            object.__setattr__(self, 'cost_seconds', _number(self.cost_seconds, 'cost_seconds', 0.))


@dataclass(frozen=True)
class Prediction:
    observation_id: int
    label: int
    score: float
    model_revision: int


@dataclass(frozen=True)
class Capabilities:
    model: str
    declared_uncertainty: bool
    expert_rule_insertion: bool
    automatic_generalist_preservation: bool
    # Abstention and selection are the session's policies, not original model mechanisms.
    session_abstention: bool = True
    session_selective_labels: bool = True


def capabilities(model):
    mapping = {EFNNGen: Capabilities('EFNN-Gen', False, False, True),
               EFNCU: Capabilities('EFNC-U', True, False, False),
               EFNCExp: Capabilities('EFNC-Exp', True, True, False)}
    try: return mapping[type(model)]
    except KeyError as e: raise TypeError('no audited HEFS adapter for this model type') from e


class HITLSession:
    """A session owns a fresh model. Do not mutate it externally or use concurrently.

    Strict wrapper validation: finite numeric features in [0,1], 0/1 labels,
    1-D target and uncertainty arrays. Native APIs are unchanged. Session IDs
    start at zero AFTER warm-up. Skipped/abstained inputs do not increment the
    native model's training counter. Budget counts online responses only.
    Audit is kept in memory and grows with the stream; export to a new directory.
    """
    def __init__(self, model, *, max_queries=None, record_inputs=False):
        self.model = model
        self.capabilities = capabilities(model)
        if model.t or model.rls.v is not None or model.priors:
            raise ValueError('pass a fresh model; insert expert rules through the session')
        self.budget = QueryBudget(max_queries)
        self.record_inputs = bool(record_inputs)
        self._ledger = []
        self._pending = None
        self._failed = False
        self._fitted = False
        self._revision = 0
        self._next_id = 0
        self._warmup = 0
        self._initial = None
        self._last_explanation = None

    @property
    def pending(self):
        return None if self._pending is None else self._pending['prediction']

    @property
    def ledger(self):
        return deepcopy(self._ledger)

    @property
    def fitted(self): return self._fitted

    @property
    def failed(self): return self._failed

    @property
    def revision(self): return self._revision

    def _ready(self, fitted=True, closed=True):
        if self._failed: raise RuntimeError('session failed; create a new model and session')
        if fitted and not self._fitted: raise RuntimeError('fit the session first')
        if closed and self._pending is not None: raise RuntimeError('close the pending observation first')

    def _sample(self, x):
        a = np.asarray(_vector(x, 'sample', 0., 1.), dtype=float)
        if a.shape != (self.model.d,): raise ValueError('wrong feature count')
        return a

    def _prior_state(self):
        # Includes both the reference fixed coefficient and actual deployed one.
        rows = []
        for r in self.model.priors:
            actual = None if self.model.rls.v is None else float(self.model.rls.v[self.model.rls.ids.index(r.id)])
            rows.append(dict(id=r.id, source=r.source, parent=r.parent, center=r.center.copy(),
                             sigma=r.sigma.copy(), weights=r.weights.copy(), mode=r.mode,
                             support=r.support, counts=r.counts.copy(), fixed=float(self.model.fixed[r.id]), deployed=actual))
        return rows

    def _state(self):
        return dict(data_rules=len(self.model.rules), prior_rules=len(self.model.priors),
                    rule_ids=[r.id for r in self.model.all_rules], native_t=int(self.model.t),
                    prior_sha256=_digest(self._prior_state()))

    def _record(self, kind, **kwargs):
        row = dict(event_id=len(self._ledger), kind=kind, **kwargs)
        # Reject nonfinite or unserializable values rather than corrupt the audit.
        self._ledger.append(json.loads(_json(row)))
        return deepcopy(self._ledger[-1])

    def _fail(self, operation, exc):
        self._failed = True
        self._record('failure', operation=operation, error_type=type(exc).__name__, message=str(exc),
                     observation_id=None if self.pending is None else self.pending.observation_id)

    def fit(self, X, y, uncertainty=None):
        self._ready(fitted=False)
        if self._fitted: raise RuntimeError('warm-up already completed')
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != self.model.d or len(X) < 2 or not np.isfinite(X).all() or np.any((X < 0) | (X > 1)):
            raise ValueError('warm-up X must be finite (n,d), n>=2, scaled to [0,1]')
        y = np.asarray(y)
        if y.shape != (len(X),) or not np.issubdtype(y.dtype, np.integer) or not np.isin(y, [0,1]).all():
            raise ValueError('warm-up requires one-dimensional integer labels 0/1')
        supplied = uncertainty is not None
        u = np.zeros(len(X)) if uncertainty is None else np.asarray(uncertainty, float)
        if u.shape != (len(X),) or not np.isfinite(u).all() or np.any((u < 0) | (u > .5)):
            raise ValueError('warm-up uncertainty must be in [0,.5]')
        if not self.capabilities.declared_uncertainty and np.any(u != 0):
            raise ValueError('EFNN-Gen does not accept nonzero uncertainty')
        try:
            if self.capabilities.declared_uncertainty: self.model.fit(X.copy(), y.copy(), u.copy())
            else: self.model.fit(X.copy(), y.copy())
            self._initial = self.model.snapshot()
            self._fitted = True; self._warmup = len(X); self._revision += 1
            self._record('warmup', samples=len(X), uncertainty_supplied=supplied, revision=self.revision, after=self._state())
        except Exception as exc:
            self._fail('fit', exc); raise
        return self

    def predict(self, x):
        self._ready()
        x = self._sample(x)
        score = float(self.model.score(x))
        if not math.isfinite(score): raise FloatingPointError('nonfinite pre-update score')
        prediction = Prediction(self._next_id, int(score > 0), score, self.revision)
        # Only the pre-update prediction is the evaluation decision.
        self._last_explanation = deepcopy(self.model.explain(x))
        self._pending = dict(prediction=prediction, x=x.copy(), before=self._state())
        self._next_id += 1
        return prediction

    def explanation(self):
        if self._last_explanation is None: raise RuntimeError('no prediction yet')
        return deepcopy(self._last_explanation)

    def _match(self, observation_id):
        self._ready(closed=False)
        if self.pending is None or self.pending.observation_id != _id(observation_id):
            raise ValueError('feedback does not match the pending observation')
        return self._pending

    def _close(self, kind, p, **kwargs):
        row = dict(prediction=asdict(p['prediction']), before=p['before'], after=self._state(), **kwargs)
        if self.record_inputs: row['x'] = p['x'].tolist()
        result = self._record(kind, **row)
        self._pending = None
        return result

    def update(self, feedback: FeedbackEvent):
        if not isinstance(feedback, FeedbackEvent): raise TypeError('expected FeedbackEvent')
        p = self._match(feedback.observation_id)
        if not self.budget.available: raise RuntimeError('label request budget exhausted; skip this observation')
        u = 0. if feedback.uncertainty is None else feedback.uncertainty
        if not self.capabilities.declared_uncertainty and u != 0:
            raise ValueError('EFNN-Gen does not accept nonzero uncertainty')
        self.budget.charge()  # a response costs one request even if it abstains
        if feedback.label is None:
            return self._close('abstained', p, feedback=asdict(feedback), revision=self.revision,
                               model_update=False, result=None, query_count=self.budget.used)
        try:
            if self.capabilities.declared_uncertainty:
                out = self.model.learn_one(p['x'].copy(), feedback.label, u)
            else: out = self.model.learn_one(p['x'].copy(), feedback.label)
            after = self._state()
            if after['native_t'] != p['before']['native_t'] + 1:
                raise RuntimeError('native training counter did not advance exactly once')
            if after['prior_sha256'] != p['before']['prior_sha256']:
                raise RuntimeError('a protected prior changed during supervised learning')
            self._revision += 1
            return self._close('label', p, feedback=asdict(feedback), revision=self.revision, model_update=True,
                               result=out, query_count=self.budget.used,
                               born_ids=sorted(set(after['rule_ids'])-set(p['before']['rule_ids'])),
                               retired_ids=sorted(set(p['before']['rule_ids'])-set(after['rule_ids'])))
        except Exception as exc:
            self._fail('learn_one', exc); raise

    def skip(self, observation_id, *, reason='policy_not_selected'):
        p = self._match(observation_id)
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 120:
            raise ValueError('short skip reason required')
        return self._close('skipped', p, reason=reason, revision=self.revision, model_update=False,
                           result=None, query_count=self.budget.used)

    def add_expert_rule(self, spec: ExpertRule):
        self._ready(fitted=False)
        if not self.capabilities.expert_rule_insertion:
            raise ValueError('model does not support explicit expert rule insertion')
        if not isinstance(spec, ExpertRule): raise TypeError('expected ExpertRule')
        if len(spec.center) != self.model.d: raise ValueError('wrong feature count in expert rule')
        before = self._state()
        old = self._prior_state()
        try:
            rid = self.model.add_expert_rule(spec.center, spec.sigma, spec.weights, spec.label, spec.connector)
            if _digest(self._prior_state()[:-1]) != _digest(old):
                raise RuntimeError('existing protected rules changed during insertion')
            self._revision += 1
            self._record('expert_rule', rule_id=rid, feedback=asdict(spec), before=before,
                         after=self._state(), revision=self.revision)
            return rid
        except Exception as exc:
            self._fail('add_expert_rule', exc); raise

    def summary(self):
        entries = self._ledger
        responses = [r for r in entries if r['kind'] in ('label','abstained')]
        rules = [r for r in entries if r['kind'] == 'expert_rule']
        costs = [r['feedback']['cost_seconds'] for r in responses + rules if r['feedback']['cost_seconds'] is not None]
        return dict(model=self.capabilities.model, warmup_labels=self._warmup,
                    online_predictions=sum(r['kind'] in ('label','abstained','skipped') for r in entries),
                    online_requests=self.budget.used, answered=sum(r['kind']=='label' for r in entries),
                    abstained=sum(r['kind']=='abstained' for r in entries),
                    skipped=sum(r['kind']=='skipped' for r in entries), expert_insertions=len(rules),
                    supplied_cost_seconds=sum(costs) if costs else None, cost_records=len(costs),
                    data_rules=len(self.model.rules), prior_rules=len(self.model.priors),
                    model_revision=self.revision, pending=self.pending is not None, failed=self.failed)

    def export_report(self, out):
        """Write a NEW directory; do not overwrite old experimental results."""
        if self.pending is not None and not self.failed: raise RuntimeError('close the pending observation before export')
        out = Path(out); out.mkdir(parents=True, exist_ok=False)
        (out/'summary.json').write_text(json.dumps(self.summary(), indent=2, allow_nan=False), encoding='utf-8')
        with (out/'events.jsonl').open('w', encoding='utf-8') as f:
            for row in self._ledger: f.write(_json(row)+'\n')
        if self._initial is not None: (out/'initial_rules.json').write_text(_json(self._initial), encoding='utf-8')
        if self._fitted and not self.failed:
            (out/'final_rules.json').write_text(_json(self.model.snapshot()), encoding='utf-8')
            (out/'rules_full.txt').write_text('\n'.join(self.model.show_rules(min_impact=0))+'\n', encoding='utf-8')
        return out
