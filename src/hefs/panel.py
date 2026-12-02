"""Generalized, event-time human feedback protocol (research alpha).

The original HITLSession and all native learners remain unchanged. This module
separates request issuance, annotation arrival, aggregation, independent
reference audits and model updates. It is intentionally single-threaded.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import numpy as np

from .admission import FeedbackAdmission
from .feedback import (FeedbackEvent, ExpertRule, Prediction, capabilities,
                       _id, _label, _number, _actor, _vector, _digest, _json)


def _limit(value):
    return None if value is None else _id(value)


def _name(value):
    _actor(value)
    if value is None:
        raise ValueError('expert identifier required')
    return value


class LearnerAdapter(ABC):
    """Explicit extension contract for binary online learners.

    All inputs are copied and normalized to [0,1] by PanelSession. A port must
    increment its update counter exactly once on learn and not mutate on predict.
    Score is a finite native signed score, not a probability. A port declaring a
    protected-state digest must verify that it remains unchanged during learning.
    This is a contract, not certification of an arbitrary third-party model.
    """
    supports_uncertainty = False
    supports_expert_rules = False
    model_name = 'custom'
    n_features: int

    @abstractmethod
    def fit(self, X, y, uncertainty): ...

    @abstractmethod
    def predict(self, x) -> tuple[int, float]: ...

    @abstractmethod
    def learn(self, x, label, uncertainty): ...

    @abstractmethod
    def state(self) -> dict:
        """Return JSON-safe summary including integer `updates` (including fit)."""

    def snapshot(self):
        return None

    def explain(self, x):
        return None

    def add_expert_rule(self, spec):
        raise NotImplementedError('this adapter does not support expert rule insertion')


class NativePanelAdapter(LearnerAdapter):
    """Adapter for the three exact HEFS native classes; no equation changes."""
    def __init__(self, model):
        cap = capabilities(model)
        if model.t or model.rls.v is not None or model.priors:
            raise ValueError('pass a fresh model; insert rules through PanelSession')
        self.model = model
        self.n_features = model.d
        self.model_name = cap.model
        self.supports_uncertainty = cap.declared_uncertainty
        self.supports_expert_rules = cap.expert_rule_insertion

    def _prior_state(self):
        m = self.model
        return [dict(id=r.id, source=r.source, parent=r.parent, center=r.center,
                     sigma=r.sigma, weights=r.weights, mode=r.mode, support=r.support,
                     counts=r.counts, fixed=float(m.fixed[r.id]),
                     deployed=None if m.rls.v is None else float(m.rls.v[m.rls.ids.index(r.id)]))
                for r in m.priors]

    def state(self):
        m = self.model
        return dict(updates=int(m.t), data_rules=len(m.rules), prior_rules=len(m.priors),
                    rule_ids=[r.id for r in m.all_rules], protected_sha256=_digest(self._prior_state()))

    def fit(self, X, y, uncertainty):
        if self.supports_uncertainty:
            self.model.fit(X, y, uncertainty)
        else:
            self.model.fit(X, y)

    def predict(self, x):
        score = float(self.model.score(x))
        return int(score > 0), score

    def learn(self, x, label, uncertainty):
        if self.supports_uncertainty:
            return self.model.learn_one(x, label, uncertainty)
        return self.model.learn_one(x, label)

    def snapshot(self):
        return self.model.snapshot()

    def explain(self, x):
        return self.model.explain(x)

    def add_expert_rule(self, spec):
        if not self.supports_expert_rules:
            raise ValueError('native model does not support expert rules')
        old = _digest(self._prior_state())
        rid = self.model.add_expert_rule(spec.center, spec.sigma, spec.weights,
                                         spec.label, spec.connector)
        if _digest(self._prior_state()[:-1]) != old:
            raise RuntimeError('existing protected rules changed during insertion')
        return rid


@dataclass(frozen=True)
class AnnotationRequest:
    request_id: int
    observation_id: int
    annotator_id: str
    issued_at: int
    deadline: int
    reliability_at_request: float


class FeedbackRejected(ValueError):
    """A response was not applied; inspect its reason and the event ledger."""
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class AggregationDecision:
    label: int | None
    uncertainty: float | None
    reason: str
    scores: tuple[float, float]
    margin: float | None
    mean_declared_uncertainty: float | None
    disagreement: bool
    votes: tuple[dict, ...]


@dataclass(frozen=True)
class VoteAggregator:
    """Transparent evidence rules, not calibrated posterior probabilities.

    Weights: uniform; declared confidence (1-2*u); audited Beta mean r;
    or their product. r is frozen at request time. Missing u has the explicit
    configured default. A tie/no positive evidence produces abstention. For a
    resolved vote u*=0.5-(0.5-mean_u)*margin, so unanimous uncertain votes do
    not become certain merely because they agree. This is a heuristic strength
    of the resulting annotation, not an estimate of its true error rate.
    """
    mode: str = 'majority'
    missing_uncertainty: float = .25

    def __post_init__(self):
        if self.mode not in ('majority', 'confidence', 'reliability', 'hybrid'):
            raise ValueError('unknown aggregation mode')
        object.__setattr__(self, 'missing_uncertainty',
                           _number(self.missing_uncertainty, 'missing_uncertainty', 0., .5))

    def resolve(self, responses):
        # Sequence of (request, FeedbackEvent), independent of response arrival order.
        votes = []
        for req, event in sorted(responses, key=lambda pair: pair[0].request_id):
            if event.label is None:
                continue
            u = self.missing_uncertainty if event.uncertainty is None else event.uncertainty
            confidence = 1. - 2. * u
            r = req.reliability_at_request
            weight = {'majority': 1., 'confidence': confidence,
                      'reliability': r, 'hybrid': r * confidence}[self.mode]
            votes.append(dict(request_id=req.request_id, annotator_id=req.annotator_id,
                              label=event.label, declared_uncertainty=event.uncertainty,
                              effective_uncertainty=u, reliability=r, weight=weight))
        scores = tuple(math.fsum(v['weight'] for v in votes if v['label'] == c) for c in (0,1))
        total = sum(scores)
        disagreement = len({v['label'] for v in votes}) > 1
        if total <= 1e-15:
            return AggregationDecision(None, None, 'no_effective_votes', scores, None, None,
                                       disagreement, tuple(votes))
        margin = abs(scores[1]-scores[0]) / total
        mean_u = math.fsum(v['weight']*v['effective_uncertainty'] for v in votes) / total
        if math.isclose(scores[0], scores[1], rel_tol=1e-12, abs_tol=1e-15):
            return AggregationDecision(None, None, 'tie', scores, margin, mean_u,
                                       disagreement, tuple(votes))
        u = mean_u if margin == 1. else min(.5, max(0., .5 - (.5 - mean_u)*margin))
        return AggregationDecision(int(scores[1]>scores[0]), u, 'resolved', scores, margin,
                                   mean_u, disagreement, tuple(votes))


class PanelSession:
    """Asynchronous logical-time feedback around an online learner.

    One request batch per observation, each request costs one annotation slot
    at issuance, even on timeout/abstention. Multiple observations may be open;
    only one may await a request/skip decision. Each panel finalizes when all
    its requests return, or when its inclusive deadline expires. Model updates
    occur in finalization/arrival order, NEVER retrospectively at prediction time.
    The evaluation truth is not accepted by predict/request/respond. A separate
    explicit audited reference may update future reliability weights, never the
    model or earlier results. Logical time is not measured wall-clock duration.
    """
    def __init__(self, model, experts, *, aggregator=None, max_requests=None,
                 max_reference_audits=0, max_pending=128, record_inputs=False,
                 reliability_prior=(1.,1.), reliability_window=None, admission=None):
        self.adapter = model if isinstance(model, LearnerAdapter) else NativePanelAdapter(model)
        if _id(self.adapter.n_features) < 1:
            raise ValueError('adapter needs a positive number of features')
        if isinstance(experts,str): raise ValueError('experts must be a sequence of identifiers')
        self._experts = tuple(_name(x) for x in experts)
        if not self._experts or len(set(self._experts)) != len(self._experts):
            raise ValueError('unique expert identifiers required')
        self._aggregator = VoteAggregator() if aggregator is None else aggregator
        if not isinstance(self._aggregator, VoteAggregator):
            raise TypeError('expected VoteAggregator')
        self._admission = FeedbackAdmission() if admission is None else admission
        if not isinstance(self._admission, FeedbackAdmission): raise TypeError('expected FeedbackAdmission')
        self._admission_history = []
        self._max_requests = _limit(max_requests)
        self._max_reference = _limit(max_reference_audits)
        self._max_pending = _id(max_pending)
        if self._max_pending < 1:
            raise ValueError('max_pending must be positive')
        if len(reliability_prior) != 2:
            raise ValueError('two positive prior counts required')
        self._prior = tuple(_number(x, 'prior count', 1e-12) for x in reliability_prior)
        self._counts = {x:[0,0] for x in self._experts}  # independently audited correct/incorrect
        self._reliability_window = _limit(reliability_window)
        if self._reliability_window == 0: raise ValueError('reliability_window must be positive or None')
        self._history = {x:[] for x in self._experts}
        self.record_inputs = bool(record_inputs)
        self._open = {}
        self._closed = {}
        self._requests = {}
        self._status = {}
        self._responses = {}
        self._late_responses = set()
        self._audited = set()
        self._ledger = []
        self._unassigned = None
        self._clock = 0
        self._revision = 0
        self._next_obs = 0
        self._warmup = 0
        self._failed = False
        self._fitted = False
        self._initial = None
        self._max_open = 0

    @property
    def clock(self): return self._clock
    @property
    def revision(self): return self._revision
    @property
    def failed(self): return self._failed
    @property
    def fitted(self): return self._fitted
    @property
    def experts(self): return self._experts
    @property
    def aggregator(self): return self._aggregator
    @property
    def admission(self): return self._admission
    @property
    def pending_count(self): return len(self._open)
    @property
    def remaining_requests(self):
        return None if self._max_requests is None else self._max_requests-len(self._requests)
    @property
    def pending_requests(self):
        return tuple(self._requests[k] for k,v in self._status.items() if v=='pending')
    @property
    def ledger(self): return deepcopy(self._ledger)
    @property
    def model(self):
        """Native model (or custom adapter's model, when exposed) for read-only inspection."""
        return getattr(self.adapter, 'model', None)

    def reliability(self):
        a,b = self._prior
        rows={}
        for k,(c,w) in self._counts.items():
            h=self._history[k]
            rc,rw=(c,w) if self._reliability_window is None else (sum(h),len(h)-sum(h))
            rows[k]=dict(correct=c,incorrect=w,audited=c+w,estimate=(a+rc)/(a+b+rc+rw),
                         effective_audits=rc+rw,recent_correct=rc,recent_incorrect=rw)
        return rows

    def _ready(self, fitted=True):
        if self.failed: raise RuntimeError('failed session; do not retry an uncertain update')
        if fitted and not self.fitted: raise RuntimeError('fit the session first')

    def _state(self):
        s = json.loads(_json(self.adapter.state()))
        if not isinstance(s, dict) or 'updates' not in s:
            raise ValueError('adapter state must contain updates counter')
        _id(s['updates'])
        return s

    def _record(self, kind, **kwargs):
        self._ledger.append(json.loads(_json(dict(event_id=len(self._ledger), kind=kind,
                                                   step=self.clock, **kwargs))))
        return deepcopy(self._ledger[-1])

    def _fail(self, operation, exc, observation_id=None):
        self._failed = True
        self._record('failure', operation=operation, error_type=type(exc).__name__,
                     message=str(exc), observation_id=observation_id)

    def fit(self, X, y, uncertainty=None):
        self._ready(False)
        if self.fitted: raise RuntimeError('warm-up already completed')
        X=np.asarray(X,float); y=np.asarray(y)
        if X.ndim!=2 or X.shape[1]!=self.adapter.n_features or len(X)<2 or not np.isfinite(X).all() or np.any((X<0)|(X>1)):
            raise ValueError('warm-up X must be finite (n,d), n>=2, scaled to [0,1]')
        if y.shape!=(len(X),) or not np.issubdtype(y.dtype,np.integer) or not np.isin(y,[0,1]).all():
            raise ValueError('warm-up requires one-dimensional binary integer labels')
        u=np.zeros(len(X)) if uncertainty is None else np.asarray(uncertainty,float)
        if u.shape!=(len(X),) or not np.isfinite(u).all() or np.any((u<0)|(u>.5)):
            raise ValueError('warm-up uncertainty must be in [0,.5]')
        if not self.adapter.supports_uncertainty and np.any(u!=0):
            raise ValueError('adapter does not accept nonzero warm-up uncertainty')
        try:
            self.adapter.fit(X.copy(), y.copy(), u.copy() if self.adapter.supports_uncertainty else None)
            self._initial=deepcopy(self.adapter.snapshot())
            after=self._state()
            self._fitted=True; self._warmup=len(X); self._revision+=1
            self._record('warmup', samples=len(X), uncertainty_supplied=uncertainty is not None,
                         after=after, revision=self.revision)
        except Exception as exc:
            self._fail('fit',exc); raise
        return self

    def predict(self, x):
        self._ready()
        if self._unassigned is not None: raise RuntimeError('request or skip the previous prediction first')
        if self.pending_count>=self._max_pending: raise RuntimeError('pending observation capacity reached; advance time')
        x=np.asarray(_vector(x,'sample',0.,1.),float)
        if x.shape!=(self.adapter.n_features,): raise ValueError('wrong feature count')
        before=self._state()
        try:
            label,score=self.adapter.predict(x.copy())
            label=_label(label); score=_number(score,'native score')
            if self._state()!=before: raise RuntimeError('adapter changed reported state during prediction')
            p=Prediction(self._next_obs,label,score,self.revision)
            self._open[p.observation_id]=dict(prediction=p,x=x.copy(),observed_at=self.clock,
                                              prediction_state=before,requests=[])
            self._unassigned=p.observation_id; self._next_obs+=1
            self._max_open=max(self._max_open,self.pending_count)
            self._record('prediction',prediction=asdict(p),state=before,
                         **({'x':x.tolist()} if self.record_inputs else {}))
            return p
        except Exception as exc:
            self._fail('predict',exc); raise

    def explanation(self, observation_id):
        """Explain an unassigned prediction before any subsequent model change."""
        self._ready()
        if _id(observation_id)!=self._unassigned: raise ValueError('only the current unassigned prediction can be explained')
        row=self._open[self._unassigned]
        if row['prediction'].model_revision!=self.revision: raise RuntimeError('prediction revision no longer current')
        return deepcopy(self.adapter.explain(row['x'].copy()))

    def request(self, observation_id, experts, *, timeout=0):
        self._ready()
        oid=_id(observation_id); timeout=_id(timeout)
        if oid!=self._unassigned: raise ValueError('request must match the unassigned prediction')
        if isinstance(experts,str): raise ValueError('experts must be a sequence of identifiers')
        names=tuple(_name(x) for x in experts)
        if not names or len(set(names))!=len(names) or any(x not in self._counts for x in names):
            raise ValueError('request a nonempty unique subset of registered experts')
        if self.remaining_requests is not None and len(names)>self.remaining_requests:
            raise RuntimeError('insufficient request budget; no partial batch issued')
        rel=self.reliability(); requests=[]; p=self._open[oid]
        for expert in names:
            req=AnnotationRequest(len(self._requests),oid,expert,self.clock,self.clock+timeout,rel[expert]['estimate'])
            self._requests[req.request_id]=req; self._status[req.request_id]='pending'
            p['requests'].append(req.request_id); requests.append(req)
            self._record('request',request=asdict(req),remaining_budget=self.remaining_requests)
        self._unassigned=None
        return tuple(requests)

    def skip(self, observation_id, *, reason='policy_not_selected'):
        self._ready(); oid=_id(observation_id)
        if oid!=self._unassigned: raise ValueError('skip must match unassigned prediction; issued requests cannot be refunded')
        if not isinstance(reason,str) or not reason.strip() or len(reason)>120: raise ValueError('short skip reason required')
        self._unassigned=None
        return self._finalize(oid, reason, skipped=True)

    def _reject(self, rid, reason):
        self._record('response_rejected',request_id=rid,reason=reason)
        raise FeedbackRejected(reason)

    def receive(self, request_id, feedback):
        self._ready()
        if self._unassigned is not None:
            raise RuntimeError('assign/skip current prediction before delivering responses')
        rid=_id(request_id)
        if rid not in self._requests: self._reject(rid,'unknown_request')
        if not isinstance(feedback,FeedbackEvent): raise TypeError('expected FeedbackEvent')
        req=self._requests[rid]; status=self._status[rid]
        if feedback.observation_id!=req.observation_id or feedback.annotator_id!=req.annotator_id:
            self._reject(rid,'identity_mismatch')
        if status=='answered': self._reject(rid,'duplicate')
        if status=='expired' or self.clock>req.deadline:
            if rid in self._late_responses: self._reject(rid,'late_duplicate')
            self._late_responses.add(rid)
            # Keep only timing/cost, not rejected label content. No extra charge.
            self._record('late_response',request_id=rid,delay=self.clock-req.issued_at,
                         cost_seconds=feedback.cost_seconds)
            self._reject(rid,'expired')
        if status!='pending': self._reject(rid,'invalid_status')
        self._responses[rid]=feedback; self._status[rid]='answered'
        self._record('response',request_id=rid,feedback=asdict(feedback),delay=self.clock-req.issued_at)
        oid=req.observation_id
        if all(self._status[k]!='pending' for k in self._open[oid]['requests']):
            return self._finalize(oid,'all_responses')
        return None

    def advance_to(self, step):
        self._ready(); step=_id(step)
        if step<self.clock: raise ValueError('logical clock cannot move backwards')
        if self._unassigned is not None: raise RuntimeError('request or skip current prediction before advancing time')
        closed=[]
        deadlines=sorted((r.deadline+1,r.observation_id) for r in self.pending_requests if r.deadline<step)
        for expiry,oid in sorted(set(deadlines)):
            if oid not in self._open: continue
            self._clock=expiry
            p=self._open[oid]
            for k in p['requests']:
                if self._status[k]=='pending':
                    self._status[k]='expired'; self._record('timeout',request_id=k,observation_id=oid)
            closed.append(self._finalize(oid,'deadline'))
        self._clock=step
        return tuple(closed)

    def _finalize(self, oid, reason, *, skipped=False):
        p=self._open[oid]; requests=p['requests']
        if any(self._status[k]=='pending' for k in requests): raise RuntimeError('panel not complete')
        pairs=[(self._requests[k],self._responses[k]) for k in requests if k in self._responses]
        decision=self.aggregator.resolve(pairs)
        before=self._state(); revision_before=self.revision; result=None; applied_u=None
        try:
            admission=self.admission.decide(decision,p['prediction'],self._admission_history)
            if admission.accepted:
                applied_u=decision.uncertainty if self.adapter.supports_uncertainty else None
                result=self.adapter.learn(p['x'].copy(), decision.label, applied_u)
                after=self._state()
                if after['updates']!=before['updates']+1: raise RuntimeError('adapter must learn exactly once')
                if 'protected_sha256' in before and after.get('protected_sha256')!=before['protected_sha256']:
                    raise RuntimeError('protected knowledge changed during learning')
                self._revision+=1
            else:
                after=before
            row=self._record('finalize',observation_id=oid,prediction=asdict(p['prediction']),
                             observed_at=p['observed_at'],age=self.clock-p['observed_at'],
                             reason=reason,skipped=skipped,decision=asdict(decision),
                             admission=asdict(admission),applied_uncertainty=applied_u,model_update=admission.accepted,
                             learning_revision_before=revision_before,revision=self.revision,
                             before=before,after=after,result=result,request_ids=requests,
                             timed_out=sum(self._status[k]=='expired' for k in requests))
            # Keep metadata for future reference audits, discard raw pending input.
            self._closed[oid]=dict(request_ids=tuple(requests),closed_at=self.clock,
                                   candidate_label=decision.label,prediction_label=p['prediction'].label,
                                   admitted=admission.accepted)
            del self._open[oid]
            return row
        except Exception as exc:
            self._fail('finalize',exc,oid); raise

    def audit_reference(self, observation_id, label, *, source, cost_seconds=None):
        """Explicit independently verified reference, not consensus or evaluation leakage.

        Only after closure. Budget is separate from requests. Accepted labels are
        compared; abstentions/timeouts do not count as correct or incorrect.
        This never retrains the learner, and cannot alter outstanding weights.
        """
        self._ready(); oid=_id(observation_id); label=_label(label)
        if self._unassigned is not None: raise RuntimeError('resolve current prediction before reference audit')
        if source not in ('verified_reference','simulated_audit'): raise ValueError('independent verified reference source required')
        if cost_seconds is not None: cost_seconds=_number(cost_seconds,'cost_seconds',0.)
        if oid not in self._closed or not self._closed[oid]['request_ids']: raise ValueError('audit requires closed queried observation')
        if oid in self._audited: raise ValueError('duplicate reference audit')
        if self._max_reference is not None and len(self._audited)>=self._max_reference: raise RuntimeError('reference audit budget exhausted')
        compared=[]
        for rid in self._closed[oid]['request_ids']:
            event=self._responses.get(rid)
            if event is not None and event.label is not None:
                c=int(event.label==label); self._counts[event.annotator_id][1-c]+=1
                if self._reliability_window is not None:
                    h=self._history[event.annotator_id]; h.append(c)
                    if len(h)>self._reliability_window: del h[:-self._reliability_window]
                compared.append(dict(request_id=rid,annotator_id=event.annotator_id,correct=bool(c)))
        closed=self._closed[oid]; candidate=closed['candidate_label']; admission_reference=None
        if candidate is not None:
            agree=candidate==closed['prediction_label']; correct=candidate==label
            self._admission_history.append((agree,correct))
            if len(self._admission_history)>self.admission.window: del self._admission_history[:-self.admission.window]
            admission_reference=dict(agreement=agree,correct=correct,admitted=closed['admitted'])
        self._audited.add(oid)
        return self._record('reference_audit',observation_id=oid,label=label,source=source,
                            cost_seconds=cost_seconds,compared=compared,reliability=self.reliability(),
                            admission_reference=admission_reference,
                            revision=self.revision,model_update=False)

    def add_expert_rule(self, spec):
        self._ready(False)
        if self._unassigned is not None: raise RuntimeError('resolve current prediction before rule insertion')
        if not self.adapter.supports_expert_rules: raise ValueError('adapter does not support explicit expert rules')
        if not isinstance(spec,ExpertRule): raise TypeError('expected ExpertRule')
        if len(spec.center)!=self.adapter.n_features: raise ValueError('wrong feature count')
        if spec.annotator_id is not None and spec.annotator_id not in self._counts: raise ValueError('unregistered expert')
        before=self._state()
        try:
            rid=self.adapter.add_expert_rule(spec); after=self._state()
            if after['updates']!=before['updates']: raise RuntimeError('rule insertion changed update counter')
            self._revision+=1
            self._record('expert_rule',rule_id=rid,feedback=asdict(spec),before=before,after=after,revision=self.revision)
            return rid
        except Exception as exc:
            self._fail('add_expert_rule',exc); raise

    def summary(self):
        rows=self._ledger
        closed=[r for r in rows if r['kind']=='finalize']
        requests=len(self._requests)
        responses=list(self._responses.values())
        costs=[f.cost_seconds for f in responses if f.cost_seconds is not None]
        late_costs=[r['cost_seconds'] for r in rows if r['kind']=='late_response' and r['cost_seconds'] is not None]
        audit_costs=[r['cost_seconds'] for r in rows if r['kind']=='reference_audit' and r['cost_seconds'] is not None]
        rule_costs=[r['feedback']['cost_seconds'] for r in rows if r['kind']=='expert_rule' and r['feedback']['cost_seconds'] is not None]
        return dict(model=self.adapter.model_name,aggregation=self.aggregator.mode,admission=self.admission.mode,clock=self.clock,
                    resolved_proposals=sum(r['decision']['label'] is not None for r in closed),
                    rejected_proposals=sum(r['decision']['label'] is not None and not r['model_update'] for r in closed),
                    warmup_labels=self._warmup,predictions=self._next_obs,closed=len(closed),
                    pending=self.pending_count,peak_pending=self._max_open,requests=requests,
                    request_limit=self._max_requests,responses=len(responses),
                    labels=sum(f.label is not None for f in responses),abstentions=sum(f.label is None for f in responses),
                    timeouts=sum(v=='expired' for v in self._status.values()),pending_requests=len(self.pending_requests),
                    rejected_responses=sum(r['kind']=='response_rejected' for r in rows),
                    model_updates=sum(r['model_update'] for r in closed),skips=sum(r['skipped'] for r in closed),
                    conflicts=sum(r['decision']['disagreement'] for r in closed),ties=sum(r['decision']['reason']=='tie' for r in closed),
                    reference_audits=len(self._audited),reference_limit=self._max_reference,
                    expert_rule_insertions=sum(r['kind']=='expert_rule' for r in rows),
                    reported_response_seconds=sum(costs) if costs else None,response_cost_records=len(costs),
                    late_responses=len(self._late_responses),reported_late_seconds=sum(late_costs) if late_costs else None,late_cost_records=len(late_costs),
                    reported_reference_seconds=sum(audit_costs) if audit_costs else None,reference_cost_records=len(audit_costs),
                    reported_rule_seconds=sum(rule_costs) if rule_costs else None,rule_cost_records=len(rule_costs),
                    reliability=self.reliability(),revision=self.revision,failed=self.failed)

    def export_report(self, out):
        if self.pending_count and not self.failed: raise RuntimeError('resolve pending observations before export')
        out=Path(out); out.mkdir(parents=True,exist_ok=False)
        (out/'summary.json').write_text(json.dumps(self.summary(),indent=2,allow_nan=False),encoding='utf-8')
        (out/'protocol.json').write_text(json.dumps(dict(experts=self.experts,aggregator=asdict(self.aggregator),admission=asdict(self.admission),
             reliability_prior=self._prior,reliability_window=self._reliability_window,max_pending=self._max_pending,record_inputs=self.record_inputs,
             time='logical steps; inclusive deadline; arrival-order learning'),indent=2),encoding='utf-8')
        with (out/'events.jsonl').open('w',encoding='utf-8') as f:
            for r in self._ledger: f.write(_json(r)+'\n')
        if self._initial is not None: (out/'initial_rules.json').write_text(_json(self._initial),encoding='utf-8')
        if self.fitted and not self.failed:
            snapshot=self.adapter.snapshot()
            if snapshot is not None: (out/'final_rules.json').write_text(_json(snapshot),encoding='utf-8')
        return out
