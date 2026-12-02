"""Controlled heterogeneous annotators with replayable latency and errors.

Potential responses are drawn ex ante, keyed by observation/expert, not by
which strategy happened to query them. The session receives only requested
responses; it has no access to the simulator's private truth vector.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .feedback import FeedbackEvent, _id, _number
from .panel import AnnotationRequest, _name


@dataclass(frozen=True)
class ExpertProfile:
    annotator_id: str
    accuracy: float = .9
    uncertainty_correct: float | None = .1
    uncertainty_incorrect: float | None = .1
    abstention_rate: float = 0.
    min_delay: int = 0
    max_delay: int = 0
    cost_seconds: float | None = None
    # (online observation ID, new accuracy) changes, fixed before the experiment.
    accuracy_schedule: tuple[tuple[int,float],...] = ()

    def __post_init__(self):
        _name(self.annotator_id)
        for name in ('accuracy','abstention_rate'):
            object.__setattr__(self,name,_number(getattr(self,name),name,0.,1.))
        for name in ('uncertainty_correct','uncertainty_incorrect'):
            v=getattr(self,name)
            if v is not None: object.__setattr__(self,name,_number(v,name,0.,.5))
        lo,hi=_id(self.min_delay),_id(self.max_delay)
        if lo>hi: raise ValueError('minimum delay exceeds maximum')
        object.__setattr__(self,'min_delay',lo);object.__setattr__(self,'max_delay',hi)
        if self.cost_seconds is not None:
            object.__setattr__(self,'cost_seconds',_number(self.cost_seconds,'cost_seconds',0.))
        schedule=tuple((_id(i),_number(v,'scheduled accuracy',0.,1.)) for i,v in self.accuracy_schedule)
        if any(schedule[i][0]>=schedule[i+1][0] for i in range(len(schedule)-1)):
            raise ValueError('accuracy schedule must be strictly increasing')
        object.__setattr__(self,'accuracy_schedule',schedule)


@dataclass(frozen=True)
class ScheduledResponse:
    request_id: int
    arrival_step: int
    feedback: FeedbackEvent


class SimulatedPanel:
    def __init__(self, truth, profiles, *, seed=42):
        y=np.asarray(truth)
        if y.ndim!=1 or not len(y) or not np.issubdtype(y.dtype,np.integer) or not np.isin(y,[0,1]).all():
            raise ValueError('truth must be a nonempty binary integer vector')
        profiles=tuple(profiles)
        if not profiles or any(not isinstance(p,ExpertProfile) for p in profiles): raise ValueError('profiles required')
        if len(set(p.annotator_id for p in profiles))!=len(profiles): raise ValueError('unique expert IDs required')
        self.horizon=len(y); self.profiles=profiles; self._answers={}; self._used=set()
        for p,ss in zip(sorted(profiles,key=lambda p:p.annotator_id),np.random.SeedSequence(_id(seed)).spawn(len(profiles))):
            rng=np.random.default_rng(ss)
            acc=np.full(len(y),p.accuracy)
            for start,new in p.accuracy_schedule: acc[start:]=new
            correct=rng.random(len(y))<acc
            observed=np.where(correct,y,1-y)
            abstained=rng.random(len(y))<p.abstention_rate
            delays=rng.integers(p.min_delay,p.max_delay+1,size=len(y))
            self._answers[p.annotator_id]=[(None if abstained[i] else int(observed[i]),
                    None if abstained[i] else p.uncertainty_correct if correct[i] else p.uncertainty_incorrect,
                    int(delays[i]),p.cost_seconds) for i in range(len(y))]

    @property
    def requests(self): return len(self._used)

    def schedule(self, request: AnnotationRequest):
        if not isinstance(request,AnnotationRequest): raise TypeError('expected AnnotationRequest')
        oid=_id(request.observation_id)
        key=(oid,request.annotator_id)
        if request.annotator_id not in self._answers or oid>=self.horizon: raise ValueError('unknown expert or observation')
        if key in self._used: raise ValueError('simulated expert already queried for this observation')
        label,u,delay,cost=self._answers[request.annotator_id][oid]
        self._used.add(key)
        return ScheduledResponse(request.request_id,request.issued_at+delay,
            FeedbackEvent(oid,label,u,source='simulated',annotator_id=request.annotator_id,cost_seconds=cost))
