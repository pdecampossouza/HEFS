"""Optional post-aggregation admission rules for supervised feedback.

These policies are descriptive decision heuristics, not calibrated safety
certificates. They never receive evaluation truth or change native equations.
Only explicit, later reference audits supply historical evidence.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from .feedback import _id, _number


@dataclass(frozen=True)
class AdmissionDecision:
    accepted: bool
    reason: str
    stratum: str
    audits: int = 0
    correct: int = 0
    observed_accuracy: float | None = None
    lower_score: float | None = None


@dataclass(frozen=True)
class FeedbackAdmission:
    """Fixed ex-ante admission policy; no change to declared uncertainty.

    always: original behavior; never: matched-evidence frozen learner;
    uncertainty: threshold on the aggregate heuristic uncertainty;
    audited: threshold on a Wilson-form score of prior resolved-label audits;
    conditional: the same score, within model/panel agreement or disagreement.

    The window is in resolved-reference release order, not stream time. A
    rejected proposal can be audited too. The Wilson expression is a score,
    NOT a coverage guarantee for adaptively generated, dependent observations.
    """
    mode: str = 'always'
    max_uncertainty: float = .30
    min_audits: int = 6
    min_lower_score: float = .55
    window: int = 24
    z: float = 1.28

    def __post_init__(self):
        if self.mode not in ('always','never','uncertainty','audited','conditional'):
            raise ValueError('unknown admission mode')
        for name,lo,hi in [('max_uncertainty',0.,.5),('min_lower_score',0.,1.),('z',0.,10.)]:
            object.__setattr__(self,name,_number(getattr(self,name),name,lo,hi))
        for name in ('window','min_audits'):
            v=_id(getattr(self,name))
            if v<1:raise ValueError(name+' must be positive')
            object.__setattr__(self,name,v)
        if self.min_audits>self.window:raise ValueError('min_audits exceeds window')

    def decide(self, candidate, prediction, evidence):
        """evidence = sequence of (agreement, correct) from prior explicit audits."""
        if candidate.label is None:
            return AdmissionDecision(False,'no_resolved_label','none')
        agree=candidate.label==prediction.label
        stratum='agreement' if agree else 'disagreement'
        if self.mode=='always':return AdmissionDecision(True,'admit_all',stratum)
        if self.mode=='never':return AdmissionDecision(False,'frozen_control',stratum)
        if self.mode=='uncertainty':
            ok=candidate.uncertainty<=self.max_uncertainty
            return AdmissionDecision(ok,'uncertainty_pass' if ok else 'uncertainty_exceeds_limit',stratum)
        h=list(evidence)[-self.window:]
        if self.mode=='conditional':h=[v for v in h if v[0]==agree]
        else:stratum='all'
        n=len(h);k=sum(int(v[1]) for v in h)
        if n:
            p=k/n;z2=self.z**2
            lower=max(0.,(p+z2/(2*n)-self.z*math.sqrt(p*(1-p)/n+z2/(4*n*n)))/(1+z2/n))
        else:p=lower=None
        if n<self.min_audits:ok=False;reason='insufficient_audits'
        else:
            ok=lower>=self.min_lower_score
            reason='audited_score_pass' if ok else 'audited_score_below_limit'
        return AdmissionDecision(ok,reason,stratum,n,k,p,lower)
