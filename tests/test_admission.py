"""Causal timing and exact admission semantics, using both real models and a test port."""
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from hefs import (FeedbackAdmission, PanelSession, FeedbackEvent, EFNNGen, EFNCU, EFNCExp,
                  ExpertRule, VoteAggregator)
from test_panel import ToyPort, data, fitted, answer, vote

class AdmissionTests(unittest.TestCase):
    def test_validate(self):
        for kw in [dict(mode='x'),dict(window=0),dict(min_audits=25),dict(max_uncertainty=.6),dict(z=-1)]:
            with self.assertRaises(ValueError):FeedbackAdmission(**kw)
    def test_original_default_and_never(self):
        for mode,expected in [('always',True),('never',False)]:
            s,X,y=fitted(ToyPort(),admission=FeedbackAdmission(mode));s.predict(X[30]);r=s.request(0,['A']);row=answer(s,r[0],1,.1)
            self.assertEqual(row['model_update'],expected);self.assertEqual(row['admission']['accepted'],expected)
            self.assertEqual(s.summary()['resolved_proposals'],1);self.assertEqual(s.summary()['rejected_proposals'],int(not expected))
            self.assertEqual(s.adapter.updates,30+int(expected));self.assertEqual(s.summary()['requests'],1)
    def test_uncertainty_rejects_without_native_mutation(self):
        s,X,y=fitted(admission=FeedbackAdmission('uncertainty',max_uncertainty=.2));p=s.predict(X[30]);r=s.request(0,['A']);row=answer(s,r[0],1,.3)
        self.assertEqual(row['admission']['reason'],'uncertainty_exceeds_limit');self.assertEqual(row['before'],row['after']);self.assertEqual(s.revision,p.model_revision)
    def test_independent_audit_of_rejected_proposal_and_no_retroactive_update(self):
        s,X,y=fitted(ToyPort(),admission=FeedbackAdmission('audited',min_audits=2,z=0.,min_lower_score=.75),max_reference_audits=2)
        for i in range(2):
            s.predict(X[30+i]);r=s.request(i,['A']);row=answer(s,r[0],1,.1)
            self.assertFalse(row['model_update']);self.assertEqual(row['admission']['audits'],i)
            event=s.audit_reference(i,1,source='simulated_audit');self.assertFalse(event['admission_reference']['admitted']);self.assertEqual(s.adapter.updates,30)
        s.predict(X[32]);r=s.request(2,['A']);row=answer(s,r[0],1,.1)
        self.assertTrue(row['model_update']);self.assertEqual(row['admission']['audits'],2);self.assertEqual(s.adapter.updates,31)
    def test_conditional_does_not_transfer_agreement_evidence(self):
        s,X,y=fitted(ToyPort(),admission=FeedbackAdmission('conditional',min_audits=1,z=0.),max_reference_audits=2)
        s.predict(X[30]);r=s.request(0,['A']);answer(s,r[0],0,.1);s.audit_reference(0,0,source='simulated_audit')
        s.predict(X[31]);r=s.request(1,['A']);row=answer(s,r[0],1,.1)
        self.assertFalse(row['model_update']);self.assertEqual(row['admission']['stratum'],'disagreement');self.assertEqual(row['admission']['audits'],0)
        s.predict(X[32]);r=s.request(2,['A']);row=answer(s,r[0],0,.1);self.assertTrue(row['model_update'])
    def test_reference_release_order_and_bounded_history(self):
        s,X,y=fitted(ToyPort(),admission=FeedbackAdmission('audited',min_audits=2,window=2,z=0.,min_lower_score=.75),max_reference_audits=3)
        for i in range(3):s.predict(X[30+i]);r=s.request(i,['A']);answer(s,r[0],1,.1)
        for i,label in [(2,1),(0,1),(1,0)]:s.audit_reference(i,label,source='simulated_audit')
        s.predict(X[33]);r=s.request(3,['A']);row=answer(s,r[0],1,.1)
        self.assertEqual(row['admission']['audits'],2);self.assertEqual(row['admission']['correct'],1);self.assertFalse(row['model_update'])
    def test_delayed_completion_uses_prior_available_audit(self):
        s,X,y=fitted(ToyPort(),admission=FeedbackAdmission('audited',min_audits=1,z=0.),max_reference_audits=1)
        p=s.predict(X[30]);slow=s.request(0,['A'],timeout=4);s.advance_to(1)
        s.predict(X[31]);fast=s.request(1,['A']);answer(s,fast[0],1,.1);s.audit_reference(1,1,source='simulated_audit');s.advance_to(2)
        row=answer(s,slow[0],1,.1);self.assertTrue(row['model_update']);self.assertEqual(row['prediction']['score'],p.score);self.assertEqual(row['admission']['audits'],1)
    def test_ties_abstentions_never_supply_admission_evidence(self):
        s,X,y=fitted(ToyPort(),admission=FeedbackAdmission('audited',min_audits=1),max_reference_audits=1)
        s.predict(X[30]);r=s.request(0,['A','B']);answer(s,r[0],0,.1);row=answer(s,r[1],1,.1)
        self.assertEqual(row['admission']['reason'],'no_resolved_label');a=s.audit_reference(0,1,source='simulated_audit');self.assertIsNone(a['admission_reference'])
        s.predict(X[31]);r=s.request(1,['A']);self.assertEqual(answer(s,r[0],1,.1)['admission']['audits'],0)
    def test_all_native_models_preserve_priors_on_rejection(self):
        for cls in (EFNNGen,EFNCU,EFNCExp):
            with self.subTest(model=cls.__name__):
                X,y=data();s=PanelSession(cls(3),['A'],admission=FeedbackAdmission('never'))
                if cls is EFNCExp:s.add_expert_rule(ExpertRule([.8,.18,.5],[.13,.13,.3],[1,1,0],1,annotator_id='A'))
                s.fit(X[:30],y[:30]);p=s.predict(X[30]);r=s.request(0,['A']);row=answer(s,r[0],1,.1);self.assertEqual(row['before'],row['after']);self.assertEqual(s.model.t,30)
    def test_export_contains_policy_and_reference(self):
        s,X,y=fitted(ToyPort(),admission=FeedbackAdmission('never'),max_reference_audits=1);s.predict(X[30]);r=s.request(0,['A']);answer(s,r[0],1,.1);s.audit_reference(0,0,source='simulated_audit')
        with TemporaryDirectory() as d:
            out=s.export_report(Path(d)/'audit');self.assertEqual(json.loads((out/'protocol.json').read_text())['admission']['mode'],'never');self.assertEqual(json.loads((out/'summary.json').read_text())['rejected_proposals'],1)
    def test_wilson_form_monotonicity(self):
        from hefs import Prediction
        p=Prediction(0,0,-.2,1);a=FeedbackAdmission('audited',min_audits=1)
        c=vote('majority',[1],[.1]);self.assertGreater(a.decide(c,p,[(False,True)]*10).lower_score,a.decide(c,p,[(False,True)]*6+[(False,False)]*4).lower_score)

if __name__=='__main__':unittest.main()
