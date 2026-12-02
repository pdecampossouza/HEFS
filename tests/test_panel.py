"""Generalized protocol tests: real native learners, explicit fake port, event invariants."""
import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
from hefs import (EFNNGen, EFNCU, EFNCExp, PanelSession, LearnerAdapter,
                  FeedbackEvent, ExpertRule, VoteAggregator, AnnotationRequest,
                  FeedbackRejected, ExpertProfile, SimulatedPanel, HITLSession)


def data(n=90):
    rng=np.random.default_rng(42); X=rng.random((n,3)); y=(X[:,0]+X[:,1]>1).astype(int)
    return X,y


def fitted(model=None,**kwargs):
    X,y=data(); s=PanelSession(EFNCU(3) if model is None else model,['A','B','C'],**kwargs).fit(X[:30],y[:30]);return s,X,y


def answer(s,req,label,u=None,**kw):
    return s.receive(req.request_id,FeedbackEvent(req.observation_id,label,u,annotator_id=req.annotator_id,**kw))


def vote(mode,labels,u,weights=None):
    weights=[.5]*len(labels) if weights is None else weights
    pairs=[(AnnotationRequest(i,0,str(i),0,1,r),FeedbackEvent(0,l,v,annotator_id=str(i))) for i,(l,v,r) in enumerate(zip(labels,u,weights))]
    return VoteAggregator(mode).resolve(pairs)


class ToyPort(LearnerAdapter):
    """Test-only non-fuzzy online port; proves interface is independent of native types."""
    n_features=3; model_name='test port'
    def __init__(self):self.updates=0;self.received=[]
    def fit(self,X,y,uncertainty):self.updates=len(y)
    def predict(self,x):return 0,-.2
    def learn(self,x,label,uncertainty):self.updates+=1;self.received.append((x.copy(),label,uncertainty))
    def state(self):return {'updates':self.updates}


class PanelTests(unittest.TestCase):
    def test_vote_majority_and_confidence_differ(self):
        self.assertEqual(vote('majority',[0,0,1],[.3,.3,0]).label,0)
        self.assertEqual(vote('confidence',[0,0,1],[.3,.3,0]).label,1)
    def test_tie_no_evidence_and_unanimous_uncertainty(self):
        self.assertEqual(vote('majority',[0,1],[.1,.2]).reason,'tie')
        self.assertEqual(vote('confidence',[0,1],[.5,.5]).reason,'no_effective_votes')
        self.assertEqual(vote('majority',[None],[None]).reason,'no_effective_votes')
        self.assertAlmostEqual(vote('majority',[1,1],[.2,.4]).uncertainty,.3)
        self.assertAlmostEqual(vote('majority',[1],[None]).uncertainty,.25)
        self.assertGreater(vote('majority',[1,1,0],[.1,.1,.1]).uncertainty,.1)
    def test_reliability_and_hybrid(self):
        self.assertEqual(vote('reliability',[0,1],[.0,.4],[.2,.9]).label,1)
        self.assertEqual(vote('hybrid',[0,1],[.0,.4],[.2,.9]).label,0)
    def test_budget_charged_at_issue_atomically(self):
        s,X,y=fitted(max_requests=2);p=s.predict(X[30]);before=s.model.t
        with self.assertRaises(RuntimeError):s.request(p.observation_id,['A','B','C'])
        self.assertEqual(s.summary()['requests'],0)
        req=s.request(p.observation_id,['A','B'],timeout=1)
        self.assertEqual(s.remaining_requests,0);self.assertEqual(s.model.t,before)
        answer(s,req[0],None,cost_seconds=1.)
        s.advance_to(2);m=s.summary();self.assertEqual((m['requests'],m['responses'],m['abstentions'],m['timeouts'],m['model_updates']),(2,1,1,1,0))
        self.assertEqual(m['reported_response_seconds'],1.)
    def test_conflict_tie_never_trains(self):
        s,X,y=fitted();p=s.predict(X[30]);r=s.request(p.observation_id,['A','B']);t=s.model.t
        self.assertIsNone(answer(s,r[0],0,.1));row=answer(s,r[1],1,.2)
        self.assertFalse(row['model_update']);self.assertEqual(row['decision']['reason'],'tie');self.assertEqual(s.model.t,t)
        self.assertEqual(s.summary()['conflicts'],1)
    def test_identity_validation_and_duplicates(self):
        s,X,y=fitted();p=s.predict(X[30]);r=s.request(p.observation_id,['A','B'],timeout=2);t=s.model.t
        with self.assertRaisesRegex(FeedbackRejected,'identity_mismatch'):s.receive(r[0].request_id,FeedbackEvent(0,0,annotator_id='B'))
        with self.assertRaisesRegex(FeedbackRejected,'unknown_request'):s.receive(99,FeedbackEvent(0,0,annotator_id='A'))
        answer(s,r[0],1)
        with self.assertRaisesRegex(FeedbackRejected,'duplicate'):answer(s,r[0],1)
        answer(s,r[1],1);s.advance_to(9)
        with self.assertRaisesRegex(FeedbackRejected,'duplicate'):answer(s,r[1],0)
        self.assertEqual(s.model.t,t+1)
    def test_deadline_is_inclusive_and_late_dropped(self):
        s,X,y=fitted();p=s.predict(X[30]);r=s.request(p.observation_id,['A','B','C'],timeout=2)
        s.advance_to(2);answer(s,r[0],1,.1);answer(s,r[1],1,.1)
        self.assertEqual(s.pending_count,1);rows=s.advance_to(3)
        self.assertEqual(rows[0]['timed_out'],1);self.assertEqual(rows[0]['decision']['label'],1)
        t=s.model.t
        with self.assertRaisesRegex(FeedbackRejected,'expired'):answer(s,r[2],0,cost_seconds=4.)
        with self.assertRaisesRegex(FeedbackRejected,'late_duplicate'):answer(s,r[2],0,cost_seconds=4.)
        self.assertEqual(s.model.t,t);self.assertEqual(s.summary()['reported_late_seconds'],4.)
    def test_out_of_order_updates_correct_input(self):
        port=ToyPort();s,X,y=fitted(port,max_pending=3)
        p=s.predict(X[30]);r=s.request(p.observation_id,['A'],timeout=8)
        s.advance_to(1);p1=s.predict(X[31]);r1=s.request(p1.observation_id,['B'],timeout=2)
        first=answer(s,r1[0],0);s.advance_to(5);second=answer(s,r[0],1,.2)
        self.assertEqual(first['observation_id'],1);self.assertEqual(second['observation_id'],0)
        self.assertEqual(second['prediction']['model_revision'],1);self.assertEqual(second['learning_revision_before'],2)
        np.testing.assert_array_equal(port.received[0][0],X[31]);np.testing.assert_array_equal(port.received[1][0],X[30]);self.assertIsNone(port.received[1][2])
    def test_clock_and_pending_limit(self):
        s,X,y=fitted(max_pending=1);p=s.predict(X[30])
        with self.assertRaises(RuntimeError):s.advance_to(1)
        with self.assertRaises(RuntimeError):s.predict(X[31])
        s.request(p.observation_id,['A'],timeout=1)
        with self.assertRaises(RuntimeError):s.predict(X[31])
        s.advance_to(20);self.assertEqual(s.pending_count,0);self.assertEqual(s.clock,20)
        with self.assertRaises(ValueError):s.advance_to(19)
        p=s.predict(X[31]);s.skip(p.observation_id);self.assertEqual(s.summary()['peak_pending'],1)
    def test_expiration_order_on_clock_jump(self):
        s,X,y=fitted(ToyPort());p=s.predict(X[30]);s.request(p.observation_id,['A'],timeout=5)
        s.advance_to(1);p1=s.predict(X[31]);s.request(p1.observation_id,['B'],timeout=1)
        rows=s.advance_to(20);self.assertEqual([(r['observation_id'],r['step']) for r in rows],[(1,3),(0,6)])
    def test_gold_reference_only_after_close_and_separate_budget(self):
        s,X,y=fitted(max_reference_audits=1);p=s.predict(X[30]);r=s.request(p.observation_id,['A','B','C'])
        with self.assertRaises(ValueError):s.audit_reference(0,1,source='verified_reference')
        answer(s,r[0],1);answer(s,r[1],0);answer(s,r[2],None);before=s.model.t;rev=s.revision
        with self.assertRaises(ValueError):s.audit_reference(0,1,source='consensus')
        self.assertEqual(s.reliability()['A']['estimate'],.5)
        s.audit_reference(0,1,source='verified_reference',cost_seconds=10.)
        self.assertAlmostEqual(s.reliability()['A']['estimate'],2/3);self.assertAlmostEqual(s.reliability()['B']['estimate'],1/3);self.assertEqual(s.reliability()['C']['audited'],0)
        self.assertEqual(s.revision,rev);self.assertEqual(s.model.t,before)
        with self.assertRaises(ValueError):s.audit_reference(0,1,source='verified_reference')
        p=s.predict(X[31]);r=s.request(1,['A']);answer(s,r[0],1)
        with self.assertRaises(RuntimeError):s.audit_reference(1,1,source='verified_reference')
        self.assertEqual(s.summary()['reported_reference_seconds'],10.)
    def test_reliability_frozen_at_request(self):
        s,X,y=fitted(max_reference_audits=3,aggregator=VoteAggregator('reliability'))
        p=s.predict(X[30]);r=s.request(0,['A','B']);answer(s,r[0],1);answer(s,r[1],0)
        p1=s.predict(X[31]);r1=s.request(1,['A','B'],timeout=3)
        s.audit_reference(0,1,source='simulated_audit')
        answer(s,r1[0],1);row=answer(s,r1[1],0);self.assertEqual(row['decision']['reason'],'tie')
        p2=s.predict(X[32]);r2=s.request(2,['A','B']);answer(s,r2[0],1);row=answer(s,r2[1],0)
        self.assertEqual(row['decision']['label'],1);self.assertGreater(r2[0].reliability_at_request,r2[1].reliability_at_request)
    def test_recent_reliability_window(self):
        s,X,y=fitted(max_reference_audits=3,reliability_window=2)
        for i,correct in enumerate([True,False,False]):
            p=s.predict(X[30+i]);r=s.request(i,['A']);answer(s,r[0],int(correct));s.audit_reference(i,1,source='simulated_audit')
        a=s.reliability()['A'];self.assertEqual((a['correct'],a['incorrect'],a['effective_audits']),(1,2,2));self.assertEqual(a['estimate'],.25)
    def test_legacy_equivalence_one_expert_immediate(self):
        X,y=data()
        for cls in (EFNNGen,EFNCU,EFNCExp):
            with self.subTest(model=cls.__name__):
                old=HITLSession(cls(3,seed=8));new=PanelSession(cls(3,seed=8),['A'],aggregator=VoteAggregator(missing_uncertainty=0.))
                if cls is EFNCExp:
                    spec=ExpertRule([.8,.18,.5],[.13,.13,.3],[1,1,0],1,annotator_id='A');old.add_expert_rule(spec);new.add_expert_rule(spec)
                old.fit(X[:30],y[:30]);new.fit(X[:30],y[:30])
                for i in range(30,60):
                    p=old.predict(X[i]);q=new.predict(X[i]);self.assertEqual(p,q)
                    u=0. if cls is EFNNGen else .17
                    old.update(FeedbackEvent(p.observation_id,int(y[i]),u,annotator_id='A'))
                    req=new.request(q.observation_id,['A']);answer(new,req[0],int(y[i]),u)
                    np.testing.assert_array_equal(old.model.rls.v,new.model.rls.v);np.testing.assert_array_equal(old.model.rls.P,new.model.rls.P)
    def test_protected_rules_all_native_models_with_late_feedback(self):
        X,y=data()
        for cls in (EFNNGen,EFNCU,EFNCExp):
            with self.subTest(model=cls.__name__):
                s=PanelSession(cls(3),['A','B'])
                if cls is EFNCExp:s.add_expert_rule(ExpertRule([.8,.18,.5],[.13,.13,.3],[1,1,0],1,annotator_id='A'))
                s.fit(X[:30],y[:30]);req=[];initial=s.adapter.state()['protected_sha256']
                for i in range(8):
                    s.advance_to(i);p=s.predict(X[30+i]);req.append(s.request(i,['A','B'],timeout=5))
                    if i>=2:
                        j=i-2;answer(s,req[j][0],int(y[30+j]),.1);row=answer(s,req[j][1],int(y[30+j]),.2)
                        self.assertEqual(row['after']['protected_sha256'],initial)
                        self.assertEqual(row['applied_uncertainty'] is None,cls is EFNNGen)
                s.advance_to(14);self.assertEqual(s.summary()['model_updates'],6)
    def test_rule_insert_during_wait_does_not_change_old_prediction(self):
        s,X,y=fitted(EFNCExp(3));p=s.predict(X[30]);r=s.request(0,['A'],timeout=5)
        rid=s.add_expert_rule(ExpertRule([.8,.18,.5],[.13,.13,.3],[1,1,0],1,annotator_id='A',cost_seconds=6.));t=s.model.t
        row=answer(s,r[0],0,.2);self.assertEqual(row['prediction']['score'],p.score);self.assertEqual(s.model.t,t+1);self.assertEqual(s.model.fixed[rid],1.)
        self.assertEqual(s.summary()['reported_rule_seconds'],6.)
    def test_fail_closed_after_native_failure(self):
        s,X,y=fitted();p=s.predict(X[30]);r=s.request(0,['A']);s.model.learn_one=lambda *_: (_ for _ in ()).throw(FloatingPointError('injected'))
        with self.assertRaises(FloatingPointError):answer(s,r[0],1)
        self.assertTrue(s.failed);self.assertEqual(s.ledger[-1]['kind'],'failure')
        with self.assertRaises(RuntimeError):answer(s,r[0],1)
    def test_no_truth_or_inputs_and_no_overwrite(self):
        s,X,y=fitted();p=s.predict(X[30]);s.skip(0)
        self.assertFalse(any('truth' in r or 'x' in r for r in s.ledger));self.assertEqual(len(s._open),0)
        with tempfile.TemporaryDirectory() as d:
            out=s.export_report(Path(d)/'audit');self.assertTrue((out/'protocol.json').exists())
            self.assertEqual(json.loads((out/'summary.json').read_text())['closed'],1)
            with self.assertRaises(FileExistsError):s.export_report(out)
    def test_request_validation_and_rejections(self):
        s,X,y=fitted();p=s.predict(X[30]);
        for names in ([],['A','A'],['D'],'A'):
            with self.assertRaises(ValueError):s.request(0,names)
        self.assertEqual(s.summary()['requests'],0);s.skip(0)
        with self.assertRaises(ValueError):s.request(0,['A'])
    def test_profile_reproducibility_and_shift(self):
        y=np.zeros(8,int);profiles=[ExpertProfile('A',1.,.1,.4,0.,1,3,2.,((4,0.),)),ExpertProfile('B',1.,abstention_rate=1.)]
        a=SimulatedPanel(y,profiles,seed=5);b=SimulatedPanel(y,list(reversed(profiles)),seed=5)
        for i in [7,0,5,1]:
            req=AnnotationRequest(i,i,'A',i,20,.5);r=a.schedule(req);self.assertEqual(r,b.schedule(req));self.assertEqual(r.feedback.label,int(i>=4));self.assertEqual(r.feedback.uncertainty,.4 if i>=4 else .1)
            self.assertTrue(i+1<=r.arrival_step<=i+3)
        r=a.schedule(AnnotationRequest(8,0,'B',0,1,.5));self.assertIsNone(r.feedback.label)
        with self.assertRaises(ValueError):a.schedule(AnnotationRequest(9,0,'B',0,1,.5))
    def test_no_label_access_for_unqueried(self):
        s,X,y=fitted(max_requests=1);panel=SimulatedPanel(y[30:], [ExpertProfile('A')]);p=s.predict(X[30]);s.skip(0)
        p=s.predict(X[31]);req=s.request(1,['A']);r=panel.schedule(req[0]);s.receive(r.request_id,r.feedback)
        self.assertEqual(panel.requests,1);self.assertEqual(s.summary()['requests'],1)
    def test_invalid_profiles_and_settings(self):
        for kw in [dict(accuracy=1.1),dict(uncertainty_correct=.6),dict(min_delay=3,max_delay=2),dict(accuracy_schedule=((5,.2),(4,.3)))]:
            with self.assertRaises(ValueError):ExpertProfile('A',**kw)
        with self.assertRaises(ValueError):PanelSession(EFNCU(3),['A'],reliability_window=0)
        with self.assertRaises(ValueError):VoteAggregator('other')
    def test_preupdate_explanation_and_export_pending(self):
        s,X,y=fitted();p=s.predict(X[30]);e=s.explanation(0)
        self.assertAlmostEqual(e['score'],p.score);r=s.request(0,['A'],timeout=2)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):s.export_report(Path(d)/'audit')
        with self.assertRaises(ValueError):s.explanation(0)
        answer(s,r[0],1)


if __name__=='__main__': unittest.main()
