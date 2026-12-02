import json
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from hefs import EFNNGen, EFNCU, EFNCExp, HITLSession, FeedbackEvent, ExpertRule, SimulatedExpert, RandomBudget, MarginBudget, AllLabels, capabilities
from hefs.legacy_demo import stream


def data(mode='u'):
    return stream(mode,42,100,40)


def fitted(mode='u', **kwargs):
    m={'gen':EFNNGen,'u':EFNCU,'exp':EFNCExp}[mode](3)
    X,y,o,u=data(mode)
    s=HITLSession(m,**kwargs).fit(X[:40],o[:40],u[:40])
    return s,X,y,o,u


def native_state(s):
    m=s.model
    return (m.t,m.rls.v.copy(),m.rls.P.copy(),json.dumps(m.snapshot(),default=lambda v:v.tolist(),sort_keys=True))


def assert_same(test,a,b):
    test.assertEqual(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[2],b[2]);test.assertEqual(a[3],b[3])


class FeedbackTests(unittest.TestCase):
    def test_validate_feedback(self):
        for kw in [dict(observation_id=-1,label=1),dict(observation_id=0,label=2),dict(observation_id=0,label=1.0),dict(observation_id=0,label=True),dict(observation_id=0,label=0,uncertainty=.6),dict(observation_id=0,label=1,uncertainty=float('nan')),dict(observation_id=0,label=None,uncertainty=.2),dict(observation_id=0,label=0,cost_seconds=-1)]:
            with self.subTest(kw=kw),self.assertRaises(ValueError): FeedbackEvent(**kw)
    def test_prediction_before_update(self):
        s,X,y,o,u=fitted();before=native_state(s);p=s.predict(X[40]);self.assertEqual(p.label,s.model.predict_one(X[40]));self.assertEqual(p.score,s.model.score(X[40]));assert_same(self,before,native_state(s));e=s.explanation();self.assertAlmostEqual(p.score,e['bias']+sum(r['contribution'] for r in e['rules']));row=s.update(FeedbackEvent(p.observation_id,int(o[40]),float(u[40])));self.assertEqual(row['prediction']['score'],p.score);self.assertEqual(row['after']['native_t'],row['before']['native_t']+1);self.assertEqual(s.explanation(),e)
    def test_duplicate_and_stale_feedback(self):
        s,X,y,o,u=fitted();p=s.predict(X[40]);before=native_state(s)
        with self.assertRaises(RuntimeError):s.predict(X[41])
        with self.assertRaises(ValueError):s.update(FeedbackEvent(9,1))
        assert_same(self,before,native_state(s));s.update(FeedbackEvent(p.observation_id,0));after=native_state(s)
        with self.assertRaises(ValueError):s.update(FeedbackEvent(p.observation_id,0))
        assert_same(self,after,native_state(s))
    def test_skip_and_abstention(self):
        for mode in ('gen','u','exp'):
            with self.subTest(mode=mode):
                s,X,y,o,u=fitted(mode);before=native_state(s);p=s.predict(X[40]);s.skip(p.observation_id);p=s.predict(X[41]);s.update(FeedbackEvent(p.observation_id,None,cost_seconds=3.));assert_same(self,before,native_state(s));a=s.summary();self.assertEqual((a['online_requests'],a['answered'],a['abstained'],a['skipped'],a['supplied_cost_seconds']),(1,0,1,1,3.))
    def test_budget(self):
        s,X,y,o,u=fitted(max_queries=1);p=s.predict(X[40]);s.update(FeedbackEvent(p.observation_id,None));p=s.predict(X[41]);before=native_state(s)
        with self.assertRaises(RuntimeError):s.update(FeedbackEvent(p.observation_id,0))
        s.skip(p.observation_id,reason='budget_exhausted');assert_same(self,before,native_state(s));self.assertEqual(s.summary()['online_requests'],1)
    def test_unsupported_feedback(self):
        s,X,y,o,u=fitted('gen');p=s.predict(X[40]);before=native_state(s)
        with self.assertRaises(ValueError):s.update(FeedbackEvent(p.observation_id,1,.2))
        assert_same(self,before,native_state(s));self.assertEqual(s.budget.used,0);s.skip(p.observation_id)
        with self.assertRaises(ValueError):s.add_expert_rule(ExpertRule([.8,.18,.5],[.13,.13,.3],[1,1,0],1))
        self.assertTrue(capabilities(s.model).automatic_generalist_preservation)
    def test_protected_priors(self):
        for mode in ('gen','exp'):
            with self.subTest(mode=mode):
                X,y,o,u=data(mode);s=HITLSession(EFNNGen(3) if mode=='gen' else EFNCExp(3))
                if mode=='exp':s.add_expert_rule(ExpertRule([.8,.18,.5],[.13,.13,.3],[1,1,0],1))
                s.fit(X[:40],o[:40],u[:40]);initial=s._state()['prior_sha256'];self.assertGreater(len(s.model.priors),0)
                for i in range(40,100):
                    p=s.predict(X[i]);row=s.update(FeedbackEvent(p.observation_id,int(o[i]),float(u[i])));self.assertEqual(row['after']['prior_sha256'],initial)
    def test_online_rule_insertion(self):
        s,X,y,o,u=fitted('exp');spec=ExpertRule([.8,.18,.5],[.13,.13,.3],[1,1,0],1);p=s.predict(X[40]);t=s.model.t
        with self.assertRaises(RuntimeError):s.add_expert_rule(spec)
        s.skip(p.observation_id);rid=s.add_expert_rule(spec);self.assertEqual(s.model.t,t);self.assertEqual(s.model.fixed[rid],1);self.assertEqual(s.model.rls.v[s.model.rls.ids.index(rid)],1)
        p=s.predict(X[41]);s.update(FeedbackEvent(p.observation_id,0,.4));self.assertEqual(s.model.rls.v[s.model.rls.ids.index(rid)],1)
    def test_invalid_warmup_and_input(self):
        s=HITLSession(EFNCU(3));X,y,o,u=data()
        for yy in (o[:40,None],o[:40].astype(float),np.full(40,3)):
            with self.assertRaises(ValueError):s.fit(X[:40],yy)
        self.assertEqual(s.model.t,0);s.fit(X[:40],o[:40]);before=native_state(s)
        with self.assertRaises(ValueError):s.predict([1.2,.3,.2])
        assert_same(self,before,native_state(s))
    def test_no_truth_or_inputs_by_default(self):
        s,X,y,o,u=fitted();p=s.predict(X[40]);row=s.update(FeedbackEvent(p.observation_id,0,.1));self.assertNotIn('truth',row);self.assertNotIn('x',row);row['prediction']['score']=999;self.assertNotEqual(s.ledger[-1]['prediction']['score'],999)
    def test_export_and_no_overwrite(self):
        s,X,y,o,u=fitted(record_inputs=True);p=s.predict(X[40]);s.update(FeedbackEvent(p.observation_id,0,.1))
        with tempfile.TemporaryDirectory() as d:
            out=s.export_report(Path(d)/'audit');events=[json.loads(line) for line in (out/'events.jsonl').read_text().splitlines()];self.assertEqual(events[-1]['x'],X[40].tolist());self.assertEqual(len(events),2);self.assertTrue((out/'final_rules.json').exists())
            with self.assertRaises(FileExistsError):s.export_report(out)
    def test_expert_uses_only_selected_observations(self):
        s,X,y,o,u=fitted(max_queries=4);expert=SimulatedExpert(o[40:],u[40:]);policy=RandomBudget(60,4,0)
        for x in X[40:]:
            p=s.predict(x)
            if policy.should_query(p,s.budget):s.update(expert.respond(p))
            else:s.skip(p.observation_id)
        self.assertEqual(expert.requests,4);self.assertEqual(s.budget.used,4);self.assertEqual(s.model.t,44)
    def test_expert_noise_reproducibility(self):
        a=SimulatedExpert.from_truth(np.zeros(60,int),.3,seed=5);b=SimulatedExpert.from_truth(np.zeros(60,int),.3,seed=5);s,X,y,o,u=fitted()
        for x in X[40:]:
            p=s.predict(x);self.assertEqual(a.respond(p),b.respond(p));s.skip(p.observation_id)
        with self.assertRaises(ValueError):a.respond(p)
    def test_native_failure_is_not_retried(self):
        s,X,y,o,u=fitted();p=s.predict(X[40]);s.model.learn_one=lambda *_: (_ for _ in ()).throw(FloatingPointError('injected failure'))
        with self.assertRaises(FloatingPointError):s.update(FeedbackEvent(p.observation_id,1))
        self.assertTrue(s.failed);self.assertEqual(s.ledger[-1]['kind'],'failure')
        with self.assertRaises(RuntimeError):s.update(FeedbackEvent(p.observation_id,1))
    def test_margin_and_random_budget(self):
        s,X,y,o,u=fitted(max_queries=0);p=s.predict(X[40]);self.assertFalse(AllLabels().should_query(p,s.budget));self.assertFalse(MarginBudget(1000).should_query(p,s.budget));self.assertFalse(RandomBudget(60,60).should_query(p,s.budget));s.skip(p.observation_id)
    def test_expert_rule_validation(self):
        for c,s,w in [([1.2,.2],[.1,.1],[1,1]),([.1,.2],[0,.1],[1,1]),([.1,.2],[.1,.1],[0,0]),([.1,.2],[.1],[1,1])]:
            with self.assertRaises(ValueError):ExpertRule(c,s,w,1)

if __name__=='__main__':unittest.main()
