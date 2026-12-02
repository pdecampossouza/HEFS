"""Optional interoperability suite: independently compare native scores and decisions."""
import importlib.util
import unittest
import numpy as np
from hefs import EFNNGen, EFNCU, EFNCExp, HITLSession, ExpertRule, FeedbackEvent
from hefs.legacy_demo import stream

@unittest.skipUnless(importlib.util.find_spec('iefs') is not None, 'install optional HEFS[iefs] dependency')
class IEFSAdapterTests(unittest.TestCase):
    def test_exact_native_operators_and_immutable_snapshots(self):
        from iefs import ModelAdapter, check_fidelity, InterpretabilityMonitor, LinguisticScale
        from hefs.iefs_adapter import register_iefs_adapters
        for mode,cls in [('gen',EFNNGen),('u',EFNCU),('exp',EFNCExp)]:
            for connector in ('AND','OR','alternating'):
                with self.subTest(model=mode,connector=connector):
                    X,y,o,u=stream(mode,42,100,40);s=HITLSession(cls(3,connector=connector))
                    if mode=='exp':s.add_expert_rule(ExpertRule([.8,.18,.5],[.13,.13,.3],[1,1,0],1,connector='AND'));s.add_expert_rule(ExpertRule([.2,.3,.5],[.12,.15,.3],[1,0,1],0,connector='OR'))
                    s.fit(X[:40],o[:40],u[:40]);ad=ModelAdapter(s.model,registry=register_iefs_adapters());base=ad.snapshot();before=base.explain(X[40]);monitor=InterpretabilityMonitor(domain=[[0]*3,[1]*3],literature=True)
                    for i in range(40,100):
                        if i%20==0:
                            b=ad.snapshot();report=check_fidelity(b,X[:30],native_predict=s.model.predict_one,native_scores=lambda x:np.array([-s.model.score(x),s.model.score(x)]));self.assertTrue(report.passed,report);monitor.observe(i,b,X[:30]);self.assertTrue(LinguisticScale.fit(X[:40]).render(b))
                        p=s.predict(X[i]);s.update(FeedbackEvent(p.observation_id,int(o[i]),float(u[i]),source='simulated'))
                    b=ad.snapshot();report=check_fidelity(b,X[:30],native_predict=s.model.predict_one,native_scores=lambda x:np.array([-s.model.score(x),s.model.score(x)]));self.assertTrue(report.passed,report);self.assertEqual(report.n_samples,30);monitor.observe(100,b,X[:30]);self.assertTrue(np.isfinite(monitor.history[-1]['native_completeness']));np.testing.assert_array_equal(before['scores'],base.explain(X[40])['scores'])
    def test_unfitted_refused(self):
        from hefs.iefs_adapter import HEFSSnapshotAdapter
        with self.assertRaises(RuntimeError):HEFSSnapshotAdapter(EFNCU(3)).snapshot()

if __name__=='__main__':unittest.main()
