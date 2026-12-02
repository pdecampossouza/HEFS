import unittest
import numpy as np
from hefs.models.core import RLS, WeightedSeparability, neuron
from hefs.models.specificity import gaussian_specificity
from hefs.legacy_demo import MODELS, run, variants, stream

class SharedTests(unittest.TestCase):
    def test_zero_impact_neutral(self):
        for mode in ('AND','OR'):
            self.assertAlmostEqual(neuron(np.array([.3,.8]),np.array([1.,0.]),mode),.3)
    def test_specificity(self):
        self.assertGreater(gaussian_specificity([.1],[1]),gaussian_specificity([.2],[1]))
    def test_rls_uncertainty_scaling(self):
        a,b=RLS(),RLS(); z=np.array([1.,.3]);Z=np.array([[1,.4],[1,.8]]);y=np.array([-1.,1.]);a.fit(Z,y,['r']);b.fit(Z,y,['r']);old=a.v.copy();a.update(z,1,0);b.update(z,1,.4);np.testing.assert_allclose(b.v-old,.6*(a.v-old));np.testing.assert_allclose(a.P,b.P)
    def test_rls_frozen(self):
        m=RLS();m.fit(np.eye(3),np.array([1.,0.,1.]),['r','e'],{'e':1.});m.update(np.ones(3),-1.,.3,{'e':1.});self.assertEqual(m.v[-1],1.);np.testing.assert_allclose(m.P,m.P.T)
    def test_weighted_statistics(self):
        s=WeightedSeparability(2);s.update(np.array([1.,2.]),0,.5);s.update(np.array([3.,4.]),0,1.);n,c,M=s.stats[0];self.assertAlmostEqual(n,1.5);np.testing.assert_allclose(c,[7/3,10/3]);s.update(np.array([100.,100.]),0,0.);np.testing.assert_allclose(s.stats[0][1],c)
    def test_resize_identity(self):
        m=RLS();m.fit(np.eye(3),np.array([1.,2.,3.]),['a','b']);m.resize(['b','c']);np.testing.assert_allclose(m.v,[1.,3.,0.]);self.assertEqual(m.P.shape,(3,3))

class ModelTests(unittest.TestCase):
    def test_stream_and_contributions(self):
        for mode in MODELS:
            with self.subTest(mode=mode):
                name,opt=variants(mode)[1 if mode!='exp' else 2]; r=run(mode,42,opt,n=100,warm=40);m=r['model'];e=m.explain(r['X'][-1]);self.assertAlmostEqual(e['score'],e['bias']+sum(q['contribution'] for q in e['rules']),places=9);self.assertEqual(len(r['log']),60);self.assertTrue(np.all(np.isfinite(m.rls.P)));self.assertLessEqual(len(m.rules),m.budget);self.assertEqual(len(m.rls.ids),len(m.all_rules)+1)
    @unittest.skipUnless('gen' in MODELS,'not this repository')
    def test_generalist_rank_and_frozen(self):
        from hefs.models.efnn_gen import EFNNGen
        X,y,_,_=stream('gen',42,100,40);m=EFNNGen(3,eta=2).fit(X[:40],y[:40]);expected=[q[0] for q in m.ranking[:2]];self.assertEqual([q.parent for q in m.priors],expected);before=[(q.center.copy(),q.sigma.copy(),q.weights.copy(),m.fixed[q.id]) for q in m.priors]
        for x,t in zip(X[40:],y[40:]):m.learn_one(x,int(t))
        for q,(c,s,w,v) in zip(m.priors,before):np.testing.assert_array_equal(q.center,c);np.testing.assert_array_equal(q.sigma,s);np.testing.assert_array_equal(q.weights,w);self.assertEqual(m.rls.v[m.rls.ids.index(q.id)],v)
    @unittest.skipUnless('u' in MODELS,'not this repository')
    def test_uncertainty_reallocation_and_reject(self):
        from hefs.models.efnc_u import EFNCU
        X,y,_,_=stream('u',42,100,40);m=EFNCU(3).fit(X[:40],y[:40]);r=m.rules[0];r.counts=np.array([9.,1.]);r2=m._new(r.center+1e-5,r.sigma,10,np.array([6.,4.]));m.rules=[r,r2];m.rls.resize([q.id for q in m.rules]);act,i,_=m.allocate(r.center,0,.15);self.assertEqual(act,'assign');self.assertEqual(i,1);n=m.n;before=m.mean.copy();o=m.learn_one(r.center,0,.45);self.assertEqual(o['event'],'reject');self.assertEqual(m.n,n);np.testing.assert_allclose(m.mean,before)
    @unittest.skipUnless('exp' in MODELS,'not this repository')
    def test_expert_immutable_and_dont_care(self):
        from hefs.models.efnc_exp import EFNCExp
        X,y,o,u=stream('exp',42,100,40);m=EFNCExp(3);rid=m.add_expert_rule([.8,.18,.5],[.13,.13,.3],[1,1,0],1,'AND');m.fit(X[:40],o[:40],u[:40]);r=m.priors[0];v=m.activation(np.array([.8,.18,0.]),r);self.assertAlmostEqual(v,1.);self.assertAlmostEqual(v,m.activation(np.array([.8,.18,1.]),r));before=[r.center.copy(),r.sigma.copy(),r.weights.copy()]
        for x,t,q in zip(X[40:],o[40:],u[40:]):m.learn_one(x,int(t),q)
        for a,b in zip(before,[r.center,r.sigma,r.weights]):np.testing.assert_array_equal(a,b)
        self.assertEqual(m.rls.v[m.rls.ids.index(rid)],1.);rid2=m.add_expert_rule([.2,.2,.5],[.1,.1,.2],[1,0,0],0,'OR');self.assertEqual(m.rls.v[m.rls.ids.index(rid2)],-1.)
    @unittest.skipUnless('exp' in MODELS,'not this repository')
    def test_exp_operators(self):
        from hefs.models.efnc_exp import EFNCExp
        m=EFNCExp(2);m.add_expert_rule([.3,.6],[.1,.1],[1,0],1,'OR');r=m.priors[0];self.assertAlmostEqual(m.activation(np.array([.3,0.]),r),1.);self.assertAlmostEqual(m.activation(np.array([.3,0.]),r),m.activation(np.array([.3,1.]),r))

if __name__=='__main__':unittest.main()
