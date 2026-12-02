"""Exact comparison with original user-supplied collection; no legacy code bundled."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, tempfile, zipfile
MODES={'gen':('EFNN-Gen','efnn_gen','EFNNGen'),'u':('EFNC-U','efnc_u','EFNCU'),'exp':('EFNC-Exp','efnc_exp','EFNCExp')}

def child(a):
    sys.path.insert(0,str(a.original))
    import numpy as np
    from demo import stream, variants
    import importlib
    from hefs import models, HITLSession, ExpertRule, FeedbackEvent
    _,mod,cls=MODES[a.mode]; old_cls=getattr(importlib.import_module(mod),cls); new_cls=getattr(models,cls)
    def canon(v):return json.dumps(v,sort_keys=True,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())
    def same(old,new):
        assert canon(old.snapshot())==canon(new.snapshot()), 'rule snapshot mismatch'
        assert old.rls.ids==new.rls.ids and old.events==new.events and old.t==new.t and old.fixed==new.fixed
        np.testing.assert_array_equal(old.rls.v,new.rls.v);np.testing.assert_array_equal(old.rls.P,new.rls.P);np.testing.assert_array_equal(old.sep.w,new.sep.w)
    rows=[]
    for seed in a.seeds:
        X,y,observed,u=stream(a.mode,seed,a.n,a.warmup)
        for variant,opts in variants(a.mode):
            options=opts.copy(); clean=options.pop('clean',False); expert=options.pop('expert',False)
            obs=y.copy() if clean else observed.copy(); unc=np.zeros(len(y)) if clean else u.copy()
            old=old_cls(3,seed=seed,**options); s=HITLSession(new_cls(3,seed=seed,**options))
            if expert:
                args=([.80,.18,.5],[.13,.13,.3],[1,1,0],1,'AND');old.add_expert_rule(*args);s.add_expert_rule(ExpertRule(*args,source='simulated'))
            if a.mode=='gen':old.fit(X[:a.warmup],obs[:a.warmup])
            else:old.fit(X[:a.warmup],obs[:a.warmup],unc[:a.warmup])
            s.fit(X[:a.warmup],obs[:a.warmup],unc[:a.warmup]);same(old,s.model)
            for i in range(a.warmup,a.n):
                x=X[i];p=s.predict(x);assert p.label==old.predict_one(x);assert p.score==old.score(x);assert canon(s.explanation())==canon(old.explain(x))
                out=old.learn_one(x,int(obs[i])) if a.mode=='gen' else old.learn_one(x,int(obs[i]),float(unc[i]))
                row=s.update(FeedbackEvent(p.observation_id,int(obs[i]),float(unc[i]),source='simulated'))
                assert canon(row['result'])==canon(out);same(old,s.model)
            rows.append(dict(model=a.mode,variant=variant,seed=seed,bootstrap=a.warmup,predictions=a.n-a.warmup,post_update_states=a.n-a.warmup,max_abs_score_error=0.,exact_match=True));print('PASS',a.mode,seed,variant,flush=True)
    a.out.write_text(json.dumps(rows,indent=2),encoding='utf-8')

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--n',type=int,default=300);p.add_argument('--warmup',type=int,default=80);p.add_argument('--seeds',type=int,nargs='+',default=[42,0,1]);p.add_argument('--original',type=Path);p.add_argument('--mode',choices=MODES);a=p.parse_args()
    if a.mode:child(a);return
    if a.archive is None:p.error('--archive is required')
    if not 20<=a.warmup<a.n:p.error('require 20 <= warmup < n')
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        with zipfile.ZipFile(a.archive) as z:
            for mode,(name,mod,_) in MODES.items():
                target=root/name;target.mkdir()
                for file in ('core.py','partitioning.py','specificity.py','weighted_soda.py','demo.py',mod+'.py'):
                    matches=[q for q in z.namelist() if q.endswith('/'+name+'/'+file)]
                    if len(matches)!=1:raise RuntimeError('unexpected original archive layout: '+name+'/'+file)
                    (target/file).write_bytes(z.read(matches[0]))
        for mode,(name,_,_) in MODES.items():
            result=root/(mode+'.json')
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--original',str(root/name),'--mode',mode,'--out',str(result),'--n',str(a.n),'--warmup',str(a.warmup),'--seeds',*map(str,a.seeds)],env=env,check=True)
            rows.extend(json.loads(result.read_text()))
    report=dict(source_archive_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),python=sys.version,scenarios=len(rows),predictions=sum(r['predictions'] for r in rows),post_update_states=sum(r['post_update_states'] for r in rows),initial_states=len(rows),max_abs_score_error=0.,rows=rows)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2),encoding='utf-8');print('PASS:',report['scenarios'],'paired runs,',report['predictions'],'exact prediction/score and state comparisons')
if __name__=='__main__':main()
