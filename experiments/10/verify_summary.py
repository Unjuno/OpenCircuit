import numpy as np,json,csv
from pathlib import Path
from run import setup,correct,PATHS
import evaluate as e
res={}
for task in ['digits','sum']:
 setup(task)
 ds=[dict(np.load(f)) for f in sorted(Path('.').glob(task+'_test_*.npz'))]
 cfg=json.load(open(task+'_thresholds.json'));rows=list(csv.DictReader(open(task+'_policies.csv')))
 summary={'n':sum(len(d['y']) for d in ds),'sha_checks':len(ds),'policies':{},'oracles':{}}
 for k,mask in [('all',np.ones(len(PATHS),bool)),('single',np.array([sum(i!=0 for i in q)==1 for q in PATHS]))]:
  new=bad=0
  for d in ds:
   w=~correct(d['native'],d['y']).any(0);b=correct(d['base'],d['y']);c=correct(d['actual'][mask],d['y'])
   new+=int((c.any(0)&w&~b).sum());bad+=int((w&~b).sum())
  summary['oracles'][k]=dict(available=new,opportunities=bad)
 for m,c in cfg.items():
  scores=np.load(task+'_'+m+'_scores.npz')['test']
  for pol,conf in c.items():
   new=lost=single=paired=0;better=zero=0
   b_rows=[a for a in rows if a['mode']==m and a['policy']==pol]
   for d,pr,row in zip(ds,scores,b_rows):
    q,a=e.choose(pr,d,conf['cut'],conf['risk']);j=np.arange(len(q))
    z=np.where(a[:,None],d['actual'][q,j],d['base']);b=correct(d['base'],d['y']);ok=correct(d['native'],d['y']);c=correct(z,d['y']);w=~ok.any(0)
    assert int(c.sum())==int(row['correct'])
    new+=int((~b&c&w).sum());lost+=int((b&~c&w).sum())
    single+=int((~b&c&w&np.array([sum(k!=0 for k in PATHS[i])==1 for i in q])).sum());paired+=int((~b&c&w&np.array([sum(k!=0 for k in PATHS[i])==2 for i in q])).sum())
    zero+=int((b&~c).sum()==0 and (~b&c).any())
   summary['policies'][m+'_'+pol]=dict(new_exclusive=new,lost_old_rescues=lost,new_single=single,new_pair=paired,positive_and_zero_harm_seeds=zero)
 # descriptive paired bootstrap across bank seeds, conditional on fixed examples
 for pol in ('zero','net'):
  aa=[a for a in rows if a['mode']=='local_both' and a['policy']==pol]
  bb=[a for a in rows if a['mode']=='local_output' and a['policy']==pol]
  delta=np.array([(int(a['correct'])-int(b['correct']))/int(a['n'])*100 for a,b in zip(aa,bb)])
  r=np.random.default_rng(42);boot=delta[r.integers(10,size=(10000,10))].mean(1)
  summary['local_both_minus_output_'+pol]=dict(mean=float(delta.mean()),wins=int((delta>0).sum()),seed_bootstrap_ci=np.quantile(boot,[.025,.975]).tolist(),range=[float(delta.min()),float(delta.max())])
 res[task]=summary
print(json.dumps(res,indent=2));json.dump(res,open('verified_summary.json','w'),indent=2)
