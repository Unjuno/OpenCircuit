import evaluate as e
from response import EARLY
import numpy as np, json,csv,time
from pathlib import Path
e.PATHS=[e.PATHS[i] for i in EARLY]
def read(task,kind):
 out=[]
 for f in sorted(Path('.').glob(f'{task}_{kind}_*.npz')):
  d=dict(np.load(f));o=np.load('response_'+f.name)['F']
  d={k:v[EARLY] if k in ['O','I','R','H','actual'] else v for k,v in d.items()}
  d['F']=o;out.append(d)
 return out
def main(task):
 e.setup(task);tr,va,te=[read(task,k) for k in ['train','val','test']];assert (len(tr),len(va),len(te))==(8,4,10)
 rows=[];mrows=[];configs={}
 for name in ['early_output','early_native','early_response']:
  mode='output' if name=='early_output' else 'both'
  for d in tr+va+te:
   if name=='early_response':d['I']=np.concatenate([d['I'][:,:,:6],d['F']],2)
  t=time.perf_counter();ms=e.fit(tr,mode);v=e.predict(va,mode,ms);p=e.predict(te,mode,ms);c=e.tune(va,v,name);configs[name]=c
  for s,d,pr in zip(range(1201,1211),te,p):
   mrows.extend(e.metrics(d,*pr,task,name,s))
   for k,config in c.items():rows.append(e.eval_policy(d,pr,config,task,name,k,s))
  np.savez_compressed(task+'_'+name+'_scores.npz',validation=np.stack([np.stack(x) for x in v]),test=np.stack([np.stack(x) for x in p]))
  print(task,name,c,'seconds',round(time.perf_counter()-t,2),flush=True)
 for name,rr in [('policies',rows),('probes',mrows)]:
  with open(task+'_early_'+name+'.csv','w') as f:
   w=csv.DictWriter(f,fieldnames=rr[0].keys());w.writeheader();w.writerows(rr)
 json.dump(configs,open(task+'_early_thresholds.json','w'),indent=2)
if __name__=='__main__':
 for task in ['digits','sum']:main(task)
