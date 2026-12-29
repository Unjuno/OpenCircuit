import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,json,csv,sys,time
from pathlib import Path
from sklearn.feature_selection import f_classif,SelectKBest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from run import PATHS,setup,pred,correct
import run
def read(task,kind):
 return [dict(np.load(f,allow_pickle=False)) for f in sorted(Path('.').glob(f'{task}_{kind}_*.npz'))]
def features(d,mode):
 if mode=='output':return d['O']
 if mode=='internal':return d['I']
 if mode=='both':return np.concatenate([d['O'],d['I'][:,:,6:]],2)
 if mode=='shuffle':
  # independently permute samples for each candidate, keep metadata and output features intact
  r=np.random.default_rng(728)
  i=np.stack([a[r.permutation(len(a))] for a in d['I'][:,:,6:]])
  return np.concatenate([d['O'],i],2)
 raise ValueError(mode)
def fit(ds,mode):
 X=np.concatenate([a.reshape(-1,a.shape[-1]) for d in ds for a in [features(d,mode)]])
 ans=[]
 for key in ['R','H']:
  y=np.concatenate([d[key].ravel() for d in ds])
  # Select using teacher labels only. Keep same max feature budget across models.
  sel=SelectKBest(f_classif,k=min(64,X.shape[1])).fit(X,y)
  model=HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=2,random_state=10,early_stopping=False)
  model.fit(sel.transform(X),y)
  ans.append((sel,model))
 del X
 return ans
def predict(ds,mode,ms=None):
 ret=[]
 for d in ds:
  if mode.startswith('local'):
   idx=['local_output','local_internal','local_both'].index(mode);rr,hh=d['local'][idx]
  else:
   X=features(d,mode);shape=X.shape[:2];X=X.reshape(-1,X.shape[-1])
   rr,hh=[m.predict_proba(s.transform(X))[:,1].reshape(shape) for s,m in ms]
  ret.append((rr,hh))
 return ret
def metrics(d,rr,hh,task,mode,seed):
 ans=[]
 N=len(d['y']);baseline=correct(d['base'],d['y'])
 for key,s,mask in [('R',rr,~baseline),('H',hh,baseline)]:
  # evaluate on eligible contexts, and for both single/pair types
  for cat,qmask in [('all',np.ones(len(PATHS),bool)),('single',np.array([sum(k!=0 for k in p)==1 for p in PATHS])),('pair',np.array([sum(k!=0 for k in p)==2 for p in PATHS]))]:
   y=d[key][qmask][:,mask].ravel();p=s[qmask][:,mask].ravel()
   auc=roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan
   ap=average_precision_score(y,p) if y.any() else np.nan
   ans.append(dict(task=task,mode=mode,seed=seed,event=key,category=cat,n=len(y),positives=int(y.sum()),auc=float(auc),ap=float(ap),prevalence=float(y.mean()) if len(y) else np.nan))
 return ans
def choose(pred,d,cut,risk):
 r,h=pred;utility=r-h
 si=np.where(h<=risk,utility,-np.inf)
 q=si.argmax(0);j=np.arange(len(q));adopt=si[q,j]>cut
 return q,adopt
def tune(ds,ps,mode):
 # Grid fixed before target test. Optimize either zero observed damage or net improvement.
 grid=[(float(a),float(b)) for a in [0,.002,.005,.01,.02,.035,.05,.08,.12,.18,.25,.4,1.] for b in [.002,.005,.01,.02,.04,.08,.16,1.]]
 out={}
 for policy in ['zero','net']:
  cand=[]
  for cut,risk in grid:
   R=H=A=0
   for d,p in zip(ds,ps):
    q,a=choose(p,d,cut,risk);j=np.arange(len(q));R+=(d['R'][q,j]&a).sum();H+=(d['H'][q,j]&a).sum();A+=a.sum()
   if policy=='zero' and H:continue
   cand.append(((R-H,R,-H,-A),cut,risk,int(R),int(H),int(A)))
  # no intervention available, included as comparator
  cand.append(((0,0,0,0),1.,0.,0,0,0))
  k=max(cand)
  out[policy]=dict(cut=k[1],risk=k[2],validation_rescue=k[3],validation_harm=k[4],validation_adopt=k[5])
 return out
def eval_policy(d,p,config,task,mode,policy,seed):
 q,a=choose(p,d,config['cut'],config['risk']);j=np.arange(len(q))
 base=correct(d['base'],d['y']);ok=correct(d['native'],d['y']);best=ok[ok.sum(1).argmax()]
 actual=d['actual'][q,j]
 z=np.where(a[:,None],actual,d['base']);c=correct(z,d['y'])
 r=int((c&~base).sum());h=int((~c&base).sum())
 assert r-h==int(c.sum())-int(base.sum())
 return dict(task=task,mode=mode,policy=policy,seed=seed,n=len(base),correct=int(c.sum()),base=int(base.sum()),best=int(best.sum()),rescue=r,harm=h,adopt=int(a.sum()),wrong_all=int((~ok.any(0)).sum()),new=int((c&~ok.any(0)).sum()),right_all=int(ok.all(0).sum()),lost=int((~c&ok.all(0)).sum()),single=int((a&np.array([sum(k!=0 for k in PATHS[i])==1 for i in q])).sum()),changed=int((pred(z)!=pred(d['base'])).any(-1).sum()))
def baseline(d,task,seed):
 N=len(d['y']);p=(np.zeros((len(PATHS),N)),)*2
 return eval_policy(d,p,{'cut':1,'risk':0},task,'ensemble','fixed',seed)
def main(task):
 setup(task)
 tr=read(task,'train');va=read(task,'val');te=read(task,'test')
 assert (len(tr),len(va),len(te))==(8,4,10)
 seeds=list(range(1201,1211));rows=[baseline(d,task,s) for d,s in zip(te,seeds)];mrows=[];configs={}
 for mode in ['output','internal','both','shuffle','local_output','local_internal','local_both']:
  t=time.perf_counter();ms=fit(tr,mode) if not mode.startswith('local') else None
  v=predict(va,mode,ms);p=predict(te,mode,ms)
  c=tune(va,v,mode);configs[mode]=c
  for d,pr,s in zip(te,p,seeds):
   mrows.extend(metrics(d,*pr,task,mode,s))
   for policy,k in c.items():rows.append(eval_policy(d,pr,k,task,mode,policy,s))
  np.savez_compressed(task+'_'+mode+'_scores.npz',validation=np.stack([np.stack(x) for x in v]),test=np.stack([np.stack(x) for x in p]))
  print(task,mode,c,'seconds',round(time.perf_counter()-t,2),flush=True)
 for name,rr in [('policies',rows),('probes',mrows)]:
  with open(task+'_'+name+'.csv','w') as f:
   w=csv.DictWriter(f,fieldnames=rr[0].keys());w.writeheader();w.writerows(rr)
 json.dump(configs,open(task+'_thresholds.json','w'),indent=2)
if __name__=='__main__':main(sys.argv[1])
