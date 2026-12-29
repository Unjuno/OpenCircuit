import phase3_auto_descriptor as p
import numpy as np,copy,hashlib,json,multiprocessing as mp
p.C=2;p.D=p.core.D=16;p.core.H=24
def digest(ms):
 return hashlib.sha256(b''.join(v.tobytes() for m in ms for v in p.flat(m))).hexdigest()
from scipy.special import softmax
import csv
def paths(ms,x):
 z=[p.forward(x,m) for m in ms];base=np.mean([v[0] for v in z],0)
 out={'mean':base}
 def read(h):return np.mean([p.logits(h,m) for m in ms],0)
 for name in ['uniform']:
  h=np.mean([v[1][0] for v in z],0)
  for j in range(3):
   a,b=[p.core.block(h,m['blocks'][j]) for m in ms]
   if name=='uniform':h=(a+b)/2
   if name=='gate':
    # input-dependent token-wise routing by residual magnitude
    w=softmax(np.stack([np.linalg.norm(v-h,axis=-1) for v in [a,b]])*2,axis=0)
    h=w[0,:,:,None]*a+w[1,:,:,None]*b
   if name=='cross':
    def att(q,k,m):
     u=p.core.norm(q)[0];v=p.core.norm(k)[0];c=m['blocks'][j]
     return (softmax((u@c['q'])@(v@c['k']).swapaxes(1,2)/4,axis=-1)@(v@c['v']))@c['o']
    h=(a+b)/2+.25*(att(a,b,ms[0])+att(b,a,ms[1]))
   if name=='delta':h=a+1.5*(b-a)
   if name=='hybrid':
    h=(p.core.block(a,ms[1]['blocks'][j])+p.core.block(b,ms[0]['blocks'][j]))/2
  out[name]=read(h)
 return np.stack([v[0] for v in z]),out
def run(seed):
 r=np.random.default_rng(seed);u=np.indices((16,)*4).reshape(4,-1).T
 d=u[:,0]*u[:,1]-u[:,2]*u[:,3]
 ids=np.stack([r.permutation(np.where(d*k>0)[0])[:7000] for k in [-1,1]],1).ravel()
 assert len(set(ids))==14000
 x=np.eye(16,dtype='f')[u[ids]];y=(d[ids]>0).astype(int)
 base=p.train(p.init(r),r,x[:8000],y[:8000],90,.003)
 w=1.+5*(u[ids[:8000],0]//2==0)
 ms=[base,p.train(copy.deepcopy(base),r,x[:8000],y[:8000],12,.0015,w/w.sum())]
 before=digest(ms)
 def decisions(a,o,k,t):
  m=o['mean'];return np.where(abs(m[:,1]-m[:,0])<=t,o[k].argmax(1),m.argmax(1))
 v,vo=paths(ms,x[8000:10000]);vy=y[8000:10000];vc=v.argmax(2)==vy
 def score(k,t):
  c=decisions(v,vo,k,t)==vy
  return int((c&~vc.any(0)).sum())-int((~c&vc.all(0)).sum()),c.sum(),-t
 ts={k:max([.05,.1,.2,.4,.8,1.6,3.2,1e6],key=lambda t:score(k,t)) for k in vo}
 a,o=paths(ms,x[10000:]);ty=y[10000:];c=a.argmax(2)==ty;bad=~c.any(0);good=c.all(0);best=c[c.sum(1).argmax()]
 rows=[];preds=[]
 for k in vo:
  for mode,t in [('raw',1e6),('guard',ts[k])]:
   pred=decisions(a,o,k,t);preds.append(pred);h=pred==ty;new=(h&bad).sum();lost=(~h&good).sum()
   # shuffle changes within unanimous answers, stratified by native margin deciles
   margin=abs(o['mean'][:,1]-o['mean'][:,0]);ex=0
   for group in np.array_split(np.flatnonzero(bad|good)[np.argsort(margin[bad|good])],10):
    ex+=bad[group].mean()*np.sum((pred!=a[0].argmax(1))[group])
   rows.append([seed,k,mode,t,h.sum(),best.sum(),bad.sum(),new,good.sum(),lost,ex,(h&~best).sum(),(~h&best).sum(),pred.sum()])
 assert before==digest(ms)
 np.savez_compressed('uniform'+str(seed),ids=ids,y=y,native=a,pred=preds,sha=before,**o)
 print(seed,flush=True);return rows
if __name__=='__main__':
 with mp.Pool(4) as pool:rows=pool.map(run,range(901,917))
 with open('control.csv','w') as h:
  wr=csv.writer(h);wr.writerow('seed method mode threshold hits best wrong new right lost expected rescue harm yes'.split());wr.writerows(sum(rows,[]))
