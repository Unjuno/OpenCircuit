import phase3_auto_descriptor as p
import numpy as np,copy,hashlib,json,multiprocessing as mp
p.C=2;p.D=p.core.D=16;p.core.H=24
def digest(ms):
 return hashlib.sha256(b''.join(v.tobytes() for m in ms for v in p.flat(m))).hexdigest()
def run(seed):
 r=np.random.default_rng(seed)
 u=np.indices((16,)*4).reshape(4,-1).T
 d=u[:,0]*u[:,1]-u[:,2]*u[:,3]
 ids=np.stack([r.permutation(np.where(d*k>0)[0])[:5000] for k in [-1,1]],1).ravel()
 assert len(set(ids))==10000
 x=np.eye(16,dtype='f')[u[ids]];y=(d[ids]>0).astype(int)
 base=p.train(p.init(r),r,x[:8000],y[:8000],90,.003)
 ms=[base]
 for j in range(31):
  w=1.+5*(u[ids[:8000],j%4]//2==j//4)
  ms.append(p.train(copy.deepcopy(base),r,x[:8000],y[:8000],12,.0015,w/w.sum()))
 before=digest(ms)
 from scipy.optimize import minimize
 from scipy.special import softmax
 import time
 fit=slice(8000,8256);valid=slice(8256,8400);test=slice(8400,None)
 plans=[];record=[];preds=[]
 def native(z):return np.stack([p.forward(z,m)[0] for m in ms])
 v=native(x[valid]);f=native(x[fit])
 def quality(z):
  a,b=p.metrics(z,y[valid]);return a,-b
 def serial(z,n,ref,alpha):
  h=p.embed(z,ms[ref])
  for i in [ref]+[j for j in range(n) if j!=ref]:
   for b in ms[i]['blocks']:
    g=p.core.block(h,b)
    h=g if alpha==1 else h+alpha*(g-h)
  return p.logits(h,ms[ref])
 for n in (2,4,8,16,32):
  ref=max(range(n),key=lambda i:quality(v[i]))
  grid=[.5/n,1/n,2/n,min(1,4/n),1.]
  alpha=max(sorted(set(grid)),key=lambda a:quality(serial(x[valid],n,ref,a)))
  def loss(q):
   w=softmax(q);z=np.einsum('i,ijk->jk',w,f[:n]);d=softmax(z,axis=1);idx=np.arange(len(z))
   l=-np.log(d[idx,y[fit]]).mean()+.0001*q@q
   d[idx,y[fit]]-=1;g=np.einsum('ijk,jk->i',f[:n],d)/len(z)
   return l,w*(g-w@g)+.0002*q
  opt=minimize(loss,np.zeros(n),jac=True,method='L-BFGS-B')
  plans.append((n,ref,alpha,softmax(opt.x),bool(opt.success)))
 tx=x[test];ty=y[test];z=native(tx);ok=z.argmax(2)==ty
 for n,ref,alpha,w,success in plans:
  best=int(ok[:n].sum(1).argmax());b=ok[best];wrong=~ok[:n].any(0);right=ok[:n].all(0)
  for name,l in [('serial',serial(tx,n,ref,1)),('auto',serial(tx,n,ref,alpha)),('parallel',z[:n].mean(0)),('learned',np.einsum('i,ijk->jk',w,z[:n]))]:
   pred=l.argmax(1);a=pred==ty;preds.append(pred)
   record.append([seed,n,name,ref,best,b.sum(),ok[ref].sum(),a.sum(),pred.sum(),(a&~b).sum(),(~a&b).sum(),wrong.sum(),(a&wrong).sum(),right.sum(),(~a&right).sum(),(a&~ok[:32].any(0)).sum(),(~a&ok.all(0)).sum()])
 assert before==digest(ms)
 np.savez_compressed(str(seed),pred=preds,native=z,ids=ids,y=y)
 json.dump([before,[(n,i,a,w.tolist(),s) for n,i,a,w,s in plans]],open(str(seed)+'.json','w'))
 print(seed,'done',flush=True)
 return record
if __name__=='__main__':
 import csv
 with mp.Pool(4) as pool:rows=pool.map(run,range(801,817))
 with open('counts.csv','w') as h:
  wr=csv.writer(h);wr.writerow('seed n method ref best best_hits ref_hits hits yes rescue harm wrong_all new right_all lost fixed_new fixed_lost'.split());wr.writerows(sum(rows,[]))
