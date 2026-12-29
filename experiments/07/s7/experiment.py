import phase3_auto_descriptor as p
import numpy as np,copy,hashlib,json,multiprocessing as mp
p.C=2;p.D=p.core.D=16;p.core.H=24
def digest(ms):
 return hashlib.sha256(b''.join(v.tobytes() for m in ms for v in p.flat(m))).hexdigest()
def run(seed):
 r=np.random.default_rng(seed)
 u=np.indices((16,)*4).reshape(4,-1).T
 d=u[:,0]+u[:,1]-u[:,2]-u[:,3]
 ids=np.stack([r.permutation(np.where(d*k>0)[0])[:5000] for k in [-1,1]],1).ravel()
 assert len(set(ids))==10000
 x=np.eye(16,dtype='f')[u[ids]];y=(d[ids]>0).astype(int)
 base=p.train(p.init(r),r,x[:8000],y[:8000],240,.003)
 ms=[base]
 for j in range(31):
  w=1.+5*(u[ids[:8000],j%4]//2==j//4)
  ms.append(p.train(copy.deepcopy(base),r,x[:8000],y[:8000],40,.0015,w/w.sum()))
 before=digest(ms)
 vx=x[8000:8256];vy=y[8000:8256];tx=x[8400:];ty=y[8400:]
 def score(m):return p.metrics(p.forward(vx,m)[0],vy)
 scores=list(map(score,ms));plans=[]
 for n in (2,4,8,16,32):
  ref=max(range(n),key=lambda i:(scores[i][0],-scores[i][1]))
  paths=[r.permutation(n).tolist() for _ in range(6)]
  paths=[(a* (32//n)) for a in paths]
  hs=[p.embed(vx,ms[ref]) for a in paths]
  for t in range(32):
   for i,a in enumerate(paths):
    for j in range(3):hs[i]=p.core.block(hs[i],ms[a[(3*t+j)%32]]['blocks'][j])
   if t+1 in (1,2,4,8,16,32):
    sc=[p.metrics(p.logits(h,ms[ref]),vy) for h in hs]
    k=max(range(6),key=lambda i:(sc[i][0],-sc[i][1]))
    plans.append((n,ref,3*(t+1),paths[k],sc[k]))
 print(seed,'planned',flush=True)
 native=np.array([p.forward(tx,m)[0].argmax(1)==ty for m in ms])
 pred=[];repeat=[];rows=[];cache={}
 for n,ref,L,path,sc in plans:
  h=p.embed(tx,ms[ref])
  for i in range(L):h=p.core.block(h,ms[path[i%32]]['blocks'][i%3])
  a=p.logits(h,ms[ref]).argmax(1)==ty
  if ref not in cache:
   h=p.embed(tx,ms[ref]);cache[ref]={}
   for i in range(96):
    h=p.core.block(h,ms[ref]['blocks'][i%3])
    if i+1 in (3,6,12,24,48,96):cache[ref][i+1]=p.logits(h,ms[ref]).argmax(1)==ty
  pred.append(a);repeat.append(cache[ref][L])
  rows.append(dict(n=n,ref=ref,L=L,path=path,val=sc))
 assert before==digest(ms)
 np.savez_compressed(str(seed),native=native,pred=pred,repeat=repeat,ids=ids,y=y)
 json.dump(dict(seed=seed,sha=before,plans=rows),open(str(seed)+'.json','w'))
 print(seed,'done',flush=True)
if __name__=='__main__':
 with mp.Pool(4) as pool:pool.map(run,range(701,709))
