from run import *
from scipy.special import softmax
def internal(ms,n,ref,x,q,y=None):
 h=p.embed(x,ms[ref]);mem=[];weights=softmax(q,axis=1).astype('f')
 for j in range(3):
  blocks=[m['blocks'][j] for m in ms[:n]]
  if y is None:out=np.stack([p.core.block(h,b) for b in blocks])
  else:
   outs,caches=zip(*(p.core.block(h,b,True) for b in blocks));out=np.stack(outs);mem.append((out,caches,blocks))
  h=np.einsum('k,kbtd->btd',weights[j],out)
 l=p.logits(h,ms[ref])
 if y is None:return l
 z=softmax(l,axis=1);z[np.arange(len(x)),y]-=1
 g=np.zeros_like(h);g[:,0]=(z@ms[ref]['head'].T)/len(x);grad=np.zeros_like(q)
 for j in [2,1,0]:
  out,caches,blocks=mem[j];w=weights[j];d=np.einsum('kbtd,btd->k',out,g);grad[j]=w*(d-w@d)
  if j:g=sum(p.core.backward(g*w[i],b,caches[i])[0] for i,b in enumerate(blocks))
 return grad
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
 old,plans=json.load(open(str(seed)+'.json'));assert old==before
 saved=np.load(str(seed)+'.npz');assert np.array_equal(ids,saved['ids'])
 qs=[]
 for n,ref,*_ in plans:
  q=np.zeros((3,n));m=0;v=0
  for t in range(1,17):
   idx=r.choice(256,32,replace=False)+8000
   g=internal(ms,n,ref,x[idx],q,y[idx]);m=.9*m+.1*g;v=.999*v+.001*g*g
   q-=.08*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
  qs.append(q)
 tx=x[8400:];ty=y[8400:];ok=saved['native'].argmax(2)==ty;record=[];preds=[]
 for (n,ref,*_),q in zip(plans,qs):
  best=int(ok[:n].sum(1).argmax());b=ok[best];wrong=~ok[:n].any(0);right=ok[:n].all(0)
  for name,l in [('hidden',internal(ms,n,ref,tx,np.zeros_like(q))),('gates',internal(ms,n,ref,tx,q))]:
   pred=l.argmax(1);a=pred==ty;preds.append(pred)
   record.append([seed,n,name,ref,best,b.sum(),ok[ref].sum(),a.sum(),pred.sum(),(a&~b).sum(),(~a&b).sum(),wrong.sum(),(a&wrong).sum(),right.sum(),(~a&right).sum(),(a&~ok[:32].any(0)).sum(),(~a&ok.all(0)).sum()])
 assert before==digest(ms)
 np.savez_compressed('hidden'+str(seed),pred=preds,**{str(q.shape[1]):q for q in qs})
 print(seed,flush=True)
 return record
if __name__=='__main__':
 import csv
 with mp.Pool(4) as pool:rows=pool.map(run,range(801,817))
 with open('combined.csv','w') as h:
  h.write(open('counts.csv').read());csv.writer(h).writerows(sum(rows,[]))
