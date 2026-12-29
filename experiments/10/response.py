"""Early block-response diagnostic: run ONLY the replacement block at native reference input.
Fit label-free downstream logit readout on original calibration trajectories.
No test downstream intervention output is used as a feature. Restrict to depth 0/1.
"""
from run import *
import run as r10
from scipy.special import softmax
EARLY=[i for i,q in enumerate(PATHS) if sum(k!=0 for k in q)==1 and q[2]==0]
assert len(EARLY)==6
def fit_readout(h,z,r):
 h=h.reshape(len(h),-1);mu=h.mean(0);s=np.maximum(h.std(0),.05)
 W=(r.normal(size=(h.shape[1],64))/np.sqrt(h.shape[1])).astype('f')
 def feat(t):
  t=(t.reshape(len(t),-1)-mu)/s
  return np.column_stack([t,np.tanh(t@W),np.ones(len(t),dtype='f')])
 v=feat(h);g=v.T@v+np.eye(v.shape[1],dtype='f')*5;coef=np.linalg.solve(g,v.T@z)
 return lambda t:feat(t)@coef
def bank2(item):
 task,seed,kind=item;setup(task);r=np.random.default_rng(seed)
 (xt,yt),(xc,yc),(xo,yo),(xv,yv),(xe,ye)=data(task)
 base=p.train(p.init(r),r,xt,yt,220 if task=='digits' else 260,.003)
 ms=[base]
 for i in range(3):
  b=(yt[:,0] if task=='digits' else yt[:,1])//4;w=np.where(b==i,3.,1.);w=w/w.sum()
  ms.append(p.train(copy.deepcopy(base),r,xt,yt,110,.0015,w))
 cal=[p.forward(xc,m)[0] for m in ms];ref=max(range(4),key=lambda i:(metric(cal[i],yc)[0],-metric(cal[i],yc)[1]))
 ms=[ms[ref]]+[m for i,m in enumerate(ms) if i!=ref];sha=fingerprint(ms)
 d=np.load(f'{task}_{kind}_{seed}.npz');assert str(d['sha'])==sha
 x,y={'train':(xo,yo),'val':(xv,yv),'test':(xe,ye)}[kind]
 c,cs,_=p.forward(xc,ms[0]);z,s,_=p.forward(x,ms[0]);assert np.allclose(z,d['native'][0])
 readers=[fit_readout(cs[j+1],c,r) for j in range(2)]
 features=[]
 for i in EARLY:
  q=PATHS[i];j=next(j for j,k in enumerate(q) if k);k=q[j]
  a=p.core.block(s[j],ms[k]['blocks'][j])
  # Intervention effect estimate; reads only candidate block output, no subsequent real layers.
  diff=readers[j](a)-readers[j](s[j+1]);est=z+diff
  pr=softmax(est.reshape(len(x),r10.K,10),axis=-1);sv=np.sort(pr,axis=-1)
  f=np.column_stack([diff,est,pr.reshape(len(x),-1),sv[:,:,-1],sv[:,:,-1]-sv[:,:,-2],rms(a-s[j+1]),cosine(a,s[j+1]),(pred(est)==pred(d['base'])).astype('f')])
  features.append(f)
 assert sha==fingerprint(ms)
 np.savez_compressed(f'response_{task}_{kind}_{seed}.npz',F=np.stack(features).astype('f'))
 print(task,kind,seed,'response',flush=True)
if __name__=='__main__':
 jobs=[(task,s,k) for task in ['digits','sum'] for k,ss in [('train',range(1001,1009)),('val',range(1101,1105)),('test',range(1201,1211))] for s in ss]
 with mp.Pool(4) as pool:pool.map(bank2,jobs)
