"""Phase 10: label-free frozen native-state descriptors and causal intervention probes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np, copy, time, hashlib, json, itertools, multiprocessing as mp, argparse
import phase3_auto_descriptor as p
from scipy.special import softmax
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score,brier_score_loss
from scipy.stats import binomtest
PATHS=[q for q in itertools.product(range(4),repeat=3) if 1<=sum(k!=0 for k in q)<=2 and len(set(k for k in q if k))==1]
# Nine single replacements, nine two-layer replacements from the same donor.
assert len(PATHS)==18
def setup(task):
 global K
 K=1 if task=='digits' else 2
 p.C=10*K;p.D=p.core.D=32;p.core.H=48
 p.grad=grad
def grad(x,y,m):
 l,s,c=p.forward(x,m,True);pr=softmax(l.reshape(len(x),K,10),axis=2)
 pr[np.arange(len(x))[:,None],np.arange(K),y]-=1
 pr=pr.reshape(len(x),-1)/len(x)
 g=np.zeros_like(s[-1]);g[:,0]=pr@m['head'].T
 gs=dict(head=s[-1][:,0].T@pr,bias=pr.sum(0),blocks=[])
 for b,cc in zip(m['blocks'][::-1],c[::-1]):
  g,gg=p.core.backward(g,b,cc);gs['blocks'].append(gg)
 gs['blocks'].reverse();gs['emb']=p.core.matgrad(x,g[:,1:]);gs['pos']=g.sum(0)
 return gs
def data(task):
 if task=='digits':
  return [(x,y[:,None]) for x,y in p.splits(2027,.30)]
 r=np.random.default_rng(2027);ids=r.permutation(16**4)[:14000]
 v=np.stack(np.unravel_index(ids,(16,)*4),1);a=v.sum(1)
 x=np.eye(16,dtype='f')[v];y=np.stack([a//10,a%10],1)
 return [(x[s:e],y[s:e]) for s,e in [(0,11000),(11000,11750),(11750,12500),(12500,13250),(13250,14000)]]
def pred(z):return z.reshape(*z.shape[:-1],K,10).argmax(-1)
def correct(z,y):return (pred(z)==y).all(-1)
def metric(z,y):
 pr=softmax(z.reshape(len(z),K,10),axis=-1)
 return (correct(z,y).mean(),-np.log(np.maximum(pr[np.arange(len(z))[:,None],np.arange(K),y],1e-12)).mean())
def fingerprint(ms):
 return hashlib.sha256(b''.join(v.tobytes() for m in ms for v in p.flat(m))).hexdigest()
def rms(a):return np.sqrt(np.mean(a*a,axis=tuple(range(1,a.ndim)))+1e-9)
def stat(a):
 v=a.reshape(len(a),-1)
 return np.stack([rms(v),np.mean(abs(v),1),np.max(abs(v),1),np.mean(v,1),np.std(v,1)],1)
def cosine(a,b):
 a=a.reshape(len(a),-1);b=b.reshape(len(b),-1)
 return (a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-8)
def native(ms,x):
 return [p.forward(x,m,True) for m in ms]
def get_blocks(v,j):
 h=v[1][j];r=v[1][j+1]-h;c=v[2][j]
 # native attention output and FF activations, both before any insertion
 return [h,r,c[6],c[9],c[10]]
def make_basis(cal):
 fit={}
 for i,v in enumerate(cal):
  for j in range(3):
   for k,a in enumerate(get_blocks(v,j)):
    a=a.reshape(len(a),-1);m=a.mean(0);scale=np.maximum(a.std(0),.01)
    z=(a-m)/scale
    pc=PCA(8,svd_solver='full').fit(z)
    fit[i,j,k]=(m,scale,pc)
 return fit
def desc(a,basis):
 m,s,pc=basis;z=(a.reshape(len(a),-1)-m)/s
 proj=pc.transform(z);norm=proj/(np.sqrt(pc.explained_variance_)+1e-6)
 # signed PCA coordinates only used by local probes; transferable features invariant to PCA sign
 return np.column_stack([stat(a),stat(z),abs(norm),rms(z-pc.inverse_transform(proj))]),norm
def extract(ms,x,y,bs):
 v=native(ms,x);z=np.stack([a[0] for a in v]);base=z.mean(0);ref=z[0];ok=correct(z,y);b=correct(base,y)
 N=len(x);P=len(PATHS)
 # probabilities from native outputs only. Full class distributions retained.
 pr=softmax(z.reshape(4,N,K,10),axis=-1)
 bp=softmax(base.reshape(N,K,10),axis=-1)
 def logfeat(a):
  sv=np.sort(a,axis=-1)
  return np.column_stack([a.reshape(N,-1),sv[:,:,-1],sv[:,:,-1]-sv[:,:,-2],-(a*np.log(a+1e-12)).sum(-1)])
 shared=np.column_stack([logfeat(bp),logfeat(pr[0]),np.mean(pr,0).reshape(N,-1),np.std(pr,0).reshape(N,-1)])
 hs={};raw={}
 for i in range(4):
  for j in range(3):
   arr=get_blocks(v[i],j);refarr=get_blocks(v[0],j);d=[];loc=[]
   for k,(a,aa) in enumerate(zip(arr,refarr)):
    f,r=desc(a,bs[i,j,k]);ff,rr=desc(aa,bs[0,j,k])
    d.append(np.column_stack([f,ff,rms(a-aa),cosine(a,aa)]));loc.append(np.column_stack([r,rr]))
   hs[i,j]=np.column_stack(d);raw[i,j]=np.column_stack(loc)
 fs=[];ins=[];locs=[];outs=[]
 h0=p.embed(x,ms[0]);first={i:p.core.block(h0,ms[i]['blocks'][0]) for i in range(4)}
 second={(i,j):p.core.block(first[i],ms[j]['blocks'][1]) for i,j in set(q[:2] for q in PATHS)}
 for q in PATHS:
  i=next(k for k in q if k);mask=np.array(q)!=0
  idfeat=np.tile(np.r_[mask, i==1,i==2,i==3],(N,1))
  fs.append(np.column_stack([idfeat,shared,logfeat(pr[i]),(pred(z[i])==pred(base)).astype(float)]))
  # block-specific state descriptors prior to intervention. Zeros mark layers not intervened.
  ins.append(np.column_stack([idfeat,*[hs[k,j] if k else np.zeros_like(hs[0,j]) for j,k in enumerate(q)]]))
  locs.append(np.column_stack([raw[k,j] if k else np.zeros_like(raw[0,j]) for j,k in enumerate(q)]))
  outs.append(p.logits(p.core.block(second[q[:2]],ms[q[2]]['blocks'][2]),ms[0]))
 out=np.stack(outs);c=correct(out,y); R=c&~b; H=~c&b
 return dict(O=np.stack(fs).astype('f'),I=np.stack(ins).astype('f'),L=np.stack(locs).astype('f'),R=R,H=H,base=base,native=z,actual=out,y=y)
def bank(item):
 task,seed,kind=item;setup(task)
 t=time.perf_counter();r=np.random.default_rng(seed)
 (xt,yt),(xc,yc),(xo,yo),(xv,yv),(xe,ye)=data(task)
 steps=220 if task=='digits' else 260
 base=p.train(p.init(r),r,xt,yt,steps,.003)
 ms=[base]
 # Same topology, no imposed feature semantics. Specialists differ in sampling.
 for i in range(3):
  bucket=(yt[:,0] if task=='digits' else yt[:,1])//4
  w=np.where(bucket==i,3.,1.);w=w/w.sum()
  ms.append(p.train(copy.deepcopy(base),r,xt,yt,110,.0015,w))
 ref=max(range(4),key=lambda i:(metric(p.forward(xc,ms[i])[0],yc)[0],-metric(p.forward(xc,ms[i])[0],yc)[1]))
 ms=[ms[ref]]+[m for i,m in enumerate(ms) if i!=ref];sha=fingerprint(ms)
 bs=make_basis(native(ms,xc))
 # Local probe training only on calibration examples, separate from global training and test.
 cal=extract(ms,xc,yc,bs)
 use={'train':(xo,yo),'val':(xv,yv),'test':(xe,ye)}[kind]
 d=extract(ms,*use,bs)
 local=[]
 for key in ('O','L','OL'):
  def f(a):
   v=a['O'] if key=='O' else np.concatenate([a['I'][:,:,:6],a['L']],2) if key=='L' else np.concatenate([a['O'],a['L']],2)
   return v.reshape(-1,v.shape[-1])
  xx=f(cal);zz=f(d);pout=[]
  for ev in ('R','H'):
   y=cal[ev].ravel().astype(int)
   if len(np.unique(y))==1:prob=np.full(len(zz),y.mean())
   else:
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.02,max_iter=250))
    m.fit(xx,y);prob=m.predict_proba(zz)[:,1]
   pout.append(prob.reshape(d[ev].shape))
  local.append(pout)
 d['local']=np.array(local,dtype='f');d.pop('L')
 assert fingerprint(ms)==sha
 d['sha']=np.array(sha);d['seconds']=np.array(time.perf_counter()-t)
 np.savez_compressed(f'{task}_{kind}_{seed}.npz',**d)
 print(task,kind,seed,'native',np.round(correct(d['native'],d['y']).mean(1),3),'base',round(correct(d['base'],d['y']).mean(),3),'R/H',d['R'].sum(),d['H'].sum(),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--tasks',nargs='+',default=['digits','sum']);a.add_argument('--workers',type=int,default=4);a=a.parse_args()
 jobs=[(task,s,k) for task in a.tasks for k,ss in [('train',range(1001,1009)),('val',range(1101,1105)),('test',range(1201,1211))] for s in ss]
 with mp.Pool(a.workers) as pool:pool.map(bank,jobs)
