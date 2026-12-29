"""Frozen layer composition with signed task utility. NumPy CPU, no ML framework."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import copy, time, itertools, csv, json, argparse
from scipy.stats import spearmanr
D=40; H=64; L=3; V=17; T=4; M=3
PART=np.random.default_rng(923).permutation(M*V**3)%10
def softmax(x):
    a=np.exp(x-x.max(axis=-1,keepdims=True)); return a/a.sum(axis=-1,keepdims=True)
def norm(x):
    r=np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-5); return x/r,r
def normback(d,y,r): return (d-y*np.mean(d*y,axis=-1,keepdims=True))/r
def matgrad(x,d): return x.reshape(-1,x.shape[-1]).T@d.reshape(-1,d.shape[-1])
def init(rng):
    def w(a,b):return (rng.normal(size=(a,b))*np.sqrt(1/a)*.5).astype('float32')
    return [{k:w(a,b) for k,a,b in [('q',D,D),('k',D,D),('v',D,D),('o',D,D),('u',D,H),('d',H,D)]} for _ in range(L)]
def block(x,p,cache=False):
    z,r=norm(x); q=z@p['q']; k=z@p['k']; v=z@p['v']
    a=softmax(q@k.swapaxes(-1,-2)/np.sqrt(D).astype('float32')); av=a@v
    y=x+av@p['o']; n,s=norm(y); u=n@p['u']; f=np.maximum(u,0)
    out=y+f@p['d']
    return (out,(z,r,q,k,v,a,av,n,s,u,f)) if cache else out
def backward(g,p,c):
    z,r,q,k,v,a,av,n,s,u,f=c
    gf=g@p['d'].T*(u>0)
    gd=matgrad(f,g); gu=matgrad(n,gf)
    gy=g+normback(gf@p['u'].T,n,s)
    go=matgrad(av,gy); gav=gy@p['o'].T
    ga=gav@v.swapaxes(-1,-2); gv=a.swapaxes(-1,-2)@gav
    gs=a*(ga-(ga*a).sum(-1,keepdims=True))/np.sqrt(D).astype('float32')
    gq=gs@k; gk=gs.swapaxes(-1,-2)@q
    gz=gq@p['q'].T+gk@p['k'].T+gv@p['v'].T
    return gy+normback(gz,z,r),dict(q=matgrad(z,gq),k=matgrad(z,gk),v=matgrad(z,gv),o=go,u=gu,d=gd)
def make_data(rng,n,probs=None,split='train'):
    split_ids={'train':np.arange(6),'cal':[6],'val':[7],'test':[8,9]}[split]
    ids=np.flatnonzero(np.isin(PART,split_ids))
    if split=='train':
        w=None if probs is None else np.asarray(probs)[ids//V**3]; w=None if w is None else w/w.sum()
        ids=rng.choice(ids,n,replace=True,p=w)
    else: ids=rng.choice(ids,min(n,len(ids)),replace=False)
    task=ids//V**3; idx=ids%V**3
    vals=np.stack([idx//V**2,idx//V%V,idx%V],axis=1)
    a=vals[np.arange(len(ids)),task]; b=vals[np.arange(len(ids)),(task+1)%3]
    y=np.where(task==0,a+b,np.where(task==1,a*b,a-b))%V
    x=np.zeros((len(ids),T,D),np.float32); x[np.arange(len(ids)),0,V+task]=1
    x[np.arange(len(ids))[:,None],np.arange(1,T),vals]=1
    x[:,np.arange(T),V+M+np.arange(T)]=1
    return x,y,task
def logits(h):return 3*h[:,0,:V]
def forward(x,ps,cache=False):
    states=[x]; caches=[]
    for p in ps:
        if cache:
            x,c=block(x,p,True); caches.append(c)
        else: x=block(x,p)
        states.append(x)
    return logits(x),states,caches
def eval_(data,ps):
    x,y,t=data; l,_,_=forward(x,ps); p=softmax(l)
    return float((l.argmax(-1)==y).mean()),float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-30)).mean()),[float((l.argmax(-1)[t==i]==y[t==i]).mean()) for i in range(M)]
def grad(x,y,ps):
    l,s,c=forward(x,ps,True); p=softmax(l); g=np.zeros_like(s[-1]); p[np.arange(len(y)),y]-=1
    g[:,0,:V]=3*p/len(y); grads=[]; gs=[g]
    for w,k in zip(ps[::-1],c[::-1]):
        g,d=backward(g,w,k); grads.append(d); gs.append(g)
    return grads[::-1],s,gs[::-1]
def train(ps,rng,steps,probs,rate=.003,only=None):
    ms=[{k:np.zeros_like(v) for k,v in p.items()} for p in ps]; vs=copy.deepcopy(ms)
    for i in range(1,steps+1):
        x,y,_=make_data(rng,64,probs); grads,_,_=grad(x,y,ps)
        for ix,(p,m,v,g) in enumerate(zip(ps,ms,vs,grads)):
            if only is not None and ix!=only: continue
            for k in p:
                m[k]=.9*m[k]+.1*g[k]; v[k]=.999*v[k]+.001*g[k]**2
                p[k]-=rate*(m[k]/(1-.9**i))/(np.sqrt(v[k]/(1-.999**i))+1e-8)
    return ps
def run(seed,base_steps,donor_steps,controlled=False,balanced=False):
    rng=np.random.default_rng(seed); clock=time.perf_counter()
    anchor=train(init(rng),rng,base_steps,None)
    donors=[]
    for i in range(M):
        probs=np.full(M,.15 if balanced else .025);probs[i]=.7 if balanced else .95
        donors.append(train(copy.deepcopy(anchor),rng,donor_steps,probs,rate=.001 if balanced else .003,only=i if controlled else None))
    # Frozen anchor + donor layers, native pre-computation only. Independent samples.
    cal=make_data(rng,768,split="cal"); val=make_data(rng,768,split="val"); test=make_data(rng,2048,split="test")
    x,y,t=cal
    param_grads,a_states,gs=grad(x,y,anchor)
    native=[forward(x,ps)[1] for ps in donors]
    pool=[p for model in donors for p in model]
    # For every target depth j and native donor layer k, signed expected first-order target loss
    # reduction vs anchor update. No candidate composed-model forward in this stage.
    param_util=np.zeros((L,M*L)); utility=np.zeros((L,M*L)); domain_util=np.zeros((L,M*L,M))
    for j in range(L):
        for k in range(M*L):
            i,depth=divmod(k,L)
            param_util[j,k]=-sum(float((param_grads[j][key]*(pool[k][key]-anchor[j][key])).sum()) for key in anchor[j])
            update=native[i][depth+1]-native[i][depth]
            anchor_update=a_states[j+1]-a_states[j]
            per=-(gs[j+1]*(update-anchor_update)).sum(axis=(1,2))*len(y)
            utility[j,k]=per.mean()
            for domain in range(M): domain_util[j,k,domain]=per[t==domain].mean()
    paths=[p for p in itertools.product(range(M*L),repeat=L) if len({k//L for k in p})>=2 and (not controlled or len({k//L for k in p if k//L==k%L})>=2)]
    def score(path):return sum(utility[j,k] for j,k in enumerate(path))
    contrib=[logits(native[i][d+1]-native[i][d]) for i,d in itertools.product(range(M),range(L))]
    def additive(path):
        pred=logits(x)+sum(contrib[k] for k in path)
        prob=softmax(pred)
        return float(-np.log(np.maximum(prob[np.arange(len(y)),y],1e-30)).mean())
    add_scores={p:-additive(p) for p in paths}
    ranked=sorted(paths,key=score,reverse=True)
    same=[p for p in ranked if all(k%L==j for j,k in enumerate(p))]
    base_eval=eval_(test,anchor); orig=[eval_(test,p) for p in donors]
    joint=train(copy.deepcopy(anchor),rng,donor_steps,None)
    joint_eval=eval_(test,joint)
    best=max([a[0] for a in orig]+[base_eval[0]])
    print('seed',seed,'base',base_eval,'donors',orig,'joint',joint_eval,flush=True)
    # Select static top1, and top8 using validation only; compare random 8 selection.
    def check(path,d): return eval_(d,[pool[k] for k in path])
    records=[]
    for name,candidates in [('any',ranked),('same_depth',same)]:
        top=candidates[:8]; random=[candidates[i] for i in rng.choice(len(candidates),min(8,len(candidates)),replace=False)]
        top_pick=max(top,key=lambda p:(check(p,val)[0],-check(p,val)[1]))
        rnd_pick=max(random,key=lambda p:(check(p,val)[0],-check(p,val)[1]))
        pranked=sorted(candidates,key=lambda p:sum(param_util[j,k] for j,k in enumerate(p)),reverse=True)
        ptop=pranked[:8]; ppick=max(ptop,key=lambda p:(check(p,val)[0],-check(p,val)[1]))
        aranked=sorted(candidates,key=lambda p:add_scores[p],reverse=True)
        atop=aranked[:8]; apick=max(atop,key=lambda p:(check(p,val)[0],-check(p,val)[1]))
        for method,path in [('additive_top1',atop[0]),('additive_top8',apick),('pre_score_top1',top[0]),('pre_score_top8',top_pick),('param_top1',ptop[0]),('param_top8',ppick),('random8',rnd_pick)]:
            a,loss,domain=check(path,test)
            records.append(dict(seed=seed,scope=name,method=method,path=list(path),acc=a,loss=loss,domain=domain,gain=a-best))
        # Exhaustive evaluation on validation, NOT used to fit utility or select top1.
        vals=[check(p,val) for p in candidates]
        oracle=candidates[max(range(len(vals)),key=lambda i:(vals[i][0],-vals[i][1]))]
        a,loss,domain=check(oracle,test); records.append(dict(seed=seed,scope=name,method='exhaustive_val',path=list(oracle),acc=a,loss=loss,domain=domain,gain=a-best))
        rho=float(spearmanr([score(p) for p in candidates],[-q[1] for q in vals]).statistic)
        arho=float(spearmanr([add_scores[p] for p in candidates],[-q[1] for q in vals]).statistic)
        print(name,'rho',rho,'add_rho',arho,'records',records[-8:],flush=True)
        for p,q in zip(candidates,vals):
            yield dict(kind='candidate',seed=seed,scope=name,path=list(p),score=float(score(p)),add_score=add_scores[p],val_acc=q[0],val_loss=q[1])
        yield dict(kind='summary',seed=seed,scope=name,rho=rho,add_rho=arho,baseline=base_eval,donors=orig,joint=joint_eval,results=records[-8:],seconds=time.perf_counter()-clock)
    yield dict(kind='descriptor',seed=seed,utility=utility.tolist(),domain_utility=domain_util.tolist(),param_utility=param_util.tolist())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--base-steps',type=int,default=60);p.add_argument('--donor-steps',type=int,default=300);p.add_argument('--controlled',action='store_true');p.add_argument('--balanced',action='store_true');p.add_argument('--output',default='phase2_results.jsonl');args=p.parse_args()
    with open(args.output,'w') as f:
        for seed in args.seeds:
            for row in run(seed,args.base_steps,args.donor_steps,args.controlled,args.balanced): f.write(json.dumps(row)+'\n');f.flush()
