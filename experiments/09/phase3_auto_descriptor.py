"""Automatic, task-score layer surrogates on ordinary trained digit Transformers.
No semantic layer labels or engineered common latent interface; only PCA learned from calibration.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np, copy, time, json, argparse, itertools
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr
import phase2_composition as core
core.D=32; core.H=48; core.L=3
D=32; T=5; L=3; M=3; F=16; C=10
def patches(x):
    return x.reshape(-1,2,4,2,4).transpose(0,1,3,2,4).reshape(-1,4,F).astype('float32')/16
def init(r):
    return dict(blocks=core.init(r), emb=(r.normal(size=(F,D))*.15).astype('float32'),
                pos=(r.normal(size=(T,D))*.13).astype('float32'),
                head=(r.normal(size=(D,C))*.15).astype('float32'),bias=np.zeros(C,np.float32))
def embed(x,m):
    a=np.zeros((len(x),T,D),np.float32);a[:,1:]=x@m['emb'];return a+m['pos']
def logits(h,m):return h[:,0]@m['head']+m['bias']
def forward(x,m,cache=False):
    h=embed(x,m); states=[h]; cs=[]
    for b in m['blocks']:
        if cache:h,c=core.block(h,b,True);cs.append(c)
        else:h=core.block(h,b)
        states.append(h)
    return logits(h,m),states,cs
def grad(x,y,m):
    l,s,c=forward(x,m,True); p=core.softmax(l); p[np.arange(len(y)),y]-=1;p/=len(y)
    g=np.zeros_like(s[-1]);g[:,0]=p@m['head'].T
    grads=dict(head=s[-1][:,0].T@p,bias=p.sum(0),blocks=[])
    for b,cc in zip(m['blocks'][::-1],c[::-1]):
        g,gg=core.backward(g,b,cc);grads['blocks'].append(gg)
    grads['blocks'].reverse();grads['emb']=core.matgrad(x,g[:,1:]);grads['pos']=g.sum(0)
    return grads
def flat(m):
    return [m['emb'],m['pos'],m['head'],m['bias']]+[w for p in m['blocks'] for w in p.values()]
def train(m,r,x,y,steps,rate,probs=None):
    ps=flat(m);mom=[np.zeros_like(p) for p in ps];vs=copy.deepcopy(mom)
    for i in range(1,steps+1):
        ix=r.choice(len(y),64,replace=True,p=probs)
        gs=flat(grad(x[ix],y[ix],m))
        for p,a,b,g in zip(ps,mom,vs,gs):
            a*=.9;a+=.1*g;b*=.999;b+=.001*g*g
            p-=rate*(a/(1-.9**i))/(np.sqrt(b/(1-.999**i))+1e-8)
    return m
def metrics(l,y):
    loss=float(-np.log(np.maximum(core.softmax(l)[np.arange(len(y)),y],1e-30)).mean())
    return float((l.argmax(-1)==y).mean()),loss
def splits(seed,noise=0):
    ds=load_digits();xp=patches(ds.images); y=ds.target
    if noise:xp=np.clip(xp+np.random.default_rng(seed+12345).normal(0,noise,xp.shape),0,1).astype("float32")
    a,b=train_test_split(np.arange(len(y)),train_size=.5,random_state=seed,stratify=y)
    cal,b=train_test_split(b,train_size=.3,random_state=seed+1,stratify=y[b])
    search,b=train_test_split(b,train_size=2/7,random_state=seed+2,stratify=y[b])
    val,test=train_test_split(b,train_size=.4,random_state=seed+3,stratify=y[b])
    assert len(set(np.concatenate([a,cal,search,val,test])))==len(y)
    return [(xp[i],y[i]) for i in [a,cal,search,val,test]]
def actual(x,donors,path):
    h=embed(x,donors[path[0]//L])
    for k in path:h=core.block(h,donors[k//L]['blocks'][k%L])
    return logits(h,donors[path[-1]//L])
def model_fit(z,out,rf=None):
    # Learn residual dynamics. Standardize using input variance (no labels).
    mean=z.mean(0); scale=np.maximum(z.std(0),.04)
    def features(q):
        a=(q-mean)/scale
        return np.concatenate([a,np.tanh(a@rf),np.ones((len(a),1),np.float32)],1) if rf is not None else np.concatenate([a,np.ones((len(a),1),np.float32)],1)
    a=features(z); gram=a.T@a
    reg=np.eye(gram.shape[0],dtype='float32')*2.0;reg[-1,-1]=0
    w=np.linalg.solve(gram+reg,a.T@(out-z))
    def apply(q):return q+features(q)@w
    return apply
def bootstrap_delta(pred,base,y,r):
    d=(pred==y).astype(float)-(base==y).astype(float)
    sims=d[r.integers(len(y),size=(2000,len(y)))].mean(1)
    return [float(q) for q in np.quantile(sims,[.025,.975])]
def run(seed,base_steps,donor_steps,mode,rank=24,noise=0):
    r=np.random.default_rng(seed);start=time.perf_counter()
    (xt,yt),(xc,yc),(xs,ys),(xv,yv),(xe,ye)=splits(seed,noise)
    base=train(init(r),r,xt,yt,base_steps,.003)
    donors=[]
    for i in range(M):
        # Training differs only through sampling weights; no engineered block roles or latent coordinates.
        w=np.where(np.minimum(yt//4,2)==i,3.,1.);w=w/w.sum()
        donors.append(train(init(r) if mode=='independent' else copy.deepcopy(base),r,xt,yt,
                           base_steps+donor_steps if mode=='independent' else donor_steps,.0015 if mode=='shared' else .003,w))
    joint=train(copy.deepcopy(base),r,xt,yt,donor_steps,.0015)
    all_models=[base,*donors,joint]
    test_logits=[forward(xe,m)[0] for m in all_models]
    base_metrics=[metrics(z,ye) for z in test_logits]
    best_idx=max(range(4),key=lambda i:base_metrics[i][0]); best_pred=test_logits[best_idx].argmax(1)
    print(seed,mode,'test base/donors/joint',base_metrics,flush=True)
    # No candidate composition executed below until proxy ranking is locked.
    t0=time.perf_counter()
    aug=np.concatenate([xc,*(np.clip(xc+r.normal(0,.045,xc.shape),0,1).astype('float32') for _ in range(2))])
    states=[forward(aug,m)[1] for m in donors]
    samples=np.concatenate([h.reshape(len(h),-1) for ss in states for h in ss],0)
    mean=samples.mean(0);_,sv,vt=np.linalg.svd(samples-mean,full_matrices=False)
    U=vt[:rank].T.copy(); var=float((sv[:rank]**2).sum()/(sv**2).sum())
    def enc(h):return (h.reshape(len(h),-1)-mean)@U
    def dec(z):return (z@U.T+mean).reshape(-1,T,D)
    native=[]; cross=[]; nonlinear=[]
    contexts=np.concatenate([h for ss in states for h in ss[:-1]],0)
    zcross=enc(contexts); rf=(r.normal(size=(rank,64))/np.sqrt(rank)).astype('float32')
    for k in range(M*L):
        i,j=divmod(k,L); z=enc(states[i][j]); out=enc(states[i][j+1])
        native.append(model_fit(z,out))
        # One-time standalone layer probes on other native states, not whole assembled candidates.
        outcross=enc(core.block(contexts,donors[i]['blocks'][j]))
        cross.append(model_fit(zcross,outcross))
        nonlinear.append(model_fit(zcross,outcross,rf))
    # Stage-specific latent dynamics. Each stage uses PCA from original trajectories only.
    stage_basis=[]
    for j in range(L+1):
        a=np.concatenate([ss[j].reshape(len(aug),-1) for ss in states])
        mu=a.mean(0); uu,sv,vv=np.linalg.svd(a-mu,full_matrices=False)
        stage_basis.append((mu,vv[:rank].T.copy()))
    def stage_enc(h,j):
        mu,u=stage_basis[j];return (h.reshape(len(h),-1)-mu)@u
    stage_linear=[];stage_nonlin=[]
    for j in range(L):
        ctx=np.concatenate([ss[j] for ss in states]);z=stage_enc(ctx,j)
        sl=[];sn=[]
        for k in range(M*L):
            out=stage_enc(core.block(ctx,donors[k//L]['blocks'][k%L]),j+1)
            # Distinct coordinates: model_fit learns y-z; algebraically valid, no semantic identity claim.
            sl.append(model_fit(z,out));sn.append(model_fit(z,out,rf))
        stage_linear.append(sl);stage_nonlin.append(sn)
    fit_s=time.perf_counter()-t0
    paths=[p for p in itertools.product(range(M*L),repeat=L) if len({k//L for k in p})>=2]
    same=[p for p in paths if all(k%L==j for j,k in enumerate(p))]
    pure=[tuple(i*L+j for j in range(L)) for i in range(M)]
    score_paths=paths+pure
    # Cache shared prefixes to give proxy and true search comparable execution strategy.
    def score_all(desc,x,y,staged=False):
        zs=[stage_enc(embed(x,m),0) if staged else enc(embed(x,m)) for m in donors]
        def apply(j,k,q): return desc[j][k](q) if staged else desc[k](q)
        first={k:apply(0,k,zs[k//L]) for k in range(M*L)}
        pairs={(a,b):apply(1,b,first[a]) for a,b in itertools.product(range(M*L),repeat=2)}
        # decode only CLS with exact learned output projection, not full original block.
        mu,u=stage_basis[-1] if staged else (mean,U)
        hs=[u[:D].T@m['head'] for m in donors]; bs=[mu[:D]@m['head']+m['bias'] for m in donors]
        out={}
        for p in score_paths:
            q=apply(2,p[2],pairs[p[:2]]); j=p[-1]//L;l=q@hs[j]+bs[j]
            out[p]=metrics(l,y)
        return out
    descs={'native_linear':native,'cross_linear':cross,'cross_nonlinear':nonlinear,'stage_linear':stage_linear,'stage_nonlinear':stage_nonlin}
    proxy={}; timing={}
    for name,d in descs.items():
        t0=time.perf_counter();proxy[name]=score_all(d,xs,ys,name.startswith("stage"));timing[name]=time.perf_counter()-t0
    # Pre-register top1 and top8 by predicted cross-entropy, not similarity; no test usage.
    source_search=[metrics(forward(xs,m)[0],ys) for m in all_models[:4]]
    ranks={scope:{name:sorted(ps,key=lambda p:proxy[name][p][1]) for name in descs} for scope,ps in [('any',paths),('same',same)]}
    # True search on same input and shared-prefix cache. For diagnostics AFTER rankings frozen.
    def true_all(x,y):
        first={k:core.block(embed(x,donors[k//L]),donors[k//L]['blocks'][k%L]) for k in range(M*L)}
        pairs={(a,b):core.block(first[a],donors[b//L]['blocks'][b%L]) for a,b in itertools.product(range(M*L),repeat=2)}
        out={}
        for p in paths:
            j=p[-1]//L;l=logits(core.block(pairs[p[:2]],donors[j]['blocks'][p[-1]%L]),donors[j])
            out[p]=metrics(l,y)
        return out
    t0=time.perf_counter();true_s=true_all(xs,ys);full_s=time.perf_counter()-t0
    true_v=true_all(xv,yv)
    result=dict(seed=seed,mode=mode,noise=noise,n=[len(yt),len(yc),len(ys),len(yv),len(ye)],rank=rank,variance=var,
                baselines=base_metrics,source_search=source_search,source_proxy={name:[proxy[name][p] for p in pure] for name in descs},best_source_index=best_idx,fit_s=fit_s,proxy_s=timing,full_s=full_s,scopes={})
    for scope,ps in [('any',paths),('same',same)]:
        vals=[]
        def pick(pool):return min(pool,key=lambda p:(-true_v[p][0],true_v[p][1]))
        def rec(name,path):
            z=actual(xe,donors,path);a,loss=metrics(z,ye)
            vals.append(dict(method=name,path=path,acc=a,loss=loss,gain=a-base_metrics[best_idx][0],ci=bootstrap_delta(z.argmax(1),best_pred,ye,r),
                             proxy_scores={k:proxy[k][path] for k in descs},val=true_v[path],true_search=true_s[path]))
        rho={name:float(spearmanr([-proxy[name][p][1] for p in ps],[-true_s[p][1] for p in ps]).statistic) for name in descs}
        gain_auc={}
        # Pairwise ranking of better-than-best donor on search, if both classes present.
        threshold=max(q[0] for q in source_search)
        depth_rho=float(spearmanr([-sum(abs(k%L-j) for j,k in enumerate(p)) for p in ps],[-true_s[p][1] for p in ps]).statistic) if scope=='any' else None
        for name in descs:
            ranked=ranks[scope][name];rec(name+'_top1',ranked[0]);rec(name+'_top8',pick(ranked[:8]))
            good=np.array([true_s[p][0]>threshold for p in ranked]);predgood=np.array([proxy[name][p][0]>max(proxy[name][q][0] for q in pure) for p in ranked])
            gain_auc[name]=dict(positive=int(good.sum()),top8=int(good[:8].sum()),predicted_positive=int(predgood.sum()),true_positive=int((predgood&good).sum()))
        rec('random8',pick([ps[k] for k in r.choice(len(ps),min(8,len(ps)),replace=False)]))
        rec('exhaustive_val',pick(ps))
        result['scopes'][scope]=dict(n=len(ps),rho=rho,depth_rho=depth_rho,gain_counts=gain_auc,selected=vals)
        print(seed,scope,'rho',rho,'selected',[(v['method'],round(v['acc'],4),v['path']) for v in vals],flush=True)
    result['seconds']=time.perf_counter()-start
    result['candidates']=[dict(path=p,truth_search=true_s[p],truth_val=true_v[p],pred={k:proxy[k][p] for k in descs}) for p in paths]
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[71,72,73]);p.add_argument('--base-steps',type=int,default=220);p.add_argument('--donor-steps',type=int,default=140);p.add_argument('--mode',choices=['shared','independent'],default='shared');p.add_argument('--rank',type=int,default=24);p.add_argument('--noise',type=float,default=0);p.add_argument('--output',default='phase3_shared.jsonl');a=p.parse_args()
    with open(a.output,'w') as f:
        for s in a.seeds:
            row=run(s,a.base_steps,a.donor_steps,a.mode,a.rank,a.noise);f.write(json.dumps(row)+'\n');f.flush()
