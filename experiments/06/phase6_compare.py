"""Phase 6, frozen-weight architectural optimization. NumPy CPU."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import phase5_calibrated as bank
import phase3_auto_descriptor as p
import numpy as np, time, json, argparse, hashlib, itertools
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D=32;T=5;H=48;L=3;C=4;BUDGET=12
MIX=bank.MIX
COUNTS=np.zeros(2,np.int64);orig_block=p.core.block;orig_back=p.core.backward
def block(x,*a,**kw):
    COUNTS[0]+=len(x);return orig_block(x,*a,**kw)
def back(g,*a,**kw):
    COUNTS[1]+=len(g);return orig_back(g,*a,**kw)
p.core.block=block;p.core.backward=back
def meter():return COUNTS.copy()
FLOP_BLOCK=2*(4*T*D*D+2*T*T*D+2*T*D*H)
def cost(t,c):
    z=COUNTS-c
    return dict(seconds=time.perf_counter()-t,forward_examples=int(z[0]),backward_examples=int(z[1]),block_matmul_flops=int(FLOP_BLOCK*(z[0]+2*z[1])))
def subcost(t,z):return dict(seconds=t,forward_examples=int(z[0]),backward_examples=int(z[1]),block_matmul_flops=int(FLOP_BLOCK*(z[0]+2*z[1])))
def fingerprint(models):
    h=hashlib.sha256()
    for m in models:
        for v in p.flat(m):h.update(v.tobytes())
    return h.hexdigest()
def features(b,x,y):
    f,g,ns,proxy=b['feats'](x,y)
    # Candidate aggregation: first and second moments in error/correct subsets, plus proxy outputs.
    arr=[]
    for i,q in enumerate(MIX):
        v=f[i]; a=[]
        for mask in [~g,g,np.ones(len(y),bool)]:
            vv=v[mask] if mask.any() else np.zeros((1,v.shape[1]),np.float32)
            a.extend([vv.mean(0),vv.std(0)])
        acc,loss=p.metrics(proxy[q],y)
        a.append(np.array([acc,loss,(proxy[q].argmax(1)[~g]==y[~g]).mean() if (~g).any() else 0,
                           (proxy[q].argmax(1)[g]!=y[g]).mean() if g.any() else 0]))
        arr.append(np.concatenate(a))
    a=np.stack(arr).astype(np.float64)
    # Center within each bank; preserve candidate differences (no test information).
    return a-a.mean(0)
def rank_train(seeds,frozen,noise):
    t=time.perf_counter();c=meter();X=[];Y=[];W=[];ties=0
    for s in seeds:
        b=bank.make_bank(s,noise,frozen,meter); x,y=b['old']; f=features(b,x,y); act=b['actual'](x)
        a=np.array([p.metrics(act[q],y)[0] for q in MIX])
        for i,j in itertools.combinations(range(len(MIX)),2):
            d=a[i]-a[j]
            if abs(d)<1e-10:ties+=1;continue
            X.extend([f[i]-f[j],f[j]-f[i]]);Y.extend([int(d>0),int(d<0)]);W.extend([abs(d)*len(y)]*2)
        print('teacher',s,'frozen',frozen,flush=True)
    m=make_pipeline(StandardScaler(with_mean=False),LogisticRegression(C=.08,fit_intercept=False,max_iter=500))
    m.fit(np.stack(X),Y,logisticregression__sample_weight=np.array(W))
    return m,dict(cost=cost(t,c),parameters=int(m[-1].coef_.size),pairs=len(Y)//2,ignored_ties=ties,seeds=seeds)
def score_rank(m,b,x,y):
    f=features(b,x,y)
    return m.decision_function(f)
def pick_best(scores):
    return max(scores,key=lambda q:(scores[q][0],-scores[q][1]))
def evaluate(b,x,y,q):
    return p.metrics(b['actual'](x,[q])[q],y)
def random_search(b,x,y,r):
    t=time.perf_counter();c=meter(); scores={}
    for i in r.choice(len(MIX),BUDGET,replace=False):
        q=MIX[i];scores[q]=evaluate(b,x,y,q)
    return pick_best(scores),dict(cost=cost(t,c),nval=len(scores),params=0)
def evolution(b,x,y,r):
    t=time.perf_counter();c=meter();scores={}
    for i in r.choice(len(MIX),4,replace=False):
        q=MIX[i];scores[q]=evaluate(b,x,y,q)
    while len(scores)<BUDGET:
        # elitist tournament, one-locus mutation; no duplicate evaluations.
        parents=sorted(scores,key=lambda q:(-scores[q][0],scores[q][1]))[:3]
        options=[]
        for a in parents:
            for j in range(3):
                for k in range(4):
                    q=tuple(k if j==i else a[i] for i in range(3))
                    if q in MIX and q not in scores:options.append(q)
        if not options:options=[q for q in MIX if q not in scores]
        q=options[r.integers(len(options))];scores[q]=evaluate(b,x,y,q)
    return pick_best(scores),dict(cost=cost(t,c),nval=len(scores),params=0)
def softmax_rows(a,temp):
    z=a/temp;zz=np.exp(z-z.max(1,keepdims=True));return zz/zz.sum(1,keepdims=True)
def selector_grad(b,x,y,a,temp=1.):
    pr=softmax_rows(a,temp).astype(np.float32)
    h=p.embed(x,b['ref']);mem=[]
    for j in range(3):
        cs=[]; outs=[]
        for k in range(4):
            z,ca=block(h,b['ms'][k]['blocks'][j],True);outs.append(z);cs.append(ca)
        out=np.stack(outs);h=np.einsum('k,kbtd->btd',pr[j],out);mem.append((out,cs))
    logits=p.logits(h,b['ref']); prob=p.core.softmax(logits); loss=p.metrics(logits,y)[1]
    prob[np.arange(len(y)),y]-=1;prob/=len(y);g=np.zeros_like(h);g[:,0]=prob@b['ref']['head'].T
    grad=np.zeros_like(a)
    for j in range(2,-1,-1):
        out,cs=mem[j]; dp=np.einsum('kbtd,btd->k',out,g)
        grad[j]=pr[j]*(dp-np.dot(pr[j],dp))/temp
        if j>0:
            # Full backward implementation computes weight gradients but discards them; no updates.
            g=sum(back(g*pr[j,k],b['ms'][k]['blocks'][j],cs[k])[0] for k in range(4))
    return loss,grad
def soft_score(a,path):return sum(a[j,k] for j,k in enumerate(path))
def differentiable(b,x,y,r,steps):
    t=time.perf_counter();c=meter();a=np.zeros((3,4),np.float32);m=np.zeros_like(a);v=np.zeros_like(a)
    for s in range(1,steps+1):
        ids=r.choice(len(y),32,replace=False);temp=1.2-(.7*(s-1)/max(1,steps-1))
        loss,g=selector_grad(b,x[ids],y[ids],a,temp)
        m=.9*m+.1*g;v=.999*v+.001*g*g;a-=.15*(m/(1-.9**s))/(np.sqrt(v/(1-.999**s))+1e-8)
    ranks=sorted(MIX,key=lambda q:soft_score(a,q),reverse=True);base=dict(cost=cost(t,c),nval=0,params=12,steps=steps,probs=softmax_rows(a,.5).tolist())
    t2=time.perf_counter();c2=meter()
    scores={q:evaluate(b,x,y,q) for q in ranks[:BUDGET]}
    rerank=dict(cost=cost(t2,c2),nval=BUDGET,params=12,steps=steps,probs=base['probs'])
    # Cumulative cost of training and actual reranking.
    for k in rerank['cost']:rerank['cost'][k]+=base['cost'][k]
    return (ranks[0],base),(pick_best(scores),rerank)
def run(seed,frozen,noise,rankmodel,steps):
    b=bank.make_bank(seed,noise,frozen,meter); x,y=b['sel'];xe,ye=b['test']; hash0=fingerprint(b['ms'])
    r=np.random.default_rng(seed+9441)
    out={}
    out['random12']=random_search(b,x,y,np.random.default_rng(r.integers(2**32)))
    out['evolution12']=evolution(b,x,y,np.random.default_rng(r.integers(2**32)))
    out['diff_top1'],out['diff_top12']=differentiable(b,x,y,np.random.default_rng(r.integers(2**32)),steps)
    # also lower-cost six-step selector, independent seed, same fixed budget of actual candidates if reranked
    out['diff6_top1'],out['diff6_top12']=differentiable(b,x,y,np.random.default_rng(r.integers(2**32)),6)
    t=time.perf_counter();c=meter();rs=score_rank(rankmodel,b,x,y);idx=np.argsort(-rs,kind='stable');rp=[MIX[i] for i in idx]
    # Descriptor construction is charged exclusively to rank optimization in addition to online cost.
    rc=cost(t,c);prep=subcost(b['fit_s'],b['fit_counts']-b['source_counts'])
    for k in rc:rc[k]+=prep[k]
    out['rank_top1']=(rp[0],dict(cost=rc,nval=0,params=int(rankmodel[-1].coef_.size)))
    t=time.perf_counter();c=meter();sc={q:evaluate(b,x,y,q) for q in rp[:BUDGET]};v=cost(t,c)
    for k in v:v[k]+=rc[k]
    out['rank_top12']=(pick_best(sc),dict(cost=v,nval=BUDGET,params=int(rankmodel[-1].coef_.size)))
    # All choices fixed. Diagnostic exhaustive validation and independent test; not used by any method.
    t=time.perf_counter();c=meter();va=b['actual'](x);vr={q:p.metrics(va[q],y) for q in MIX};excost=cost(t,c)
    out['exhaustive_val']=(pick_best(vr),dict(cost=excost,nval=len(MIX),params=0))
    nat=b['native'](xe);ac=[p.metrics(z,ye) for z in nat];bestid=max(range(4),key=lambda i:ac[i][0]);best=ac[bestid][0]
    te=b['actual'](xe);testoracle=max(p.metrics(z,ye)[0] for z in te.values())
    for name,(q,info) in out.items():
        z=te[q];a,l=p.metrics(z,ye);info.update(path=q,acc=a,loss=l,gain=a-best,val=vr[q][0],ci=p.bootstrap_delta(z.argmax(1),nat[bestid].argmax(1),ye,r))
    nochange=hash0==fingerprint(b['ms']);assert nochange
    rho=float(spearmanr(rs,[vr[q][0] for q in MIX]).statistic)
    print(seed,frozen,'best',round(best,4),'oracle',round(testoracle-best,4),'gains',[(k,round(v[1]['gain']*100,2)) for k,v in out.items()],'rank rho',round(rho,3),flush=True)
    return dict(seed=seed,frozen=frozen,best=best,ref=ac[0][0],source=ac,oracle_test=testoracle,weights_unchanged=nochange,rank_rho=rho,
                source_cost=subcost(b['source_s'],b['source_counts']-b['bank_counts']),methods={k:v[1] for k,v in out.items()})
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--train-seeds',nargs='+',type=int,default=list(range(201,211)));a.add_argument('--seeds',nargs='+',type=int,default=list(range(301,311)));a.add_argument('--frozen',action='store_true');a.add_argument('--noise',type=float,default=.35);a.add_argument('--steps',type=int,default=24);a.add_argument('--output',default='phase6_results.jsonl');args=a.parse_args()
    model,meta=rank_train(args.train_seeds,args.frozen,args.noise)
    with open(args.output,'w') as f:
        f.write(json.dumps(dict(kind='rank_training',**meta))+'\n');f.flush()
        for s in args.seeds:
            f.write(json.dumps(dict(kind='bank',**run(s,args.frozen,args.noise,model,args.steps)))+'\n');f.flush()
