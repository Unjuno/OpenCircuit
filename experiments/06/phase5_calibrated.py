"""Cross-bank calibrated independent rescue/harm probabilities, fixed held-out image IDs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import phase4_synergy as v4
import phase3_auto_descriptor as p
import numpy as np, itertools, copy, time, json, argparse
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from scipy.stats import spearmanr
D=p.D; L=p.L; T=p.T
PATHS=list(itertools.product(range(4),repeat=3)); ZERO=(0,0,0); MIX=[q for q in PATHS if len(set(q))>1]
def margin(z,y):return v4.margin(z,y)
def corr(a,b):
    x=spearmanr(a,b).statistic
    return float(x) if np.isfinite(x) else None
def make_bank(seed,noise,frozen=False,meter=None):
    bank_start=time.perf_counter(); bank_counts=meter() if meter else None
    rng=np.random.default_rng(seed)
    # Fixed source-image partition across all banks: train/cal/search/val/test.
    (xt,yt),(xc,yc),(xs,ys),(xv,yv),(xe,ye)=p.splits(2027,noise)
    base=p.train(p.init(rng),rng,xt,yt,220,.003);models=[base]
    for i in range(3):
        w=np.where(np.minimum(yt//4,2)==i,3.,1.);w=w/w.sum()
        model=copy.deepcopy(base)
        models.append(v4.train_frozen(model,rng,xt,yt,140,w) if frozen else p.train(model,rng,xt,yt,140,.0015,w))
    # Choose reference from calibration only. No candidate selected using any true mixed forward.
    refid=min(range(4),key=lambda i:(-p.metrics(p.forward(xc,models[i])[0],yc)[0],p.metrics(p.forward(xc,models[i])[0],yc)[1]))
    ms=[models[refid]]+[m for i,m in enumerate(models) if i!=refid]; ref=ms[0]
    source_s=time.perf_counter()-bank_start; source_counts=meter() if meter else None
    t0=time.perf_counter()
    aug=np.concatenate([xc,*[np.clip(xc+rng.normal(0,.045,xc.shape),0,1).astype('float32') for _ in range(2)]])
    st=[p.forward(aug,m)[1] for m in ms]; basis=[]
    for j in range(4):
        a=np.concatenate([s[j].reshape(len(aug),-1) for s in st])
        mu=a.mean(0);_,_,vv=np.linalg.svd(a-mu,full_matrices=False);basis.append((mu,vv[:64].T.copy()))
    def enc(h,j):
        mu,u=basis[j];return (h.reshape(len(h),-1)-mu)@u
    rf=(rng.normal(size=(64,64))/8).astype('float32'); dn=[]; dl=[]
    for j in range(3):
        ctx=np.concatenate([s[j] for s in st]); h=np.stack([s[j] for s in st]); N=len(aug);ix=np.arange(N)
        blends=[]
        for _ in range(4):
            a=h[rng.integers(4,size=N),ix];b=h[rng.integers(4,size=N),ix];coef=rng.uniform(-.4,1.4,size=(N,1,1)).astype('float32')
            blends.append(a+(b-a)*coef)
        ctx=np.concatenate([ctx,*blends]);z=enc(ctx,j);d1=[];d2=[]
        for m in ms:
            out=enc(p.core.block(ctx,m['blocks'][j]),j+1)
            d1.append(p.model_fit(z,out,rf));d2.append(p.model_fit(z,out))
        dn.append(d1);dl.append(d2)
    fit_s=time.perf_counter()-t0; fit_counts=meter() if meter else None
    def native(x):return [p.forward(x,m)[0] for m in ms]
    def proxy(x,desc,cor=True):
        logits,states,_=p.forward(x,ref); z=[enc(h,j) for j,h in enumerate(states)]
        c=[z[j+1]-desc[j][0](z[j]) if cor else 0 for j in range(3)]
        mu,u=basis[-1];head=u[:D].T@ref['head']; bias=mu[:D]@ref['head']+ref['bias']
        a={i:desc[0][i](z[0])+c[0] for i in range(4)}
        b={(i,j):desc[1][j](a[i])+c[1] for i,j in itertools.product(range(4),repeat=2)}
        out={q:(desc[2][q[2]](b[q[:2]])+c[2])@head+bias for q in PATHS}
        if cor:
            error=logits-out[ZERO];out={q:v+error for q,v in out.items()}
        return out
    def actual(x,paths=MIX):
        h=p.embed(x,ref);a={i:p.core.block(h,ms[i]['blocks'][0]) for i in set(q[0] for q in paths)}
        b={(i,j):p.core.block(a[i],ms[j]['blocks'][1]) for i,j in set(q[:2] for q in paths)}
        return {q:p.logits(p.core.block(b[q[:2]],ms[q[2]]['blocks'][2]),ref) for q in paths}
    def feats(x,y):
        ns=native(x); nmargin=np.stack([margin(z,y) for z in ns]);m0=nmargin[0]
        pred=proxy(x,dn); plin=proxy(x,dl);punc=proxy(x,dn,False)
        mg={q:margin(z,y) for q,z in pred.items()};ml={q:margin(z,y) for q,z in plin.items()};mu={q:margin(z,y) for q,z in punc.items()}
        d={q:mg[q]-m0 for q in PATHS}
        good=ns[0].argmax(1)==y; data=[]
        nsort=np.sort(nmargin,axis=0)
        for q in MIX:
            one=np.stack([d[tuple(k if j==i else 0 for j in range(3))] for i,k in enumerate(q)])
            pair=[]
            for i,j in [(0,1),(0,2),(1,2)]:
                qq=tuple(k if t in (i,j) else 0 for t,k in enumerate(q));pair.append(d[qq]-one[i]-one[j])
            pair=np.stack(pair);triple=d[q]-one.sum(0)-pair.sum(0)
            # No input pixels or image ID; only native model outputs and counterfactual surrogate functions.
            f=np.column_stack([m0,mg[q],ml[q],mu[q],d[q],mg[q]-ml[q],mg[q]-mu[q],
                               nsort.T,(nmargin>0).sum(0),
                               nmargin[q[0]],nmargin[q[1]],nmargin[q[2]],
                               one.T,pair.T,triple,one.sum(0),pair.sum(0),
                               np.full(len(y),sum(k!=0 for k in q)),np.full(len(y),len(set(q)))])
            data.append(f.astype(np.float32))
        return np.stack(data),good,ns,pred
    return dict(seed=seed,refid=refid,ms=ms,ref=ref,source_s=source_s,bank_counts=bank_counts,source_counts=source_counts,fit_counts=fit_counts,fit_s=fit_s,feats=feats,actual=actual,native=native,
                old=(xs,ys),cal=(xc,yc),sel=(xv,yv),test=(xe,ye))
def labels(bank,x,y,good):
    z=bank['actual'](x)
    c=np.stack([z[q].argmax(1)==y for q in MIX])
    return c & ~good,~c & good,c
def train_calibrators(seeds,noise,frozen=False):
    R=[];H=[];ry=[];hy=[];start=time.perf_counter()
    for seed in seeds:
        b=make_bank(seed,noise,frozen);x,y=b['old'];f,g,_,_=b['feats'](x,y);rr,hh,_=labels(b,x,y,g)
        R.append(f[:,~g].reshape(-1,f.shape[-1]));H.append(f[:,g].reshape(-1,f.shape[-1]))
        ry.append(rr[:,~g].ravel());hy.append(hh[:,g].ravel());print('training bank',seed,'ref errors',int((~g).sum()),flush=True)
    R=np.concatenate(R);H=np.concatenate(H);ry=np.concatenate(ry);hy=np.concatenate(hy)
    models={}
    for name in ['logistic','tree']:
        def init():
            if name=='logistic':return make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=200))
            return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=5,learning_rate=.07,random_state=42)
        models[name]=(init().fit(R,ry),init().fit(H,hy))
    return models,dict(rescue_n=len(ry),harm_n=len(hy),rescue_rate=float(ry.mean()),harm_rate=float(hy.mean()),seconds=time.perf_counter()-start)
def probabilities(models,f,g):
    out={}
    for name,(r,h) in models.items():
        pr=np.zeros(f.shape[:2]);ph=np.zeros_like(pr)
        if (~g).any():pr[:,~g]=r.predict_proba(f[:,~g].reshape(-1,f.shape[-1]))[:,1].reshape(len(f),-1)
        if g.any():ph[:,g]=h.predict_proba(f[:,g].reshape(-1,f.shape[-1]))[:,1].reshape(len(f),-1)
        out[name]=(pr,ph)
    return out
def eval_probs(pred,y):
    pred=pred.ravel();y=y.ravel()
    return dict(n=len(y),positive=int(y.sum()),brier=float(brier_score_loss(y,pred)),
                auc=float(roc_auc_score(y,pred)) if np.unique(y).size>1 else None,
                ap=float(average_precision_score(y,pred)),rate=float(y.mean()),pred_mean=float(pred.mean()))
def run(seed,noise,models,frozen=False,expanded=False):
    b=make_bank(seed,noise,frozen);r=np.random.default_rng(seed+777);x,y=b['sel'];xe,ye=b['test']; start=time.perf_counter()
    if expanded:
        xc,yc=b['cal'];x=np.concatenate([xc,x]);y=np.concatenate([yc,y])
    f,g,ns,pred=b['feats'](x,y);probs=probabilities(models,f,g)
    # selection accuracy estimate = native reference accuracy + independently calibrated rescue - harm.
    # A uniform probability ensemble was fixed before held-out evaluation.
    probs['ensemble']=tuple((a+c)/2 for a,c in zip(probs['logistic'],probs['tree']))
    scores={}
    for name,(pr,ph) in probs.items():
        scores[name]=(pr-ph).mean(1)
        if name=='ensemble':
            scores['rescue_only']=pr.mean(1)
            scores['harm_only']=-ph.mean(1)
            scores['risk_averse']=(pr-1.25*ph).mean(1)
    scores['raw_net']=np.array([(pred[q].argmax(1)==y).mean()-g.mean() for q in MIX])
    scores['raw_loss']=np.array([-p.metrics(pred[q],y)[1] for q in MIX])
    ranks={k:np.argsort(-v,kind='stable') for k,v in scores.items()}
    # Strict fixed policy: choose top predicted candidate, or return the actual best native
    # on the selection split if predicted candidate accuracy does not beat it by >=1 point.
    bestsel=max(range(4),key=lambda i:(p.metrics(ns[i],y)[0],-p.metrics(ns[i],y)[1]))
    threshold=p.metrics(ns[bestsel],y)[0]
    idx=int(ranks['ensemble'][0]); predacc=float(g.mean()+scores['ensemble'][idx]);adopt=predacc>=threshold+.01
    # no actual candidate called before all ranks and policy fixed
    selection_s=time.perf_counter()-start
    t=time.perf_counter(); av=b['actual'](x);full_s=time.perf_counter()-t
    tv=np.array([(av[q].argmax(1)==y).mean()-g.mean() for q in MIX])
    er,eh,cc=labels(b,x,y,g)
    rho={k:corr(v,tv) for k,v in scores.items()}
    # test diagnostics: all candidate forecasts generated first, then real candidates
    fe,ge,nse,pe=b['feats'](xe,ye);probse=probabilities(models,fe,ge)
    probse['ensemble']=tuple((a+c)/2 for a,c in zip(probse['logistic'],probse['tree']))
    re,he,ce=labels(b,xe,ye,ge)
    diagnostics={}
    for name,(pr,ph) in probse.items():
        diagnostics[name]=dict(rescue=eval_probs(pr[:,~ge],re[:,~ge]),harm=eval_probs(ph[:,ge],he[:,ge]),
                               rescue_rho=corr(pr.sum(1),re.sum(1)),harm_rho=corr(ph.sum(1),he.sum(1)),net_rho=corr((pr-ph).mean(1),(re.astype(float)-he.astype(float)).mean(1)))
    diagnostics['raw']=dict(rescue=eval_probs(expit(fe[:,~ge,1]),re[:,~ge]),harm=eval_probs(expit(-fe[:,ge,1]),he[:,ge]))
    bestid=max(range(4),key=lambda i:p.metrics(nse[i],ye)[0]);best=p.metrics(nse[bestid],ye)[0];ref=p.metrics(nse[0],ye)[0]
    source_select=p.metrics(nse[bestsel],ye)[0];selected={}
    allwrong=~np.any([z.argmax(1)==ye for z in nse],0)
    def record(k,i):
        q=MIX[i];g2=ce[i]; acc=float(g2.mean());predz=b['actual'](xe,[q])[q]
        selected[k]=dict(path=q,acc=acc,gain=acc-best,ref_gain=acc-ref,rescue=int(re[i].sum()),harm=int(he[i].sum()),
                         novel=int((g2&allwrong).sum()),test_ce=p.metrics(predz,ye)[1],
                         ci=p.bootstrap_delta(predz.argmax(1),nse[bestid].argmax(1),ye,r))
    for k in ranks:record(k,int(ranks[k][0]))
    # Direct candidate validations are separate equal-budget baselines (on selection only).
    record('ensemble_top8',int(ranks['ensemble'][:8][np.argmax(tv[ranks['ensemble'][:8]])]))
    ri=r.choice(len(MIX),8,replace=False);record('random8',int(ri[np.argmax(tv[ri])]))
    record('oracle_validation',int(np.argmax(tv)))
    policy_acc=selected['ensemble']['acc'] if adopt else source_select
    res=dict(seed=seed,noise=noise,frozen=frozen,expanded=expanded,selection_n=len(y),refid=b['refid'],best=best,ref=ref,baseline_selected=source_select,selected=selected,adopt=bool(adopt),policy_acc=policy_acc,policy_gain=policy_acc-best,
             predicted_acc=predacc,selection_best=threshold,diagnostics=diagnostics,rho=rho,
             test_wrong=int((~ge).sum()),test_correct=int(ge.sum()),fit_s=b['fit_s'],selection_s=selection_s,full_s=full_s,
             candidate=[dict(path=q,pred_net={k:float(v[i]) for k,v in scores.items()},sel_actual=float(tv[i]),test_acc=float(ce[i].mean()),
                             rpred=float(probse['ensemble'][0][i].sum()),hpred=float(probse['ensemble'][1][i].sum()),ractual=int(re[i].sum()),hactual=int(he[i].sum())) for i,q in enumerate(MIX)])
    print(seed,'best',round(best,4),'ref',round(ref,4),'pred',round(predacc,4),'selbest',round(threshold,4),'adopt',adopt,'gains',[(k,round(v['gain']*100,2)) for k,v in selected.items()],'rho',rho['ensemble'],flush=True)
    return res
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--train-seeds',nargs='+',type=int,default=list(range(201,211)));a.add_argument('--seeds',nargs='+',type=int,default=list(range(211,221)));a.add_argument('--noise',type=float,default=.35);a.add_argument('--frozen',action='store_true');a.add_argument('--expanded',action='store_true');a.add_argument('--output',default='phase5_result.jsonl');args=a.parse_args()
    models,meta=train_calibrators(args.train_seeds,args.noise,args.frozen)
    with open(args.output,'w') as f:
        f.write(json.dumps(dict(kind='training',seeds=args.train_seeds,**meta))+'\n');f.flush()
        for s in args.seeds:
            f.write(json.dumps(dict(kind='test',**run(s,args.noise,models,args.frozen,args.expanded)))+'\n');f.flush()
