"""Error-targeted counterfactual layer utility and factorial synergy.
Only original source trajectories + calibration standalone probes before ranking.
Actual combinations run only after locking proxy ranks.
"""
import phase3_auto_descriptor as p
import numpy as np, itertools, json, time, copy, argparse
from scipy.stats import spearmanr
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
D=p.D; L=p.L; T=p.T
def margin(logits,y):
    a=logits.copy();a[np.arange(len(y)),y]=-np.inf
    return logits[np.arange(len(y)),y]-a.max(1)
def rho(a,b):
    v=spearmanr(a,b).statistic
    return float(v) if np.isfinite(v) else None
def train_frozen(m,r,x,y,steps,weights):
    ps=[v for b in m['blocks'] for v in b.values()]
    mom=[np.zeros_like(v) for v in ps];vs=copy.deepcopy(mom)
    for i in range(1,steps+1):
        ix=r.choice(len(y),64,replace=True,p=weights)
        gs=[v for b in p.grad(x[ix],y[ix],m)['blocks'] for v in b.values()]
        for w,a,b,g in zip(ps,mom,vs,gs):
            a*=.9;a+=.1*g;b*=.999;b+=.001*g*g
            w-=.0015*(a/(1-.9**i))/(np.sqrt(b/(1-.999**i))+1e-8)
    return m
def run(seed,noise=.35,frozen=False,rank=32,blend=False):
    r=np.random.default_rng(seed);start=time.perf_counter()
    (xt,yt),(xc,yc),(xs,ys),(xv,yv),(xe,ye)=p.splits(seed,noise)
    base=p.train(p.init(r),r,xt,yt,220,.003); sources=[base]
    for i in range(3):
        w=np.where(np.minimum(yt//4,2)==i,3.,1.);w=w/w.sum()
        m=copy.deepcopy(base)
        sources.append(train_frozen(m,r,xt,yt,140,w) if frozen else p.train(m,r,xt,yt,140,.0015,w))
    joint=p.train(copy.deepcopy(base),r,xt,yt,140,.0015)
    refid=min(range(4),key=lambda i:(-p.metrics(p.forward(xc,sources[i])[0],yc)[0],p.metrics(p.forward(xc,sources[i])[0],yc)[1]))
    # Move reference to ID 0, others unchanged. All candidates use reference's learned embed/head.
    models=[sources[refid]]+[m for i,m in enumerate(sources) if i!=refid];ref=models[0]
    n=len(models);paths=list(itertools.product(range(n),repeat=L));zero=(0,)*L
    # Calibration PCA and standalone probes on native donor states. No mixed forward.
    t0=time.perf_counter()
    aug=np.concatenate([xc,*[np.clip(xc+r.normal(0,.045,xc.shape),0,1).astype('float32') for _ in range(2)]])
    states=[p.forward(aug,m)[1] for m in models];basis=[]
    for j in range(L+1):
        a=np.concatenate([s[j].reshape(len(aug),-1) for s in states])
        mu=a.mean(0);_,_,v=np.linalg.svd(a-mu,full_matrices=False);basis.append((mu,v[:rank].T.copy()))
    def enc(h,j):
        mu,u=basis[j];return (h.reshape(len(h),-1)-mu)@u
    rf=(r.normal(size=(rank,64))/np.sqrt(rank)).astype('float32');desc=[]
    for j in range(L):
        ctx=np.concatenate([s[j] for s in states])
        if blend:
            # Synthetic perturbations around native trajectories; no candidate-prefix execution.
            h=np.stack([s[j] for s in states]); N=len(aug); ix=np.arange(N)
            variants=[]
            for _ in range(4):
                a=h[r.integers(n,size=N),ix]; b=h[r.integers(n,size=N),ix]
                coef=r.uniform(-.4,1.4,size=(N,1,1)).astype(np.float32)
                variants.append(a+(b-a)*coef)
            ctx=np.concatenate([ctx,*variants])
        z=enc(ctx,j)
        desc.append([p.model_fit(z,enc(p.core.block(ctx,m['blocks'][j]),j+1),rf) for m in models])
    fit_s=time.perf_counter()-t0
    def native(x):
        return [p.forward(x,m)[0] for m in models]
    def proxy(x,corrected=True):
        logits,s,_=p.forward(x,ref); z=[enc(h,j) for j,h in enumerate(s)]
        # subtract the reference descriptor's error at the original reference state.
        correction=[z[j+1]-desc[j][0](z[j]) if corrected else 0 for j in range(L)]
        mu,u=basis[-1]; head=u[:D].T@ref['head'];bias=mu[:D]@ref['head']+ref['bias']
        first={a:desc[0][a](z[0])+correction[0] for a in range(n)}
        pairs={(a,b):desc[1][b](first[a])+correction[1] for a,b in itertools.product(range(n),repeat=2)}
        pred={q:(desc[2][q[2]](pairs[q[:2]])+correction[2])@head+bias for q in paths}
        if corrected:
            # recover any residual discarded by PCA in the logit coordinates.
            err=logits-pred[zero];pred={q:v+err for q,v in pred.items()}
        return pred
    def classify(z,y):return z.argmax(1)==y
    def utilities(logs,y,reference_logits,all_logits):
        m0=margin(reference_logits,y); wrong=m0<=0
        allwrong=~np.any([classify(z,y) for z in all_logits],axis=0)
        # Soft success is smooth margin utility. Use a hard-error-specific rescue/harm score.
        u0=expit(m0/1.0); vals={}; margins={}
        for q,z in logs.items():
            mm=margin(z,y);margins[q]=mm
            # samplewise counterfactual gain, oriented towards correct classification.
            vals[q]=expit(mm/1.0)-u0
        # discrete factorial interaction, per sample; calculate exact decomposition in proxy.
        basev=vals[zero]; singles={};pairs={};triple={}
        for q in paths:
            active=[j for j,k in enumerate(q) if k]
            if len(active)==1:singles[q]=vals[q]-basev
            if len(active)==2:
                terms=[]
                for j in active:
                    a=[0]*L;a[j]=q[j];terms.append(singles.get(tuple(a),vals[tuple(a)]-basev))
                pairs[q]=vals[q]-basev-sum(terms)
        rows={}
        for q in paths:
            active=[j for j,k in enumerate(q) if k]
            first=np.zeros(len(y));second=np.zeros(len(y))
            for j in active:
                a=[0]*L;a[j]=q[j];first+=singles[tuple(a)]
            for j,k in itertools.combinations(active,2):
                a=[0]*L;a[j]=q[j];a[k]=q[k];second+=pairs[tuple(a)]
            third=vals[q]-basev-first-second
            good=margins[q]>0
            rows[q]=dict(margin=margins[q],utility=vals[q],first=first,second=second,third=third,
                         rescue=good&wrong,harm=(~good)&(~wrong),novel=good&allwrong,correct=good)
        for q,item in rows.items():
            active=[j for j,k in enumerate(q) if k]
            strict=item['rescue'].copy() if len(active)>=2 else np.zeros(len(y),bool)
            if len(active)>=2:
                for size in range(1,len(active)):
                    for subset in itertools.combinations(active,size):
                        sub=tuple(q[j] if j in subset else 0 for j in range(L))
                        strict &= ~rows[sub]['correct']
            item['strict']=strict
        return rows,wrong,allwrong
    t0=time.perf_counter();ns=native(xs);pr=proxy(xs);unc=proxy(xs,False)
    pu,wrong,allwrong=utilities(pr,ys,ns[0],ns)
    uu,_,_=utilities(unc,ys,ns[0],ns)
    # No test data, no actual mixed model inference. Soft target utility weighted equally
    # across examples; error-targeted score adds 0.5 weight to reference errors, 0.25 to all-source errors.
    weights=1+.5*wrong+.25*allwrong
    def wavg(v):return float(np.mean(v*weights))
    # mixed models must use at least two distinct block sources. Pure source paths excluded.
    ps=[q for q in paths if len(set(q))>=2]
    score={}
    for q in ps:
        a=pu[q]
        score[q]=dict(loss=-p.metrics(pr[q],ys)[1],uncorrected=-p.metrics(unc[q],ys)[1],
                      first=wavg(a['first']),pair=wavg(a['first']+a['second']),
                      full=wavg(a['utility']),net=float(a['rescue'].mean()-a['harm'].mean()),
                      novel=float(a['novel'].mean()),synergy=wavg(a['second']+a['third']),strict=float(a['strict'].mean()),synergy_target=wavg(a['utility'])+.5*float(a['strict'].mean()))
    methods=['loss','uncorrected','first','pair','full','net','synergy_target']
    ranks={m:sorted(ps,key=lambda q:(score[q][m],score[q]['loss']),reverse=True) for m in methods}
    proxy_s=time.perf_counter()-t0
    # All top1 rankings are locked. Only now execute combinations for heldout validation & diagnostics.
    def actual_all(x):
        h=p.embed(x,ref)
        a={i:p.core.block(h,m['blocks'][0]) for i,m in enumerate(models)}
        b={(i,j):p.core.block(a[i],models[j]['blocks'][1]) for i,j in itertools.product(range(n),repeat=2)}
        return {q:p.logits(p.core.block(b[q[:2]],models[q[2]]['blocks'][2]),ref) for q in paths}
    t0=time.perf_counter();truth=actual_all(xs);truth_s=time.perf_counter()-t0
    tu,_,_=utilities(truth,ys,ns[0],ns)
    vv=actual_all(xv);nv=native(xv);ne=native(xe)
    bestid=max(range(n),key=lambda i:p.metrics(ne[i],ye)[0]); best=p.metrics(ne[bestid],ye)
    base_test=p.metrics(ne[0],ye);test_wrong=~classify(ne[0],ye);test_allwrong=~np.any([classify(z,ye) for z in ne],0)
    def actual(q,x):
        h=p.embed(x,ref)
        for j,k in enumerate(q):h=p.core.block(h,models[k]['blocks'][j])
        return p.logits(h,ref)
    def pick(qs):return min(qs,key=lambda q:(-p.metrics(vv[q],yv)[0],p.metrics(vv[q],yv)[1]))
    selected={}
    for name,q in [(m,ranks[m][0]) for m in methods]+[('full_top8',pick(ranks['full'][:8])),('random8',pick([ps[i] for i in r.choice(len(ps),8,replace=False)])),('exhaustive_val',pick(ps))]:
        zz=actual(q,xe);acc,loss=p.metrics(zz,ye);good=classify(zz,ye)
        active=[j for j,k in enumerate(q) if k];strict=(good&test_wrong).copy() if len(active)>=2 else np.zeros(len(ye),bool)
        if len(active)>=2:
            for size in range(1,len(active)):
                for subset in itertools.combinations(active,size):
                    sub=tuple(q[j] if j in subset else 0 for j in range(L))
                    strict &= ~classify(actual(sub,xe),ye)
        selected[name]=dict(path=q,strict_rescue=int(strict.sum()),acc=acc,loss=loss,gain_best=acc-best[0],gain_ref=acc-base_test[0],
                            rescued=int((good&test_wrong).sum()),harmed=int((~good&~test_wrong).sum()),
                            novel=int((good&test_allwrong).sum()),ci=p.bootstrap_delta(zz.argmax(1),ne[bestid].argmax(1),ye,r),
                            predicted=score[q],actual_search_gain=float(tu[q]['correct'].mean()-tu[zero]['correct'].mean()))
    # Validate predicted per-sample interactions and functional effects on search, not just ranking.
    act=[q for q in ps if sum(k!=0 for k in q)>=2];all_single=[q for q in paths if sum(k!=0 for k in q)==1]
    def flatten(u,keys,field):return np.concatenate([u[q][field] for q in keys])
    interaction_rho=rho(flatten(pu,act,'second')+flatten(pu,act,'third'),flatten(tu,act,'second')+flatten(tu,act,'third'))
    first_rho=rho(flatten(pu,all_single,'first'),flatten(tu,all_single,'first'))
    sign=np.sign(flatten(pu,act,'second')+flatten(pu,act,'third')); truesign=np.sign(flatten(tu,act,'second')+flatten(tu,act,'third'))
    # use a meaningful threshold, exclude true near-zero interactions.
    pi=flatten(pu,act,'second')+flatten(pu,act,'third');ti=flatten(tu,act,'second')+flatten(tu,act,'third');mask=abs(ti)>.05
    inter_sign=float((sign[mask]==truesign[mask]).mean()) if mask.any() else None
    truegain=[float(tu[q]['correct'].mean()-tu[zero]['correct'].mean()) for q in ps]
    rhos={m:rho([score[q][m] for q in ps],truegain) for m in methods}
    rhos['rescue']=rho([pu[q]['rescue'].sum() for q in ps],[tu[q]['rescue'].sum() for q in ps])
    def binary_event(pred,truth):
        truth=truth.astype(bool)
        return dict(n=len(truth),positive=int(truth.sum()),predicted=int(pred.sum()),tp=int((pred&truth).sum()),
                    precision=float((pred&truth).sum()/pred.sum()) if pred.sum() else None,
                    recall=float((pred&truth).sum()/truth.sum()) if truth.sum() else None)
    events={}
    for key in ['rescue','novel','strict']:
        event_mask=allwrong if key=='novel' else wrong
        pairs=[q for q in ps if key!='strict' or sum(k!=0 for k in q)>=2]
        pred=np.concatenate([pu[q][key][event_mask] for q in pairs])
        true=np.concatenate([tu[q][key][event_mask] for q in pairs])
        events[key]=binary_event(pred,true)
    # Independent test event diagnostic AFTER rankings and real-validation picks have been locked.
    pet=proxy(xe); put,wrong_t,allwrong_t=utilities(pet,ye,ne[0],ne)
    tut,_,_=utilities(actual_all(xe),ye,ne[0],ne)
    test_events={}
    for key in ['rescue','novel','strict']:
        em=allwrong_t if key=='novel' else wrong_t
        qs=[q for q in ps if key!='strict' or sum(k!=0 for k in q)>=2]
        pp=np.concatenate([put[q][key][em] for q in qs]); tt=np.concatenate([tut[q][key][em] for q in qs])
        test_events[key]=binary_event(pp,tt)
    rhos['novel']=rho([pu[q]['novel'].sum() for q in ps],[tu[q]['novel'].sum() for q in ps])
    result=dict(seed=seed,noise=noise,frozen=frozen,rank=rank,blend=blend,refid=refid,best=best,ref=base_test,sources=[p.metrics(z,ye) for z in ne],joint=p.metrics(p.forward(xe,joint)[0],ye),
                chosen=selected,search_wrong=int(wrong.sum()),search_allwrong=int(allwrong.sum()),test_wrong=int(test_wrong.sum()),test_allwrong=int(test_allwrong.sum()),
                first_rho=first_rho,interaction_rho=interaction_rho,interaction_sign=inter_sign,inter_n=int(mask.sum()),rho=rhos,events=events,test_events=test_events,
                fit_s=fit_s,proxy_s=proxy_s,truth_s=truth_s,seconds=time.perf_counter()-start,
                candidates=[dict(path=q,score=score[q],actual_search_gain=truegain[i],actual_rescue=int(tu[q]['rescue'].sum()),actual_harm=int(tu[q]['harm'].sum()),actual_novel=int(tu[q]['novel'].sum()),actual_interaction=wavg(tu[q]['second']+tu[q]['third'])) for i,q in enumerate(ps)])
    print(seed,noise,frozen,'best',best,'ref',base_test,'rho',rhos,'int',interaction_rho,'selected',[(k,round(v['gain_best']*100,2),v['rescued'],v['harmed'],v['novel']) for k,v in selected.items()],flush=True)
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seeds',nargs='+',type=int,default=[91,92,93,94,95]);a.add_argument('--noise',type=float,default=.35);a.add_argument('--frozen',action='store_true');a.add_argument('--rank',type=int,default=32);a.add_argument('--blend',action='store_true');a.add_argument('--output',default='phase4_noisy.jsonl');args=a.parse_args()
    with open(args.output,'w') as f:
        for seed in args.seeds:
            f.write(json.dumps(run(seed,args.noise,args.frozen,args.rank,args.blend))+'\n');f.flush()
