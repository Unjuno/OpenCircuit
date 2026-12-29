import json
import numpy as np
from pathlib import Path
def describe(rows):
    p=lambda a:dict(mean=float(np.mean(a)),median=float(np.median(a)),min=float(np.min(a)),max=float(np.max(a)))
    out=dict(n=len(rows),weights_unchanged=all(b['weights_unchanged'] for b in rows),
             best_source_acc=p([b['best'] for b in rows]),oracle_gain=p([b['oracle_test']-b['best'] for b in rows]),
             oracle_wins=sum(b['oracle_test']>b['best']+1e-9 for b in rows),rank_rho=p([b['rank_rho'] for b in rows]),
             source_cost={k:p([b['source_cost'][k] for b in rows]) for k in rows[0]['source_cost']},methods={})
    for k in rows[0]['methods']:
        a=[b['methods'][k] for b in rows];d=np.array([x['gain'] for x in a])
        out['methods'][k]=dict(wins=int((d>1e-9).sum()),ties=int((abs(d)<=1e-9).sum()),losses=int((d< -1e-9).sum()),
                               gain=p(d),accuracy=p([x['acc'] for x in a]),paired_ci_positive=sum(x['ci'][0]>0 for x in a),
                               cost={k:p([x['cost'][k] for x in a]) for k in a[0]['cost']},nval=a[0]['nval'],params=a[0]['params'])
    return out
if __name__=='__main__':
    allrows=[];result={}
    for name,file in [('normal','phase6_results.jsonl'),('fixed_endpoints','phase6_frozen.jsonl')]:
        entries=[json.loads(l) for l in Path(file).read_text().splitlines()]
        teacher,*rows=entries;assert len(rows)==10
        allrows+=rows;result[name]=dict(teacher=teacher,**describe(rows))
    result['combined']=describe(allrows)
    Path('phase6_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for k,v in result.items():
        print(k,'oracle',v['oracle_wins'],'/',v['n'],'rho',round(v['rank_rho']['median'],3),'source',round(v['best_source_acc']['median']*100,2))
        for m,a in v['methods'].items():
            print(m,a['wins'],a['ties'],round(a['gain']['median']*100,2),round(a['gain']['mean']*100,2),round(a['gain']['min']*100,2),round(a['gain']['max']*100,2),round(a['cost']['seconds']['median']*1000,1),round(a['cost']['block_matmul_flops']['median']/1e9,3),a['paired_ci_positive'])
