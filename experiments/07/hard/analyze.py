import numpy as np,json,csv
rows=[]
for s in range(701,709):
 z=np.load(str(s)+'.npz');m=z['native'];assert len(set(z['ids']))==10000
 for i,p in enumerate(json.load(open(str(s)+'.json'))['plans']):
  n,L=p['n'],p['L'];a=z['pred'][i];r=m[p['ref']];b=m[:n];w=~b.any(0);c=b.all(0);f=~m.any(0);g=m.all(0)
  rows.append([s,n,L,a.sum(),w.sum(),(a&w).sum(),c.sum(),(~a&c).sum(),(a&~r).sum(),(~a&r).sum(),r.sum(),b.sum(1).max(),z['repeat'][i].sum(),(a&f).sum(),(~a&g).sum(),len(set(p['path'][:L]))])
with open('counts.csv','w') as h:
 wr=csv.writer(h);wr.writerow('seed n depth correct wrong_all rescued correct_all destroyed ref_rescue ref_harm ref_correct best_correct repeat_correct rescue_fixed32 harm_fixed32 used'.split());wr.writerows(rows)
for n in [2,4,8,16,32]:
 for l in [3,6,12,24,48,96]:
  a=np.array([x for x in rows if x[1:3]==[n,l]]);t=a.sum(0)
  print(n,l,*np.round([t[3]/128,t[4]/8,t[5]/8,100*t[5]/t[4],100*t[7]/t[6],t[8]/8,t[9]/8,t[10]/128,t[11]/128,t[12]/128,t[13]/8,t[14]/8],2),sum(a[:,3]>a[:,11]))
