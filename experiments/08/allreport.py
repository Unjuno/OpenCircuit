import csv,numpy as np,json
rows=list(csv.DictReader(open('combined.csv')))
assert len(rows)==480
print('failed fits',sum(not t[-1] for s in range(801,817) for t in json.load(open(str(s)+'.json'))[1]))
for n in (2,4,8,16,32):
 for m in ('serial','auto','parallel','learned','hidden','gates'):
  a=[r for r in rows if int(r['n'])==n and r['method']==m]
  def v(k):return np.array([int(r[k]) for r in a])
  h=v('hits');b=v('best_hits');d=h-b;yes=v('yes')
  assert np.all(d==v('rescue')-v('harm'))
  print(n,m,*np.round([h.mean()/16,np.median(h)/16,b.mean()/16,d.mean()/16,np.median(d)/16,(h-v('ref_hits')).mean()/16],3),sum(d>0),sum(d==0),sum(abs(yes-800)>=720),sum(abs(yes-800)==800),*[v(k).sum() for k in 'rescue harm wrong_all new right_all lost'.split()])
