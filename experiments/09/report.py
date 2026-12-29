import csv,numpy as np
rows=list(csv.DictReader(open('counts.csv')))
assert len(rows)==160
for m in ['mean','gate','cross','delta','hybrid']:
 for mode in ['guard','raw']:
  a=[r for r in rows if r['method']==m and r['mode']==mode]
  def v(k):return np.array([float(r[k]) for r in a])
  h=v('hits');b=v('best');d=v('new')-v('lost')
  assert np.all(h-b==v('rescue')-v('harm'))
  print(m,mode,*np.round([h.mean()/40,np.median(h)/40,b.mean()/40,(h-b).mean()/40,sum(h>b),*[v(k).sum() for k in ['wrong','new','right','lost','expected']],sum(d>0),sum(d<0),v('yes').min(),v('yes').max()],3))
