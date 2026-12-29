import csv,numpy as np,sys
from pathlib import Path
for task in ['digits','sum']:
 if not Path(task+'_policies.csv').exists():continue
 print('\n',task)
 rows=list(csv.DictReader(open(task+'_policies.csv')))
 for m in dict.fromkeys(r['mode'] for r in rows):
  for policy in dict.fromkeys(r['policy'] for r in rows if r['mode']==m):
   a=[r for r in rows if r['mode']==m and r['policy']==policy];n=np.sum([int(r['n']) for r in a])
   def v(k):return np.array([int(r[k]) for r in a])
   gain=v('correct')-v('base');best=v('correct')-v('best')
   print(m,policy,'acc/base/best',*[round(v(k).sum()/n*100,3) for k in ['correct','base','best']],'R/H/new/lost/adopt/changed',*[v(k).sum() for k in ['rescue','harm','new','lost','adopt','changed']],'winBase',sum(gain>0),'winBest',sum(best>0),'medianGainPt',round(np.median(gain/v('n'))*100,3),'rangePt',np.round([min(gain/v('n'))*100,max(gain/v('n'))*100],3))
 p=list(csv.DictReader(open(task+'_probes.csv')))
 for m in dict.fromkeys(r['mode'] for r in p):
  o=[]
  for ev in ['R','H']:
   a=[r for r in p if r['mode']==m and r['event']==ev and r['category']=='all']
   o.extend(round(np.nanmedian([float(r[k]) for r in a]),3) for k in ['auc','ap','prevalence'])
  print(m,'AUC/AP/prevalence R,H',o)
 print('all-source wrong/right',sum(int(r['wrong_all']) for r in rows if r['mode']=='ensemble'),sum(int(r['right_all']) for r in rows if r['mode']=='ensemble'))
