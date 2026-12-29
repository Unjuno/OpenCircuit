exec(open('layer_test.py').read().split('bs=[[basis')[0])
import pandas as pd
hs=[inputs(m) for m in models]
rows=[]
with torch.no_grad():
 for a,m in enumerate(models):
  baseline=loss(m)
  for j in range(1,4):
   p=hs[a][j]; orig=m.layers[j]; target=orig(p); P=p.flatten(0,1); pm=P.mean(0)
   for b,n in enumerate(models):
    if a==b:continue
    for k,l in enumerate(n.layers):
     q=hs[b][k].flatten(0,1); qm=q.mean(0); u,s,v=torch.linalg.svd((P-pm).T@(q-qm)); R=u@v; scale=s.sum()/(P-pm).square().sum();
     class Stitch(nn.Module):
      def forward(self,h):return ((l((h-pm)@R*scale+qm)-qm)@R.T)/scale+pm
     st=Stitch(); pred=l(p); aligned=st(p); denom=(target-p).square().mean().item()+1e-9
     scores=[-(P-q).square().mean().item(),-((P-pm)@R*scale+qm-q).square().mean().item(),-(pred-target).square().mean().item()/denom,-(aligned-target).square().mean().item()/denom]
     m.layers[j]=l; raw=loss(m)-baseline; m.layers[j]=st; al=loss(m)-baseline; m.layers[j]=orig
     rows.append([a,j,b,k,*scores,raw,al])
df=pd.DataFrame(rows,columns=['target','position','donor','layer','raw_input','aligned_input','raw_local','aligned_local','raw_loss','aligned_loss']);df.to_csv('layer_next.csv',index=False)
print(df.corr(method='spearman').loc[['raw_input','aligned_input','raw_local','aligned_local'],['raw_loss','aligned_loss']]);print(df[['raw_loss','aligned_loss']].agg(['mean','median']));print('improved', (df.aligned_loss<df.raw_loss).mean())
