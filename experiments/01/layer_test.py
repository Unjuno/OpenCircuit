import torch, numpy as np, time
from torch import nn
from scipy.stats import spearmanr
import copy, csv
torch.set_num_threads(2); torch.manual_seed(42)
class Model(nn.Module):
 def __init__(self):
  super().__init__(); self.emb=nn.Embedding(16,32); self.pos=nn.Parameter(torch.randn(8,32)*.1); self.layers=nn.ModuleList([nn.TransformerEncoderLayer(32,4,64,dropout=0,batch_first=True,norm_first=True) for _ in range(4)]); self.head=nn.Linear(32,16)
 def forward(self,x):
  h=self.emb(x)+self.pos
  for l in self.layers:h=l(h)
  return self.head(h[:,0])
def batch(n):
 x=torch.randint(16,(n,8)); return x,x[:,1]
base=Model(); models=[]; t=time.time()
for k in range(4):
 m=copy.deepcopy(base) if k<2 else Model(); opt=torch.optim.AdamW(m.parameters(),lr=.003)
 for step in range(100):
  x,y=batch(32); loss=nn.functional.cross_entropy(m(x),y); opt.zero_grad(); loss.backward(); opt.step()
 models.append(m.eval())
x,y=batch(256); xc,yc=batch(128)
@torch.no_grad()
def loss(m):return nn.functional.cross_entropy(m(x),y).item()
@torch.no_grad()
def acc(m):return (m(x).argmax(-1)==y).float().mean().item()
@torch.no_grad()
def basis(l):
 w=torch.cat([l.linear1.weight,l.self_attn.in_proj_weight],0); out=torch.cat([l.linear2.weight,l.self_attn.out_proj.weight],1); return torch.linalg.svd(out,full_matrices=False).U[:,:8],torch.linalg.svd(w,full_matrices=False).Vh[:8].T
@torch.no_grad()
def inputs(m):
 h=m.emb(xc)+m.pos; a=[]
 for l in m.layers:a.append(h);h=l(h)
 return a
bs=[[basis(l) for l in m.layers] for m in models]; hs=[inputs(m) for m in models]; rows=[]
with torch.no_grad():
 for a,m in enumerate(models):
  baseline=loss(m); print('base',a,baseline,acc(m),flush=True)
  for j in range(1,4):
   for b,n in enumerate(models):
    if a==b:continue
    for k in range(4):
     u=bs[a][j-1][0]; v=bs[b][k][1]; s=((u.T@v)**2).sum().item()/8
     p=hs[a][j].flatten(0,1); q=hs[b][k].flatten(0,1); dist=(p-q).square().mean().item()
     orig=m.layers[j]; m.layers[j]=n.layers[k]; delta=loss(m)-baseline; accuracy=acc(m); m.layers[j]=orig
     rows.append([a,j,b,k,s,-dist,delta,accuracy])
with open('layer_results.csv','w') as f:
 w=csv.writer(f);w.writerow(['target','position','donor','donor_layer','static_overlap','negative_activation_mse','loss_delta','accuracy']);w.writerows(rows)
r=np.array(rows);print('n',len(r),'seconds',time.time()-t)
for mask in [np.ones(len(r),bool),r[:,0]!=r[:,2]]:
 for i in [4,5]:print(i,spearmanr(r[mask,i],-r[mask,6]))
for i in [4,5]:
 order=np.argsort(r[:,i]);print('quartiles',i,r[order[-36:],6].mean(),r[order[:36],6].mean())
print('range',r[:,6].min(),r[:,6].max())
