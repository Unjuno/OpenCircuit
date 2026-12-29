import phase6_compare as q
import numpy as np
r=np.random.default_rng(17)
ms=[q.p.init(r) for _ in range(4)]
b={'ms':ms,'ref':ms[0]}
x=r.normal(size=(8,4,16)).astype('float32')
y=r.integers(0,10,8)
a=r.normal(0,.2,(3,4)).astype('float32')
loss,g=q.selector_grad(b,x,y,a,.8)
for j,k in [(0,1),(1,2),(2,3)]:
    h=.002;ap=a.copy();am=a.copy();ap[j,k]+=h;am[j,k]-=h
    fd=(q.selector_grad(b,x,y,ap,.8)[0]-q.selector_grad(b,x,y,am,.8)[0])/(2*h)
    err=abs(g[j,k]-fd)
    print(j,k,float(g[j,k]),fd,float(err))
    assert err<1e-4
print('PASS')
