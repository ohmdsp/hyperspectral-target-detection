"""Small neural networks against ACE and the neighbor rule, on the same scene.
Train on one half of the scene and test on the other half, then swap. Needs torch.
usage: neural_net.py FOLD(0|1) KIND(pixel|patch) SEED [nocloth]   (nocloth leaves the large cloths out of the test)"""
import sys; from experiments import *; import torch,torch.nn as nn,time
fold,kind,seed=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]); torch.manual_seed(seed); torch.set_num_threads(2); dev='mps' if torch.backends.mps.is_available() else 'cpu'
mid=V.shape[1]//2; L=np.zeros_like(V); L[:,:mid-5]=True; Rr=np.zeros_like(V); Rr[:,mid+5:]=True; TR,TE=(V&L,V&Rr) if fold==0 else (V&Rr,V&L)
BIG=np.zeros_like(V)
for i in range(64):
    if g.Targets_Size[i]>3: a_,b_=int(g.Targets_rowIndices[i])-1,int(g.Targets_colIndices[i])-1; BIG[a_-9:a_+10,b_-9:b_+10]=True
nc=len(sys.argv)>4; TE=TE&~BIG if nc else TE; print('large cloth pixels: train',(BIG&TR).sum(),'test half',(BIG&(L if fold else Rr)).sum())
def whiten(Y,W=None):
    if W is None: mu=Y[V].mean(0); W=(mu,np.linalg.inv(np.linalg.cholesky(np.cov(Y[V].T))))
    Z=(Y-W[0])@W[1].T; s=W[1]@(t-W[0]); s/=np.linalg.norm(s); n=np.linalg.norm(Z,axis=2,keepdims=True); pr=(Z@s)[...,None]
    return np.where(V[...,None],np.concatenate([pr/n*4,pr/3,n/8.5-1,Z/2],2),0).clip(-6,6).astype(np.float32),W
k=3 if kind=='patch' else 1; C=lambda a,b,q:nn.Sequential(nn.Conv2d(a,b,q,padding=q//2),nn.GELU())
net=nn.Sequential(C(75,64,1),nn.Dropout2d(.1),C(64,32,1),C(32,32,k),C(32,32,k),nn.Conv2d(32,1,1)).to(dev)
_,W0=whiten(X); r=np.random.default_rng(100+seed+10*fold); opt=torch.optim.AdamW(net.parameters(),3e-3,weight_decay=1e-2); N=900; sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=N)
F0,_=whiten(X,W0); base=torch.tensor(F0,device=dev).permute(2,0,1)[None]; tm=torch.tensor(TR,device=dev); t0=time.time(); rows,cols=np.nonzero(TR)
for it in range(N):
    P=np.zeros(V.shape,bool); Y=[]; fr=np.zeros(V.shape)
    for _ in range(60):                          # random size and strength every time
        z=int(r.choice([1,2,3,4,5])); q=r.integers(len(rows)); i,j=rows[q],cols[q]
        if i+z<V.shape[0] and j+z<V.shape[1] and TR[i:i+z,j:j+z].all(): P[i:i+z,j:j+z]=True; fr[i:i+z,j:j+z]=r.uniform(.08,.4)
    f=fr[P][:,None]; y=(1-f)*X[P]+f*t; Z=(y-W0[0])@W0[1].T; s=W0[1]@(t-W0[0]); s=s/np.linalg.norm(s); n=np.linalg.norm(Z,axis=1,keepdims=True); pr=(Z@s)[:,None]
    v=torch.tensor(np.concatenate([pr/n*4,pr/3,n/8.5-1,Z/2],1).clip(-6,6).astype(np.float32),device=dev); x=base.clone(); pi,pj=(torch.tensor(q,device=dev) for q in np.nonzero(P)); x[0,:,pi,pj]=v.T; lab=torch.tensor(P,device=dev).float()
    if kind=='patch':
        m=int(r.integers(4)); fl=bool(r.integers(2)); aug=lambda q:torch.rot90(q.flip(-1) if fl else q,m,(-2,-1))
    else: aug=lambda q:q
    o=net(aug(x))[0,0]; la,ma=aug(lab),aug(tm); l=nn.functional.binary_cross_entropy_with_logits(o[ma],la[ma],pos_weight=torch.tensor(5.,device=dev)); opt.zero_grad(); l.backward(); opt.step(); sch.step()
net.eval(); out={}
with torch.no_grad(): q0=net(base)[0,0].cpu().numpy()
TT=TE; top=np.sort(q0[TT])[-30]; fr_,fc_=np.nonzero((q0>=top)&TT); print('30 highest background pixels, on large cloth:',int(BIG[fr_,fc_].sum()),'| rows',np.unique(fr_//20*20,return_counts=True),'cols',np.unique(fc_//20*20,return_counts=True))
for name,frac,size in [('10%',.1,3),('15%',.15,3),('20%',.2,3),('30%',.3,3),('1px 20%',.2,1),('1px 30%',.3,1),('2px 15%',.15,2),('5px 15%',.15,5)]:
    o=[]
    for sd in range(20):
        Y,T=scene(frac,size,1000+sd); A=ace(Y,V,t); S=sharpen(prob(A)); x,_=whiten(Y)
        with torch.no_grad(): n_=net(torch.tensor(x,device=dev).permute(2,0,1)[None])[0,0].cpu().numpy()
        if (T&TE).sum(): o.append([pd_at(z,T,TE,1e-4) for z in (A,S,n_)])
    out[name]=np.mean(o,0)
np.savez(H+f'/results/nn_{kind}_{fold}_{seed}{'_nocloth' if nc else ''}.npz',names=list(out),v=np.array(list(out.values()))); print(kind,fold,seed,'loss %.4f'%l.item(),'%.0fs'%(time.time()-t0),{a:np.round(b,2).tolist() for a,b in out.items()},flush=True)
