"""Weak targets placed in a real hyperspectral scene: ACE alone, with neighbors, and a 3 x 3 average."""
import os; os.environ.update(OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from hsi_tools import *; from multiprocessing import Pool
H=os.path.dirname(os.path.abspath(__file__)); X,V,g,RGB,sig,wl=load(H+'/data'); t=sig['pea_green']
V=V.copy()                                       # leave out the real panels of the same color
for i in range(64):
    if g.Targets_Type[i]=='pea green': r,c=int(g.Targets_rowIndices[i])-1,int(g.Targets_colIndices[i])-1; V[max(r-3,0):r+4,max(c-3,0):c+4]=False
def scene(frac,size,seed,n=15):
    r=np.random.default_rng(seed); Y=X.copy(); T=np.zeros(V.shape,bool); c=0
    while c<n:
        i,j=r.integers(3,V.shape[0]-size-3),r.integers(3,V.shape[1]-size-3)
        if V[i-2:i+size+2,j-2:j+size+2].all() and not T[i-4:i+size+4,j-4:j+size+4].any(): T[i:i+size,j:j+size]=True; c+=1
    Y[T]=(1-frac)*Y[T]+frac*t; return Y,T
def job(q):
    frac,size,seed,a=q; Y,T=scene(frac,size,seed); A=ace(Y,V,t); return [pd_at(z,T,V,fa) for fa in (1e-4,1e-3) for z in (A,sharpen(prob(A,a)),uniform_filter(A,3))]
if __name__=='__main__':
    N=30; FR=(.05,.1,.15,.2,.25,.3,.4,.5,.6); SZ=(1,2,3,4,5,7); AA=(5,10,14.2,20,40)
    Q=[(f,3,s,14.2) for f in FR for s in range(N)]+[(.2,z,s,14.2) for z in SZ for s in range(N)]+[(.2,3,s,a) for a in AA for s in range(N)]+[(.4,z,s,14.2) for z in SZ for s in range(N)]
    with Pool(10) as P: R=np.array(P.map(job,Q,chunksize=5)).reshape(-1,N,6)
    m=R.mean(1); se=R.std(1)/N**.5; i=len(FR); j=i+len(SZ); k=j+len(AA); np.savez(H+'/results/experiments.npz',FR=FR,SZ=SZ,AA=AA,fr=m[:i],frse=se[:i],sz=m[i:j],aa=m[j:k],sz4=m[k:])
    np.set_printoptions(precision=2,suppress=True); print('cols: raw,neighbors,mean @1e-4 then @1e-3'); print('fraction\n',np.c_[FR,m[:i]],'\nsize at 20%\n',np.c_[SZ,m[i:j]],'\nslope a\n',np.c_[AA,m[j:k]],'\nsize at 40%\n',np.c_[SZ,m[k:]],'\nmax se',se.max())
