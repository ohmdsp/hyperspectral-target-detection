"""ACE detector, neighbor reasoning, and scoring."""
import numpy as np,scipy.io as sio,itertools
from scipy.ndimage import uniform_filter
def load(D,f='muufl_gulfport_campus_w_lidar_1.mat'):
    h=sio.loadmat(D+'/'+f,struct_as_record=False,squeeze_me=True)['hsi']; s=sio.loadmat(D+'/tgt_img_spectra.mat',struct_as_record=False,squeeze_me=True)['tgt_img_spectra']
    return h.Data.astype(float),h.valid_mask>0,h.groundTruth,h.RGB,dict(zip(s.names,s.spectra.T.astype(float))),s.wavelengths
def ace(X,V,t):
    Y=X[V]; mu=Y.mean(0); C=np.cov(Y.T); W=np.linalg.inv(np.linalg.cholesky(C)); Z=(X-mu)@W.T; s=W@(t-mu); c=(Z@s)/(np.linalg.norm(Z,axis=2)*np.linalg.norm(s)); return np.where(V,np.sign(c)*c*c,0)
def prob(c2,a=14.2,b=2.1): c2=np.clip(c2,0,.9999); x=c2/(1-c2); return (1-np.exp(-a*x))**b
OFF=[(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
def sharpen(p,m=3):
    P=np.pad(p,1); n=np.array([P[1+i:1+i+p.shape[0],1+j:1+j+p.shape[1]] for i,j in OFF]); S=np.prod(n,0)
    for k in range(m,8):
        for i in range(8):
            q=np.ones_like(p)
            for j in range(8): q=q*(n[(i+j)%8] if j<k else 1-n[(i+j)%8])
            S=S+q
    return p*S
def roc(score,truth,V):
    s=score[V]; t=truth[V]; o=np.argsort(-s,kind='stable'); t=t[o]; return np.cumsum(~t)/(~t).sum(),np.cumsum(t)/t.sum()
def pd_at(s,t,V,fa): a,b=roc(s,t,V); return b[max(np.searchsorted(a,fa,side='right')-1,0)]
