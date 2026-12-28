"""How many background pixels beat each real cloth panel, before and after using the neighbors."""
import os; from hsi_tools import *
H=os.path.dirname(os.path.abspath(__file__)); X,V,g,RGB,sig,wl=load(H+'/data'); B=V.copy(); n=len(g.Targets_Type)
rc=[(int(g.Targets_rowIndices[i])-1,int(g.Targets_colIndices[i])-1) for i in range(n)]
for i,(r,c) in enumerate(rc): k=8 if g.Targets_Size[i]>3 else 4; B[max(r-k,0):r+k+1,max(c-k,0):c+k+1]=False   # background: away from every panel
rows=[]
for k,t in sig.items():
    A=ace(X,V,t); S=sharpen(prob(A)); M=uniform_filter(A,3)
    for i,(r,c) in enumerate(rc):
        if g.Targets_Type[i]==k.replace('_',' ') and g.Targets_HumanConf[i]<=2:
            w=lambda z:int((z[B]>=z[max(r-2,0):r+3,max(c-2,0):c+3].max()).sum()); rows.append((g.Targets_Size[i],k,int(g.Targets_HumanCat[i]),int(g.Targets_HumanConf[i]),round(A[max(r-2,0):r+3,max(c-2,0):c+3].max(),2),w(A),w(S),w(M)))
print('background pixels',B.sum()); print('size color category confidence ACE | background pixels above: ACE neighbors mean')
for q in sorted(rows,key=lambda q:-q[0]): print(*q)
