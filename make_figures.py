"""Figures and animation for the post. Run experiments.py first. Needs matplotlib and imageio-ffmpeg too."""
import os,subprocess; from experiments import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':13,'axes.spines.top':False,'axes.spines.right':False}); O=H+'/results/'
BL,OR,GR,PU,DK='#257de0','#e0601c','#00936f','#7a4fb5','#191919'
def save(f,n,**k): f.savefig(O+n,bbox_inches='tight',facecolor='white',**k); plt.close(f)
def main():
    rgb=np.clip(RGB,0,1); Y,T=scene(.15,3,4); A=ace(Y,V,t); N=sharpen(prob(A)); res={}
    def cut(z,want=.8):
        a,b=roc(z,T,V); i=np.searchsorted(b,want-1e-9); th=np.sort(z[V])[::-1][i]; return z>=th
    for k,z in (('ACE alone',A),('With neighbors',N)): d=cut(z)&V; res[k]=d; print(k,'false alarms at 80%',int((d&~T).sum()),'found',int((d&T).sum()),'of',int(T.sum()))
    def spots(a,d):
        a.imshow(rgb*.62); y,x=np.nonzero(d&~T); a.plot(x,y,'s',color='#ff6a1f',ms=3.8,mew=0); y,x=np.nonzero(d&T); a.plot(x,y,'s',color='#5cf0b8',ms=3.8,mew=0); a.set(xticks=[],yticks=[],xlim=(0,336),ylim=(324,0)); [q.set_visible(False) for q in a.spines.values()]
    f,ax=plt.subplots(1,2,figsize=(16,9)); 
    for a,(k,d) in zip(ax,res.items()): spots(a,d); a.set_title(k,fontsize=26)
    f.text(.36,.045,'■ target',color='#00936f',fontsize=20,ha='center'); f.text(.62,.045,'■ false alarm',color='#e0601c',fontsize=20,ha='center'); f.subplots_adjust(.015,.09,.985,.92,.03); f.savefig(O+'main.png',dpi=100,facecolor='white'); plt.close(f)
    # neighbours
    f,ax=plt.subplots(1,5,figsize=(13,3.1)); cs=[('Corner of a target\n3 in a row: yes',(0,0,0,1,1,1,0,0),1),('Edge of a target\n5 in a row: yes',(0,0,0,1,1,1,1,1),1),('Middle of a target\nall 8: yes',(1,)*8,1),('Alone\n0: no',(0,)*8,0),('Scattered\n3, not in a row: no',(1,0,0,1,0,0,1,0),0)]
    for a,(ti,v,g_) in zip(ax,cs):
        a.add_patch(Rectangle((1,1),1,1,fc=DK,ec='white',lw=2)); a.text(1.5,1.5,'x',color='white',ha='center',va='center',fontsize=18)
        for k,(i,j) in enumerate(OFF): a.add_patch(Rectangle((1+j,1+i),1,1,fc=(GR if g_ else OR) if v[k] else '#e9edf2',ec='white',lw=2)); a.text(1.5+j,1.5+i,str(k),ha='center',va='center',color='white' if v[k] else '.45')
        a.set(xlim=(0,3),ylim=(3,0),aspect='equal'); a.axis('off'); a.set_title(ti,fontsize=13)
    save(f,'fig_neighbors.png',dpi=140)
    # results
    d=np.load(O+'experiments.npz'); f,ax=plt.subplots(1,2,figsize=(13,4.8)); L=(('ACE alone',BL,'-'),('With neighbors',OR,'-'),('3 × 3 average',GR,'--'))
    for k,(n,c,l) in enumerate(L): ax[0].plot(100*d['FR'],100*d['fr'][:,k],l,color=c,lw=2.4,marker='o',ms=5,label=n); ax[1].plot(d['SZ'],100*d['sz'][:,k],l,color=c,lw=2.4,marker='o',ms=5)
    ax[0].set(xlabel='Target share of each pixel (%)',ylabel='Target pixels found (%)',title='Targets 3 pixels wide',ylim=(-3,104)); ax[1].set(xlabel='Width of the target (pixels)',title='Target share of 20%',ylim=(-3,104)); ax[0].legend(frameon=False,loc='lower right'); [a.grid(alpha=.25) for a in ax]; save(f,'fig_results.png',dpi=140)
    # animation: walk through the bands
    import imageio_ffmpeg; pts=[('Tree',(130,300),GR),('Red cloth',(165,159),'#c23b22'),('Grass',(125,60),PU),('Pavement',(300,235),'#b8860b')]; W,Hh=1100,560; F=[]
    f=plt.figure(figsize=(W/100,Hh/100),dpi=100)
    for b in range(72):
        f.clf(); a=f.add_axes([.01,.02,.485,.9]); im=X[:,:,b]; lo,hi=np.percentile(im[V],(1,99)); a.imshow(im,cmap='gray',vmin=lo,vmax=hi); a.axis('off'); nm=wl[b]; band='violet and blue' if nm<490 else 'green' if nm<580 else 'yellow and orange' if nm<620 else 'red' if nm<700 else 'infrared'; a.set_title(f'{nm:.0f} nm ({band})',fontsize=16)
        q=f.add_axes([.58,.13,.4,.79])
        for n,(r,c),cc in pts: a.plot(c,r,'o',mfc='none',mec=cc,mew=2.4,ms=13); q.plot(wl,100*X[r-1:r+2,c-1:c+2].mean((0,1)),color=cc,lw=2.2,label=n)
        q.axvline(nm,color=DK,lw=1.2); q.set(xlabel='Wavelength (nm)',ylabel='Light reflected (%)',xlim=(360,1050),ylim=(0,100)); q.legend(frameon=False,loc='upper left',fontsize=12); f.canvas.draw(); z=np.asarray(f.canvas.buffer_rgba())[:,:,:3]
        F.append(z.tobytes()); 
        if b==52: plt.imsave(O+'poster_bands.png',z)
    p=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{Hh}','-r','7','-i','-','-c:v','libx264','-crf','27','-pix_fmt','yuv420p','-movflags','+faststart',O+'bands.mp4'],stdin=subprocess.PIPE); p.communicate(b''.join(F))
if __name__=='__main__': main()
