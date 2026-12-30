"""Image evidence inside the segmented silhouette. White skating boots in this program
can be localized independently of hip/knee labelling, including elevated boots.
Only use this cue on productions configured for white boots. Other videos fall back
to the two keypoint views and endpoint heatmaps.
"""
from pathlib import Path
import numpy as np,cv2
from .util import read_many,get,jpg,label
from .timeline import load
from .mask import load_seg,invert
from .bg import config
from .skeleton import norm,unit
from .body import read_body
from .events import read_motion
def components(mask,image,A,k):
    # Compute connected components at equal scale in metres when possible.
    rgb=image.astype('f')
    b,g,r=rgb.transpose(2,0,1)
    low=rgb.min(-1)
    high=rgb.max(-1)
    bright=np.clip((low-145.)/57.,0,1)*np.clip((50.-np.abs(r-b))/28.,0,1)
    bright*=np.clip((67.-high+low)/40.,0,1)
    sc=k*A[0,0]
    depth=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    bright*=np.clip((depth-.004*sc)/max(1,sc*.012),0.,1)
    px=bright>.26
    opened=cv2.morphologyEx(px.astype('u1'),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    dilate=cv2.morphologyEx(opened,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    n,z,stats,centers=cv2.connectedComponentsWithStats(dilate)
    candidates=[]
    for l in range(1,n):
        x,y,w,h,area=stats[l]
        if area<max(7,.0016*sc**2) or area>.093*sc**2:continue
        p0=bright[y:y+h,x:x+w]*(z[y:y+h,x:x+w]==l)
        v,u=np.nonzero(p0>0.)
        m=p0[v,u]
        points=np.c_[u+x,v+y]
        ctr=np.average(points,0,weights=m)
        a=(points-ctr)/sc
        cov=a.T@(a*m[:,None])/np.sum(m)
        ev,vec=np.linalg.eigh(cov)
        minor,major=np.sqrt(ev.clip(0))
        Q=np.clip(m.sum()/sc**2/.013,0,1)*np.clip((major-.018)/.015,0,1)
        Q*=np.clip((.143-major)/.048,.06,1)*np.clip((.085-minor)/.034,.05,1)
        candidates.append([*invert(A,ctr),*vec[:,1],major,minor,Q])
    boot=np.zeros((4,7))
    z=sorted(candidates,key=lambda p:p[-1],reverse=True)[:4]
    if z:boot[:len(z)]=z
    # Centre of dark hair patch. It is not the centre of the face.
    dark=(1-np.clip((high-43.)/59.,0,1))*np.clip((depth-.008*sc)/(.024*sc),0,1)
    smooth=cv2.GaussianBlur(dark,(0,0),max(.6,min(15,sc*.034)))
    top=cv2.minMaxLoc(smooth)
    hair=np.r_[invert(A,np.array(top[3])),np.clip(top[1]/.72,0,1)]
    return boot,hair
def run():
    seg,A,quality=load_seg()
    T=load()
    k=np.load('work/track.npz')['scale']
    def process(i):
        patch=cv2.warpAffine(get(T.frames[i]),A[i],(256,256))
        return components(seg[i],patch,A[i],k[i])
    boot,hair=map(np.array,zip(*read_many(range(len(A)),process,6)))
    settings=config().get('appearance',{})
    if not settings.get('white_boots',False):boot[:,:,-1]=0
    if not settings.get('dark_hair',False):hair[:,-1]=0
    boot[:,:,-1]*=quality[:,None]
    hair[:,-1]*=quality
    np.savez('work/appearance.npz',ids=T.frames,boots=boot,hair=hair)
    print('boot proposals',np.sum(boot[...,-1]>.25,axis=0),'hair',np.sum(hair[:,-1]>.53))
    match()
def match():
    B=read_body()
    q=np.load('work/appearance.npz')
    k=np.load('work/track.npz')['scale']
    base=q['boots'][:,:,:2]
    d=norm(B.blade.mean(2)[:,:,None]-base[:,None])/k[:,None,None]
    conf=q['boots'][:,:,-1]
    ok=B.blade_conf>.71
    nearest=np.min(d+.25*(conf[:,None]<.23),-1)
    if ok.any():print('to blade centre, metre-equivalent',np.percentile(nearest[ok],[10,50,90,95]).round(3))
if __name__=='__main__':run()
