"""Transfer markings through an orthomosaic to register the two high cameras.
The localization uses image correlation on ice patches with skater and OSD removed.
Only the supplied program needs these chart extents and the two-PTZ initialization.
"""
import numpy as np,cv2,sys
from pathlib import Path
from .mapref import patch
from .ptz import project,basis
from .features import mask_points
from .util import get,read_many,write_json,jpg
from .bg import read_boxes
from .cameras import summarize
R=86
AREAS={'mid':[-6.2,8.2,7.,-6.8],'left':[-22.8,2.5,-11.8,-3.]}
def mosaic():
    for name,area in AREAS.items():patch(area,'floor_'+name,tag='survey',stride=24 if name=='mid' else 9,res=R)
def resample(world,cam,c):
    # Evaluate the smooth optical map on a 4-pixel lattice and bilinearly upsample.
    h,w=world.shape[:2]
    sm=world[::4,::4]
    uv=project(sm,cam,c).astype('f')
    sx,sy=np.meshgrid(np.arange(w,dtype='f')*.25,np.arange(h,dtype='f')*.25)
    return cv2.remap(uv,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def photo(im,sigma):
    return cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(0,0),sigma)
def template(name):
    image=cv2.imread('work/floor_'+name+'.jpg')
    img=photo(image,2.4 if name=='mid' else 3.1)
    h,w=img.shape
    oy,ox=np.mgrid[0:h,0:w]
    x0,y1,x1,y0=AREAS[name]
    plane=np.stack([x0+ox/R,y1-oy/R,np.zeros_like(oy)],axis=2).astype('f')
    mask=(img>40)&(img<204)&((oy>78)&(oy<h-66))&(ox>57)&(ox<w-57)
    if name=='mid':
        mask&=(ox>74)&(ox<w-78)&((oy>740)|((ox>271)&(ox<875)))
    pts=cv2.goodFeaturesToTrack(img,maxCorners=360,qualityLevel=.006,minDistance=38 if name=='mid' else 46,
                                mask=mask.astype('u1'),blockSize=23)
    return img,plane,pts[:,0].astype(int)
def correlation(img,original,x,y,h,d):
    small=original[y-h:y+h+1,x-h:x+h+1]
    big=img[y-h-d:y+h+d+1,x-h-d:x+h+d+1]
    corr=cv2.matchTemplate(big,small,cv2.TM_CCOEFF_NORMED)
    j,i=np.unravel_index(corr.argmax(),corr.shape)
    if i<1 or i>=d*2 or j<1 or j>=d*2:return None
    peak=corr[j,i]
    if peak<.75:return None
    def shift(a,b):
        return .5*(b-a)/max(1.e-6,2*peak-a-b)
    dx=i-d+shift(corr[j,i-1],corr[j,i+1])
    dy=j-d+shift(corr[j-1,i],corr[j+1,i])
    return dx,dy,float(peak),float(np.std(small)),float(np.std(big[j:j+h*2+1,i:i+h*2+1]))
def find(key,stride=4):
    ref=np.load('work/survey_'+key+'.npz')
    ids,c,cam=ref['ids'],ref['center'],ref['cam']
    boxes=read_boxes()
    data={name:template(name) for name in (['mid','left'] if key=='wide' else ['mid'])}
    def one(i):
        image=get(ids[i])
        rows=[]
        for name,(img,plane,pts) in data.items():
            p=plane[pts[:,1],pts[:,0]].astype('d')
            pix=project(p,cam[i],c[i])
            ok=mask_points(ids[i],pix,boxes)&(((p-c[i])@basis(cam[i])[2])>1.)
            if not ok.any():continue
            uv=resample(plane,cam[i],c[i])
            affine=cv2.remap(image,uv,None,cv2.INTER_LINEAR)
            other=photo(affine,2.45 if key=='overhead' else 2.1)
            for idx in np.where(ok)[0]:
                x,y=pts[idx]
                hh,dd=(30,18) if name=='mid' else (34,21)
                corners=uv[y-hh:y+hh+1:2*hh,x-hh:x+hh+1:2*hh].reshape(-1,2)
                if not np.all(mask_points(ids[i],corners,boxes)):continue
                out=correlation(other,img,x,y,hh,dd)
                if out is None:continue
                dx,dy,quality,s1,s2=out
                if min(s1,s2)<7.:continue
                real=p[idx]+[dx/R,-dy/R,0.]
                hit=project(real,cam[i],c[i])
                rows.append([ids[i],*p[idx],*hit,quality,dx/R,-dy/R,idx+1000*int(name=='left'),*pix[idx]])
        return np.array(rows).reshape(-1,12)
    ix=np.unique(np.r_[np.arange(0,len(ids),stride),len(ids)-1])
    matches=np.vstack(list(read_many(ix,one,4)))
    np.save('work/floor_'+key+'.npy',matches)
    for ts in np.unique(matches[:,0])[::5]:
        z=matches[matches[:,0]==ts]
        print(int(ts),len(z),'median cm',np.median(z[:,7:9],0).round(3)*100,'p90 cm',np.percentile(abs(z[:,7:9]),90,axis=0).round(3)*100,'px',np.percentile(np.linalg.norm(z[:,10:]-z[:,4:6],axis=1),[50,90]).round(2))
    return matches
if __name__=='__main__':
    if '--reuse' not in sys.argv:mosaic()
    for key in ['wide','overhead']:find(key)
