"""Project static floor markings from the solved camera into a common world chart."""
from .calibrate import *
def patch(roi,out,ref='main',tag='cal',res=100,stride=13):
    x0,y1,x1,y0=roi
    ids,cam=unpack(ref,tag)
    d=np.load(f'work/{tag}_{ref}.npz')
    c=d['center']
    if c.ndim==1:c=np.tile(c,(len(ids),1))
    box=read_boxes()
    a,b=np.meshgrid(np.arange(round((x1-x0)*res))/res+x0,y1-np.arange(round((y1-y0)*res))/res)
    xyz=np.stack([a,b,np.zeros_like(a)],axis=-1).astype('f')
    values=[]
    ids0=np.arange(0,len(ids),stride)
    approx=xyz[::50,::50].reshape(-1,3)
    p=project(approx[None],cam[ids0,None],c[ids0,None])
    ok=np.max(np.abs(p-CENTER)/[960,540],axis=-1)<1.0
    n=ok.sum(axis=-1)
    ids0=ids0[n>len(approx)*.075]
    X=np.zeros((*a.shape,3),'f')
    W=np.zeros(a.shape,'f')
    print('patch frames',len(ids0),flush=True)
    for i,im in zip(ids0,read_many(ids[ids0])):
        T=cam[i].astype('f')
        uv=project(xyz,T,c[i].astype('f')).astype('f')
        good=mask_points(ids[i],uv.reshape(-1,2),box).reshape(a.shape)&((xyz-c[i])@basis(T)[2]>1)
        # blend near-central measurements, reject overexposed pixels
        sm=cv2.remap(im,uv,None,cv2.INTER_LINEAR)
        q=(1.06-np.maximum(abs(uv[:,:,0]-960)/960,abs(uv[:,:,1]-540)/540)**4).clip(.0,1.)
        w=(good*q*np.exp((T[3]-8.3)*.8)*np.clip((250-sm[:,:,2].astype('f'))*.02,.1,1))
        W+=w
        X+=sm*w[...,None]
    photo=(X/np.maximum(W[:,:,None],1.e-8)).clip(0,255).astype('u1')
    jpg(out,photo)
    return photo
if __name__=='__main__':
    patch([-6,8,8,-6],'mid',stride=32)
    patch([-23,3,-10,-3],'left',stride=4)
