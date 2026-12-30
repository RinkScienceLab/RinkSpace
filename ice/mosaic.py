"""Orthographic and cylindrical diagnostics for the recovered camera, from this source only."""
from .rink import *

def mosaic(key,tag='cal',kind='floor',res=50,show_grid=True,stride=14):
    src=np.load(f'work/{tag}_{key}.npz')
    ids,a,c=src['ids'],src['cam'],src['center']
    if c.ndim==1:c=np.tile(c,(len(a),1))
    if kind=='floor':
        W,H=int(60*res),int(30*res)
        x,y=np.meshgrid(np.arange(W)/res-30,15-np.arange(H)/res)
        xyz=np.stack([x,y,np.zeros_like(x)],-1)
    elif kind=='wall':
        W,H=int(134*res),int(3*res)
        # Around the rounded perimeter from the far centre, both directions.
        t=np.arange(W)/res-67
        u=np.abs(t)
        r=config()['dimensions'][2]
        p=30-r
        d=np.clip((u-p)/r,0,np.pi/2)
        s=np.clip(u-p-r*np.pi/2,0,30-2*r)
        b=(u-p-r*np.pi/2-s).clip(0,r*np.pi/2)/r
        x=np.sign(t)*(u.clip(0,p)+r*np.sin(d)-r*(1-np.cos(b)))
        y=15-r*(1-np.cos(d))-s-r*np.sin(b)
        z=2-np.arange(H)/res
        xyz=np.stack(np.broadcast_arrays(x[None],y[None],z[:,None]),-1)
    else:
        raise ValueError(kind)
    boxes=read_boxes()
    cam_indices=np.arange(0,len(ids),stride)
    im=np.zeros((H,W,3),np.uint8)
    weight=np.zeros((H,W),'f')
    for k,f in zip(cam_indices,read_many(ids[cam_indices])):
        i=ids[k]
        g=a[k]
        R=basis(g)
        grid=xyz[::12,::12]-c[k]
        ok=(grid@R[2]>.2)
        pix=project(grid,g,np.zeros(3))
        ok&=(np.abs(pix[...,0]-960)<1080)&(abs(pix[...,1]-540)<650)
        yy,xx=np.where(ok)
        if not len(yy):continue
        window=np.s_[max(0,yy.min()*12-20):yy.max()*12+21,max(0,xx.min()*12-20):xx.max()*12+21]
        sub=xyz[window]
        p=project(sub,g,c[k]).astype('f')
        good=mask_points(i,p.reshape(-1,2),boxes).reshape(p.shape[:2])&((sub-c[k])@R[2]>.2)
        w=(2-((p[...,0]-960)/1030)**2-((p[...,1]-540)/650)**2)*np.exp(g[3]*.5)
        use=good&(w>weight[window])
        if not use.any():continue
        sampled=cv2.remap(f,p,None,cv2.INTER_LINEAR)
        weight[window][use]=w[use]
        im[window][use]=sampled[use]
    if show_grid:
        for xx in range(0,W,res):
            v=xx//res-W//res//2
            cv2.line(im,(xx,0),(xx,8),(100,225,200),1)
            if v%5==0:label(im,v,xx,20)
        for yy in range(0,H,res):
            v=(15 if kind=='floor' else 2)-yy//res
            cv2.line(im,(0,yy),(9,yy),(100,225,200),2)
            if v%5==0:label(im,v,3,yy)
    jpg(f'{kind}_{key}_{tag}',im,96)
if __name__=='__main__':
    mosaic(*sys.argv[1:4],res=int(sys.argv[4]))
