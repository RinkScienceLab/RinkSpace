"""Recover endpoint observations missing from conventional foot-keypoint proposals.
Run frozen heatmaps on boot-sized light regions of the tracked silhouette.
"""
from .blade import *
from .body import read_body
from .skeleton import norm,uvpack
from .events import read_motion
def infer(tta=4,files=None):
    A=np.load('work/appearance.npz')['boots']
    B=read_body()
    C,T,M=read(),load(),read_motion()
    K=np.load('work/track.npz')['scale']*B.scale
    nets=[load_net(p) for p in (files or paths())]
    box=A[...,:2].copy()
    q=A[...,-1].copy()
    q[~C.valid&~C.local_body]=0
    ii,jj=np.where(q>.055)
    weights=np.zeros_like(q)
    px=np.zeros((*q.shape,2,2))
    ts=time.perf_counter()
    def sample(ind):
        i,j=ii[ind],jj[ind]
        u,v=box[i,j]
        return patch(get(T.frames[i]),u,v+.024*K[i],K[i]*.47)
    for start in range(0,len(ii),224):
        ind=np.arange(start,min(len(ii),start+224))
        im=np.stack(list(read_many(ind,sample,6)))
        x=torch.as_tensor(im,device=DEV).permute(0,3,1,2)
        r=ensemble(nets,x,tta).cpu().numpy()
        i,j=ii[ind],jj[ind]
        pp=box[i,j].copy()
        pp[:,1]+=.024*K[i]
        v=r[:,:4].reshape(-1,2,2)*K[i,None,None]*.47+pp[:,None]
        px[i,j]=v
        weights[i,j]=r[:,4]
        if start%1120==0:print('boots',start,len(ii),round(time.perf_counter()-ts,1),flush=True)
    print('usable',np.sum(weights>.36))
    np.savez('work/bootviews.npz',ids=T.frames,uv=px,conf=weights,boots=A)
if __name__=='__main__':
    files=None
    if len(sys.argv)>2:
        from .batch.adapt import model_paths
        files=model_paths(sys.argv[2])
    infer(int(sys.argv[1]) if len(sys.argv)>1 else 4,files)
