"""ViTPose++ independent view observations. Input and heatmap endpoints follow UDP."""
from .hmr import image_tensor,batch,SAMPLE
import sys,time,torch
import numpy as np,cv2
from .util import read_many,get
from .timeline import load
from .rtm import FLIP
from .paths import asset
from scipy.ndimage import gaussian_filter

def input_image(im,box,angle=0,pad=1.25,flip=False):
    wh=np.array([192,256])
    size=wh*max(box[2:4]/wh)*pad
    rot=cv2.getRotationMatrix2D(tuple(map(float,box[:2])),float(angle),1.)
    rot[:,2]-=box[:2]
    rot*=((wh-1)/size)[:,None]
    rot[:,2]+=(wh-1)/2
    if flip:
        rot[0]*=-1
        rot[0,2]+=wh[0]-1
    return cv2.warpAffine(im,rot,tuple(wh)),cv2.invertAffineTransform(rot)
def decode(heatmap,inv):
    B,J,H,W=heatmap.shape
    n=B*J
    h=heatmap.reshape(n,H,W)
    ii=np.arange(n)
    k=h.reshape(n,-1).argmax(axis=-1)
    y,x=k//W,k%W
    scores=h[ii,y,x].copy()
    g=gaussian_filter(h,.8,axes=(1,2),radius=1)
    v=np.pad(np.log(np.clip(g,.001,50)),((0,0),(1,1),(1,1)),mode='edge')
    def q(dx=0,dy=0):return v[ii,y+1+dy,x+1+dx]
    # Unbiased subpixel peak of a locally Gaussian kernel in log space.
    gx,gy=.5*(q(1)-q(-1)),.5*(q(0,1)-q(0,-1))
    xx,yy=q(-1)+q(1)-2*q(),q(0,-1)+q(0,1)-2*q()
    xy=.25*(q(-1,-1)+q(1,1)-q(-1,1)-q(1,-1))
    det=(xx*yy-xy*xy).clip(1.e-5)
    ux,uy=((gy*xy-gx*yy)/det).clip(-.9,.9),((gx*xy-gy*xx)/det).clip(-.9,.9)
    uv=np.stack([(x+ux)*191/(W-1),(y+uy)*255/(H-1),np.ones_like(x)],axis=-1)
    r=np.einsum('bij,bkj->bki',inv,uv.reshape(B,J,3))
    return np.concatenate([r,scores.reshape(B,J,1)],axis=-1)
def predict(model,device,ids,b,tag='vit',angle=0,pad=1.25,flip=False,bs=32):
    out=[]
    def prep(i):return input_image(get(i),b[i],angle,pad,flip)
    t=time.perf_counter()
    with torch.inference_mode():
        for data in batch(read_many(ids,prep,threads=4),bs):
            images,M=zip(*data)
            x=image_tensor(images,device)
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
                y=model(x,dataset_index=torch.zeros(len(x),dtype=torch.long,device=device)).heatmaps
            item=decode(y.float().cpu().numpy(),np.stack(M))
            if flip:item=item[:,FLIP[:17]]
            out.extend(item)
            if len(out)%400<bs or len(out)==len(ids) or len(out)==bs:
                print(tag,len(out),np.percentile(item[:,:,2],[10,50,90]).round(3),round(time.perf_counter()-t,2),flush=True)
    np.savez(f'work/{tag}.npz',ids=ids,pose=np.array(out,'f'))
def run(mode='all',bs=32):
    from transformers import VitPoseForPoseEstimation
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float16 if device=='cuda' else torch.float32
    model=VitPoseForPoseEstimation.from_pretrained(str(asset('models/vitpose')),local_files_only=True,dtype=dtype).eval().to(device)
    ids=load().frames
    b=np.load('work/boxes.npy')
    configs={'base':('vit',0,1.25,False),'flip':('vit_flip',0,1.24,True),'rot':('vit_rot',17,1.34,False),'rot2':('vit_rot2',-17,1.34,True)}
    if mode=='sample':predict(model,device,np.array([i for i in SAMPLE if i<len(b)]),b,'vit_sample',bs=bs)
    else:
        for k,settings in configs.items():
            if mode in ('all',k):predict(model,device,ids,b,*settings,bs=bs)
if __name__=='__main__':run(*sys.argv[1:2],bs=int(sys.argv[2]) if len(sys.argv)>2 else 32)
