"""Per-frame silhouette and contour measurements using the single tracked box as a prompt.
No temporal warping of the source. A mask can be dropped if its reprojection is inconsistent.
"""
from pathlib import Path
import numpy as np,cv2,sys,time
from .util import get,jpg,label,read_many
from .timeline import load
from .paths import asset
from .cameras import read

SIZE=256
def square(b,n=1024,pad=1.27):
    L=max(b[2:4])*pad
    sc=n/L
    M=np.array([[sc,0,n*.5-sc*b[0]],[0,sc,n*.5-sc*b[1]]],np.float32)
    w,h=b[2:4]*sc*.51
    return M,np.array([n/2-w,n/2-h,n/2+w,n/2+h],'f')
def infer(quick=False,bs=6):
    from .hmr import batch,image_tensor
    from transformers import Sam2Model
    import torch
    torch.set_num_threads(4)
    gpu='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.bfloat16 if gpu=='cuda' else torch.float32
    net=Sam2Model.from_pretrained(str(asset('models/sam2')),local_files_only=True,dtype=dtype).to(gpu).eval()
    T=load()
    b=np.load('work/boxes.npy')
    sample=[56,99,192,289,612,754,828,857,865,916,1241,1428,1473,1556,1597,1623,1669,1717,2052,2330,2612,2715,2848,2890,2955,3048,3387,3898,4555,4772,4845,4904,4931,4968,5001,5078]
    ids=T.frames if not quick else [i for i in sample if i<len(b)]
    def prep(i):
        M,p=square(b[i])
        im=cv2.warpAffine(get(i),M,(1024,1024))
        return im,p,M
    out=[];marks=[];scores=[]
    t=time.perf_counter()
    with torch.inference_mode():
        for data in batch(read_many(ids,prep,threads=3),bs):
            images,box,mat=zip(*data)
            x=image_tensor(images,gpu)
            box=torch.as_tensor(np.stack(box),device=gpu)[:,None]
            with torch.autocast(device_type=gpu,dtype=dtype,enabled=gpu=='cuda'):
                y=net(x,input_boxes=box,multimask_output=False)
            data=y.pred_masks[:,0,0].float().cpu().numpy()
            out.extend(np.packbits(data>.0,axis=-1))
            marks.extend(mat)
            scores.extend(y.iou_scores[:,0,0].float().cpu().numpy())
            if len(out)%125<bs or len(out)==len(ids) or len(out)==bs:
                print('segment',len(out),'of',len(ids),np.percentile(scores,[5,50,95]).round(2),np.mean(data>0).round(3),round(time.perf_counter()-t,1),flush=True)
    tag='seg_sample' if quick else 'seg'
    A=np.stack(marks)/4
    A[...,2]-=.375
    np.savez_compressed('work/'+tag+'.npz',ids=ids,affine=A,score=scores,masks=np.stack(out))
    preview(tag)
def preview(tag='seg',num=36):
    s=np.load('work/'+tag+'.npz')
    keep=np.linspace(0,len(s['ids'])-1,min(num,len(s['ids']))).astype(int)
    data=np.unpackbits(s['masks'][keep],axis=-1)
    mosaic=[]
    for i,M,a,q in zip(s['ids'][keep],s['affine'][keep],data,s['score'][keep]):
        im=cv2.warpAffine(get(i),M,(SIZE,SIZE))
        im[a==0]=(im[a==0]*.48).astype('u1')
        cv2.drawContours(im,cv2.findContours(a,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(75,240,113),1,cv2.LINE_AA)
        label(im,f'{i} / {q:.2f}')
        mosaic.append(cv2.resize(im,(176,176),interpolation=cv2.INTER_AREA))
    while len(mosaic)%6:mosaic.append(mosaic[-1]*0)
    jpg(tag,np.vstack([np.hstack(mosaic[i:i+6]) for i in range(0,len(mosaic),6)]))
def transforms(mask):
    return cv2.distanceTransform(1-mask,cv2.DIST_L2,5)-cv2.distanceTransform(mask,cv2.DIST_L2,5)
def invert(M,x):
    return (x-M[...,2])/M[...,:1,0]
def load_seg():
    v=np.load('work/seg.npz')
    assert np.array_equal(v['ids'],load().frames)
    return np.unpackbits(v['masks'],axis=-1),v['affine'],v['score']
def contours(step_count=124):
    """Deterministic uniform arclength sampling on long external contours."""
    masks,A,s=load_seg()
    n=len(A)
    polys=np.zeros((n,step_count,2),'f')
    bottom=np.zeros((n,2),'f')
    fill=np.zeros(n)
    for i,a in enumerate(masks):
        loops=cv2.findContours(a,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        points=[x[:,0] for x in loops if len(x)>21]
        if not points:continue
        x=np.vstack(points)
        pts=x[np.arange(step_count)*len(x)//step_count]
        polys[i]=invert(A[i],pts)
        top=x[:,1]>=x[:,1].max()-1
        bottom[i]=invert(A[i],[np.median(x[top,0]),x[:,1].max()])
        fill[i]=a.mean()
    valid=(fill>.012)&(fill<.52)
    np.savez('work/contours.npz',points=polys,bottom=bottom,trust=s*valid,fill=fill)
if __name__=='__main__':
    if 'contours' not in sys.argv:infer('sample' in sys.argv,int(sys.argv[2]) if len(sys.argv)>2 else 6)
    if 'sample' not in sys.argv:contours()
