"""Central performer tracking by YOLOX, temporal association and shot-aware interpolation."""
import numpy as np, cv2, time, os
from .util import get, probe, read_many, shots
from .timeline import load
from .paths import asset
from scipy.ndimage import median_filter,gaussian_filter1d
def session(path,threads=6):
    import onnxruntime as ort
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=threads
    opt.inter_op_num_threads=1
    providers=['CPUExecutionProvider']
    if 'CUDAExecutionProvider' in ort.get_available_providers() and os.getenv('CPU')!='1':
        import torch
        if torch.cuda.is_available():
            _=torch.zeros((2,2),device='cuda')
            providers.insert(0,('CUDAExecutionProvider',dict(cudnn_conv_algo_search='HEURISTIC')))
    net=ort.InferenceSession(path,sess_options=opt,providers=providers)
    print('Using',net.get_providers(),flush=True)
    return net

class Detector:
    def __init__(self):
        self.net=session(str(asset('models/yolox.onnx')))
        self.name=self.net.get_inputs()[0].name
        self.grids=np.concatenate([np.stack(np.meshgrid(np.arange(640//s),np.arange(640//s)),-1).reshape(-1,2) for s in [8,16,32]])
        self.strides=np.repeat([8,16,32],[(640//s)**2 for s in [8,16,32]])[:,None]
    def run(self,im,ratio=.64):
        H,W=im.shape[:2]
        x0=int((1-ratio)*W/2)
        crop=im[:,x0:W-x0]
        r=640/max(crop.shape[:2])
        resize=cv2.resize(crop,(round(crop.shape[1]*r),round(H*r)))
        data=np.full((640,640,3),114,'f')
        data[:resize.shape[0],:resize.shape[1]]=resize
        out=self.net.run(None,{self.name:np.ascontiguousarray(data.transpose(2,0,1))[None]})[0][0]
        scores=out[:,4]*out[:,5]
        keep=scores>.04
        scores=scores[keep]
        xy=(out[keep,:2]+self.grids[keep])*self.strides[keep]/r+[x0,0]
        wh=np.exp(out[keep,2:4])*self.strides[keep]/r
        idx=cv2.dnn.NMSBoxes(np.c_[xy-.5*wh,wh].tolist(),scores.tolist(),.04,.55)
        idx=np.asarray(idx,dtype=int).ravel()
        boxes=np.c_[xy,wh,scores][idx]
        if not len(idx):return boxes
        # cost favours the central, full-size foreground performer
        score=np.log(boxes[:,4])+np.log(np.maximum(boxes[:,3],boxes[:,2]*.65)/H)*.65
        score-=.5*(((boxes[:,0]/W-.5)/.125)**2+((boxes[:,1]/H-.565)/.25)**2)
        return boxes[np.argsort(-score)[:12]]
def detect(stride=1):
    T=load()
    ids=T.frames[::stride]
    det=Detector()
    out=np.zeros((len(ids),12,5),'f')
    start=time.perf_counter()
    for j,(i,im) in enumerate(zip(ids,read_many(ids))):
        boxes=det.run(im,1.0 if i<100 else .68)
        out[j,:len(boxes)]=boxes
        if j%100==0:
            print(j,i,boxes[:1].round(2),round((time.perf_counter()-start),2),flush=True)
        if j%500==499: np.savez('work/partial.npz',ids=ids[:j+1],boxes=out[:j+1])
    np.savez('work/det.npz',ids=ids,boxes=out)
    choose()
def choose():
    T=load()
    ds=np.load('work/det.npz')
    ids,boxes=ds['ids'],ds['boxes']
    meta=probe()
    W,H=meta['width'],meta['height']
    out=np.empty((len(T.pts),5))
    for a,b in shots():
        mask=(ids>=a)&(ids<b)
        sub=boxes[mask].astype(float)
        xy=sub[:,:,:2]
        size=np.maximum(np.linalg.norm(sub[:,:,2:4],axis=2),1)
        cost=-np.log(np.maximum(1.e-6,sub[:,:,4]))-.8*np.log(size/H)
        cost+=.5*(((xy[:,:,0]/W-.5)/.12)**2+((xy[:,:,1]/H-.555)/.25)**2)
        cost=np.c_[cost,np.full(len(xy),4.6)]
        paths=[]
        acc=cost[0]
        for j in range(1,len(sub)):
            d=np.linalg.norm(xy[j,:,None,:]-xy[j-1,None,:,:],axis=2)/(.16*H)
            transition=(np.log(size[j,:,None]/size[j-1,None,:])*3.2)**2+d**2
            transition=np.pad(transition,((0,1),(0,1)),constant_values=1.75)
            transition[-1,-1]=0
            e=acc[None]+np.minimum(20,transition)
            paths.append(e.argmin(1))
            acc=cost[j]+e.min(1)
        selected=[int(acc.argmin())]
        for v in reversed(paths):selected.append(v[selected[-1]])
        selected=np.array(selected[::-1])
        valid=selected<sub.shape[1]
        track=sub[np.where(valid)[0],selected[valid]]
        good=ids[mask][valid]
        if not valid.any(): raise ValueError('No subject candidates for shot at '+str(a))
        print('shot',a,'skipped',(~valid).sum(),ids[mask][~valid][:25],'range',track.min(0).round(1),track.max(0).round(1))
        for k in range(4):out[a:b,k]=np.interp(T.idx[a:b],T.idx[good],track[:,k])
        out[a:b,4]=0
        out[good,4]=track[:,4]
    import json
    from pathlib import Path
    if Path('program.json').exists():
        profile=json.loads(Path('program.json').read_text(encoding='utf8'))
        if profile.get('sha256')==meta['sha256']:
            for i,box in profile.get('box_edits',{}).items():out[int(i)]=box
    np.save('work/boxes.npy',out[T.frames][T.idx])
if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='choose': choose()
    else:detect(int(sys.argv[1]) if len(sys.argv)>1 else 1)
