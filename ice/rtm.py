"""Independent view-based 133 point (including foot, hand) detections and depth prior."""
from pathlib import Path
import numpy as np,cv2,sys,time
from .detect import session
from .paths import asset
from .util import *
from .timeline import load

FLIP=np.arange(133)
for a,b in ([(j,j+1) for j in range(1,17,2)]+[(j,j+3) for j in range(17,20)]+
            [(j,j+21) for j in range(91,112)]+
            [(23+j,23+k) for j,k in ([(i,16-i) for i in range(8)]+[(i,43-i) for i in range(17,22)]+[(31,35),(32,34),(36,45),(37,44),(38,43),(39,42),(40,47),(41,46),(48,54),(49,53),(50,52),(55,59),(56,58),(60,64),(61,63),(65,67)])]):
    FLIP[a],FLIP[b]=b,a
assert (FLIP[FLIP]==np.arange(133)).all()
def crop(im,box,wh=(288,384),pad=1.25,angle=0.,flip=False):
    center=box[:2]
    factor=min(wh[0]/box[2],wh[1]/box[3])/pad
    M=cv2.getRotationMatrix2D(tuple(map(float,center)),float(angle),float(factor))
    M[:,2]+=np.asarray(wh)*.5-center
    if flip:
        M[0]*=-1
        M[0,2]+=wh[0]-1
    data=cv2.warpAffine(im,M,wh,flags=cv2.INTER_LINEAR)
    return data,cv2.invertAffineTransform(M)
def peak(y):
    # Local quadratic sub-bin refinement, no averaging between modes.
    y=y[0]
    idx=y.argmax(axis=-1)
    ar=np.arange(len(idx))
    v=y[ar,idx]
    a,b=y[ar,(idx-1).clip(min=0)],y[ar,(idx+1).clip(max=y.shape[-1]-1)]
    sub=.5*(b-a)/np.maximum(2*v-a-b,1.e-6)
    return idx+sub.clip(-.5,.5),v

def infer(net,c,inv,flip=False,bgr=False):
    x=c if bgr else c[:,:,::-1]
    x=(x.astype('f')-np.array([123.675,116.28,103.53],'f'))/np.array([58.395,57.12,57.375],'f')
    out=net.run(None,{'input':np.ascontiguousarray(x.transpose(2,0,1))[None]})
    (u,sx),(v,sy),(d,sz)=map(peak,out)
    xy=np.column_stack([u*.5,v*.5,np.ones_like(v)])@inv.T
    z=(d/(out[-1].shape[-1]*.5)-1)*2.1744869
    z-=np.mean(z[11:13])
    scores=np.minimum(sx,sy)
    results=np.column_stack([xy,z,scores,sz])
    return results[FLIP] if flip else results
def trial():
    net=session(str(asset('models/rtmw3d.onnx')))
    b=np.load('work/boxes.npy')
    for i in [0,96,190,311,503,810,872,1512,2390,3045,3456,4911,5144]:
        c,M=crop(get(i),b[i])
        z=infer(net,c,M)
        y=infer(net,c,M,bgr=True)
        print(i,'RGB,BGR',np.round([z[:23,3].mean(),y[:23,3].mean()],3),np.round(z[[0,5,6,11,12,15,16,17,20],2],3))
        if i==190:print(z[:23].round(3))
def run(flip=False,pad=1.25,angle=0,bgr=False,tag='rtm',ids=None):
    net=session(str(asset('models/rtmw3d.onnx')))
    b=np.load('work/boxes.npy')
    if ids is None:ids=load().frames
    out=np.zeros((len(ids),133,5),'f')
    start=time.perf_counter()
    def prep(i):return crop(get(i),b[i],pad=pad,flip=flip,angle=angle)
    for j,(i,(c,M)) in enumerate(zip(ids,read_many(ids,prep,threads=2))):
        out[j]=infer(net,c,M,flip,bgr)
        if j%150==0:
            print(j,i,round(out[j,:23,3].mean(),3),round(time.perf_counter()-start,1),flush=True)
        if j%500==499:np.savez(f'work/{tag}_partial.npz',ids=ids[:j+1],pose=out[:j+1])
    save_complete(tag,ids,out)
    print(tag,len(ids),np.percentile(out[:,:23,3].mean(1),[0,1,5,10,50,90,99]))

def save_complete(tag,ids,pose):
    final=Path(f'work/{tag}.npz')
    np.savez(final,ids=ids,pose=pose)
    with np.load(final,allow_pickle=False) as check:
        if len(check['ids'])!=len(ids) or check['pose'].shape!=pose.shape:
            raise RuntimeError(f'Incomplete archive {final}')
    Path(f'work/{tag}_partial.npz').unlink(missing_ok=True)
if __name__=='__main__':
    if len(sys.argv)==1:run()
    elif sys.argv[1]=='trial':trial()
    elif sys.argv[1]=='flip':run(flip=True,pad=1.21,tag='rtm_flip')
    elif sys.argv[1]=='extra':
        run(angle=12,pad=1.27,tag='rtm_rot')
        run(angle=-12,pad=1.27,tag='rtm_rot2',flip=True)
