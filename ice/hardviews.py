"""Additional rotated crops for inverted / foreshortened poses only.
Masks use just spin, angular speed, foreshortening and observation reliability.
"""
import sys
from pathlib import Path
import numpy as np
from .paths import asset


def selection(folder='.'):
    work=Path(folder)/'work'
    with np.load(work/'measure.npz') as q, np.load(work/'motion.npz') as m, np.load(work/'cameras.npz') as c:
        if not np.array_equal(c['ids'],m['ids']):
            raise ValueError('Motion and calibration indices disagree')
        s=q['score'][:,:17]
        pts=q['pts']
        dr=pts[:,5:7].mean(1)-pts[:,11:13].mean(1)
        unusual=(s.mean(1)<.635)|(np.abs(dr[:,0])>.78*np.abs(dr[:,1]))|(dr[:,1]>-.155*q['scale'])
        use=(m['spin']>0)|unusual|(~c['valid'])|(m['flight']>0)
        return c['ids'][use]

def extra3(bs=8):
    from .hmr import evaluate,net,torch
    torch.set_num_threads(4)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    model,joints=net(dev)
    b=np.load('work/boxes.npy')
    ids=selection()
    for a,flip in [(-68,False),(69,True),(169,False)]:
        evaluate(model,joints,ids,b,f'hmr_ax{a}',bs,dev,angle=a,pad=1.39,flip=flip)
def extra2(bs=32):
    from .vit import predict,torch
    from transformers import VitPoseForPoseEstimation
    torch.set_num_threads(4)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float16 if dev=='cuda' else torch.float32
    model=VitPoseForPoseEstimation.from_pretrained(str(asset('models/vitpose')),local_files_only=True,dtype=dtype).eval().to(dev)
    ids=selection()
    b=np.load('work/boxes.npy')
    for a,flip in [(-70,False),(68,True),(140,True),(-143,False)]:
        predict(model,dev,ids,b,f'vit_ax{a}',a,1.40,flip,bs=bs)
if __name__=='__main__':
    if len(selection())==0:sys.exit(0)
    if '2d' in sys.argv:extra2()
    elif '3d' in sys.argv:extra3()
    else:
        bs=int(sys.argv[1]) if len(sys.argv)>1 else 8
        extra2(4*bs)
        extra3(bs)
