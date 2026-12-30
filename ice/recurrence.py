"""Spin clock diagnostic based on repeated appearances of the mask alone.
This is a cross-check within the same film. No pose angles in the selection.
"""
import numpy as np,cv2
from .util import unit,write_json
from .cameras import summarize

def matches(p):
    data=np.load('work/seg.npz')
    all_masks=data['masks']
    diagnostics=[]
    hz=p.hz
    crop=lambda a:cv2.GaussianBlur(cv2.resize(a.astype('f'),(48,48),interpolation=cv2.INTER_AREA),(5,5),.89)
    for s,spin in enumerate(p.M.info['spins']):
        idx=np.where((p.M.spin==s+1)&p.observed)[0]
        if len(idx)<hz*1.2:continue
        mask=np.unpackbits(all_masks[idx],axis=-1)
        m=np.stack(list(map(crop,mask))).reshape(len(idx),-1)
        table=unit(m-m.mean(1,keepdims=True))
        D=table@table.T
        rows=[]
        for k in range(len(idx)):
            # Prefer the first strong recurrence, allowing a later, better peak
            # when the silhouette changes between neighbouring revolutions.
            first=max(4,round(.235*hz))
            last=min(len(idx)-k-2,round(.86*hz))
            if first>last:continue
            t=np.arange(k+first,k+last+1)
            scores=D[k]
            ok=(scores[t]>=scores[t-1])&(scores[t]>=scores[t+1])
            ok&=(scores[t]>.78)&(p.C.shot[idx[t]]==p.C.shot[idx[k]])
            t=t[ok]
            if not len(t):continue
            j=t[np.argmax(scores[t]-.14*(t-k)/hz)]
            a,b,c=scores[j-1:j+2].astype(float)
            if b-np.min(scores[k+max(1,round(.08*hz)):j])<.18:continue
            d=.5*(c-a)/max(1.e-6,2.*b-a-c)
            a0,b0=p.K.take[idx[[k,j]]]
            gap=b0-a0+d
            if (gap<=0 or not p.good[a0:b0+1].all() or not p.good[int(np.clip(b0+np.sign(d),0,len(p.k)-1))]):continue
            yaw=np.interp(b0+d,p.k,p.yaw)
            advance=(yaw-p.yaw[a0])/(2.*np.pi)
            rows.append(dict(start=int(p.C.ids[idx[k]]),end=int(p.C.ids[idx[j]]),peak_score=b,
                             lag_s=gap/hz,rotation_during_lag=advance))
        rotation=np.array([r['rotation_during_lag'] for r in rows])*spin['sign']
        d=abs(rotation-1.)
        check=dict(code=spin['code'],matches=len(rows),rotation_at_return=summarize(rotation),
                   abs_error_from_one_turn=summarize(d),
                   share_within_015=float(np.mean(d<=.15)) if len(d) else None,records=rows)
        diagnostics.append(check)
    return diagnostics
if __name__=='__main__':
    from .kinematics import Program
    rec=matches(Program())
    write_json('work/recurrence.json',rec)
    for r in rec:print({k:v for k,v in r.items() if k!='records'})
