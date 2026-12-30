"""Screen for unusually long motion steps *inside* a constant-PTS shot.

Measure camera motion on the static background, then measure foreground
displacement relative to that motion. The two tests share the background
transform. Neither is sufficient to infer a camera timestamp. Emit candidates
for review and a record for each explicit step, never change the clock here.
"""
import numpy as np
from ice.timeline import acquisition_steps
from .tripod import flow_errors,view_inputs


def step_ratio(x):
    """Project onto adjacent velocities, using one-sided values at the ends."""
    x=np.asarray(x,float)
    if len(x)<3:
        raise ValueError('Need at least three motion intervals')
    base=(np.roll(x,1,axis=0)+np.roll(x,-1,axis=0))*.5
    base[0]=.65*x[1]+.35*x[2]
    base[-1]=.65*x[-2]+.35*x[-3]
    power=(base*base).sum(-1)
    ratio=(base*x).sum(-1)/np.maximum(power,1.e-4)
    return ratio,np.sqrt(power)


def ratios(mats,uv):
    # LK reports a similarity on a 1920 x 1080 image. Represent zoom by
    # the change of scale at a radius of 560 pixels about the screen centre.
    aff=mats[:,:2,:2]
    scale=np.sqrt(np.abs(np.linalg.det(aff)))
    if not (np.isfinite(mats).all() and (scale>0).all()):
        raise ValueError('Invalid registration transform')
    xy=mats[:,:2]@np.array([960.,540.,1.])-[960,540]
    bg,speed=step_ratio(np.c_[xy,560.*np.log(scale)])
    body=uv[1:]-uv[:-1]@aff.transpose(0,2,1)-mats[:,:2,2][:,None]
    joints,_=step_ratio(body)
    return bg,speed,np.median(joints,axis=1)


def outline_steps(views,filename='work/seg.npz'):
    """A separate image check without the background motion or keypoint tracks.

    Compare the 75th percentile of bidirectional silhouette distances with
    three neighbouring intervals on each available side. Never set a clock
    from this ratio. A turning or almost stationary skater need not preserve it.
    """
    import cv2
    from scipy.spatial import cKDTree
    with np.load(filename,allow_pickle=False) as seg:
        ids=seg['ids']
        masks=seg['masks']
        aff=seg['affine']
        scores=seg['score']

    def contour(j):
        binary=np.unpackbits(masks[j],axis=-1)
        outlines,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        pieces=[x[:,0] for x in outlines if len(x)>15]
        if not pieces:
            return
        return (np.concatenate(pieces)-aff[j,:,2])/aff[j,0,0]

    def shift(a,b):
        if a is None or b is None:
            return None
        return float(np.percentile(np.r_[cKDTree(a).query(b)[0],cKDTree(b).query(a)[0]],75))

    rows=[]
    for shot in views:
        start,stop=np.searchsorted(ids,shot['range'])
        for f,n in shot.get('acquisition_steps',[]):
            k=np.searchsorted(ids,f)
            if not (start<k<stop and ids[k]==f):
                raise ValueError('Unexpected image index for the silhouette measurement')
            j=np.arange(max(start,k-4),min(stop,k+4))
            xy=[contour(i) for i in j]
            values=[shift(a,b) for a,b in zip(xy,xy[1:])]
            focus=int(k-j[0]-1)
            neighbors=[x for t,x in enumerate(values) if t!=focus and x is not None]
            reference=float(np.median(neighbors)) if neighbors else None
            ratio=values[focus]/reference if values[focus] is not None and reference else None
            rows.append(dict(frame=f,step=n,first_frame=int(ids[j[0]]),p75_px=values,
                             neighbour_median_px=reference,ratio=ratio,mask_score_min=float(scores[j].min())))
    return rows


def inspect(c,rate,views,uv):
    checks=[]
    tested=0
    for i,v in enumerate(views):
        if v['type']!='ptz':
            continue
        ids,mats,ob,_=view_inputs(v)
        positions=np.flatnonzero(c.shot==i)
        if not np.array_equal(ids,c.ids[positions]):
            raise ValueError('Different camera and background sampling')
        if len(ids)<4:
            continue
        tested+=len(mats)
        steps=acquisition_steps(v,ids,rate)
        bg,velocity,body=ratios(mats,uv[positions,:17])
        candidate=(bg>1.55)&(velocity>2.3)&(body>1.45)
        for k in np.flatnonzero(candidate|(steps!=1)):
            a,b=map(int,ids[k:k+2])
            pair=ob[(ob[:,0]==a)&(ob[:,1]==b)]
            err=flow_errors(ids,c.cam[positions],pair)
            checks.append(dict(frames=[a,b],background_ratio=float(bg[k]),body_ratio=float(body[k]),
                               typical_motion_px=float(velocity[k]),candidate=bool(candidate[k]),
                               step=int(steps[k]),flow_matches=len(pair),
                               flow_median_px=float(np.median(err)) if len(err) else None))
    return dict(tested_intervals=tested,candidates=sum(r['candidate'] for r in checks),checks=checks,
                method='Within PTZ shots only. Project centre motion and zoom onto adjacent intervals. '
                       'Check median across 17 body points after removing the same background motion. '
                       'Candidate requires a background ratio >1.55, reference motion >2.3 px, and '
                       'body ratio >1.45. These are motion diagnostics, not measured exposure times.')


if __name__=='__main__':
    from ice.bg import config
    from ice.cameras import read
    from ice.timeline import load
    report=inspect(read(),float(load().rate),config()['views'],np.load('work/measure.npz')['pts'])
    print(report['tested_intervals'],'intervals,',report['candidates'],'candidates')
    for row in report['checks']:
        print(row['frames'][1],'background %.2f, body %.2f, configured %d' %
              (row['background_ratio'],row['body_ratio'],row['step']))
