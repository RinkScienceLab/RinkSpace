"""Calibration for another production. Coordinate canvas 1920 x 1080, z up, metres.
Anchors carry explicit cameras, or known 3D locations and image observations.
No assumption that a painted mark always has the same physical location.
"""
from pathlib import Path
import math, re
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from .ptz import project,basis,ray,angles,adjust,CENTER,undist
from .bg import temporal,read_boxes,config
from .timeline import load,samples,acquisition_steps
from .util import probe,write_json
from .cameras import summarize

def unpack(R):
    # Inverse of ice.ptz.basis for tilt strictly between -90 and +90 degrees.
    return np.array([np.arctan2(R[2,0],R[2,1]),-np.arcsin(np.clip(R[2,2],-1,1)),
                     np.arctan2(-R[0,2],-R[1,2])])

def known(a,name,view,default=None):
    return a.get(name,view.get(name,default))

def points(a):
    x=np.asarray(a['points'],float)
    if x.ndim!=2 or x.shape[1]!=5 or not np.isfinite(x).all():
        raise ValueError('points = [[X_m,Y_m,Z_m,u_1920,v_1080],...]')
    if len(x)<4 or np.linalg.matrix_rank(x[:,:3]-x[:,:3].mean(0))<2:
        raise ValueError('Need four or more non-collinear controls')
    return x[:,:3],x[:,3:]

def planar_focal(x,uv):
    """Initialize a square-pixel camera with centred principal point.
    H maps a Euclidean basis for the measured plane to centred, undistorted
    pixels. Columns 1 and 2 of K^-1 H are orthogonal and have equal length.
    A fronto-parallel plane has no focal-length information.
    """
    xc=x-x.mean(0)
    base=np.linalg.svd(xc,full_matrices=False)[2][:2].T
    H,_=cv2.findHomography(xc@base,uv,0)
    if H is None or not np.isfinite(H).all():return None
    u,v=H[:2,:2].T
    a,b=H[2,:2]
    den=np.array([2*a*b,a*a-b*b])
    num=np.array([2*u@v,u@u-v@v])
    if np.linalg.norm(den)<1.e-20:return None
    f2=-den@num/(den@den)
    return np.sqrt(f2) if 200.1**2<f2<89999.**2 else None

def control_gain(residual,z,known_f,known_c,fit_k=False):
    """Local linear response to independent 1 px changes in each image coordinate.
    Unrobustified Jacobian at the robust solution. This is a conditioning
    diagnostic only, with world coordinates and principal point fixed.
    """
    h=1.e-6
    J=np.column_stack([(residual(z+r)-residual(z-r))/(2*h)for r in h*np.eye(len(z))])
    _,d,V=np.linalg.svd(J,full_matrices=False)
    if not np.all(np.isfinite(d)) or d[-1]<=max(1.e-9,d[0]*1.e-10):
        raise ValueError('Degenerate camera geometry. Supply known focal length, lens position or better-spread controls.')
    # Diagonal of inverse normal matrix.
    gain=np.sqrt(((V/d[:,None])**2).sum(0))
    return dict(focal_fraction_per_px=0. if known_f else float(gain[-1-int(fit_k)]),
                estimate_k=fit_k,distortion_per_px=float(gain[-1])if fit_k else 0.,
                centre_m_per_px=0. if known_c else float(np.linalg.norm(gain[:3])),
                orientation_deg_per_px=float(np.linalg.norm(np.degrees(gain[(0 if known_c else 3):][:3]))))

def calibrate(a,view,info=None):
    k=float(known(a,'k',view,0.))
    if not abs(k)<.15: raise ValueError('Check division distortion k')
    f=known(a,'focal_px',view)
    c=known(a,'center',view)
    ori=known(a,'angles_deg',view)
    if f is not None and not 200.<f<90000.:raise ValueError('Check focal_px at 1920 px width')
    if c is not None:
        c=np.array(c,float)
        if c.shape!=(3,) or not np.isfinite(c).all() or c[2]<=0:raise ValueError('Expected a positive camera height')
    if 'points' not in a:
        if ori is None or f is None or c is None:raise ValueError('Anchor requires center, angles_deg, focal_px, or measured points')
        cam=np.array([*np.radians(ori),np.log(f),k])
        if cam.shape!=(5,) or not np.isfinite(cam).all():raise ValueError('Expected pan, down-tilt, roll')
        return c,cam,np.empty(0)
    x,uv=points(a)
    fit_k=known(a,'estimate_k',view,False)
    if not isinstance(fit_k,bool):raise ValueError('estimate_k must be a boolean')
    if fit_k and len(x)<8:
        raise ValueError('Use 8 or more controls spread over the image for a free distortion coefficient, or fix k')
    if f is None and len(x)<6:raise ValueError('Use 6 or more controls for unknown focal length')
    planar=bool(np.linalg.matrix_rank(x-x.mean(0))==2)
    if np.linalg.matrix_rank(uv-uv.mean(0))<2:
        raise ValueError('Image points must span two dimensions')
    def unpack_vars(z):
        pos=z[:3] if c is None else c
        ix=3 if c is None else 0
        cam=np.r_[z[ix:ix+3],np.log(f) if f is not None else z[ix+3],z[-1] if fit_k else k]
        return pos,cam
    def residual(z):
        co,cam=unpack_vars(z)
        depth=(x-co)@basis(cam)[2]
        if np.min(depth)<.01:return np.full(2*len(x),1.e5)
        return (project(x,cam,co)-uv).ravel()
    und=undist(uv,np.array([0.,0.,0.,0.,k]))+CENTER
    candidates=[]
    guesses=[float(f)] if f is not None else list(np.geomspace(520,26000,15))
    if f is None and c is None and planar:
        seed=planar_focal(x,und-CENTER)
        if seed is not None:guesses.insert(0,seed)
    for focal in guesses:
        K=np.array([[focal,0,960.],[0,focal,540.],[0,0,1.]])
        if c is not None:
            # Orthogonal Procrustes for known camera centre. Unit-vector weights.
            r=(x-c)/np.linalg.norm(x-c,axis=1,keepdims=True)
            q=np.c_[(und-CENTER)/focal,np.ones(len(x))]
            q/=np.linalg.norm(q,axis=1,keepdims=True)
            U,_,V=np.linalg.svd(q.T@r)
            R=U@np.diag([1,1,np.linalg.det(U@V)])@V
            initials=[(R,c)]
        else:
            try:
                _,rv,tv,*_=cv2.solvePnPGeneric(np.ascontiguousarray(x),np.ascontiguousarray(und),K,None,flags=cv2.SOLVEPNP_SQPNP)
            except cv2.error:continue
            initials=[]
            for v,t in zip(rv,tv):
                R=cv2.Rodrigues(v)[0]
                initials.append((R,-R.T@t.ravel()))
        for R,pos in initials:
            z=np.r_[pos if c is None else [],unpack(R),[np.log(focal)] if f is None else [],[k] if fit_k else []]
            cost=np.median(np.abs(residual(z)))
            if np.isfinite(cost):candidates.append((cost,z))
    results=[]
    for _,z in sorted(candidates,key=lambda item:item[0])[:5]:
        lo=np.full_like(z,-np.inf);hi=-lo
        if f is None:lo[-1-int(fit_k)],hi[-1-int(fit_k)]=np.log(200.),np.log(90000.)
        if fit_k:lo[-1],hi[-1]=-.15,.15
        sol=least_squares(residual,z,bounds=(lo,hi),loss='soft_l1',f_scale=1.8,x_scale='jac',max_nfev=300)
        center,cam=unpack_vars(sol.x)
        if center[2]>.08 and 200.<np.exp(cam[3])<90000. and np.max(abs(sol.fun))<500:
            results.append((sol.cost,center,cam,np.linalg.norm(sol.fun.reshape(-1,2),axis=1),sol.x))
    if not results:raise ValueError('No physically valid camera found. Check landmark correspondences and units.')
    _,center,cam,err,z=min(results,key=lambda item:item[0])
    if info is not None or (f is None and c is None) or fit_k:
        gain=control_gain(residual,z,f is not None,c is not None,fit_k)
        if info is not None:
            info.update(planar=planar,known_focal=f is not None,known_center=c is not None,**gain)
        if fit_k and (abs(cam[-1])>.14999 or gain['distortion_per_px']>view.get('max_k_gain',.015)):
            raise ValueError('Weak or implausible radial estimate. Add central and outer image controls, or fix k.')
        if f is None and c is None and gain['focal_fraction_per_px']>float(view.get('max_focal_gain',.10)):
            raise ValueError('Focal length is weakly determined (local 1 px sensitivity {:.1%}). Supply a known focal length or centre, or use wider controls at different heights.'.format(gain['focal_fraction_per_px']))
    if np.median(err)>view.get('max_median_error_px',8):
        raise ValueError(f'Control error {np.median(err):.2f}px, check anchor {a["frame"]}')
    return center,cam,err

def interpolate(at,v,n,steps=None):
    t=np.arange(n) if steps is None else np.r_[0,np.cumsum(steps)]
    if steps is not None and np.any(np.asarray(steps)==0):
        _,first=np.unique(t[at],return_index=True)
        at,v=np.asarray(at)[first],np.asarray(v)[first]
    if len(at)==1:return np.broadcast_to(v,(n,*v.shape[1:])).copy()
    return PchipInterpolator(t[at],v,axis=0)(np.clip(t,t[at[0]],t[at[-1]]))

def integrate_one(prev,A):
    delta=(CENTER-(A[:2,:2]@CENTER+A[:2,2]))/np.exp(prev[3])
    step=np.array([np.cos(prev[2])*delta[0]-np.sin(prev[2])*delta[1],
                   np.sin(prev[2])*delta[0]+np.cos(prev[2])*delta[1]])
    zoom=np.linalg.norm(A[0,:2])
    new=prev.copy()
    new[:2]+=step/[max(.06,np.cos(prev[1])),1.]
    if .82<zoom<1.22:new[3]+=np.log(zoom)
    return new

def tripod(i,ids,at,q,report,rate=25.,steps=None):
    """Integrate around the first anchor, distribute global drift through all controls,
    then adjust every frame via static features with a changing focal length."""
    if len(at)==len(ids):return q
    key=f'group{i:03d}_{ids[0]}_{ids[-1]}'
    boxes=read_boxes()
    temporal(key,[ids],boxes)
    with np.load('work/lk_'+key+'.npz') as obs:
        pairs,ob,A,n=map(obs.__getitem__,['pairs','ob','M','n'])
    assert np.array_equal(ids,np.r_[pairs[:,0],pairs[-1,1]])
    if len(ob)<4*len(pairs):
        raise ValueError('Too few static features for PTZ. Add per-frame anchors or use static only for a locked camera.')
    m=len(ids)
    cam=np.zeros((m,5))
    cam[at[0]]=q[0]
    for j in range(at[0]+1,m):cam[j]=integrate_one(cam[j-1],A[j-1])
    for j in range(at[0]-1,-1,-1):cam[j]=integrate_one(cam[j+1],np.linalg.inv(A[j]))
    cam+=interpolate(at,q-cam[at],m,steps)
    targets={int(ids[f]):(pos,np.array([.4,.4,1.,1.8,.35])/np.exp(pos[3])) for f,pos in zip(at,q)}
    camera=adjust(ids,cam,ob,anchors=targets,roll=float(np.median(q[:,2])),rate=rate,steps=steps,
                  sigmas=[12.,8.,5.,3.,2.3,1.8,1.3,1.,.8,.65,.6,.55,.55,.5,.5])
    bad=np.where(n<7)[0]
    report['sparse_pairs']=ids[bad]
    a,b=np.searchsorted(ids,ob[:,:2]).T
    loc1=angles(ob[:,2:4],camera[a])
    loc2=angles(ob[:,4:],camera[b])
    diff=loc1-loc2
    diff[:,0]*=np.cos(.5*(loc1[:,1]+loc2[:,1]))
    report['optical_flow_ray_residual_px']=summarize(np.linalg.norm(diff,axis=1)*np.exp(.5*(camera[a,3]+camera[b,3])))
    if len(bad)>0:print('Review low feature pairs:',len(bad),ids[bad][:20])
    return camera

def floor_track(i,view,ids,at,centre,cam,report,rate=25.):
    """Use actual ice-plane matches to register a panning or translating camera.
    Only for visible textured ice, with the lens path and camera centres constrained
    at sparse control frames. No athlete features can set the coordinate system.
    """
    from .moving import sparse_term
    from .ptz import make_diff
    from .ptz import plane as ground
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    x0=np.column_stack([cam,centre])
    if len(at)==len(ids):return centre,cam
    key=f'floorview{i:03d}_{ids[0]}_{ids[-1]}'
    temporal(key,[ids],read_boxes())
    with np.load('work/lk_'+key+'.npz') as obs:
        pairs,ob,n=map(obs.__getitem__,['pairs','ob','n'])
    assert np.array_equal(ids,np.r_[pairs[:,0],pairs[-1,1]])
    a,b=np.searchsorted(ids,ob[:,:2]).T
    p,q=ob[:,2:4],ob[:,4:6]
    rect=np.array(view.get('floor_region',[0.,0.,1920.,1080.]),float)
    if rect.shape!=(4,) or not np.isfinite(rect).all() or np.any(rect[:2]>=rect[2:]):
        raise ValueError('floor_region should be [left,top,right,bottom] in 1920 x 1080')
    def onfloor(pix,idx):
        low=ray(pix,cam[idx])[:,2]<-.035
        inside=((pix>=rect[:2])&(pix<=rect[2:])).all(1)
        world=ground(pix,cam[idx],centre[idx])
        return low&inside&(abs(world[:,:2])<np.array(config()['dimensions'][:2])*.49).all(1)
    keep=onfloor(p,a)&onfloor(q,b)
    a,b,p,q=[x[keep]for x in (a,b,p,q)]
    n=np.bincount(a,minlength=len(ids)-1)
    if (n<7).mean()>.12:raise ValueError('Too little ice texture for floor tracking. Supply denser camera controls and use moving.')
    report['sparse_pairs']=ids[np.flatnonzero(n<7)]
    report['feature_count']=len(p)
    def transfer(left,right):
        w=ground(p,left[:,:5],left[:,5:])
        return project(w,right[:,:5],right[:,5:])-q
    n,cols=x0.shape
    reg1=[.12,.12,.0018,.0018,.00021,.09,.09,.04]
    reg2=[.003,.003,.00045,.00055,.00011,.016,.016,.012]
    close=[.12,.10,.018,.021,.005,.30,.30,.17]
    steps=acquisition_steps(view,ids,rate)
    D1=sparse.kron(make_diff(np.arange(n),1,rate,steps),sparse.diags(1/np.array(reg1)))
    D2=sparse.kron(make_diff(np.arange(n),2,rate,steps),sparse.diags(1/np.array(reg2)))
    D0=sparse.diags(np.tile(1/np.array(close),n))
    pri=(D0.T@D0+D1.T@D1+D2.T@D2).tocsc()
    prior=D0.T@(D0@x0.ravel())
    free=np.flatnonzero(~np.repeat(np.isin(np.arange(n),at),cols))
    x=x0.copy()
    stats=lambda x:summarize(np.linalg.norm(transfer(x[a],x[b]),axis=1))
    report['initial_transfer_px']=stats(x)
    for scale in [40.,23.,12.,7.,4.,2.4,1.8,1.4,1.2,1.1,1.1]:
        J,e,_=sparse_term(transfer,[a,b],x,1.,scale,cols)
        h=pri+J.T@J
        delta=pri@x.ravel()-prior+J.T@e
        step=spsolve(h[free,:][:,free].tocsc(),delta[free])
        x.ravel()[free]-=step
    report['fitted_transfer_px']=stats(x)
    if not np.isfinite(x).all() or np.any(x[:,7]<.3) or np.any(abs(x[:,4])>=.15):
        raise ValueError('Check floor controls, motion and lens scale, or use moving')
    if report['fitted_transfer_px']['median']>float(view.get('max_median_flow_px',3.5)):
        raise ValueError('Ice motion is poorly constrained. Use more controls, a smaller floor_region, or moving.')
    assert np.array_equal(x[at],x0[at])
    print(key,len(a),'matches, residual',report['fitted_transfer_px'])
    return x[:,5:],x[:,:5]
def solve_view(i,v,ids,rate=25.):
    mode=v['type']
    steps=acquisition_steps(v,ids,rate)
    reps=[]
    if mode=='static' and not v.get('anchors'):v['anchors']=[dict(frame=int(ids[0]))]
    for a in sorted(v.get('anchors',[]),key=lambda a:a['frame']):
        frame=a['frame']
        if frame not in ids:raise ValueError(f'Anchor {frame} is outside shot {i} or a repeated frame. Pick a physical sample.')
        if reps and frame==reps[-1][0]:raise ValueError('Repeated control frame')
        center,cam,err=calibrate(a,v)
        reps.append((frame,center,cam,err,a))
    if not reps:raise ValueError(f'No control frames for view {i}')
    at=np.searchsorted(ids,[r[0] for r in reps])
    c=np.stack([r[1] for r in reps])
    q=np.stack([r[2] for r in reps])
    q[:,0]=np.unwrap(q[:,0])
    report={'id':v['id'],'range':v['range'],'mode':mode,'samples':len(ids)}
    if mode in ('static','ptz'):
        centre=np.median(c,axis=0)
        report['initial_center_spread_m']=np.max(np.linalg.norm(c-centre,axis=1))
        if report['initial_center_spread_m']>v.get('max_center_spread_m',.75):
            raise ValueError('Fixed-camera positions disagree. Use consistent controls or supply center.')
        for j,(_,_,_,_,a) in enumerate(reps):
            if 'points' in a:
                _,cam,_=calibrate(dict(a,center=centre),v)
                q[j]=cam
        q[:,0]=np.unwrap(q[:,0])
        if mode=='static':
            if len(reps)>1:raise ValueError('Use one anchor for a static shot')
            cam=interpolate(at,q,len(ids),steps)
        else:cam=tripod(i,ids,at,q,report,rate,steps)
    elif mode in ('moving','floor'):
        gap=samples(rate,2.4 if mode=='floor' else .24)
        if at[0]!=0 or at[-1]!=len(ids)-1 or np.max(np.diff(np.r_[0,np.cumsum(steps)][at]),initial=0)>int(v.get('max_gap',gap)):
            raise ValueError("Moving views need anchors at both ends and at least every max_gap effective steps")
        centre=interpolate(at,c,len(ids),steps)
        cam=interpolate(at,q,len(ids),steps)
        if mode=='floor':
            centre,cam=floor_track(i,v,ids,at,centre,cam,report,rate)
            report['tracked_cameras']=len(ids)-len(reps)
        else:report['interpolated_cameras']=len(ids)-len(reps)
    else:raise ValueError('Use ptz, static, floor, moving, or closeup as shot type')
    report['anchors']=[]
    for aidx,(frame,pos,param,err,a) in zip(at,reps):
        after=[]
        if 'points' in a:
            x,uv=points(a)
            after=np.linalg.norm(project(x,cam[aidx],centre if centre.ndim==1 else centre[aidx])-uv,axis=1)
            if np.median(after)>v.get('max_median_error_px',8):
                raise ValueError(f'Unable to reconcile anchor {frame} with shared camera centre')
        report['anchors'].append(dict(frame=frame,before_px=summarize(err),adjusted_px=summarize(after)))
    if not np.all(np.isfinite(cam)) or np.any(abs(cam[:,1])>np.pi/2):raise ValueError('Unphysical camera')
    report['min_max_focal_px']=np.exp([cam[:,3].min(),cam[:,3].max()])
    return centre,cam,report

def validate(d,T):
    if not d.get('generic'):raise ValueError('Use the dedicated registration recipe for the original film')
    rate=float(T.rate)
    if not (22.9<=rate<=31.1 or 49.9<=rate<=50.1) or len(T.t)<100:
        raise ValueError('Use 100+ effective frames sampled at a uniform 23–31 or 50 Hz')
    dt=np.diff(T.pts)
    if np.max(np.abs(dt/np.median(dt)-1.))>.08:raise ValueError('Variable presentation cadence. Transcode to constant frame rate first.')
    length,width,radius=d['dimensions']
    if not (0<radius<=width/2<=length/2):raise ValueError('Check rink dimensions in metres')
    cursor=0
    for v in d['views']:
        a,b=v['range']
        if a!=cursor or b<=a or b>len(T.pts) or T.dup[a]:raise ValueError(f'Check view starting at {a}. Ranges must partition the film and start on a new sample.')
        if not re.fullmatch('[a-zA-Z0-9_-]{1,24}',v['id']): raise ValueError('Choose a short alphanumeric camera label')
        delay=v.get('acquisition_offset',0)
        if int(delay)!=delay or abs(delay)>max(6,samples(rate,.24)):raise ValueError('Invalid delay at cut')
        if v.get('acquisition_steps'):
            acquisition_steps(v,np.flatnonzero(~T.dup[a:b])+a,rate)
        cursor=b
    if cursor!=len(T.pts):raise ValueError('Missing views at the end')
    return True

def run():
    from .cameras import combine
    d=config();T=load()
    validate(d,T)
    chunks={};records=[]
    for i,v in enumerate(d['views']):
        if v['type']=='closeup':continue
        a,b=v['range']
        ids=T.frames[(T.frames>=a)&(T.frames<b)]
        co,cam,info=solve_view(i,v,ids,T.rate)
        chunks.setdefault(v['id'],[]).append((ids,np.broadcast_to(co,(len(ids),3)),cam))
        records.append(info)
    for key,rows in chunks.items():
        frames,c,cam=[np.concatenate(z) for z in zip(*rows)]
        np.savez('work/anchor_'+key+'.npz',ids=frames,center=c,cam=cam,dim=d['dimensions'])
    if not chunks:raise ValueError('At least one shot with a solved camera is required')
    combine('anchor',False)
    write_json('work/camera_test.json',dict(views=records,sha256=d['sha256'],
        notes='Manual controls and tracking residuals, not independent camera ground truth.'))
if __name__=='__main__':run()
