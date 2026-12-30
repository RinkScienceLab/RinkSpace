"""Initialization for a metric full-body and skate bundle adjustment."""
import numpy as np
from scipy.ndimage import gaussian_filter1d,median_filter,maximum_filter1d
from .skeleton import *
from .body import read_body
from .timeline import odd_window
from .posture import seed_catches, RELATION_JOINT, paired_palms
from .track import read,read_motion,load
from .ptz import ray,basis,project
from .orbit import localto,reproject,seed_held
from .util import unit,write_json

def smooth(x,n=1.):return gaussian_filter1d(x,n,axis=0,mode='nearest')
def blend(a,b,w):
    w=np.asarray(w).reshape((*np.shape(w),)+(1,)*(a.ndim-np.ndim(w)))
    return a+(b-a)*w
def stable_forward(X,B,C,M,E,k,rate):
    """Infer facing and pitch of both blades from camera, white boot and calf.
    The transverse tilt is not directly identifiable from a single blade line.
    """
    scale=B.scale
    gkw=gear_kwargs(B)
    rail_m=float(B.gear['rail']) if hasattr(B,'gear') else GEAR['rail']*scale
    F,U=boot_axes(B.xyz)
    Q=unit(X[:,13:15]-X[:,15:17])
    spin=M.spin>0
    R=C.rotation_matrices(safe=True)
    ts=turn(F,-M.theta)
    held=spin[:,None]&(np.arange(2)[None]==M.support[:,None])
    for side in [0,1]:
        m=spin.copy()
        Xl=turn(X[:,[15+side]],-M.theta)[:,0]
        sm=smooth(ts[:,side],rate*.124)
        F[m,side]=unit(turn(sm[:,None],M.theta)[m,0])
    f=E['blade'][:,:,1]-E['blade'][:,:,0]
    w=E['bladeq']
    # Lift the projected direction to the unit sphere, keep depth sign from the ankle prior.
    projected=f/np.maximum((k*rail_m)[:,None,None],1.)
    old=F@R.transpose(0,2,1)
    z=np.sqrt(np.maximum(.0004,1-dot(projected,projected)))
    # Estimate the direction under the hypothesis of a level support blade.
    horiz=unit(np.cross(UP,np.cross(C.ray_directions(E['blade'][:,:,0],unit=False,safe=True),
                                    C.ray_directions(E['blade'][:,:,1],unit=False,safe=True))))
    direct=horiz@R.transpose(0,2,1)
    direct*=np.where(dot(direct[...,:2],projected)>0,1.,-1.)[...,None]
    short=np.maximum(np.abs(R[:,2,2]),.008)[:,None]
    from_blade=(.19+.73*np.clip((short-.045)*5.5,0,1))*np.clip(1.-np.abs(norm(direct[...,:2])-norm(projected))/.21,.0,1.)
    h=dot(old,direct)
    from_blade*=np.where(h>0.,1.,.18)
    predicted=np.where((direct[...,2]*old[...,2]<0)&(from_blade>.62),direct[...,2],old[...,2])
    fimg=unit(np.concatenate([projected,(z*np.sign(predicted))[...,None]],-1))
    fimg=unit(blend(fimg,direct,from_blade*.48))
    df=unit(fimg@R)
    vis=np.minimum(1.,norm(f)/np.maximum(7.,(k*.08)[:,None]))
    alpha=np.clip(w*1.20,0,.9)*vis
    F=unit(blend(F,df,alpha))
    U=normals(.58*Q+.42*U,F)
    U=normals(blend(U,.62*UP+.38*Q,held.astype('d')*.90),F)
    F=unit(turn(smooth(turn(F,-M.theta),rate*.0264),M.theta))
    U=normals(turn(smooth(turn(U,-M.theta),rate*.03),M.theta),F)
    return F,U
def support_guess(X,F,U,B,M,C,E,rate):
    s=float(B.scale)
    gkw=gear_kwargs(B)
    ankle_up_m=float(B.gear['ankle_up']) if hasattr(B,'gear') else GEAR['ankle_up']*s
    _,end,rocker=foot_shape(X[:,15:17],F,U,s,**gkw)
    Rmid=end.mean(2)
    ctr=C.optical_centers(safe=True)
    def obs_h(p,xyz):
        a=C.ray_directions(p,unit=False,safe=True)
        return ctr[:,None,2]+a[...,2]*dot(a[...,:2],xyz[...,:2]-ctr[:,None,:2])/dot(a[...,:2],a[...,:2]).clip(.01)
    b=E['blade']
    i=np.arange(len(b))
    z=obs_h(b.mean(2),Rmid)
    dh=abs(obs_h(b[:,:,1],end[:,:,1])-obs_h(b[:,:,0],end[:,:,0]))
    h1=(z-.004*s-dh*.46)/s
    h2=(obs_h(E['boot'],Rmid)-.086*s)/s
    h3=rocker[...,2].min(2)/s
    ankle=(obs_h(E['uv'][:,15:17],X[:,15:17])-ankle_up_m)/s
    allv=np.stack([h1,h2,h3,ankle],2)
    blade_w=E['bladeq']**1.6*3.7
    ankle_w=E['weight'][:,15:17]*.58
    if getattr(C.model,'kind','')=='chongqing_sp26':
        blade_w=blade_w*np.where(C.valid[:,None],C.ground_risk(b.mean(2))['depth_trust'],1.)
        ankle_w=ankle_w*np.where(C.valid[:,None],C.ground_risk(E['uv'][:,15:17])['depth_trust'],1.)
    w=np.stack([blade_w,E['bootq']*1.25,np.ones_like(h1)*.53,ankle_w],2)
    h=(w*allv).sum(2)/w.sum(2).clip(.01)
    h=smooth(h,rate*.0204)
    delta=h-h.min(1,keepdims=True)
    q=np.exp(-np.maximum(delta-.008,0)**2/(2*.025**2))
    q=np.maximum(q,np.exp(-np.maximum(h-.007,0)**2/(2*.021**2))*.66)
    q[np.abs(h-h.min(1,keepdims=True))>.13]=0
    cert=M.support>=0
    q[cert]=np.minimum(q[cert],.13)
    q[cert&(M.spin>0)]=0
    q[i[cert],M.support[cert]]=1.
    q[M.flight>0]=0
    q[~C.valid]=.70
    for a,b,leg in M.info.get('knee_slide',[]):
        q[(C.ids>=a)&(C.ids<=b),'LR'.index(leg)]=0.
    if M.info.get('boot_slide'):
        from .posture import sliding_boots
        q[sliding_boots(C.ids,M.info)]=0.
    return q,h
def fix_closeup(X,C,M,B):
    """Neutral lower-body fill for cropped frames. Do not include these samples in metrics."""
    for a,b,leg in M.info.get('knee_slide',[]):
        # The local origin is free. Start a reviewed kneeling pose at the ice.
        use=(C.ids>=a)&(C.ids<=b)&C.local_body
        dz=.057*float(B.scale)-X[use,13+'LR'.index(leg),2]
        X[use,:,2]+=dz[:,None]
    close=~C.valid&~C.local_body
    if not close.any():return X
    index=np.where(close)[0]
    b=X[close]
    hip=center(b,11)
    d=axis(b,5,6)
    d[:,2]=0.
    d=unit(d)
    f=unit(np.cross(d,UP))
    scale=float(B.scale)
    for j,sign in enumerate([1.,-1.]):
        b[:,11+j]=hip+sign*d*.087*scale
        b[:,13+j]=hip+(sign*d*.103+f*.074-UP*.351)*scale
        b[:,15+j]=hip+(sign*d*.12-f*.018-UP*.684)*scale
        for off,dv in zip([17,18,19],[.135,.115,-.043]):
            b[:,off+3*j]=b[:,15+j]+(dv*f-UP*.069+sign*d*((off-17.5)*.047 if off<19 else 0.))*scale
    b+=((.814*scale-hip[:,2])[:,None,None]*UP)
    X[close]=b
    return X
def solve_contacts_guess(G,F,U,M,C,B,E):
    # Co-rotating trajectory of the boot is particularly useful for blade catches.
    scale=float(B.scale)
    leg_scale=scale*float(getattr(B,'leg_ratio',1.))
    w=E['spin_bootq']
    lift=E['spin_boot'].copy()
    in_spin=M.spin>0
    l=lift+turn(.037*U-.028*F,-M.theta)*scale
    for leg in [0,1]:
        skating=in_spin&(M.support==leg)
        l[skating,leg,2]=scale*.124
        alpha=np.clip((w[:,leg]-.08)/.48,0,1)*np.minimum(1.,norm(l[:,leg]-G[:,15+leg])/(.08*scale)+.43)
        alpha*=np.where(skating,.40,.92)*in_spin
        G[:,15+leg]=blend(G[:,15+leg],l[:,leg],alpha)
        G[skating,15+leg,2]=scale*.122
        zmid=(G[:,11+leg]+G[:,15+leg])/2
        # Do not start in the false local minimum where a raised skate
        # is assigned to the skating leg, particularly in steep overhead shots.
        d=unit(G[:,15+leg]-G[:,11+leg])
        v=G[:,13+leg]-zmid
        h=length(G[:,11+leg]-G[:,15+leg])*.5
        bend=np.sqrt(np.maximum(.008**2,(.352*leg_scale)**2-h*h))
        seed=zmid+normals(v,d)*bend
        G[:,13+leg]=blend(G[:,13+leg],seed,in_spin*.62)
    seed_catches(C.ids,M.info,G,lift,leg_scale)
    for a,b,source,dest,sep in M.info['relations']:
        # Neither hand is a fixed target when both are in motion.
        if paired_palms(source,dest,sep):continue
        use=(C.ids>=a)&(C.ids<=b)
        side='LR'.index(source[0])
        tar='LR'.index(dest[0])
        loc=dest[2:]
        target=G[:,RELATION_JOINT[loc]+tar].copy()
        if loc=='skate':target=lift[:,tar]
        if loc=='calf':target=.5*(target+G[:,15+tar])
        j=side+9
        # Seed the wrist based on the nearest feasible catch to the corresponding shoulder.
        dr=unit(G[:,5+side]-target)
        toward=unit(G[:,j]-target)
        dest=target+unit(.39*toward+.61*dr)*sep*scale
        far=norm(G[:,j]-dest)
        G[:,j]=blend(G[:,j],dest,np.clip(far/.26,.44,.96)*use)
        G[use,23+side]=target[use]+dr[use]*.036*scale
        # Recover a plausible elbow pole from previous estimates.
        u=G[:,j]-G[:,5+side]
        mid=G[:,5+side]+.54*u
        pole=normals(G[:,7+side]-mid,unit(u))
        l=np.sqrt(np.maximum(.025**2,(scale*.227)**2-(length(u)*.5)**2))
        G[:,7+side]=blend(G[:,7+side],mid+l*pole,.6*use)
    return G

def seed_sweeps(X,C,info,E,scale,rate,leg_ratio=1.,segments=None):
    """Choose the near or far branch on the limb's reach sphere.
    Interpolate *directions* through occlusions for initialization only.
    No pixel or weight is created in E.
    """
    from .cameras import ensure_cameras
    from .posture import free_sweeps,arm_reaches
    C=ensure_cameras(C)

    def seed(j,k,sign,straight,arm):
        base=(5 if arm else 11)+k
        limb_scale=scale if arm else scale*leg_ratio
        lengths=segments or {k:v*limb_scale for k,v in LENGTHS.items()}
        first=lengths['upper' if arm else 'femur']
        last=lengths['fore' if arm else 'tibia']
        start=X[j,base]
        end=base+4
        rays=C.ray_directions(E['uv'][j,end],j=j,unit=True)
        v=start-C.optical_centers(j)
        offset=rays*dot(rays,v)[:,None]-v
        # A short initial reach leaves room for a bent knee on high lifts.
        reach=(first+last)*(.985 if arm else .997 if straight else .82)
        span=np.sqrt(np.maximum(0.,reach**2-dot(offset,offset)))
        direct=unit(offset+sign*span[:,None]*rays)
        seen=E['weight'][j,end]>.29
        if not arm:
            other=E['uv'][j,16-k]
            px_m=C.focal_px(j)/norm(v)
            seen&=norm(E['uv'][j,end]-other)>.07*px_m*scale
        if seen.sum()<2:
            return
        u=np.stack([np.interp(C.ids[j],C.ids[j[seen]],axis[seen]) for axis in direct.T],1)
        u=unit(smooth(u,.028*rate))
        along=(first**2-last**2+reach**2)/(2.*reach)
        pole=X[j,base+2]-start if straight else np.broadcast_to(-UP,u.shape)
        pole=pole-u*dot(u,pole)[:,None]
        fallback=np.eye(3)[np.abs(u).argmin(1)]
        pole=unit(np.where(norm(pole)[:,None]<1.e-6,np.cross(u,fallback),pole))
        X[j,base+2]=start+along*u+np.sqrt(max(0.,first**2-along**2))*pole
        target=start+reach*u
        if arm:
            X[j,23+k]+=target-X[j,end]
        X[j,end]=target

    for j,k,sign,straight in free_sweeps(C.ids,C.shot,C.valid,info):
        seed(j,k,sign,straight,arm=False)
    for j,k,sign in arm_reaches(C.ids,C.shot,C.valid,info):
        if sign:
            seed(j,k,sign,True,arm=True)


def initialize(B,M,C,T,E):
    obs=np.load('work/orbit.npz')
    d=np.load('work/track.npz')
    scale=float(B.scale)
    prior=obs['prior'].copy()
    local=obs['local']
    base=obs['ground'].copy()
    rate=float(T.rate)
    q=median_filter(prior,size=(odd_window(rate,.04),1,1))
    q=blend(q,prior,.64)
    mid=smooth(q,rate*.0264)
    spin=(M.spin>0)
    air=(M.flight>0)&(abs(M.omega)>1.36)
    beta=np.minimum(1.,smooth(spin.astype('d'),rate*.04)*1.35)*.92
    beta=np.maximum(beta,air*.62)
    beta=np.maximum(beta,((abs(M.omega)>.90)&C.valid)*.27)
    G=blend(mid,local,beta)
    X=localto(C,M,base,G)
    X=fix_closeup(X,C,M,B)
    F,U=stable_forward(X,B,C,M,E,d['scale'],rate)
    G=solve_contacts_guess(G,F,U,M,C,B,E)
    seed_held(C,M,base,E,G,scale)
    X=localto(C,M,base,G)
    if M.info.get('limb_review'):
        seed_sweeps(X,C,M.info,E,scale,rate,float(getattr(B,'leg_ratio',1.)),getattr(B,'segments',None))
    X=fix_closeup(X,C,M,B)
    if getattr(B,'segments',None) is not None:
        X=enforce_rigid_segments_np(X,B.segments,scale=scale)
    F,U=stable_forward(X,B,C,M,E,d['scale'],rate)
    if M.info.get('settled_kneel'):
        from .posture import seed_settled
        seed_settled(C,M.info,X,F,U)
        if getattr(B,'segments',None) is not None:
            X=enforce_rigid_segments_np(X,B.segments,scale=scale)
    # Extend the generic foot direction prior with actual evidence from toe and heel.
    f=uvpack(E['uv'])
    weights=E['weight'][:,17:23].reshape(-1,2,3).mean(2)
    ground,h=support_guess(X,F,U,B,M,C,E,rate)
    F=unit(blend(F,unit(F-np.clip(F[...,2:],-.5,.5)*UP),ground*.58))
    U=normals(blend(U,.56*UP+.44*unit(X[:,13:15]-X[:,15:17]),ground*.77),F)
    # Use the smooth preliminary track for nonspinning positions.
    a=mass(X)
    root=d['xyz'].copy()
    root=blend(root,a,beta*.85)
    root[~C.valid,2]=a[~C.valid,2]
    root[:,:2]=blend(root[:,:2],base[:,:2],spin[:,None]*.63)
    gkw=gear_kwargs(B)
    z=foot_shape(X[:,15:17],F,U,scale,**gkw)[-1][...,2].min((1,2))
    root[:,2]=np.where(M.flight>0,root[:,2],blend(root[:,2],a[:,2]-z,np.where(spin,.72,.23)))
    if M.info.get('hand_support'):
        from .posture import hand_support
        palms=hand_support(C.ids,M.info)
        j=palms.any(1)
        # Set the starting height from wrists, never from the elevated blades.
        wrist=(X[j,9:11,2]*palms[j]).sum(1)/palms[j].sum(1)
        root[j,2]=a[j,2]+.075*scale-wrist
        ground[j]=0.
    root[:,2]=np.clip(root[:,2],.26*scale,1.77*scale)
    if M.info.get('seated'):
        from .posture import seated
        j=seated(C.ids,M.info)
        root[j,2]=a[j,2]+.093*scale-X[j,11:13,2].min(1)
        ground[j]=0.
    X+=root[:,None]-a[:,None]
    from .axial import resolve_directions
    from .clocking import Clock
    F,U=resolve_directions(X,F,U,ground,C,M,Clock(C,T),E,scale,**gkw)
    dots_init,_,_=foot_shape(X[:,15:17],F,U,scale,**gkw)
    X[:,17:23]=dots_init.reshape(len(X),6,3)
    return dict(xyz=X,F=F,U=U,contact=ground,height=h,root=root)

def save():
    from .binding import load_project_binding,stamp_npz_provenance
    binding=load_project_binding('.',require=False,entry_point='ice.initialize.save')
    C,T,M,B=read(),load(),read_motion(),read_body()
    E=dict(np.load('work/observations.npz'))
    result=initialize(B,M,C,T,E)
    x=result['xyz']
    p=C.project(x)
    p[~C.valid]=B.prior_pixels[~C.valid]
    prov=stamp_npz_provenance(binding,camera_digest=C.camera_digest,step_name='ice.initialize')
    np.savez('work/initial.npz',ids=C.ids,points=p,**result,**prov)
    print('contact counts',np.bincount((result['contact']>.43).sum(1)))
    for f in [5,7,11,13]:
        print(f,np.percentile(norm(x[:,f]-x[:,f+2]),[1,10,50,90,99]).round(2))
if __name__=='__main__':save()
