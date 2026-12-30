"""Associate anatomical identities across cameras, views and augmentations.
First choose root-relative three-dimensional hypotheses with second order Viterbi
in the athlete's co-rotating frame. Then reassign the raw 2D and skate hypotheses.
"""
import json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d,median_filter
from .cameras import read,tilt_scale,local_basis,ensure_cameras
from .timeline import load,odd_window
from .events import read_motion,review_file
from .posture import suppress,suppress_skates,order_cost,order_chains,occlusion_order
from .rtm import FLIP
from .ptz import basis,CENTER
from .measure import read_tta,fuse
from .skeleton import *
from .util import write_json
from .binding import load_project_binding,stamp_npz_provenance,verify_npz_provenance

def leg_proportion(x, side, camera, scale, span=None):
    """Robust location per view/side. Give extended, supported spans priority."""
    j=np.arange(len(x))
    thigh=norm(x[j,11+side]-x[j,13+side])
    shin=norm(x[j,13+side]-x[j,15+side])
    paired=thigh+shin
    a,b=LENGTHS['femur'],LENGTHS['tibia']
    clean=(np.abs(thigh/(a*scale)-1)<.32)&(np.abs(shin/(b*scale)-1)<.32)
    views={}
    records=[]
    for key in np.unique(camera):
        for leg in range(2):
            use=clean&(side==leg)&(camera==key)
            n=int(use.sum())
            if n<8:continue
            # Use the fraction only to apportion the sum. Independent high
            # quantiles would double-count noise in the shared knee.
            direct=float(np.median(paired[use]))
            selected=use & np.isfinite(span) if span is not None else np.zeros_like(use)
            count=int(selected.sum())
            weight=count/(count+12.)
            total=direct if not count else direct+weight*(float(np.median(span[selected]))-direct)
            fraction=float(np.median((thigh/(thigh+shin).clip(.01))[use]))
            views.setdefault(str(key),{})['LR'[leg]]=dict(samples=n,sum_m=total,thigh_fraction=fraction,
                extended=count,direct_sum_m=direct)
            # Adjacent exposures are strongly correlated within each view.
            records.append((total,fraction,n/(n+50.)*(.2+.8*weight),n))
    if not records:return 1.,a/(a+b),views
    total,frac,weight,counts=np.array(records).T
    middle=np.median(total)
    weight/=1.+((total-middle)/(.045*scale))**2
    # Shrink small samples continuously towards the population template.
    support=np.sum(counts)
    trust=support/(support+24.)
    ratio=np.average(total,weights=weight)/((a+b)*scale)
    split=a/(a+b)
    fraction=split+.60*trust*(np.average(frac,weights=weight)-split)
    return (float(np.clip(1.+trust*(ratio-1.),.96,1.10)),
            float(np.clip(fraction,.49,.54)),views)


def segment_proportions(C,M,B,p,score,k,blade,conf,record):
    """Use upright, plausibly loaded legs and near-flat blades.

    Lift each ray separately. A near-level skate fixes depth at the ice,
    with the ankle ray as a fallback. The body prior supplies differences
    along the line of sight only, never absolute range or body height.
    """
    scale=record['scale']
    thigh=unit(B[:,11:13]-B[:,13:15])
    shin=unit(B[:,13:15]-B[:,15:17])
    trunk=unit(center(B,5)-center(B,11))
    front,up=boot_axes(B)
    ankle=C.ray_directions(p[:,15:17],unit=True,safe=True)
    steel=C.ray_directions(blade.mean(2),unit=True,safe=True)
    height=C.optical_centers(safe=True)[:,2,None]
    depth=(GEAR['ankle_up']*scale-height)/ankle[...,2].clip(max=-.001)
    offset=scale*(GEAR['ankle_back']*front-(GEAR['ankle_up']-.005)*up)
    floor=(.005*scale-height)/steel[...,2].clip(max=-.001)-dot(offset,steel)
    range_m=np.where((conf>.45)&(abs(depth-floor)<.09*depth),floor,depth)
    zoom=C.focal_px(safe=True)[:,None]/dot(C.rotation_matrices(safe=True)[:,None,2],ankle).clip(.1)
    upright=C.valid&~C.dissolve&(M.spin==0)&(M.flight==0)&(trunk[:,2]>np.cos(np.deg2rad(17)))
    # HMR estimates an unshod foot. Check its pitch, lift, roll and the
    # ordered steel endpoint rays independently, discarding cropped ankles.
    support=(B[:,15:17,2]-B[:,15:17,2].min(1,keepdims=True)<.06*scale)
    support&=(p[:,15:17,1]<1055)&(score[:,11:17].reshape(-1,3,2).min(1)>.56)
    support&=(shin[...,2]>.84)&(thigh[...,2]>.79)&(dot(thigh,shin)>np.cos(np.deg2rad(26)))
    support&=(abs(front[...,2])<.43)&(up[...,2]>.80)
    support&=(abs(k[:,None]*range_m/zoom-1.)<.095)&(depth>2)&(depth<68)
    i,side=np.where(upright[:,None]&support)
    anchor=ankle[i,side,None]
    rays=C.ray_directions(p[i],j=i,unit=True,safe=True)
    depth_offset=dot(B[i]-B[i,15+side,None],anchor)
    x=rays*((range_m[i,side,None]+depth_offset)/dot(rays,anchor).clip(.1))[...,None]
    # Independent straight-leg cue. Only use near-broadside leg axes and
    # near-straight image chains. Downweight depth offsets, which can encode
    # the same knee ambiguity that the calibration is meant to resolve.
    img_a=unit(p[i,11+side]-p[i,13+side])
    img_b=unit(p[i,13+side]-p[i,15+side])
    straight=dot(img_a,img_b)>np.cos(np.deg2rad(7.))
    depth_leg=depth_offset[np.arange(len(i)),11+side]
    straight&=abs(depth_leg)<.20*scale
    # Use consistent ice rays over the whole stance. Requiring only the
    # highest-scoring endpoints would over-select large, close-up skates.
    agrees=(abs(depth-floor)<.08*depth)&(conf>.15)
    distance=np.where(agrees,floor,depth)
    span=norm(np.cross(rays[np.arange(len(i)),11+side],anchor[:,0]))*distance[i,side]
    span=np.sqrt(span**2+(.50*depth_leg)**2)
    if (straight&agrees[i,side]).sum()>=80:
        straight&=agrees[i,side]
    span=np.where(straight&(span>.58*scale)&(span<.84*scale),span,np.nan)
    ratio,fraction,views=leg_proportion(x,side,C.label[i],scale,span)
    total=(LENGTHS['femur']+LENGTHS['tibia'])*scale*ratio
    # The initial magnification comes from 2-D segment quantiles. Couple
    # the final template scale weakly to the independent support estimate.
    record['image_scale']=scale
    scale*=float(np.clip((1.+min(ratio,1.))*.5,.97,1.))
    ratio=total/((LENGTHS['femur']+LENGTHS['tibia'])*scale)
    record.update(scale=scale,skate={k:v*scale for k,v in GEAR.items()},
                  extended_samples=int(np.isfinite(span).sum()))
    lengths=record['reference']={k:v*scale for k,v in LENGTHS.items()}
    lengths.update(femur=total*fraction,tibia=total*(1.-fraction))
    # Mild independent corrections to the upper body. A shoulder-span
    # outlier is never allowed to rescale a leg or the opposite arm.
    def estimate(key,dist,quality,percentile,weight,limit):
        good=(quality>.57)&np.isfinite(dist)
        if good.sum()<24:return
        target=lengths[key]
        observed=np.percentile(dist[good],percentile)
        lengths[key]=float(target+np.clip(weight*(observed-target),-limit*scale,limit*scale))
    for key,a,b in [('upper',5,7),('fore',7,9),('shoulder',5,6),('hip',11,12)]:
        sides=[0,1] if b-a==2 else [0]
        left,right=np.add(a,sides),np.add(b,sides)
        quality=np.minimum(score[i][:,left],score[i][:,right])
        estimate(key,norm(x[:,left]-x[:,right]),quality,60,.48,.010)
    estimate('neck',norm(center(x,3)-center(x,5)),score[i,3:7].mean(1),75,.36,.005)
    estimate('trunk',norm(center(x,5)-center(x,11)),score[i,5:7].mean(1),50,.15,.003)
    record.update(leg_ratio=ratio,leg_views=views,stance_legs=int(len(i)),
                  method='Paired median links and supported straight spans by view and side')
    return lengths


def sizes(C,T,M,q):
    # robust upper quantiles of imaged lengths give a lower scale cue;
    # avoid low look angles and large moving-camera parallax
    p,s,k=q['pts'],q['score'],q['scale']
    down=C.rotation_matrices(safe=True)[:,2,2]
    valid=C.valid&~C.dissolve&(M.spin==0)&(M.flight==0)&(down<-.079)&(down>-.47)
    if valid.sum()<130:valid=C.valid&~C.dissolve&(M.flight==0)
    clean=valid&(s[:,5:17].mean(1)>.70)
    if clean.sum()<40:clean=valid
    records={}
    factors=[]
    for key,a,b,pct in [('upper',5,7,83),('fore',7,9,80),('femur',11,13,76),('tibia',13,15,75),('shoulder',5,6,89),('hip',11,12,90)]:
        ids=[0,1] if b-a==2 else [0]
        ratios=np.stack([norm(p[:,a+i]-p[:,b+i])/k for i in ids],1)
        val=np.percentile(ratios[clean],pct)
        records[key]=dict(percentile=pct,projected_m=val,template_m=LENGTHS[key])
        factors.append(val/LENGTHS[key])
    scale=float(np.clip(np.median(factors),.73,1.40))
    reference={k:v*scale for k,v in LENGTHS.items()}
    return scale,dict(samples=int(clean.sum()),scale=scale,projected_lengths=records,
                      reference=reference,
                      skate={k:v*scale for k,v in GEAR.items()})

def frames(C,q):
    # In tight shots the relation of the crop's optical axis to the cut-in camera
    # is not observable. Use a local orientation only and mask absolute coordinates.
    R=C.rotation_matrices(safe=True)
    if (~C.valid).any():
        R=R.copy()
        R[~C.valid]=local_basis(C)[~C.valid]
    u=C.undistort_normalized(q['boxes'][:,:2],safe=True)
    u[~C.valid]=0
    z=unit(np.c_[u,np.ones(len(R))])
    x=unit(np.stack([np.ones(len(R)),np.zeros(len(R)),-z[:,0]],-1))
    y=np.cross(z,x)
    return np.stack([x,y,z],1)@R

def load_views(C,q,scale=1.,extra=True):
    X,P,score=[],[],[]
    files=[Path(f'work/{k}.npz') for k in ('hmr','hmr_flip','hmr_rot')]
    if extra:files+=sorted(Path('work').glob('hmr_ax*[0-9].npz'))
    B=frames(C,q)
    n=len(B)
    for path in files:
        if not path.is_file():continue
        with np.load(path) as v:
            at=np.searchsorted(C.ids,v['ids'])
            assert np.array_equal(C.ids[at],v['ids'])
            x,j,uv,u,conf=[v[k].astype('d') for k in ('coco','joints','points','uv','conf')]
            # Palm reference at middle metacarpophalangeal joint.
            x=relative(np.concatenate([x,j[:,[63,89]]],1))
            px=np.concatenate([uv,u[:,[63,89]]],1)
            # Keep a view-specific depth and perspective prior with a common body size.
            f=norm(x[:,11]-x[:,13])+norm(x[:,12]-x[:,14])+norm(x[:,13]-x[:,15])+norm(x[:,14]-x[:,16])
            corr=(1.36*scale/np.maximum(f,.05)).clip(.69*scale,1.19*scale)
            dx=(x@B[at])*corr[:,None,None]
            xyz=np.zeros((n,25,3));points=np.zeros((n,25,2));sc=np.zeros(n)
            xyz[at],points[at],sc[at]=dx,px,conf
            sc[at[f<.65]]=0.
            X.append(xyz);P.append(points);score.append(sc)
    return np.stack(X,1),np.stack(P,1),np.stack(score,1)

def dist2(a,b):
    return np.maximum(0.,np.sum(a*a,-1)[:,:,None]+np.sum(b*b,-1)[:,None]-2*a@b.transpose(0,2,1))
def second_order(z,cost,wvel=1.3,wacc=1.65,transition=None,rate=25.):
    """Robust constant-velocity path. z[t, candidate, standardized coordinate].
    Squared second differences use a distance identity, avoiding n*K^3*D storage.
    """
    n,k=cost.shape
    if n<3:return cost.argmin(1)
    d1=dist2(z[:-1],z[1:])
    d2=dist2(z[:-2],z[2:])
    back=np.empty((n,k,k),np.int16)
    # Positions are standardized once. First and second differences
    # are proportional to dt and dt² respectively, before squaring.
    ratio=float(rate)/25.
    v=wvel*np.log1p(d1*ratio**2)
    if transition is not None:v+=transition
    acc=v[0]+cost[0,:,None]+cost[1,None,:]
    for i in range(2,n):
        a=2*(d1[i-2,:,:,None]+d1[i-1,None])-d2[i-2,:,None,:]
        score=acc[:,:,None]+wacc*np.log1p(np.maximum(0,a)*ratio**4)
        back[i]=score.argmin(0)
        acc=score.min(0)+v[i-1]+cost[i,None,:]
    r=np.zeros(n,int)
    r[-2:]=np.unravel_index(acc.argmin(),acc.shape)
    for i in range(n-1,1,-1):r[i-2]=back[i,r[i-1],r[i]]
    return r

def resolve_held_skate(X,F,U,C,M,clock):
    """Restart an inverted free boot in the moving frame of a bent leg.

    Limit the restart to a reviewed grip in a spin on the opposite foot.
    Only the starting boot frame changes. The detector, grasp point and
    full pose are still fitted by the usual objective.
    """
    from scipy.ndimage import maximum_filter1d
    calf=unit(X[:,13:15]-X[:,15:17])
    femur=unit(X[:,11:13]-X[:,13:15])
    cosine=dot(calf,femur)
    front=unit(cosine[...,None]*calf-femur)
    radius=round(.16*clock.rate)
    good=C.valid&~C.dissolve&(clock.count[clock.take]==1)&(M.flight==0)&(M.spin>0)
    # Expand only within a contiguous, single-view grip.
    split=(np.diff(C.shot)!=0)|(np.diff(clock.take)!=1)
    for a,b,_,part,*_ in M.info.get('relations',[]):
        if not part.endswith('_skate'):continue
        k='LR'.index(part[0])
        ok=good&(M.support==1-k)&(C.ids>=a)&(C.ids<=b)&(cosine[:,k]<.77)&(cosine[:,k]>-.99)
        j=np.flatnonzero(ok)
        if not len(j):continue
        for z in np.split(j,np.flatnonzero((np.diff(j)>1)|split[j[:-1]])+1):
            bad=(cosine[z,k]<.62)&(dot(front[z,k],F[z,k])<-.18)
            if not bad.any():continue
            m=z[maximum_filter1d(bad,2*radius+1,mode='constant')]
            _boot_frame(F,U,m,k,front[m,k],calf[m,k])


def resolve_release(X,F,U,C,M,clock,E):
    """Restart an inverted fold where a free leg opens after a spin grip.

    Require a strong reversal of the horizontal bend and multiple image
    discrepancies. Use the pre-release thigh depth and the opposite shin
    branch of the camera rays. Only the initial guess is affected.
    """
    C=ensure_cameras(C)
    rate=clock.rate
    pre,post=max(2,round(.08*rate)),max(3,round(.26*rate))
    good=C.valid&~C.dissolve&(clock.count[clock.take]==1)&(M.flight==0)&(M.spin>0)
    grips=[(a,b,p) for a,b,_,p,*_ in M.info.get('relations',[]) if p.endswith('_skate')]
    for a,b,p in grips:
        if b-a<pre or any(d<=b+1<=e and q==p for d,e,q in grips):continue
        k='LR'.index(p[0])
        j=np.flatnonzero((C.ids>=b-pre)&(C.ids<=b+post))
        if (len(j)!=pre+1+post or not good[j].all() or np.any(np.diff(C.shot[j]))
                or np.any(np.diff(M.spin[j])) or (M.support[j]!=1-k).any()
                or np.any(np.diff(clock.take[j])!=1)):continue
        hip,knee,ankle=[X[j,l+k] for l in (11,13,15)]
        thigh,shin=knee-hip,ankle-knee
        normal=np.cross(unit(thigh),unit(shin))[:,2]
        before=normal[:pre].mean()
        if abs(before)<.6 or np.min(np.sign(before)*normal[pre:])>-.6:continue
        o=C.optical_centers(j)
        ix=j[:,None],np.array([13+k,15+k])
        weight=E['weight'][ix]
        if not (weight[pre-1:]>.29).all():continue
        err=norm(C.project(X[ix],j=j)-E['uv'][ix])
        scale=C.focal_px(j)/norm(hip-o)
        miss=(err>.075*scale[:,None])&(weight>.48)
        if np.count_nonzero(miss.any(1))<max(2,round(.06*rate)):continue
        depth=dot(unit(thigh[:pre]),unit(hip[:pre]-o[:pre])).mean()
        if abs(depth)<.3:continue
        j=j[pre-1:]
        base=X[j,11+k]
        links=[]
        for joint,sign,link in [(13+k,1,thigh),(15+k,-1,shin)]:
            length=norm(link[pre-1:])
            d=C.ray_directions(E['uv'][j,joint],j=j,unit=True)
            v=base-C.optical_centers(j)
            offset=dot(v,d)[:,None]*d-v
            along=np.sqrt(np.maximum(.001,length**2-dot(offset,offset)))
            direction=unit(offset+sign*np.sign(depth)*along[:,None]*d)
            links.append(unit(gaussian_filter1d(direction,.022*rate,axis=0,mode='nearest')))
            base=base+length[:,None]*links[-1]
        # Reject a hypothesis that still reverses the bend or degenerates.
        t,h=links
        if not (np.sign(before)*np.cross(t,h)[:,2]>.05).all():continue
        X[j,13+k]=hip[pre-1:]+norm(thigh[pre-1:])[:,None]*t
        X[j,15+k]=base
        _boot_frame(F,U,j,k,unit(t-dot(t,h)[:,None]*h),-h)


def _boot_frame(F,U,j,k,front,calf):
    # Modest plantar flexion, with no fixed world-space orientation.
    angle=np.deg2rad(12.)
    c,s=np.cos(angle),np.sin(angle)
    F[j,k]=c*front-s*calf
    U[j,k]=c*calf+s*front


def resolve_head_turns(X,C,clock):
    """Reinitialize an isolated half-turn of the face relative to the chest.

    A smooth fit can get stuck on the long path through a full neck rotation.
    Interpolate in the moving torso frame, preserving the ear midpoint and
    rigid facial geometry. This changes the initial guess only.
    """
    from scipy.spatial.transform import Rotation
    head=center(X,3)
    front=unit(X[:,0]-head)
    left=normals(X[:,3]-X[:,4],front)
    face=np.stack((front,left,np.cross(front,left)),1)
    up=unit(center(X,5)-center(X,11))
    forward=unit(np.cross(X[:,5]-X[:,6],up))
    torso=np.stack((forward,np.cross(up,forward),up),1)
    rel=torso@face.transpose(0,2,1)
    trace=np.trace(rel,axis1=1,axis2=2)
    # A proper rotation has trace 1+2 cos(angle). Keep real side bends
    # unless a short, otherwise continuous passage exceeds 130 degrees.
    good=(C.valid&~C.dissolve&(clock.count[clock.take]==1)
          &(np.linalg.det(rel)>.99))
    high=good&(trace<1.)
    for u,v in np.flatnonzero(np.diff(np.r_[False,high,False])).reshape(-1,2):
        if not u or v==len(X) or v-u>.60*clock.rate:continue
        if trace[u:v].min()>=1.+2.*np.cos(np.deg2rad(130)):continue
        if not (good[u-1] and good[v]):continue
        if np.ptp(C.shot[u-1:v+1]) or not np.all(np.diff(clock.take[u-1:v+1])==1):continue
        j=slice(u,v)
        lo,hi=Rotation.from_matrix(rel[[u-1,v]]).as_rotvec()
        g=np.arange(1,v-u+1)[:,None]/(v-u+1)
        new=Rotation.from_rotvec(lo+(hi-lo)*g).as_matrix().transpose(0,2,1)@torso[j]
        local=(X[j,:5]-head[j,None])@face[j].transpose(0,2,1)
        X[j,:5]=head[j,None]+local@new


def free_arms(C,M,clock):
    """Preserve contacts, reviewed depth, and ambiguous exposures at cuts."""
    ok=C.valid&~C.dissolve&(M.flight==0)&(clock.count[clock.take]==1)
    free=np.repeat(ok[:,None],2,axis=1)
    def lock(a,b,side=None):
        j=(C.ids>=a)&(C.ids<=b)
        if side is None:free[j]=False
        else:free[j,'LR'.index(side[0])]=False
    for a,b,first,second,*_ in M.info.get('relations',[]):
        for key in (first,second):
            if key.endswith(('wrist','elbow','palm')):lock(a,b,key)
    for key in ('hand_ice','forearm_ice','hand_support'):
        for row in M.info.get(key,[]):lock(*row)
    for a,b,side,mode in M.info.get('limb_review',[]):
        if mode.startswith(('reach','arm','wrist')):lock(a,b,side)
    for a,b,part,*_ in M.info.get('occlusion_order',[]):
        if part in ('elbow','wrist'):lock(a,b)
    cuts=np.flatnonzero((np.diff(C.shot)!=0)|(np.diff(clock.take)!=1))
    free[cuts]=free[cuts+1]=False
    return free,cuts+1


def resolve_arm_depth(X,C,B,M,clock,E):
    """Reseed an extended arm trapped in a folded monocular solution.

    Reflect either link along the shoulder ray. Each alternative preserves
    lengths and the weak-perspective image. Only the initial state changes.
    The full perspective, contact and dynamics fit still runs afterwards.
    """
    from scipy.ndimage import distance_transform_edt,minimum_filter1d
    C=ensure_cameras(C)
    free,cuts=free_arms(C,M,clock)
    rate=clock.rate
    s=float(B.scale)
    win=1+2*max(1,round(.04*rate))
    def cosine(x):
        return dot(unit(x[:,7:9]-x[:,5:7]),unit(x[:,9:11]-x[:,7:9]))
    def support(x,q,angle,conf):
        strength=q[:,5:11].reshape(-1,3,2).min(1)
        return np.clip((cosine(x)-angle[0])/angle[1],0,1)*np.clip((strength-conf[0])/conf[1],0,1)
    # Require extension both in the augmented pose hypotheses and in
    # the image detections, with all three joints visible.
    agreement=support(B.xyz,B.prior_conf,(.51,.31),(.53,.28))
    agreement*=support(E['uv'],E['weight'],(.35,.45),(.37,.27))
    weight=median_filter(agreement,(win,1))*minimum_filter1d(free,win,axis=0)
    reach=cosine(B.xyz)
    for k in range(2):
        shoulder,elbow,wrist=[X[:,j+k] for j in (5,7,9)]
        ray=unit(shoulder-C.optical_centers(safe=True))
        upper,fore=(elbow-shoulder)/s,(wrist-elbow)/s
        zero=np.zeros_like(upper)
        du=np.stack([zero,-2*ray*dot(upper,ray)[:,None],zero],1)
        df=np.stack([zero,zero,-2*ray*dot(fore,ray)[:,None]],1)
        a,b=upper[:,None]+du,fore[:,None]+df
        extension=dot(unit(a),unit(b))
        shortfall=np.clip(reach[:,k,None]-.10-extension,0,1.55)
        target=dot(B.xyz[:,[7+k,9+k]]-B.xyz[:,5+k,None],ray[:,None])/s
        depth=dot(np.stack([a,a+b],2),ray[:,None,None])
        err=np.sum((depth-target[:,None])**2,axis=-1)
        cost=weight[:,k,None]*(7.*shortfall+np.log1p(err/.09**2))
        cost[:,1:]+=.38+.6*norm(du+df)[:,1:]+.8*(weight[:,k,None]<.03)
        cost[:,1:]+=4.*np.maximum(0.,extension[:,:1]-extension[:,1:])
        cost[~free[:,k],1:]=1.e6
        # Prefer a smooth movement relative to the shoulder and a smooth
        # correction. Discourage switching at high relative wrist speed.
        shift=np.stack([du,du+df],2)
        trajectory=shift+.72*np.stack([upper,upper+fore],1)[:,None]
        speed=norm((a+b)[1:,None]-(a+b)[:-1,:,None])*rate
        transition=(np.maximum(0.,speed-5.)/5.25)**2
        path=np.zeros(len(X),int)
        for j in np.split(np.arange(len(X)),cuts):
            if weight[j,k].any():
                z=trajectory[j].reshape(len(j),3,6)/.145
                path[j]=second_order(z,cost[j],1.,1.4,transition[j[:-1]],rate)
        fix=shift[np.arange(len(X)),path]
        for run in np.split(fix,np.flatnonzero(np.diff(free[:,k]))+1):
            if run.any():run[:]=gaussian_filter1d(run,.054*rate,axis=0,mode='constant')
        if not free[:,k].all():
            fix*=np.minimum(distance_transform_edt(free[:,k])/(.095*rate),1.)[:,None,None]
        elbow+=s*fix[:,0]
        wrist+=s*fix[:,1]
        X[:,23+k]+=s*fix[:,1]


def coarse_scale(C,q,x,p,conf,rate):
    # Estimate a virtual weak-perspective scale for the uncalibrated closeups.
    k=q['scale'].astype('d')
    j=np.arange(len(k))
    c=conf[:,:3].argmax(1)
    y=x[j,c]
    px=p[j,c]
    loc=y@frames(C,q).transpose(0,2,1)
    ks=norm(px[:,:11]-center(px,5)[:,None])/(norm(loc[:,:11,:2]-center(loc[:,:,:2],5)[:,None])+.002)
    a=np.median(ks,1)
    k[~C.valid]=median_filter(a,size=odd_window(rate,.12))[~C.valid].clip(200,4500)
    return k

def closeup_scale(C, q, xyz, pixels, initial, rate):
    """Catch a high-scoring crop of the wrong size in a tight shot.

    Check the temporally associated HMR reprojections against independent 2-D
    detections. Measure distances from the shoulder midpoint in the local
    image plane so that a turned head or a foreshortened arm is admissible.
    No change to registered focal lengths, dimensions or metric trajectories.
    """
    k=initial.copy()
    at=np.flatnonzero(~C.valid)
    if not len(at):
        return k
    xy=xyz[at,:11]@local_basis(C)[at,:2].transpose(0,2,1)
    def span(p):
        return norm(p-center(p,5)[:,None])
    length=span(xy)
    score=q['score'][at,:11]
    ok=(score>.55)&(score[:,5:7].min(1)>.55)[:,None]&(length>.05)
    def ratio(p):
        return span(p[at,:11])/np.maximum(length,.05)
    virtual=ratio(pixels)
    direct=ratio(q['pts'])
    ok&=np.isfinite(virtual+direct)&(direct>0)&(virtual>0)
    candidate=ok.sum(1)>=4
    def robust(values):
        return np.nanmedian(np.where(ok[candidate],values[candidate],np.nan),axis=1)
    a,b=robust(virtual),robust(direct)
    weak=np.full(len(k),np.nan)
    agree=np.abs(np.log(a/b))<np.log(1.22)
    weak[at[candidate][agree]]=np.sqrt(a[agree]*b[agree]).clip(200,4500)
    for shot in np.unique(C.shot[at]):
        ix=at[C.shot[at]==shot]
        good=ix[np.isfinite(weak[ix])]
        if not len(good):
            continue
        # Fill brief detector dropouts only within the same close-up.
        near=good[np.clip(np.searchsorted(good,ix),0,len(good)-1)]
        prev=good[np.clip(np.searchsorted(good,ix,side='right')-1,0,len(good)-1)]
        estimate=median_filter(np.interp(ix,good,weak[good]),
                               size=odd_window(rate,.10),mode='nearest')
        replace=np.minimum(abs(near-ix),abs(ix-prev))<=.10*rate
        replace&=np.abs(np.log(estimate/k[ix]))>np.log(1.4)
        k[ix[replace]]=estimate[replace]
    return k

def choose(C,T,M,q,scale,extra=True):
    X,P,conf=load_views(C,q,scale,extra)
    n,m=X.shape[:2]
    k=coarse_scale(C,q,X,P,conf,T.rate)
    # Swapped observations are admissible. A swap is less probable a priori.
    swap=np.r_[FLIP[:23],24,23]
    X=np.concatenate([X,X[:,:,swap]],1)
    P=np.concatenate([P,P[:,:,swap]],1)
    rev=(np.arange(2*m)>=m)[None]
    weight=np.tile(conf,(1,2))
    wcost=-np.log(weight.clip(.01))*.47+(weight<.06)*1.e4
    wcost+=((np.arange(m*2)%m>=3)*.32)[None]
    R=rotz(-M.theta)[:,None]
    G=X@R
    d=norm(P[:,:,:23]-q['pts'][:,None,:23])/k[:,None,None]/scale
    quality=q['score'][:,None,:23].clip(.025,.9)**2
    quality[~C.valid&~C.local_body,:,11:]=0
    err=np.log1p((d/.049)**2)*quality
    j=np.arange(n)
    out=X[:,0].copy()
    pix=P[:,0].copy()
    occlusions=list(occlusion_order(C.ids,C.shot,C.valid,M.info))
    if occlusions:
        direction=frames(C,q)[:,2]
    states={}
    trusts=np.zeros((n,25))
    probs=np.zeros((n,25))
    for part,indices,sig in [
        ('upper',[0,3,4,5,6,7,8,9,10],[.068,.080,.080,.056,.056,.095,.095,.127,.127]),
        ('lower',[11,12,13,14,15,16,17,20],[.037,.037,.069,.069,.092,.092,.105,.105])]:
        grp=np.arange(0,11) if part=='upper' else np.arange(11,23)
        cost=wcost+rev*(1.12 if part=='upper' else .82)
        cost+=np.mean(err[:,:,grp].clip(0.,3.1),-1)*(2.0 if part=='upper' else 2.55)
        if part=='upper':
            v=unit(center(X,5)-center(X,11))
            lateral=axis(X,5,6)
            face=unit(X[:,:,0]-center(X,3))
            eye=axis(X,3,4)
            cost+=.36*np.maximum(.25-dot(lateral,eye),0.)
            cost+=.45*np.maximum(-.17-dot(np.cross(lateral,v),face),0.)
        else:
            # Trunk torsion is allowed. A nearly reversed hips/shoulders axis is suspect.
            v=unit(center(out,5)-center(out,11))
            pelvis=axis(X,11,12)
            sh=axis(out,5,6)
            cost+=.37*(1-dot(pelvis,sh[:,None]))
            diff=X[:,:,15,2]-X[:,:,16,2]
            mismatch=diff*np.where(M.support[:,None]==0,1,-1)
            cost+=np.where(M.support[:,None]>=0,np.clip((mismatch+.018*scale)/(.103*scale),0,6)*1.64,0)
            # On a supported spin the skating ankle is close to the central axis.
            a=norm(X[:,:,15:17,:2])
            st=np.where(M.support[:,None]==0,a[...,0],a[...,1])
            cost+=np.where((M.spin[:,None]>0)&(M.support[:,None]>=0),1.12*np.clip((st/scale-.17)/.23,0,2),0.)
        order_cost(cost,C.ids,review_file(),part=='upper',P,k*scale)
        for at,near,far,margin in occlusions:
            if near in indices:
                gap=dot(X[at,:,far]-X[at,:,near],direction[at,None,:])/scale
                cost[at]+=7.*np.clip(.5-gap/margin,0.,1.)
        z=G[:,:,indices]/(np.array(sig)[None,None,:,None]*scale)
        z=z.reshape(n,2*m,-1)/np.sqrt(len(indices))
        trans=.1*(float(T.rate)/25.)*(np.arange(2*m)[:,None]!=np.arange(2*m)[None,:])
        state=second_order(z,cost,wvel=1.19,wacc=1.68,transition=trans,rate=T.rate)
        states[part]=state
        take=np.r_[grp,[23,24]] if part=='upper' else grp
        best=X[j,state][:,take]
        dp=norm(X[:,:,take]-best[:,None])/scale
        ww=np.exp((cost[j,state,None]-cost).clip(-15,1.3))*weight
        ww*=np.where(rev==rev[0,state,None],1.,.22)
        alpha=ww[:,:,None]/(1+(dp/.074)**2)**1.7
        alpha[j,state]+=.51
        alpha/=alpha.sum(1,keepdims=True)
        out[:,take]=(X[:,:,take]*alpha[...,None]).sum(1)
        pix[:,take]=(P[:,:,take]*alpha[...,None]).sum(1)
        agree=(weight[:,:m,None]/(1+(dp[:,:m]/.099)**2)).sum(1)/(weight[:,:m].sum(1)[:,None]+.05)
        trusts[:,take]=np.clip(.28*weight[j,state,None]+.70*agree,0,1)
        probs[:,take]=cost[j,state,None]
        print(part,'switches',np.sum(state[1:]!=state[:-1]),'swaps',np.sum(state>=m),'extra',np.sum(state%m>=3),'trust',np.percentile(trusts[:,take],[5,25,50]).round(2))
    # Re-centre; the mixing of paired hypotheses can move the hip centre a little.
    out=relative(out)
    k=closeup_scale(C,q,out,pix,k,T.rate)
    return out,pix,trusts,k,states,m

def pixel_sources(T,extra=True):
    r=read_tta('rtm',T)
    v=read_tta('vit',T)
    v[...,2]=(v[...,2]*1.025).clip(0,1)
    p=np.concatenate([r[:,:17],v],2)
    if extra:
        for file in sorted(Path('work').glob('vit_ax*[0-9].npz')):
            q=np.load(file)
            put=np.zeros((len(T.frames),17,1,3),'f')
            idx=T.idx[q['ids']]
            put[idx,:,0]=q['pose']
            put[idx,:,0,2]*=.81
            p=np.concatenate([p,put],2)
    return p,r

def choose2d(raw,tar,scale,limbs,prior=.24):
    # raw (N,J,views,3), target (N,J,2), scale (N) px/m
    which=[]
    res=raw.copy()
    for left,right in limbs:
        l=raw[:,left]
        r=raw[:,right]
        def e(t,data):
            d2=((t[:,:,None]-data[...,:2])**2).sum(-1)/scale[:,None,None]**2
            return (data[...,2].clip(.01,1)**2*np.log1p(d2/.055**2).clip(0,4.6)).mean(1)
        a,b=tar[:,left],tar[:,right]
        same=e(a,l)+e(b,r)
        diff=e(a,r)+e(b,l)
        swap=(diff+prior<same)
        which.append(swap)
        res[:,left]=np.where(swap[:,None,:,None],r,l)
        res[:,right]=np.where(swap[:,None,:,None],l,r)
    return res,np.stack(which,1)

def weighted_mode(raw,uv,sc,baseline=8):
    # Aggregate the strongest spatial mode. Do not reward occlusion by averaging
    # hypotheses on opposite sides of a limb. HMR only affects mode selection.
    px=raw[...,:2].copy()
    score=raw[...,2].clip(.0,1)
    size=(sc*.047+1.0)[:,None,None]
    diff=norm(px-uv[:,:,None])/size
    nw=score*(.44+.56/(1.+(diff/2.8)**2))
    select=np.concatenate([px,nw[...,None]],-1)
    xy,conf,disp=fuse(select,sc*.046+1)
    err2=(norm(px-xy[:,:,None])/size)**2
    w=score**2/(1.+err2)**1.65
    mid=(w[...,None]*px).sum(2)/np.maximum(w.sum(2),1.e-7)[...,None]
    xy=np.where((w.sum(2)>.1)[...,None],mid,xy)
    valid=(score>0).sum(2).clip(1,baseline)
    trust=np.sqrt((score**2/(1.+err2)).sum(2)/valid)
    return xy,np.minimum(trust,.96),disp

def assign2d(T,C,reference,scale,extra=True):
    # Treat elbows and wrists as a chain; do the same for knees and ankles.
    p,r=pixel_sources(T,extra)
    hp,flips=choose2d(p,reference,scale,[([1,3],[2,4]),([5],[6]),([7,9],[8,10]),([11],[12]),([13,15],[14,16])])
    order_chains(hp,flips,C.ids,review_file(),scale)
    uv,score,disp=weighted_mode(hp,reference[:,:17],scale)
    side=flips[:,4,:r.shape[2]]
    hand=flips[:,2,:r.shape[2]]
    feet=r[:,17:23].reshape(len(uv),2,3,-1,3)
    feet=np.where(side[:,None,None,:,None],feet[:,::-1],feet).reshape(len(uv),6,-1,3)
    fu,fs,fd=weighted_mode(feet,reference[:,17:23],scale,4)
    palm=r[:,[100,121]]
    palm=np.where(hand[:,None,:,None],palm[:,::-1],palm)
    hu,hs,hd=weighted_mode(palm,reference[:,23:25],scale,4)
    def cc(a,b,c):return np.concatenate([a,b,c],axis=1)
    uv,score,disp=cc(uv,fu,hu),cc(score,fs,hs),cc(disp,fd,hd)
    score[~C.valid&~C.local_body,11:23]=0
    outside=(uv[...,0]<4)|(uv[...,0]>1916)|(uv[...,1]<4)|(uv[...,1]>1076)
    score[outside]*=.065
    suppress(C.ids,review_file(),uv,score,scale)
    return uv,score,disp,flips

def assign_blades(uv,s,ref,k,file='work/blade.npz',proj=None):
    # There may be two proposals for one skate. Reward unique matches and
    # suppress duplicate evidence. A missed skate stays unobserved.
    with np.load(file) as a:
        px=a['uv'].astype('d')
        q=a['confidence'].astype('d')
    n=len(uv)
    pos=uvpack(uv).mean(2)
    mid=px.mean(2)
    ref2=uvpack(ref).mean(2)
    y=pos.copy()
    y[...,1]+=.046*k[:,None]
    ref2[...,1]+=.036*k[:,None]
    def d(x):return norm(x[:,:,None]-mid[:,None,:])/k[:,None,None]
    match=d(y)
    confidence=s[:,17:23].reshape(n,2,3).mean(2)
    p=confidence.clip(.06,.84)
    dist=(p[:,:,None]*match+(1.-p[:,:,None])*d(ref2))
    if proj is not None:
        dist=.18*dist+.68*d(proj.mean(2))+.14*(norm(proj[:,:,None]-px[:,None]).mean(-1)/k[:,None,None])
    swap=(dist[:,0,1]+dist[:,1,0]+.013<dist[:,0,0]+dist[:,1,1])
    idx=np.where(swap[:,None],[[1,0]],[[0,1]])
    i=np.arange(n)[:,None]
    a=px[i,idx]
    conf=q[i,idx]
    diff=dist[i,np.array([0,1])[None],idx]
    conf=conf/(1.+(diff/(.125 if proj is not None else .156))**4)
    duplicate=norm(mid[:,0]-mid[:,1])/k
    suspect=(duplicate<.057)&(norm(px[:,0]-px[:,1]).mean(-1)/k<.073)
    ori=np.argmin(conf/(.032+diff)**1.23,axis=1)
    conf[np.where(suspect)[0],ori[suspect]]*=.025
    return a,conf,swap

def compute(extra=True):
    binding=load_project_binding('.',require=False,entry_point='ice.body.compute')
    C,T,M=read(),load(),read_motion()
    q=dict(np.load('work/measure.npz'))
    if binding is not None:
        scale=float(binding.body_scale)
        view_scale=scale
        lengths=dict(binding.segments_m)
        gear_m=dict(binding.gear_m)
        record=dict(
            method='Authoritative entity binding (rinkscience.entity_binding/1.1); no per-clip re-estimation or body-scaled skate',
            scale=scale,
            leg_ratio=binding.leg_ratio,
            reference=lengths,
            skate=gear_m,
            gear_scale=binding.gear_scale,
            rocker_5pt_local_m=dict(binding.rocker_5pt_local_m),
            boot_sections_m=list(binding.boot_sections_m),
            bare_ankle_m=binding.bare_ankle_m,
            ear_to_vertex_m=binding.ear_to_vertex_m,
            model_net_height_m=binding.model_net_height_m,
            derived_boot_lift_m=binding.derived_boot_lift_m,
            derived_skating_height_m=binding.derived_skating_height_m,
            entity_binding=binding.cache_signature(),
            appearance={
                **binding.appearance_record,
                'appearance_id': binding.appearance_id,
                'appearance_hash': binding.appearance_hash,
            },
            stance_legs=0,
        )
        X,P,w,k,states,m=choose(C,T,M,q,scale,extra)
        uv,s,d,flips=assign2d(T,C,P,k*scale,extra)
        blade,conf,rev=assign_blades(uv,s,P,k*scale)
        suppress_skates(C.ids,M.info,uv,k*scale,blade.mean(2),conf)
        extra_npz=dict(
            gear_names=list(gear_m.keys()),
            gear_m=list(gear_m.values()),
            gear_scale=np.float64(binding.gear_scale),
            rocker_5pt_m=binding.rocker_5pt_array(),
            boot_sections_m=binding.boot_sections_array(),
            bare_ankle_m=np.float64(binding.bare_ankle_m),
            ear_to_vertex_m=np.float64(binding.ear_to_vertex_m),
            model_net_height_m=np.float64(binding.model_net_height_m),
            **stamp_npz_provenance(binding,camera_digest=C.camera_digest,step_name='ice.body'),
        )
    else:
        scale,record=sizes(C,T,M,q)
        X,P,w,k,states,m=choose(C,T,M,q,scale,extra)
        uv,s,d,flips=assign2d(T,C,P,k*scale,extra)
        blade,conf,rev=assign_blades(uv,s,P,k*scale)
        suppress_skates(C.ids,M.info,uv,k*scale,blade.mean(2),conf)
        lengths=segment_proportions(C,M,X,uv,s,k,blade,conf,record)
        view_scale=scale
        scale=record['scale']
        if Path('annotations/segment_pool.json').is_file():
            from .batch.segments import shared
            scale,lengths,ratio,source=shared(Path('.'))
            record.update(independent_scale=record['scale'],independent_segments=record['reference'],
                          segment_pool_sha256=source,reference=lengths,leg_ratio=ratio,
                          scale=scale,skate={k:v*scale for k,v in GEAR.items()})
        extra_npz=stamp_npz_provenance(None,camera_digest=C.camera_digest,step_name='ice.body')
    print('segment lengths',lengths,'upright samples',record['stance_legs'])
    print('2d score mean',np.mean(s[:,:17]).round(3),'L/R assignments',flips.mean((0,2)).round(3))
    print('skate assignments',rev.mean().round(3),'q',np.percentile(conf,[5,25,50,75,95]).round(3))
    write_json('work/body_scale.json',record)
    np.savez('work/body.npz',ids=C.ids,xyz=X,prior_pixels=P,prior_conf=w,scale=scale,view_scale=view_scale,leg_ratio=record['leg_ratio'],k=k,views=m,**states,
             segment_names=list(lengths),segment_m=list(lengths.values()),
             points=uv,score=s,disp=d,flips=flips,blade=blade,blade_conf=conf,blade_swap=rev,
             **extra_npz)


def read_body(tag='body',*,verify=True):
    path=Path('work/'+tag+'.npz')
    if verify:
        binding=load_project_binding('.',require=False,entry_point='ice.body.read_body')
        if binding is not None:
            cam_digest=read().camera_digest if Path('work/cameras.npz').is_file() else None
            verify_npz_provenance(path,binding=binding,expected_camera_digest=cam_digest,entry_point='ice.body.read_body')
    with np.load(path) as f:
        data=dict(f)
    if 'segment_m' in data:
        data['segments']=dict(zip([str(x) for x in data['segment_names'].tolist()],
                                   [float(x) for x in data['segment_m'].tolist()],strict=True))
    if 'gear_m' in data and 'gear_names' in data:
        data['gear']=dict(zip([str(x) for x in data['gear_names'].tolist()],
                              [float(x) for x in data['gear_m'].tolist()],strict=True))
    if 'rocker_5pt_m' in data:
        data['rocker_5pt']=np.asarray(data['rocker_5pt_m'],dtype=np.float64)
    if 'boot_sections_m' in data:
        data['boot_sections']=np.asarray(data['boot_sections_m'],dtype=np.float64)
    if 'gear_scale' in data:
        data['gear_scale']=float(data['gear_scale'])
    return type('Body',(),data)()
if __name__=='__main__':compute('--base' not in sys.argv)
