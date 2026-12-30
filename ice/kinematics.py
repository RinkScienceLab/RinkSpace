"""Metric and quality series on the estimated capture-time grid.
Public output is additionally mapped to every decoded PTS in export.py.
"""
from pathlib import Path
import json,numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from .timeline import load,odd_window
from .cameras import read,summarize
from .clocking import Clock
from .events import read_motion
from .refine import fitting
from .skeleton import *
from .ptz import basis,project,plane,ray
from .phase import ranges
from .continuation import CLOSEUP, INFERRED_LEGS, continue_motion, display_window
from .util import write_json,probe

EDGE=['n/a','outside','inside','near_flat','toe','unclear','lifted','heel']
EDGE_ZH=['无测量','外刃倾向','内刃倾向','近平刃','刀齿','难判','离冰','刀尾']
PHASE=['unknown','skate','jump','hop','spin','step','kneel']
PHASE_ZH=['近景 / 过渡','滑行','跳跃','短腾空','旋转','接续步段','跪滑']
SUPPORT=['unknown','L','R','both','flight','L_knee','R_knee','both_knees','hands','seated']
SUPPORT_ZH=['难判','左刀','右刀','双刀','腾空','左膝接冰','右膝接冰','双膝接冰','手撑冰','坐冰']
FLAGS={1:'no_rink_solution',2:'dissolve',4:'near_cut',8:'low_angle',16:'wide',32:'overhead',
       64:'pose_weak',128:'blade_evidence_weak',256:'contact_ambiguous',512:'kneeling',1024:'timing_overlap',
       2048:'near_capture_gap',4096:'repeat_of_source',8192:'interpolated_capture',16384:'direction_ambiguous',
       32768:'torso_angle_from_reviewed_clock',CLOSEUP:'closeup_continuation',
       INFERRED_LEGS:'cropped_lower_body_inferred'}
def smooth(x,sigma,valid=None):
    """Gaussian at uniform step, odd extension at endpoints to preserve linear motion."""
    x=np.asarray(x)
    if sigma<.16 or len(x)<3:return x.copy()
    k=max(2,int(np.ceil(sigma*3.7)))
    parts=[(0,len(x))] if valid is None else ranges(valid)
    out=x.copy()
    for a,b in parts:
        data=x[a:b]
        if len(data)<3:continue
        pad=np.pad(data,[(k,k)]+[(0,0)]*(x.ndim-1),mode='reflect',reflect_type='odd')
        out[a:b]=gaussian_filter1d(pad,sigma,axis=0,mode='nearest',truncate=3.65)[k:-k]
    return out
def derivative(x,rate,valid=None):
    if valid is None:return np.gradient(x,axis=0)*rate
    v=np.zeros_like(x)
    for a,b in ranges(valid):
        if b-a>1:v[a:b]=np.gradient(x[a:b],axis=0)*rate
    return v
def ang(u,v):
    return np.degrees(np.arccos(dot(unit(u),unit(v)).clip(-1.,1.)))
def az(x):
    return np.arctan2(x[...,1],x[...,0])


def bridge_axis(offset, width, checked):
    """Continue the torso angle when the transverse axis approaches vertical.

    The azimuth of an almost vertical vector can reverse or gain whole turns
    from a very small tilt. Only bridge within verified head cycles, between
    two well-conditioned samples. Interpolate *residual* yaw, preserving the
    nonuniform rotation of the viewing-angle-corrected clock. No body points
    are changed. Return the exact mask for the public data and player.
    """
    raw=np.asarray(offset,dtype=float)
    result=raw.copy()
    used=np.zeros(len(raw),bool)
    for i,j in ranges(checked & (width<.40)):
        if (i==0 or j==len(raw) or not (checked[i-1] and checked[j])
                or width[i:j].min()>=.10):
            continue
        delta=np.angle(np.exp(1j*(raw[j]-raw[i-1])))
        result[i:j]=raw[i-1]+delta*np.arange(1,j-i+1)/(j-i+1)
        used[i:j]=True
    return np.unwrap(result),used

def delta_deg(u,v):
    return (u-v+180.)%360.-180.
def planar_path(x,rate,valid,sigma):
    xx=smooth(x[:,:2],rate*sigma,valid)
    vel=derivative(xx,rate,valid)
    speed=norm(vel)
    ds=norm(xx[1:]-xx[:-1])*(valid[:-1]&valid[1:])
    dist=np.r_[0.,ds].cumsum()
    return xx,vel,speed,dist
def roll_angle(F,U):
    return np.degrees(np.arctan2(-np.cross(U,F)[...,2],U[...,2]))*np.array([1.,-1.])
def tilt_pitch(f):
    return np.degrees(np.arcsin(f[...,2].clip(-1.,1.)))
def clipped(x):return np.clip(x,0.,1.)
def direction_index(x):return np.where(x>0,1,-1).astype(np.int8)
def classify_edges(roll,pitch,ground,speed,along,across,conf,sensitivity,valid):
    # Sign conventions for the two feet differ. An edge score is withheld in
    # steep pitching, very slow/pivoting or ambiguous lateral motion.
    roll_abs=abs(roll)
    tilt=np.where(roll>0,1,2)
    flat=roll_abs<=4.0
    uncertain=(roll_abs<7.)&~flat
    degree=np.maximum(1.,sensitivity)
    uncertain|=(roll_abs>4.)&(roll_abs<degree+3.5)
    uncertain|=flat&(degree>4.)
    uncertain|=(speed<.72)|(abs(across)>np.maximum(.92,abs(along)*.54))
    uncertain|=(conf<.38)|(abs(pitch)>11.)
    code=np.where(flat,3,tilt)
    code=np.where(uncertain,5,code)
    code=np.where((pitch<=-16.)&(conf>.29),4,code)
    code=np.where((pitch>=16.)&(conf>.29),7,code)
    code=np.where(ground,code,6)
    return np.where(valid[:,None],code,0).astype(np.int8)
def sensitivity_cm(C,X):
    """Magnitude of horizontal displacement for a +/-1 image-row perturbation.
    A conditioning diagnostic at a ground point. Not a prediction interval.
    """
    if hasattr(C,'project') and hasattr(C,'plane'):
        pix=C.project(X)
        p=C.plane(pix+[0.,1.],z=0.0)
        q=C.plane(pix-[0.,1.],z=0.0)
        return .50*norm(p[:,:2]-q[:,:2])
    pix=project(X,C.cam,C.center)
    p=plane(pix+[0,1],C.cam,C.center)
    q=plane(pix-[0,1],C.cam,C.center)
    return .50*norm(p[:,:2]-q[:,:2])
def centroid_motion(V,valid,rate):
    pos,v,s,d=planar_path(V,rate,valid,.096)
    x=smooth(V[:,:2],rate*.145,valid)
    acc=derivative(derivative(x,rate,valid),rate,valid)
    z=derivative(smooth(V[:,2],rate*.052,valid),rate,valid)
    turnrate=(v[:,0]*acc[:,1]-v[:,1]*acc[:,0])/np.maximum(.25,s*s)
    kappa=turnrate/np.maximum(.65,s)
    return pos,v,s,d,acc,z,kappa
def rigid_skates_in_gaps(xyz,forward,up,scale,*,gear_kw=None,boot_sections=None):
    """Rebuild rigid skates after interpolating the ankle and boot axes.
    The normalised axes and linearly interpolated steel would otherwise
    disagree. Lift the whole sample just enough to clear the ice.
    """
    dots,_,profile=foot_shape(xyz[:,15:17],forward,up,scale,**(gear_kw or {}))
    shell=boot_clearance(profile[:,:,2],forward,up,scale,boot_sections=boot_sections)
    low=np.minimum.reduce([profile[...,2].min((1,2)),shell.min(1),dots[...,2].min((1,2))])
    dz=np.maximum(0.,-low)
    xyz=xyz.copy()
    xyz[:,17:23]=dots.reshape(len(xyz),6,3)
    xyz[...,2]+=dz[:,None]
    profile[...,2]+=dz[:,None,None]
    return xyz,profile,dz

def wall_height(meta, dimensions):
    """Read the vertical reference paired with these calibrated cameras."""
    link = meta.get('links', {}).get('venue')
    if not link:
        return None
    venue = json.loads(Path(link).read_text(encoding='utf-8-sig'))
    height = float(venue['wall_top_m'])
    if (venue['venue_id'] != meta['venue_id'] or not np.isfinite(height) or height <= 0.
            or not np.allclose(venue['dimensions_m'], dimensions, rtol=0., atol=1.e-5)):
        raise ValueError('Mismatched rink calibration')
    return height


class Program:
    def __init__(self,tag='solution',evidence='ev8',hands='fingers',alternative='no_steel'):
        from .body import read_body
        from .binding import load_project_binding,verify_npz_provenance
        self.binding=load_project_binding('.',require=False,entry_point='ice.kinematics.Program')
        self.T,self.C,self.M=T,C,M=load(),read(),read_motion()
        self.B=read_body() if Path('work/body.npz').is_file() else None
        if self.binding is not None:
            for req_tag in (tag,evidence,hands):
                verify_npz_provenance(f'work/{req_tag}.npz',binding=self.binding,expected_camera_digest=C.camera_digest,
                                      entry_point=f'ice.kinematics.Program:{req_tag}')
        self.K=K=Clock(C,T)
        self.hz=hz=float(T.rate)
        self.V,self.E,self.H=V,E,H=tuple(map(fitting,(tag,evidence,hands)))
        src_gear=self.B if (self.B is not None and hasattr(self.B,'gear')) else (V if hasattr(V,'gear') else None)
        if src_gear is not None:
            self.gear=dict(src_gear.gear)
            self.gear_scale=float(getattr(src_gear,'gear_scale',float(V.scale)))
            self.rocker_5pt=getattr(src_gear,'rocker_5pt',None)
            self.boot_sections=getattr(src_gear,'boot_sections',None)
            self.segments=dict(getattr(self.B,'segments',{})) if self.B is not None else None
        else:
            self.gear=None
            self.gear_scale=None
            self.rocker_5pt=None
            self.boot_sections=None
            self.segments=dict(getattr(self.B,'segments',{})) if (self.B is not None and hasattr(self.B,'segments')) else None
        for source in (V,E,H):assert np.array_equal(C.ids,source.ids)
        self.alt=fitting(alternative) if alternative and Path('work/'+alternative+'.npz').is_file() else None
        self.observed=C.valid&~C.dissolve
        self.camera_count=np.bincount(K.take[self.observed],minlength=len(K.grid))
        self.good=valid=self.camera_count>0
        self.continued=np.zeros(len(K.grid),bool)
        self.inferred_legs=np.zeros_like(self.continued)
        meta=json.loads(Path('meta.json').read_text(encoding='utf-8-sig')) if Path('meta.json').is_file() else {}
        self.display_window=display_window(meta,T,K) if meta.get('cut_review') else None
        self.wall_top_m=(wall_height(meta,C.dim) if meta.get('links',{}).get('venue')
                         else float(C.venue.wall_top_m)) if self.display_window else None
        self.k=K.grid;self.time=K.seconds;self.s=float(V.scale)
        self.ic=K.primary
        self.frames=K.primary_f.copy()
        self.confidence_views()
        self.xyz=X=K.pack(V.xyz).copy()
        self.root=R=K.pack(V.root).copy()
        self.hand_xyz=K.pack(H.xyz).copy()
        self.F=unit(K.pack(V.F))
        self.U=normals(K.pack(V.U),self.F)
        self.pivot=K.pack(V.rocker).copy()
        self.rails=K.pack(V.rails).copy()
        self.h=K.pack(V.height).copy()
        self.gap_lift=np.zeros(len(R))
        gap=K.missing
        if len(gap):
            if self.segments is not None:
                X[gap],self.hand_xyz[gap]=enforce_rigid_segments_np(
                    X[gap],self.segments,scale=self.s,hands=self.hand_xyz[gap])
            if M.info.get('segment_clearance') or self.segments is not None or self.gear is not None:
                X[gap],self.pivot[gap],dz=rigid_skates_in_gaps(
                    X[gap],self.F[gap],self.U[gap],self.s,
                    gear_kw=gear_kwargs(self),boot_sections=boot_sections_arg(self))
                self.gap_lift[gap]=dz
                self.hand_xyz[gap,...,2]+=dz[:,None,None]
                R[gap]=mass(X[gap])
                self.rails[gap]=self.pivot[gap][:,:,(0,4)]
                self.h[gap]=self.pivot[gap,...,2].min(2)
        self.center,self.v,self.speed,self.distance,self.acc,self.vz,self.curvature=centroid_motion(R,valid,hz)
        if self.display_window:
            continue_motion(self,self.v)
            self.center[self.continued]=R[self.continued,:2]
        self.visible=valid|self.continued|(K.count==0)
        self.flight=K.flight_labels(M.flight,M.info['flights'])
        self.spin=K.labels(M.spin,bridge=True)
        self.phase=np.where(valid,1,0)
        self.step=np.zeros_like(valid)
        if M.info.get('step_review'):
            x,y=M.info['step_review']['search']
            self.step[self.um(x):self.um(y)+1]=True
            self.phase[self.step]=5
        self.phase[self.spin>0]=4
        self.phase[self.flight>0]=2
        for i,j in enumerate(M.info['flights']):
            if j['type']!='rotational':self.phase[self.flight==i+1]=3
        self.near=K.labels(V.knee>.5)
        self.phase[self.near.any(1)&valid]=6
        self.phase[self.continued]=0
        self.near[~valid]=False
        self.knee=ang(X[:,11:13]-X[:,13:15],X[:,13:15]-X[:,15:17])
        self.elbow=ang(X[:,5:7]-X[:,7:9],X[:,7:9]-X[:,9:11])
        self.hip=center(X,11)
        self.chest=center(X,5)
        self.head=center(X,3)
        self.trunk=ang(self.chest-self.hip,UP)
        self.shoulders=axis(X,5,6)
        self.pelvis=axis(X,11,12)
        self.twist=delta_deg(np.degrees(az(self.shoulders)),np.degrees(az(self.pelvis)))
        self.torso()
        self.boots()
        self.masks()
        self.sensitivity()
    def um(self,f):
        return int(self.K.take[self.T.idx[min(max(0,int(f)),len(self.T.idx)-1)]])
    def original(self,u):
        # A missing capture instant has no frame number. Find the nearest source
        # observation only for navigation to a marker in the viewer.
        if self.frames[u]>=0:return int(self.frames[u])
        i=self.K.covered
        return int(self.frames[i[np.argmin(abs(i-u))]])
    def confidence_views(self):
        C,V,E,K=self.C,self.V,self.E,self.K
        self.pxscale=np.load('work/track.npz')['scale']
        dp=norm(E.uv-V.points)
        self.pose_error=dp
        b=np.load('work/boxes.npy')[C.ids]
        self.box=b
        size=np.max(b[:,2:4],1)
        e=dp[:,5:17]/np.maximum(64.,size[:,None])
        w=clipped(E.weight[:,5:17]/.84)
        median=np.median(e,axis=1)
        score=clipped(np.mean(w*np.exp(-np.minimum(6.,(e/.068)**1.5)),axis=1))
        area=clipped((size-80.)/275.)
        confidence=score*(.71+.29*area)
        self.body_q=confidence*np.where(C.dissolve,.32,1.)
        footdiff=norm(V.blade_uv-E.blade).mean(2)/self.pxscale[:,None]
        white=norm(V.boot_uv-E.boot)/self.pxscale[:,None]
        self.blade_score=clipped(E.bladeq/.86)*np.exp(-np.minimum(6.,(footdiff/.086)**1.5))
        self.boot_score=clipped(E.bootq/.80)*np.exp(-np.minimum(6.,(white/.088)**1.5))
        self.foot_q=(.47*self.blade_score+.23*self.boot_score+.18*self.body_q[:,None]+
                     .12*clipped(E.weight[:,15:17]/.76))*(.77+.23*area[:,None])
        target=np.c_[V.root[:,:2],np.zeros(len(C.ids))]
        self.m_per_px=sensitivity_cm(C,target)
        self.nrm_residual=median
    def torso(self):
        hz=self.hz
        # Fused transverse body axis. De-rotate before smoothing the vector so
        # that spins can pass through 180 degrees without a wrap-around.
        phi=self.K.pack(self.V.angles.astype(float))
        a=self.shoulders[:,:2]*.46+self.pelvis[:,:2]*.54
        length_xy=norm(a)
        checked=np.zeros(len(phi),bool)
        for spin in self.M.info['spins']:
            for trace in spin.get('head_passes',[]):
                frames=trace['frames']
                start,end=self.um(frames[0]),self.um(frames[-1])
                if np.all(self.good[start:end+1] & (self.K.count[start:end+1]==1)):
                    checked[start:end+1]=True
        offset=az(a)-phi
        relative,self.yaw_bridge=bridge_axis(offset,length_xy,checked)
        self.yaw_bridges=[]
        for i,j in ranges(self.yaw_bridge):
            raw=np.unwrap(offset[i-1:j+1])
            turns=(phi[j]-phi[i-1])/TAU
            self.yaw_bridges.append(dict(u0=int(i),u1=int(j-1),
                start_frame=self.original(i),end_frame=self.original(j-1),
                anchors=[self.original(i-1),self.original(j)],
                min_horizontal_axis=float(length_xy[i:j].min()),
                raw_turns=turns+(raw[-1]-raw[0])/TAU,
                clock_turns=turns,reported_turns=turns+(relative[j]-relative[i-1])/TAU))
        ref=smooth(relative,.056*hz,self.good)
        self.yaw=phi+relative
        self.yaw_s=phi+ref
        self.rotation_clock=phi
        self.face_heading=(np.degrees(self.yaw)-90.+180.)%360.-180.
        self.rps=derivative(smooth(self.yaw,hz*.073,self.good),hz,self.good)/TAU
        self.clock_rps=derivative(smooth(phi,hz*.059,self.good),hz,self.good)/TAU
        self.yaw_q=clipped(length_xy/.69)*self.K.pack(self.body_q)
        self.yaw_q[self.yaw_bridge]=0.
    def boots(self):
        K,V,hz=self.K,self.V,self.hz
        f,u=self.F,self.U
        self.boot=self.rails.mean(2)
        self.pcontact=K.pack(V.touch_conf,True)
        prior=K.labels(V.contact)
        self.touch=(prior>.5)&(self.h<.014)&self.good[:,None]&~self.near
        self.conf=K.pack(self.foot_q,True)
        # Use a 31 ms Gaussian kernel before the central difference to
        # preserve short changes in heading while controlling quantisation.
        b=smooth(self.boot,hz*.031,self.good)
        v=derivative(b,hz,self.good)
        self.blade_velocity=v
        self.blade_speed=norm(v[...,:2])
        self.blade_speed3=norm(v)
        xy=unit(f[...,:2])
        y=np.stack([-xy[...,1],xy[...,0]],-1)
        self.along=dot(v[...,:2],xy)
        self.across=dot(v[...,:2],y)
        self.roll=roll_angle(f,u)
        self.pitch=tilt_pitch(f)
        self.heading=np.degrees(np.unwrap(az(f),axis=0))
        self.spin_blade=derivative(smooth(self.heading,hz*.039,self.good),hz,self.good)
        self.dir=np.where((abs(self.along)>.47)&self.touch,np.sign(self.along),0).astype('i1')
        near=np.max(abs(self.roll),1)
        if self.alt is not None:
            r=roll_angle(K.pack(self.alt.F),K.pack(self.alt.U))
            self.roll_delta=np.abs(delta_deg(self.roll,r))
            self.fd=ang(f,K.pack(self.alt.F))
        else:
            self.roll_delta=np.full(self.roll.shape,2.)
            self.fd=np.full(self.roll.shape,6.)
        self.edge_q=self.conf*(.62+.38*clipped(self.pcontact))*np.exp(-.35*clipped(self.fd/25.))
        self.edge=classify_edges(self.roll,self.pitch,self.touch,self.blade_speed,self.along,self.across,
                                self.edge_q,self.roll_delta,self.good)
        unknown=(~self.touch)&(self.h<.019)&(self.flight[:,None]==0)&self.good[:,None]&(~self.near)
        self.edge[unknown]=5
        self.edge[self.near]=0
        self.edge[K.missing]=0
        pair=self.touch[1:]&self.touch[:-1]
        dl=norm(b[1:,:,:2]-b[:-1,:,:2])
        self.ice_length=np.vstack([np.zeros(2),(dl*pair).cumsum(0)])
        self.foot_length=np.vstack([np.zeros(2),(norm(b[1:]-b[:-1])*(self.good[1:]&self.good[:-1])[:,None]).cumsum(0)])
        self.support=self.touch[:,0].astype('i1')+self.touch[:,1].astype('i1')*2
        self.support[self.flight>0]=4
        self.support[self.near[:,0]]=5
        self.support[self.near[:,1]]=6
        self.support[self.near.all(1)]=7
        if self.M.info.get('hand_support'):
            from .posture import hand_support
            idx=K.take[hand_support(self.C.ids,self.M.info).any(1)]
            if self.touch[idx].any() or self.near[idx].any():
                raise ValueError('Conflicting support classification')
            self.support[idx]=8
        if self.M.info.get('seated'):
            from .posture import seated
            idx=K.take[seated(self.C.ids,self.M.info)]
            if self.touch[idx].any():
                raise ValueError('Loaded blade during seated contact')
            self.support[idx]=9
        self.support[~self.good|(K.count==0)]=0
        # A quasi-static heuristic for ordering weight transfers in the technical
        # detector. The two-boot estimate is never published as measured loading.
        target=self.center-self.acc*(self.root[:,2:]/9.80665)
        difference=self.boot[:,0,:2]-self.boot[:,1,:2]
        t=clipped((dot(target-self.boot[:,1,:2],difference)+.008)/(dot(difference,difference)+.016))
        self.preference=np.where(self.support==1,1.,np.where(self.support==2,0.,np.where(self.support==3,t,.5)))
    def masks(self):
        K=self.K;C=self.C
        flags=np.zeros(len(C.ids),np.int32)
        change=np.diff(C.shot)!=0
        cut=maximum_filter1d(np.r_[change,False]|np.r_[False,change],max(3,int(self.hz*.45)|1))
        def add(mask,code):flags[np.asarray(mask,bool)]|=code
        add(~C.valid,1);add(C.dissolve,2);add(cut,4)
        add(C.valid&(C.optical_centers(safe=True)[:,2]<1.45),8)
        add(C.label=='wide',16);add(C.label=='overhead',32)
        add(self.body_q<.53,64)
        add((self.foot_q<.42).any(1),128)
        add(K.expand(((self.pcontact>.20)&(self.pcontact<.80)).any(1)),256)
        add(K.expand(self.near.any(1)),512)
        add(K.expand(K.count>1),1024)
        add(K.expand(maximum_filter1d((K.count==0).astype('u1'),odd_window(self.hz,.20))>0),2048)
        add(K.expand(((self.fd>16.)&self.touch).any(1)),16384)
        add(K.expand(self.yaw_bridge),32768)
        add(K.expand(self.continued),CLOSEUP)
        add(K.expand(self.inferred_legs),INFERRED_LEGS)
        self.flags=flags
        self.flags_acq=flags[K.primary].copy()
        # Do not inherit another view's quality, overlap or support flags.
        self.flags_acq[K.missing]=8192|2048
        self.flags_acq[self.continued]|=CLOSEUP
        self.flags_acq[self.inferred_legs]|=INFERRED_LEGS
    def sensitivity(self):
        K=self.K
        valid=self.good
        self.med_range=K.pack(self.m_per_px)
        traces=[]
        for w in [.056,.096,.156]:
            p,v,s,d=planar_path(self.root,self.hz,valid,w)
            traces.append(dict(sigma_s=w,meters=float(d[-1]),peak=float(np.max(s[valid])),p95=float(np.percentile(s[valid],95))))
        self.window=traces
        if self.alt is not None:
            baseline=K.pack(self.alt.root.astype(float))
            self.root_delta=norm(baseline-self.root)
            self.alt_v=planar_path(baseline,self.hz,valid,.096)[2]
            self.knee_delta=np.abs(self.knee-K.pack(ang(self.alt.xyz[:,11:13]-self.alt.xyz[:,13:15],self.alt.xyz[:,13:15]-self.alt.xyz[:,15:17])))
        else:
            self.root_delta=np.zeros(len(valid))
            self.alt_v=self.speed.copy()
            self.knee_delta=np.zeros_like(self.knee)
    def stats(self):
        C=self.C;K=self.K
        valid=self.good
        ind=np.where(valid)[0]
        if not len(ind):raise ValueError('There are no calibrated motion samples')
        support=self.touch
        moving=valid&(self.spin==0)&(self.flight==0)&(self.speed>.75)
        num=int(np.sum(valid[1:]&valid[:-1]))
        peak=int(ind[np.argmax(self.speed[valid])])
        raw=self.observed
        # Reproduce the confidence cut exactly from the exchanged float32 array.
        reliable=self.E.weight[:,:17].astype('f4')>np.float32(.64)
        table={}
        for v in sorted(np.unique(C.label)):
            ok=raw&(C.label==v)
            if not ok.any():continue
            keep=valid&(C.label[K.primary]==v)&(K.count>0)
            row=dict(samples=int(keep.sum()),ray_m_for_one_image_row=summarize(self.m_per_px[ok]),body_index=summarize(self.body_q[ok]),
                     image_fit_residual_px=summarize(self.pose_error[:,:17][ok[:,None]&reliable]),
                     root_change_without_steel_m=summarize(self.root_delta[keep]))
            table[str(v)]=row
        dtime=num/self.hz
        edges=self.edge[moving[:,None]&support]
        return dict(source_frames=len(self.T.idx),source_duration_s=float(probe()['duration']),
              effective_samples=len(self.T.frames),capture_instants=len(self.k),rate_hz=self.hz,
              missing_capture_instants=K.missing,overlap_pairs=len(K.double),
              first_metric_frame=self.original(ind[0]),last_metric_frame=self.original(ind[-1]),
              metric_observed=int(valid.sum()),duration_metric_s=dtime,
              metric_scope='camera_count > 0 only. Path and duration use adjacent measured pairs.',
              continued_instants=int(self.continued.sum()),
              horizontal_path_m=float(self.distance[-1]),speed_mean_mps=float(self.distance[-1]/max(.001,dtime)),
              peak_frame=self.original(peak),peak_speed_mps=float(self.speed[peak]),speed_mps=summarize(self.speed[valid]),
              ice_path_m=self.ice_length[-1],blade_3d_path_m=self.foot_length[-1],
              smoothing_sensitivity=self.window,view_diagnostics=table,
              edge_moving_contact_samples={key:int((edges==i).sum()) for i,key in enumerate(EDGE)},
              sensitivity_no_steel=dict(root_shift_m=summarize(self.root_delta[valid]),
                   speed_shift_mps=summarize(abs(self.speed-self.alt_v)[valid]),heading_shift_deg=summarize(self.fd[support]),
                   knee_shift_deg=summarize(self.knee_delta[support]),edge_roll_shift_deg=summarize(self.roll_delta[support])),
              source_view_errors_px=summarize(self.pose_error[:,:17][raw[:,None]&reliable]))
if __name__=='__main__':
    m=Program()
    info=m.stats()
    write_json('work/metrics.json',info)
    print(m.window,info['peak_frame'])
    print(info['edge_moving_contact_samples'])
    print('support',np.bincount(m.support),'angles',np.percentile(m.rps,[0,50,97,100]))
