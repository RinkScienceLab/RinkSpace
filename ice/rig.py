"""Differentiable skeleton and rocker profiles. No proprietary mesh assets are required."""
import torch
import numpy as np
from .skeleton import LENGTHS,GEAR,center,unit,norm
from .axial import components, DEG, LOWER, UPPER
def length(v):
    return torch.sqrt((v*v).sum(-1)+1.e-10)
def normalize(v):
    return v*torch.rsqrt((v*v).sum(-1,keepdim=True)+1.e-10)
def unit_vec(v):
    return v/torch.linalg.vector_norm(v,dim=-1,keepdim=True).clamp_min(1.e-12)
def dot(v,w):
    return (v*w).sum(-1)
def cross(v,w):
    return torch.linalg.cross(v,w,dim=-1)
def ortho(v,w):
    return normalize(v-dot(v,w)[...,None]*w)
def ortho_exact(v,w):
    return unit_vec(v-dot(v,w)[...,None]*w)
def spin(v,ang):
    """Active rotation about up, independently per timestep."""
    c=ang.cos()[:,None]
    s=ang.sin()[:,None]
    x,y,z=v.unbind(-1)
    return torch.stack([c*x-s*y,s*x+c*y,z],-1)
def mid(x,i):
    return (x[:,i]+x[:,i+1])*.5
def huber(x,r=2.5):
    # Pseudo-Huber with unit curvature at the origin in squared-loss convention.
    v=x/r
    return 2.*x.square()/(1.+torch.sqrt(1.+v.square()))
def softlog(x,r=2.5):
    return r*r*torch.log1p((x/r).square())
def encode(X,F,U,s):
    h=center(X,3)
    f=unit(X[:,0]-h)
    l=unit(X[:,3]-X[:,4])
    return np.concatenate([np.stack([h,f*.108*s,l*.078*s],1),X[:,5:17],X[:,23:25],F*.136*s,U*.116*s],1)
def prepare_hand(X,*,segments=None):
    # In cases with a missed palm, preserve the forearm direction until the hand can be fitted.
    v=X[:,23:25]-X[:,9:11]
    n=norm(v)
    palm_len=float(segments['palm']) if segments is not None and 'palm' in segments else .086
    suspect=(n<.034)|(n>.153)
    d=unit(X[:,9:11]-X[:,7:9])
    X[:,23:25]=X[:,9:11]+palm_len*np.where(suspect[...,None],d,unit(v))
    return X

class Rig:
    def __init__(self,s,tensor,leg_ratio=1.,*,segments=None,gear=None,rocker_5pt=None,gear_scale=None):
        self.s=s
        self.segments=dict(segments) if segments is not None else None
        self.gear=dict(gear) if gear is not None else None
        self.up=tensor([0.,0.,1.])
        self.lat=tensor([[[1.],[-1.]]])
        if gear is None:
            self.gs=float(s)
            self.ankle_up=GEAR['ankle_up']
            self.ankle_up_m=GEAR['ankle_up']*s
            self.ankle_back_m=GEAR['ankle_back']*s
            self.rail_m=GEAR['rail']*s
            self.tip_lift_m=GEAR['tip_lift']*s
            self.tail_lift_m=GEAR['tail_lift']*s
            self.rc=tensor([-.1185,-.068,0,.065,.1185])[None,None,:,None]*s
            self.rz=tensor([GEAR['tail_lift'],.001,0,.001,GEAR['tip_lift']])[None,None,:,None]*s
        else:
            self.gs=float(gear_scale) if gear_scale is not None else float(gear['rail'])/GEAR['rail']
            self.ankle_up_m=float(gear['ankle_up'])
            self.ankle_back_m=float(gear['ankle_back'])
            self.rail_m=float(gear['rail'])
            self.tip_lift_m=float(gear['tip_lift'])
            self.tail_lift_m=float(gear['tail_lift'])
            self.ankle_up=self.ankle_up_m/max(float(s),1.e-8)
            if rocker_5pt is not None:
                if isinstance(rocker_5pt,dict):
                    rk=np.array([rocker_5pt[k] for k in ('tail','rear','mid','fore','pick')],dtype=float)
                else:
                    rk=np.asarray(rocker_5pt,dtype=float)
                self.rc=tensor(rk[:,0])[None,None,:,None]
                self.rz=tensor(rk[:,1])[None,None,:,None]
            else:
                self.rc=tensor([-.5*self.rail_m,-.068*self.gs,0.,.065*self.gs,.5*self.rail_m])[None,None,:,None]
                self.rz=tensor([self.tail_lift_m,.001*self.gs,0.,.001*self.gs,self.tip_lift_m])[None,None,:,None]
        self.dist=tensor([LENGTHS[k] for k in ['upper','upper','fore','fore','femur','femur','tibia','tibia','shoulder','hip','palm','palm']])*s
        self.dist[4:8]*=leg_ratio
        self.neck=LENGTHS['neck']*s
        self.trunk=LENGTHS['trunk']*s
        self.ears_m=.134*s
        self.nose_m=.104*s
        self.fixed_segments=segments is not None
        if segments is not None:
            names_12=('upper','upper','fore','fore','femur','femur','tibia','tibia','shoulder','hip')
            if 'palm' in segments:
                self.dist=tensor([segments[name] for name in (*names_12,'palm','palm')])
            else:
                self.dist[:10]=tensor([segments[name] for name in names_12])
            self.upper_m=float(segments['upper'])
            self.fore_m=float(segments['fore'])
            self.femur_m=float(segments['femur'])
            self.tibia_m=float(segments['tibia'])
            self.shoulder_m=float(segments['shoulder'])
            self.hip_m=float(segments['hip'])
            self.palm_m=float(segments.get('palm',LENGTHS['palm']*s))
            self.neck=float(segments['neck'])
            self.trunk=float(segments['trunk'])
            if 'ears' in segments:
                self.ears_m=float(segments['ears'])
            if 'nose' in segments:
                self.nose_m=float(segments['nose'])
        self.pairs=tensor([[5,6,7,8,11,12,13,14,5,11,9,10],[7,8,9,10,13,14,15,16,6,12,23,24]]).long()
        self.raw_pairs=tensor([[0,1,2,3,6,7,8,9,0,6,4,5],[2,3,4,5,8,9,10,11,1,7,12,13]]).long()
        self.excess=tensor([1.,1.,1.,1.,.90,.90,.85,.85,2.65,1.25,1.66,1.66])
        self.facev=tensor([.108,.078,.136,.136,.116,.116])*s
        self.dirs=tensor([1,2,17,18,19,20]).long()
    def __call__(self,raw,root):
        s=self.s
        gs=self.gs
        # Kinematic centre is kept separate from internal deformation.
        verts=raw[:,3:17]
        h=raw[:,0]
        if self.fixed_segments:
            # Exact differentiable fixed-length forward kinematics for bound rigid segments,
            # keeping shoulder-girdle 3D orientation, pelvis 3D orientation, spine, and neck free.
            sh_mid=mid(verts,0)
            pel_mid=mid(verts,6)
            sh_dir=unit_vec(verts[:,0]-verts[:,1])
            hip_dir=unit_vec(verts[:,6]-verts[:,7])
            sh=torch.stack([sh_mid+.5*self.shoulder_m*sh_dir,sh_mid-.5*self.shoulder_m*sh_dir],1)
            hips=torch.stack([pel_mid+.5*self.hip_m*hip_dir,pel_mid-.5*self.hip_m*hip_dir],1)
            elbows=sh+self.upper_m*unit_vec(verts[:,2:4]-verts[:,0:2])
            wrists=elbows+self.fore_m*unit_vec(verts[:,4:6]-verts[:,2:4])
            palms=wrists+self.palm_m*unit_vec(verts[:,12:14]-verts[:,4:6])
            knees=hips+self.femur_m*unit_vec(verts[:,8:10]-verts[:,6:8])
            ankles=knees+self.tibia_m*unit_vec(verts[:,10:12]-verts[:,8:10])
            verts_fk=torch.cat([sh,elbows,wrists,hips,knees,ankles,palms],1)
            norm_fn=unit_vec
            ortho_fn=ortho_exact
        else:
            verts_fk=verts
            norm_fn=normalize
            ortho_fn=ortho
        bary=h*.082+mid(verts_fk,0)*.205+mid(verts_fk,2)*.044+mid(verts_fk,4)*.028+mid(verts_fk,6)*.355+mid(verts_fk,8)*.176+mid(verts_fk,10)*.11
        shift=root-bary
        head=h+shift
        limbs=verts_fk+shift[:,None]
        self.head=head
        fw=norm_fn(raw[:,1])
        left=ortho_fn(raw[:,2],fw)
        up=cross(fw,left)
        self.head_axes=(fw,left,up)
        half_ear=.5*self.ears_m
        nose_fwd=self.nose_m
        eye_fwd=nose_fwd*(.081/.104)
        eye_lat=half_ear*(.028/.067)
        face=torch.stack([head+nose_fwd*fw,head+eye_fwd*fw+.022*s*up+eye_lat*left,
                          head+eye_fwd*fw+.022*s*up-eye_lat*left,
                          head+half_ear*left,head-half_ear*left],1)
        self.hair=head+(.052*up-.044*fw)*s
        F=norm_fn(raw[:,17:19])
        U=ortho_fn(raw[:,19:21],F)
        L=cross(U,F)
        self.F,self.U,self.L=F,U,L
        ankle=limbs[:,10:12]
        middle=ankle+self.ankle_back_m*F-self.ankle_up_m*U
        self.middle=middle
        self.rocker=middle[:,:,None]+self.rc*F[:,:,None]+self.rz*U[:,:,None]
        self.rails=self.rocker[:,:,[0,-1]]
        self.boot=ankle+(.024*F-.037*U)*gs
        sign=self.lat*L
        feet=torch.stack([middle+(.094*F+.044*U-.028*sign)*gs,
                          middle+(.074*F+.040*U+.030*sign)*gs,
                          middle+(-.084*F+.084*U)*gs],2)
        x=torch.cat([face,limbs[:,:12],feet.flatten(1,2),limbs[:,12:]],1)
        self.raw=raw
        self.x=x
        self.pelvis=mid(x,11)
        self.chest=mid(x,5)
        self.femur=normalize(x[:,11:13]-x[:,13:15])
        self.calf=normalize(x[:,13:15]-x[:,15:17])
        return x
    def lengths(self,stiffness=1.,lengths=None):
        target=self.dist if lengths is None else lengths
        r=self.raw
        if self.fixed_segments and lengths is None:
            # Rigid link lengths on `self.x` are already exact; regularize only the latent radial gauge in `raw`.
            rv=r[:,3:17]
            distance=length(rv[:,self.raw_pairs[0]]-rv[:,self.raw_pairs[1]])
            e=(distance-target)/(.009*self.s)
        else:
            distance=length(self.x[:,self.pairs[0]]-self.x[:,self.pairs[1]])
            e=(distance-target)/(self.s*self.excess*(.0032/stiffness))
        ortho_loss=torch.cat([dot(normalize(r[:,1]),normalize(r[:,2]))[:,None],dot(normalize(r[:,17:19]),normalize(r[:,19:21]))],1)/.09
        frame=(length(r[:,self.dirs])-self.facev)/(.009*self.s)
        neck=(length(self.head-self.chest)-self.neck)/(.0033*self.s/stiffness)
        return e.square().sum()+frame.square().sum()+ortho_loss.square().sum()+neck.square().sum()
    def anatomy(self):
        s=self.s
        x=self.x
        F,U,L=self.F,self.U,self.L
        calf,fem=self.calf,self.femur
        hf,hl,hu=self.head_axes
        trunk=self.chest-self.pelvis
        t=normalize(trunk)
        lateral=normalize(x[:,5]-x[:,6])
        hip=normalize(x[:,11]-x[:,12])
        neck=self.head-self.chest
        h=normalize(neck)
        arm=normalize(x[:,9:11]-x[:,7:9])
        palm=normalize(x[:,23:25]-x[:,9:11])
        bodyfront=cross(lateral,t)
        knee=x[:,13:15]-.5*(x[:,11:13]+x[:,15:17])
        elbow=x[:,7:9]-.5*(x[:,5:7]+x[:,9:11])
        # Knee bend should be toward the boot toe and close to its sagittal plane.
        # Tolerate the larger relative ankle excursion in pointed, airborne feet.
        def pos(z):return torch.relu(z)
        legax=normalize(fem+calf)
        pole=ortho(F,legax)
        bendl=dot(knee,pole)/s
        axial=dot(calf,F)
        stance=dot(calf,U)
        sn,cs=components(x,F,cross,self.up)
        # Signed rotation about the calf, independent of world pitch. The
        # asymmetric barrier preserves turnout, including a full spread eagle.
        yaw=self.axial=torch.atan2(sn,cs+1.e-8)*self.lat[...,0]
        straight=(((t[:,2]-.82)/.14).clamp(0.,1.)*
                  ((dot(calf,fem).amax(1)-.74)/.17).clamp(0.,1.))
        extension=(length(trunk)-self.trunk)/s
        min_trunk=self.trunk/s-.082
        a=(
            extension/(.019-.011*straight),
            pos(extension-.0075)*straight/.0020,
            pos(min_trunk-length(trunk)/s)/.011,
            pos(extension-.039)/.010,
            pos(LOWER-yaw)/(.075),
            pos(yaw-UPPER)/(.096),
            pos(yaw.abs()-117.*DEG)/(.023),
            pos(.67-dot(h,t))/.14,
            dot(lateral,t)/.235,
            dot(hip,t)/.34,
            pos(dot(hip,t).abs()-.50)/.050,
            pos(hip[:,2].abs()-.76)/.065,
            pos(.43-dot(hip,lateral))/.21,
            pos(-.08-dot(h,t))/.19,
            pos(-.10-dot(hl,lateral))/.20,
            pos(-.33-dot(hu,t))/.21,
            pos(.17-dot(hu,h))/.34,
            pos(-.44-dot(hf,bodyfront))/.27,
            pos(-.16-dot(arm,palm))/.19,
            pos(.32-dot(arm,palm))/.43,
            pos(-.025-bendl)/.017,
            dot(knee,L)/(s*.066),
            dot(calf,L)/.194,
            pos(axial-.79)/.12,
            pos(-.72-axial)/.12,
            pos(.45-stance)/.10,
            pos(-.85-dot(fem,calf))/.06,
            pos(.057-length(x[:,13]-x[:,14])/s)/.022,
            pos(.051-length(x[:,15]-x[:,16])/s)/.021,
            pos(.10-length(x[:,7:9]-self.chest[:,None])/s)/.025,
        )
        return sum(z.square().sum() for z in a)
