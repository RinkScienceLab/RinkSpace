"""Camera reprojection and silhouette losses. Fixed original optics for rink views.
A separate weak-perspective image fit is used on shots with no ground reference.
"""
import numpy as np,cv2,torch
import torch.nn.functional as nnf
from pathlib import Path
from .rig import *
from .ptz import basis,project
from .cameras import local_basis
from .mask import transforms,load_seg
from .util import read_many

def weak_initial(C,B,X,E):
    R=local_basis(C)[:,:2].transpose(0,2,1)
    b=B.k.copy()
    xy=(X[:,0:11]-center(X,5)[:,None])@R
    delta=(E['uv'][:,:11]-xy*b[:,None,None])
    t=np.average(delta,axis=1,weights=np.repeat((E['weight'][:,:11]**4+.0001)[...,None],2,axis=-1))
    e=delta-t[:,None]
    w=E['weight'][:,:11]**3/(1+(np.linalg.norm(e,axis=-1)/b[:,None]/.061)**2)
    t=(w[...,None]*delta).sum(1)/(w.sum(1)[:,None]+1.e-7)
    return np.c_[t,np.log(b)],R
def prep_sdf():
    file=Path('work/distance.npy')
    mask,a,q=load_seg()
    if not file.is_file():
        def compute(m):
            sd=transforms(m)
            sd=cv2.resize(sd,(128,128),interpolation=cv2.INTER_AREA)
            return sd.astype('f2')
        arr=np.stack(list(read_many(mask,compute,threads=6)))
        np.save(file,arr)
    return np.load(file),a,q

class Projection:
    # Multipliers of the robust joint scale for the last two stages.
    joint_scales=(.72,.61)

    def calibrate_legs(self):
        """Relax only hip through foot observations, including the skate markers.

        Projection uses the 25 observed points, not the 21 rig parameters.
        The two palms follow the six foot markers and retain the arm scale.
        """
        scales = []
        for tight in Projection.joint_scales:
            scale = torch.full_like(self.radii, tight)
            scale[11:23] = 1.
            scales.append(scale)
        self.joint_scales = tuple(scales)

    def __init__(self,C,B,X,E,tensor):
        self.C=C
        self.camera_torch=C.model.to_torch(tensor)
        self.R=tensor(C.rotation_matrices(safe=True))
        self.center=tensor(C.optical_centers(safe=True))
        self.f=tensor(C.focal_px(safe=True))
        self.valid=tensor(C.valid).bool()
        self.s=float(B.scale)
        self.k=tensor(np.load('work/track.npz')['scale'])
        self.quality=tensor(C.model.quality_weights())
        self.velocity_fn=None
        self.blade_risk=None
        self.ankle_risk=None
        if getattr(C.model,'kind','')=='chongqing_sp26':
            # Per-landing-point ground_info risk: weak points stay active (>0)
            # while damped so a single far-low weak point cannot dictate whole-body depth or lift-off.
            gi_b=C.ground_risk(E['blade'].mean(2))
            gi_a=C.ground_risk(E['uv'][:,15:17])
            self.blade_risk=tensor(np.where(C.valid[:,None],gi_b['depth_trust'],1.))
            self.ankle_risk=tensor(np.where(C.valid[:,None],gi_a['depth_trust'],1.))
        weak,R=weak_initial(C,B,X,E)
        self.weak0=tensor(weak)
        self.Rw=tensor(R)
        self.weak=None
        self.angles=tensor(C.safe_cam()[:,:3])
        self.weak_scale=tensor([.064,.064,.074])
        self.radii=tensor([.015,.016,.016,.020,.020,.021,.021,.018,.018,.017,.017,
                           .028,.028,.017,.017,.021,.021,.029,.03,.029,.029,.03,.029,.023,.023])
        self.conf=tensor([.89,.34,.34,.54,.54,.91,.91,.98,.98,1.,1.,.79,.79,1.,1.,.94,.94,
                         .48,.39,.51,.48,.39,.51,.83,.83])
        self.tensor=tensor
        self.evidence(E)
    def evidence(self,E):
        self.E={k:self.tensor(E[k]) for k in ['uv','weight','blade','bladeq','boot','bootq','hair','hairq']}
        if getattr(self.C.model,'kind','')=='chongqing_sp26':
            gi_b=self.C.ground_risk(E['blade'].mean(2))
            gi_a=self.C.ground_risk(E['uv'][:,15:17])
            self.blade_risk=self.tensor(np.where(self.C.valid[:,None],gi_b['depth_trust'],1.))
            self.ankle_risk=self.tensor(np.where(self.C.valid[:,None],gi_a['depth_trust'],1.))
    def frame(self,x,offset):
        self.offset=offset
        self.ref=mid(x,5)
        self.weak=self.weak0+offset*self.weak_scale
        self.weak_coord=self.weak0[:,:2]+self.k[:,None]*(offset[:,:2]*.064)
    def map(self,x,*,velocity=None,motion_compensated=False):
        vel=velocity
        if vel is None and not motion_compensated and self.camera_torch.has_rolling_shutter and self.velocity_fn is not None:
            vel=self.velocity_fn(x)
        raw=self.camera_torch.project(x,velocity=vel,motion_compensated=motion_compensated)
        local=(x-self.ref[:,None])@self.Rw
        local=self.weak_coord[:,None]+local*torch.exp(self.weak[:,None,2:])
        return torch.where(self.valid[:,None,None],raw,local)
    def bundle(self,rig):
        pts32=torch.cat([rig.x,rig.rails.flatten(1,2),rig.boot,rig.hair[:,None]],1)
        p=self.map(pts32)
        self.p=p[:,:25]
        self.rails=p[:,25:29].view(-1,2,2,2)
        self.boot=p[:,29:31]
        self.hair=p[:,31]
        self.px_m=self.k*self.s
    def image_cost(self,rig,stage=0):
        E=self.E
        self.bundle(rig)
        s=self.px_m[:,None]
        a=1. if stage==0 else (.81 if stage==1 else .75)
        # Explicit pixel noise floor for small figures in the wide shot.
        error=length(self.p-E['uv'])
        sig=torch.sqrt((s*self.radii*a)**2+1.85**2)
        # Tighten the high-confidence joint likelihood only after settling
        # the discrete 2-D associations. Retain the robust outlier tails.
        if stage>=2:sig=sig*self.joint_scales[min(stage,3)-2]
        mask=(E['weight']/.84).clamp_max(1.16).square()*self.conf*self.quality[:,None]
        if self.ankle_risk is not None:
            mask=mask.clone()
            mask[:,15:17]=mask[:,15:17]*self.ankle_risk
            mask[:,17:23]=mask[:,17:23]*self.ankle_risk.repeat_interleave(3,dim=1)
        if stage==0:points=(huber(error/sig,2.4)*mask).sum()
        else:points=((.12*huber(error/sig,2.)+.88*softlog(error/sig,3.6))*mask).sum()
        q=(E['bladeq']/.81).clamp_max(1.)**2*self.quality[:,None]
        if self.blade_risk is not None:
            q=q*self.blade_risk
        d=length(self.rails-E['blade'])/torch.sqrt((s[...,None]*.012*a)**2+2.6**2)
        rails=(softlog(d,4.5 if stage==0 else 2.75)*q[...,None]).sum()
        diff=length(self.boot-E['boot'])/torch.sqrt((s*.025*a)**2+2.1**2)
        z=(E['bootq']/.89).clamp_max(1.)*self.quality[:,None]
        if self.blade_risk is not None:
            z=z*torch.sqrt(self.blade_risk.clamp_min(1.e-4))
        boots=(z*softlog(diff,4.8 if stage==0 else 3.1)).sum()
        hair=((E['hairq']**2)*softlog(length(self.hair-E['hair'])/(.045*s[:,0]),2.2)).sum()
        regular=self.offset.square().sum()*.18
        return points,rails+boots*.90+hair*.45,regular
    def weak_camera(self):
        return torch.cat([self.weak_coord,self.weak[:,2:]],1)
def marker_weights(ids,shot,review):
    """Layout matches Outline.markers and its radii, including both sides."""
    from .posture import outline_omissions,hidden_boot
    base,arm,leg=12,12,14
    weights=np.ones((len(ids),base+2*(arm+leg)),np.float32)
    for j,k,limb in outline_omissions(ids,shot,review):
        start=base+k*(arm+leg)
        target=slice(start,start+arm) if limb=='arm' else slice(start+arm,start+arm+leg)
        weights[j,target]=0.
    # The cut through the shin is a frame edge. The thigh is still seen.
    for j,k in hidden_boot(ids,review,below=True):
        start=base+k*(arm+leg)+arm+4
        weights[j,start:start+leg-4]=0.
    return weights


class Outline:
    def __init__(self,C,B,M,view,tensor):
        self.view=view
        self.s=view.s
        sdf,A,q=prep_sdf()
        self.sdf=tensor(sdf)[:,None]
        self.a=tensor(A[:,:,2])
        self.f=tensor(A[:,0,0])
        self.ppt=self.f*view.k*self.s
        # The segmenter's confident contour stops at the top of the boards.
        # A distance-transform penalty on the complete body would pull both
        # boots up to that edge and fold the knees. Keep visible joint rays
        # and the motion/contact model, omit the incomplete silhouette.
        from .posture import masks
        occluded=masks(C.ids,M.info)
        self.w=tensor((C.valid|C.local_body)*(~C.dissolve)*(~occluded)*np.clip((q-.68)/.22,0.,1.))
        self.radius=tensor([
            .077,.086,.079,.117,.11,.086,.105,.07,.068,.065,.062,.079,
            *([.042,.042,.039,.036,.033,.033,.033,.029,.025,.027,.028,.021,
               .067,.076,.069,.060,.049,.045,.048,.042,.038,.037,.044,.042,.032,.026]*2)
        ])
        self.outer_weight=self.w[:,None]
        if M.info.get('outline_omissions') or M.info.get('boot_occluded'):
            # If the segmenter cropped out a visible skate, exclusion alone
            # can force a knee to fold despite the ankle ray. Still explain
            # observed contour points and keep the remaining limbs inside.
            self.outer_weight=self.outer_weight*tensor(marker_weights(C.ids,C.shot,M.info))
        self.fr=tensor([.14,.39,.64,.86])[None,:,None]
        self.f3=tensor([.20,.54,.88])[None,:,None]
        self.f2=tensor([.28,.78])[None,:,None]
        self.edges=tensor(np.load('work/contours.npz')['points'][:,::2])
        self.nearest=None
    def line(self,x,y,frac):
        return x[:,None]+(y-x)[:,None]*frac
    def markers(self,r):
        x=r.x
        head=r.head
        chest=r.chest
        mid=r.pelvis
        # Short overlapping sphere chains approximate a clothed silhouette.
        base=torch.stack([head,head+r.head_axes[2]*.037*self.s,head-r.head_axes[2]*.035*self.s,
                    mid,mid+.22*(chest-mid),mid+.45*(chest-mid),mid+.75*(chest-mid),chest,
                    .62*chest+.38*x[:,5],.62*chest+.38*x[:,6],.64*chest+.36*head,r.hair],1)
        items=[base]
        for j in [0,1]:
            shoulder=x[:,5+j]
            elbow=x[:,7+j]
            wrist=x[:,9+j]
            palm=x[:,23+j]
            hip=x[:,11+j]
            knee=x[:,13+j]
            ankle=x[:,15+j]
            f,u=r.F[:,j]*r.gs,r.U[:,j]*r.gs
            items.extend([self.line(shoulder,elbow,self.fr),self.line(elbow,wrist,self.fr),
                self.line(wrist,palm,self.f2),self.line(palm,palm+(palm-wrist)*.64,self.f2),
                self.line(hip,knee,self.fr),self.line(knee,ankle,self.fr),
                torch.stack([ankle+u*.054,ankle,ankle-.037*u,ankle+.042*f-.049*u,ankle+.086*f-.058*u,
                            ankle+.116*f-.062*u],1)])
        return torch.cat(items,1)
    def cost(self,r,update=False):
        pix=self.view.map(self.markers(r))
        coord=pix*self.f[:,None,None]+self.a[:,None]
        grid=(coord+.5)/128-1.
        # Signed distance at each marker, in equivalent metres.
        signed=nnf.grid_sample(self.sdf,grid[:,None],align_corners=False,padding_mode='border')[:,0,0]
        outer=torch.relu(signed/self.ppt[:,None]+.70*self.radius[None]-.007)
        border=torch.relu(grid.abs()-1.).sum(-1)*128/self.ppt[:,None]
        e=outer+border
        exclusion=(huber(e/.023,2.6)*self.outer_weight).sum()
        if self.nearest is None or update:
            with torch.no_grad():
                dist=torch.cdist(self.edges,pix,compute_mode='donot_use_mm_for_euclid_dist')
                dist-=self.radius[None,None]*self.view.px_m[:,None,None]
                self.nearest=dist.argmin(-1)
        at=self.nearest
        nearest=pix.gather(1,at[...,None].expand(-1,-1,2))
        offset=length(self.edges-nearest)/self.view.px_m[:,None]-self.radius[at]
        e2=torch.relu(offset-.006)
        coverage=(softlog(e2/.028,3.4)*self.w[:,None]).sum()
        return exclusion*.48+coverage*.39
