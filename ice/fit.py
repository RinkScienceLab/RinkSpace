"""Global three-dimensional fitting of the complete sequence on one GPU.
Image observations, physical priors and review relations remain distinct.
All losses use metres (or pixel residuals scaled by the projected calibration).
"""
from pathlib import Path
import argparse,sys,time
import numpy as np
import torch
import torch.nn.functional as nnf
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from .rig import *
from .axial import glide_evidence, resolve_directions, DEG, EXCURSION, WINDOW
from .viewloss import Projection,Outline
from .body import read_body,resolve_arm_depth,resolve_head_turns,resolve_held_skate,resolve_release
from .posture import RELATION_JOINT,paired_palms,held_spin_steps,held_pairs,held_skate_pairs,occlusion_order,rail_order
from .events import read_motion
from .timeline import load,odd_window
from .clocking import Clock
from .cameras import read
from .skeleton import mass,turn,gear_kwargs
from .util import write_json
from .binding import load_project_binding,stamp_npz_provenance,verify_npz_provenance

def palm_pair_cost(left,right,scale,separation):
    """Allow different wrist and elbow angles while the hands stay together."""
    gap=length(left-right)/scale-separation
    return (huber(gap/.011,2.1)+(torch.relu(gap-.012)/.0045).square()).sum()

def depth_order_cost(gap,margin):
    """The joint radii are approximate, but a traced occlusion fixes the sign.

    A saturated loss alone can preserve a reversed front/back assignment
    all the way through an unwrapping landing. Only a reversed ordering
    gets the quadratic term. No target depth is supplied.
    """
    return huber(torch.relu(margin-gap)/.016,2.5)+(torch.relu(-gap)/.018).square()


def support_gap_cost(height,reviewed,scale):
    """Keep a reviewed support from floating when a second blade is low.

    The generic floor term sees only the lower of the two blades. Retain
    the robust contact loss near the ice and add curvature for clear gaps.
    """
    return (reviewed*torch.relu(height/scale-2.).square()).sum()


def lower_crop_cost(y,edge,px_m):
    """A one-sided observation without a target outside the frame."""
    sig=torch.sqrt((.012*px_m).square()+2.**2)
    return huber(torch.relu(edge-y)/sig,2.2).sum()


def rail_direction_cost(rail,normal,px_m,q):
    """Perpendicular component in pixels, independent of image translation.

    Leave tolerance for a few degrees and the image noise floor. Reuse the
    active endpoint weights so the steel ablation removes this term too.
    """
    err=dot(rail[:,0]-rail[:,1],normal).abs()
    z=torch.relu(err-.012*px_m)/torch.sqrt((.008*px_m).square()+1.6**2)
    return ((q/.28).clamp(0,1)*huber(z,2.)).sum()


def knots(n,spacing,tensor):
    # Uniform cubic B-splines. Coarse corrections can change range without
    # causing a sawtooth derivative at the interpolation knots.
    t=np.arange(n,dtype=float)/spacing
    a=t-np.floor(t)
    w=np.stack([(1.-a)**3,4.-6*a*a+3*a**3,1+3*a+3*a*a-3*a**3,a**3],1)/6.
    i=t.astype('i')[:,None]+np.arange(4)
    return int(i.max()+1),tensor(i).long(),tensor(w[...,None])
def read_init(tag='initial'):
    return dict(np.load('work/'+tag+'.npz'))
def dyn_diff(x):return x[2:]+x[:-2]-2.*x[1:-1]
def grip_reach(gap):
    """Distance from middle knuckle to steel, normalized by body scale.

    The middle finger has 74 mm of links before flexion. At a fast release a
    robust loss alone can leave the held rail beyond even a straight finger.
    """
    return (1.85*huber((gap-.036)/.016,2.4)+(torch.relu(gap-.067)/.005).square()).sum()


def grip_motion(local,dt):
    """Allow sliding along the rail while discouraging a grip through the sole.

    Coordinates follow the boot frame (fore-aft, lateral, up). Looser wrist
    constraints allow the hand to pivot through a large body extension.
    """
    palm,wrist=local.unbind(1)
    # The mounting space above the rail is limited. Near either end or
    # beyond the side of the boot the wrist can pass higher.
    limit=torch.relu(palm[:,2]-.008)
    room=torch.relu(wrist[:,0].abs()-.10)+torch.relu(wrist[:,1].abs()-.03)
    intrusion=torch.relu(wrist[:,2]-.030-1.6*room)
    penalty=(limit/.008).square().sum()+(intrusion/.014).square().sum()
    v=(local[1:]-local[:-1])/dt[:,None,None]
    across=length(v[...,1:])
    drift=length(v)*.65+across*.35
    return penalty+huber(drift[:,0]/.23,2.2).sum()+.5*huber(drift[:,1]/.47,2.2).sum()


class Problem:
    def __init__(self,device='cuda',init='initial',outline=True,evidence='observations',release=False,*,reseed=False):
        self.binding=load_project_binding('.',require=False,entry_point='ice.fit.Problem')
        C,T,M,B=read(),load(),read_motion(),read_body()
        if self.binding is not None:
            verify_npz_provenance(f'work/{init}.npz',binding=self.binding,expected_camera_digest=C.camera_digest,entry_point='ice.fit.Problem')
            verify_npz_provenance(f'work/{evidence}.npz',binding=self.binding,expected_camera_digest=C.camera_digest,entry_point='ice.fit.Problem')
        E=dict(np.load(f'work/{evidence}.npz'))
        data=read_init(init)
        self.C,self.M,self.T,self.B=C,M,T,B
        self.n=n=len(C.ids)
        self.refining=init!='initial'
        self.continuity=None
        self.s=s=float(B.scale)
        rate=float(T.rate)
        self.rate=rate
        self.device=device
        self.tensor=tensor=lambda a:torch.as_tensor(a,dtype=torch.float32,device=device)
        self.clock=Clock(C,T)
        self.share,self.sequence=self.clock.torch_maps(tensor)
        self._take_tensor=tensor(self.clock.take).long()
        self.np=lambda a:a.detach().cpu().numpy()
        self.params=[]
        def new(x):
            # as_tensor may alias the initial prior on CPU.
            z=torch.nn.Parameter(tensor(x).clone())
            self.params.append(z)
            return z
        self.create=new
        self.valid=tensor(C.valid)
        self.ids=C.ids
        gkw=gear_kwargs(B)
        self.rig=Rig(s,tensor,float(getattr(B,'leg_ratio',1.)),segments=getattr(B,'segments',None),**gkw)
        # Initialization and weak monocular prior are intentionally different.
        X=data['xyz'].copy()
        if reseed and 'touch_conf' in data and M.info.get('segment_clearance'):
            resolve_arm_depth(X,C,B,M,self.clock,E)
            resolve_head_turns(X,C,self.clock)
            resolve_held_skate(X,data['F'],data['U'],C,M,self.clock)
            resolve_release(X,data['F'],data['U'],C,M,self.clock,E)
        if reseed and self.refining and not release:
            data['F'],data['U']=resolve_directions(X,data['F'],data['U'],data['contact'],
                                                  C,M,self.clock,E,s,warm=True,**gkw)
        _,glide=glide_evidence(X,data['F'],data['U'],data['contact'],C.valid&~C.dissolve,M,self.clock,s,**gkw)
        self.glide_weight=tensor(glide)
        x0=prepare_hand(X.copy(),segments=getattr(B,'segments',None))
        raw=encode(x0,data['F'],data['U'],s)
        charge=mass(x0)
        raw[:,[0]+list(range(3,17))]-=charge[:,None]
        self.raw=new(raw)
        self.view=Projection(C,B,X,E,tensor)
        if C.model.has_rolling_shutter:
            self.view.velocity_fn=self._capture_velocity
        self.outline=Outline(C,B,M,self.view,tensor) if outline else None
        self.start=tensor(raw)
        self.weak=new(np.zeros((n,3)))
        if 'weak' in data:self.view.weak0=tensor(data['weak'])
        self.refangle=tensor(M.theta)
        self.delta=new(data.get('delta',np.zeros(n)))
        self.spin=tensor(M.spin>0)
        steps=held_spin_steps(C.ids,self.clock.take,M.spin,M.flight,M.info.get('held_spin',[]))
        self.held=tensor(steps).long()
        left,right=held_pairs(steps,rate).T
        self.spans=tensor(left).long(),tensor(right).long(),tensor(.025+.12*(right-left)/rate)
        self.air_hold=None
        if M.info.get('held_air'):
            from .posture import air_steps
            self.air_hold=tensor(air_steps(C.ids,self.clock.take,M.flight,M.info)).long()
        self.boot_pairs=[]
        held_free=np.zeros((n,2),bool)
        for leg,pairs in held_skate_pairs(C.ids,self.clock.take,M.spin,M.flight,M.support,M.info,rate):
            a,b=pairs.T
            held_free[:,leg]|=np.isin(self.clock.take,np.unique(pairs))
            # A hand can release the shin or change sides without the folded
            # skate rocking through the other leg. No position is prescribed.
            gap=(b-a)/rate
            pos=np.where(b-a==1,.25*gap,.019+.073*gap)
            direction=np.where(b-a==1,1.10*gap,.10+.48*gap)
            self.boot_pairs.append((leg,tensor(a).long(),tensor(b).long(),tensor(pos),tensor(direction)))
        self.still_points=[]
        if 'touch_conf' in data and M.info.get('segment_clearance'):
            from .posture import settled_anchor
            # A hand may stay planted after the knee leaves the ice. Test
            # each reviewed interval separately, using both cameras for the
            # rays but only one world-space penalty per shared capture.
            supports=[(a,b,None) for a,b in M.info.get('settled_kneel',[])]
            supports.extend((a,b,9+'LR'.index(k)) for a,b,k in M.info.get('hand_ice',[]))
            for a,b,wrist in supports:
                j=np.flatnonzero((C.ids>=a)&(C.ids<=b))
                fix=settled_anchor(C,j,E,s,wrist)
                if fix is not None:
                    joints,xy=fix
                    _,first=np.unique(self.clock.take[j],return_index=True)
                    self.still_points.append((tensor(j[first]).long(),tensor(joints).long(),tensor(xy)))
        self.settled=None
        if M.info.get('settled_kneel'):
            from .posture import settled_pairs,settled_views
            self.still=[tensor(np.unique(self.clock.take[j])).long()
                        for j in settled_views(C.ids,C.shot,C.valid,M.info)]
            a,b=settled_pairs(C.ids,self.clock.take,M.spin,M.flight,C.valid|C.local_body,M.info,rate).T
            gap=(b-a)/rate
            pos=np.where(b-a==1,.12*gap,.008+.025*gap)
            direction=np.where(b-a==1,.56*gap,.04+.14*gap)
            self.settled=tensor(a).long(),tensor(b).long(),tensor(pos),tensor(direction)
        self.flight=tensor(M.flight>0)
        self.air=self.flight.bool()
        vi=(M.spin>0).astype('d')
        win=gaussian_filter1d(vi,rate*.061)
        wair=gaussian_filter1d((M.flight>0).astype('d'),rate*.050)
        self.win=tensor(win)
        self.fast=tensor(np.maximum(np.abs(M.omega)/2.5,np.maximum(win,wair)).clip(0,1))
        self.rigidity=tensor(np.clip(np.maximum(win, wair*.6),.0,1.))
        self.attn=tensor(np.where(C.valid,1.,.27))
        self.q=tensor(data['contact'])
        self.seat=None
        if M.info.get('seated'):
            from .posture import seated
            mask=seated(C.ids,M.info)
            self.seat=tensor(np.flatnonzero(mask)).long()
            self.q=self.q*(1.-tensor(mask)[:,None])
        self.hands_only=None
        if M.info.get('hand_support'):
            from .posture import hand_support
            self.hands_only=tensor(hand_support(C.ids,M.info).any(1))
            self.q=self.q*(1.-self.hands_only[:,None])
        self.slide=None
        if M.info.get('boot_slide'):
            from .posture import sliding_boots
            self.slide=tensor(sliding_boots(C.ids,M.info))
            self.side_slide=tensor(sliding_boots(C.ids,M.info,'side'))
            self.toe_slide=tensor(sliding_boots(C.ids,M.info,'toe'))
            self.q=self.q*(1.-self.slide)
        self.toes=self.steep=None
        if M.info.get('toe_steps'):
            from .posture import toe_steps
            self.toes=tensor(toe_steps(C.ids,M.info))
            steep=toe_steps(C.ids,M.info,steep=True)
            if steep.any():
                self.steep=tensor(steep)
            self.glide_weight*=1.-self.sequence(self.toes)
        from .posture import free_sweeps,arm_reaches,outline_omissions
        arms=list(arm_reaches(C.ids,C.shot,C.valid,M.info))
        self.reaching=None
        if arms:
            rows=np.concatenate([np.stack([j,np.full_like(j,k),np.full_like(j,sign)],1)
                                 for j,k,sign in arms])
            j,k,sign=tensor(rows).T
            self.reaching=j.long(),k.long(),sign
        self.sweeps=[(tensor(j).long(),leg,sign,straight) for j,leg,sign,straight
                     in free_sweeps(C.ids,C.shot,C.valid,M.info)]
        # With contact inference complete, fit the clearance of every
        # visibly lifted skate, including brief crossings. During the earlier
        # solves only held positions are stable enough for this cue.
        if 'touch_conf' in data and M.info.get('segment_clearance'):
            held_free[:]=True
        confirmed=np.zeros_like(E['weight'],dtype=bool)
        clear=np.zeros_like(held_free)
        for a,b,side in M.info.get('visible_free',[]):
            idx=np.flatnonzero((C.ids>=a)&(C.ids<=b))
            leg='LR'.index(side)
            self.q[tensor(idx).long(),leg]=0.
            clear[idx,leg]=True
            # A visually confirmed separation can otherwise be discarded as
            # an outlier when both 3D ankles project onto the supporting boot.
            # Retain only confident, distinct image detections. No test marks
            # or prescribed separation distances are used.
            ankles=E['uv'][idx,15:17]
            visible=(E['weight'][idx,15:17].min(1)>.43)
            separated=np.linalg.norm(ankles[:,0]-ankles[:,1],axis=1)>.07*B.k[idx]*s
            use=idx[visible&separated]
            confirmed[use,15+leg]=True
        # A landmark reviewed outside its mask can otherwise get nearly
        # zero influence in the saturating part of the image loss. Retain
        # robust influence only for detected, distinct and visible endpoints.
        for j,k,limb in outline_omissions(C.ids,C.shot,M.info):
            joint=(9 if limb=='arm' else 15)+k
            other=joint+1-2*k
            gap=np.linalg.norm(E['uv'][j,joint]-E['uv'][j,other],axis=1)
            seen=(E['weight'][j,joint]>.35)&(gap>.065*B.k[j]*s)
            confirmed[j[seen],joint]=True
        self.lower_crop=None
        if M.info.get('boot_occluded'):
            from .posture import hidden_boot
            from .util import probe
            below=np.zeros((n,2),bool)
            for j,k in hidden_boot(C.ids,M.info,below=True):
                below[j,k]=True
            if below.any():
                j,k=np.where(below)
                self.lower_crop=tensor(j).long(),tensor(k+15).long(),float(probe()['height'])
                # Preserve the visible knee while the ankle is censored.
                confirmed[j,13+k]|=E['weight'][j,13+k]>.64
        self.confirmed=tuple(tensor(idx).long() for idx in np.where(confirmed))
        self.free_margin=tuple(tensor(j).long() for j in np.where(clear&held_free))
        self.details={key:data[key] for key in ['touch_score','touch_conf','free_height'] if key in data}
        self.form=None
        if 'knee' in data:
            from .balance import Form
            self.form=Form(self,data)
        self.manual=tensor(np.where(M.support[:,None]>=0,M.support[:,None]==np.array([0,1])[None],False))
        # A free toe can touch the ice beside the weight-bearing skate.
        # This geometric cue does not determine the load on either skate.
        from .posture import extra_contacts
        required=tensor(extra_contacts(C.ids,M.info))
        self.q=torch.maximum(self.q,required)
        self.manual=torch.maximum(self.manual,required)
        # When relaxing to test a second contact, keep reviewed stances and
        # require at least one blade (or a knee) at the ice. Other terms still
        # know which way a skate is travelling.
        self.plant=self.manual*self.q if release else self.q
        self.release=release
        self.wrap_grip=M.info.get('grip_fit')=='wrap'
        self.relations=[]
        self.shared_grip=[]
        self.grip_times={}
        if self.wrap_grip:
            # Two hands may grasp the same blade. Avoid putting their
            # middle knuckles at the same point during the handover.
            holds=np.zeros((n,2,2),bool)
            for a,b,src,dst,_ in M.info['relations']:
                if dst.endswith('_skate'):
                    holds[(C.ids>=a)&(C.ids<=b),'LR'.index(src[0]),'LR'.index(dst[0])]=True
            idx=np.flatnonzero(holds.all(axis=1).any(axis=1))
            if len(idx):
                self.shared_grip.append(tensor(idx).long())
        self.hand_ice=[]
        orders=list(rail_order(C.ids,C.shot,C.valid,M.info))
        self.rail_order=[(tensor(j).long(),leg,dim,sign) for j,leg,dim,sign in orders]
        self.support_rails=None
        if 'touch_conf' in data and M.info.get('segment_clearance'):
            from .posture import support_rails
            j,leg,normal=support_rails(C,self.clock,M,E,self.np(self.view.k)*s,data['contact'])
            if len(j):
                self.support_rails=tensor(j).long(),tensor(leg).long(),tensor(normal)
        self.toe_rails=None
        if orders and self.toes is not None and 'touch_conf' in data:
            from .posture import toe_rail_gaps
            gaps=toe_rail_gaps(orders,toe_steps(C.ids,M.info),E['blade'],self.np(self.view.k)*s)
            j,leg=np.where(gaps.any(axis=2)&(E['bladeq']<.5))
            if len(j):
                self.toe_rails=(tensor(j).long(),tensor(leg).long(),tensor(gaps[j,leg]),
                                tensor(np.sign(E['blade'][j,leg,0]-E['blade'][j,leg,1])))
        self.occlusions=[(tensor(idx).long(),near,far,margin)
                         for idx,near,far,margin in occlusion_order(C.ids,C.shot,C.valid,M.info)]
        self.forearm_ice=[]
        self.kneeling=[]
        for a,b,side in M.info.get('knee_slide',[]):
            use=np.flatnonzero((C.ids>=a)&(C.ids<=b))
            if len(use):self.kneeling.append((tensor(use).long(),13+'LR'.index(side)))
        self.catches=[]
        for a,b,side,shape in M.info.get('overhead_catch',[]):
            use=np.flatnonzero((C.ids>=a)&(C.ids<=b))
            if len(use):self.catches.append((tensor(use).long(),'LR'.index(side),shape))
        for a,b,side in M.info.get('hand_ice',[]):
            use=np.flatnonzero((C.ids>=a)&(C.ids<=b))
            if len(use):self.hand_ice.append((tensor(use).long(),'LR'.index(side)))
        for a,b,side in M.info.get('forearm_ice',[]):
            use=np.flatnonzero((C.ids>=a)&(C.ids<=b))
            if len(use):self.forearm_ice.append((tensor(use).long(),'LR'.index(side)))
        for a,b,src,dst,value in M.info['relations']:
            use=np.nonzero((C.ids>=a)&(C.ids<=b))[0]
            if paired_palms(src,dst,value):
                _,first=np.unique(self.clock.take[use],return_index=True)
                use=use[first]
            if len(use):
                if self.wrap_grip and dst.endswith('_skate') and M.info.get('segment_clearance'):
                    # Evaluate relative motion once per actual capture. Two
                    # source views can overlap or be out of acquisition order.
                    capture,first=np.unique(self.clock.take[use],return_index=True)
                    self.grip_times[len(self.relations)]=(tensor(use[first]).long(),tensor(np.diff(capture)/rate))
                self.relations.append((tensor(use).long(),'LR'.index(src[0]),'LR'.index(dst[0]),dst[2:],value))
        # Global motion components. The per-sample offset resolves the remaining
        # image residual, and two coarser bases allow sub-metre parallax correction.
        anchor=np.load('work/track.npz')['xyz']
        self.anchor=tensor(anchor)
        self.coast=None
        if 'touch_conf' in data and M.info.get('segment_clearance'):
            from .balance import coast_weights
            d,w=coast_weights(anchor,C,M,self.clock)
            if w.any():self.coast=d,tensor(w)
        self.root0=tensor(charge)
        self.tr=new(np.zeros((n,3)))
        self.normalizer=tensor([.325,.325,.74])
        self.controls=[]
        for gap,scale in [(4,.62),(15,1.18),(42,1.16)]:
            size,idx,w=knots(n,max(2,int(gap*rate/25)),tensor)
            self.controls.append((new(np.zeros((size,2))),idx,w*scale))
        self.up=tensor([0.,0.,1.])
        self.sigma_vel=tensor([.041,.030,.026,.039,.039,.078,.078,.096,.096,.026,.026,.056,.056,.081,.081,.10,.10,.054,.054,.043,.043])*s*(25./rate)
        self.sigma_acc=tensor([.017,.014,.014,.016,.016,.028,.028,.037,.037,.011,.011,.022,.022,.032,.032,.04,.04,.027,.027,.021,.021])*s*(25./rate)**1.65
        self.posids=tensor([0,3,4,5,6,7,8,9,10,11,12,13,14,15,16]).long()
        self.rawsigma=tensor([.110,.064,.061,.090,.090,.128,.128,.149,.149,.065,.065,.12,.12,.14,.14,.165,.165,.129,.129,.115,.115])*s
        on=tensor(np.where(C.valid,1.,.58))
        self.prior_w=on[:,None]*(.70+self.rigidity[:,None]*.08)
        self.impact=tensor(maximum_filter1d((M.flight>0).astype(float),odd_window(rate,.16)))
        self.freq=(25./rate)**2
        self.buffer=tensor([1.,1.,1.])
        self.gravity=tensor([0.,0.,-9.80665/rate**2])
        self.air_vertical_sigma=.0023
        self.ankle_lateral_sigma=.085
        self.xy_noise=tensor((.0065-.0048*win)*(25/rate)**2)
        self.z_noise=tensor((.0104-.0044*win)*(25/rate)**2)
        self.sg=tensor([.44,.44,.19])
        self.leg_dir=tensor(np.array([1.,-1.]))
        self.wscale=1.
        self.shape=None
        self.tm={key:self.sequence(getattr(self,key)) for key in
                 ['fast','rigidity','win','flight','xy_noise','z_noise','impact']}
    def _capture_velocity(self,pts_j):
        """Continuous human-clock 3D velocity `v(u)` mapped to exposures `j` for rolling-shutter projection."""
        seq=self.sequence(pts_j)
        m=seq.shape[0]
        if m<2:
            return torch.zeros_like(pts_j)
        if m==2:
            dv=(seq[1:2]-seq[0:1])*self.rate
            v_u=torch.cat([dv,dv],dim=0)
        else:
            v_mid=(seq[2:]-seq[:-2])*(.5*self.rate)
            v_0=(seq[1:2]-seq[0:1])*self.rate
            v_last=(seq[-1:]-seq[-2:-1])*self.rate
            v_u=torch.cat([v_0,v_mid,v_last],dim=0)
        return v_u[self._take_tensor]
    def root_xyz(self):
        t=self.root0+self.tr*self.normalizer
        dv=sum((a[where]*w).sum(1) for a,where,w in self.controls)
        return torch.cat([t[:,:2]+dv,t[:,2:]],1)
    def joint_motion(self):
        """Bound local articulation on the capture clock, never world spin."""
        r=self.rig
        x=r.x
        neck=(r.head-r.chest)/self.s
        vertical=normalize(r.chest-r.pelvis)
        front=normalize(cross(x[:,5]-x[:,6],vertical))
        axes=torch.stack([front,cross(vertical,front),vertical],1)
        local=self.sequence(dot(axes,neck[:,None]))
        cost=.54*huber(length(dyn_diff(local))/(.008*(25./self.rate)**1.6),2.4).sum()
        angle=self.sequence(r.axial)
        # The allowed interval spans less than pi. Crossing the +/-pi seam
        # in one step is an error, not a permissible wrap-around.
        speed=abs(angle[1:]-angle[:-1])*self.rate
        cost+=.16*huber(speed/3.2,2.).sum()+(torch.relu(speed-5.2)/2.7).square().sum()
        # Short windows also catch a reversal hidden by a rotating knee pole.
        # Use 3-D chord distances so a near-vertical blade is well conditioned.
        hip=normalize(x[:,11,:2]-x[:,12,:2])
        def local_frame(v):
            a,b,z=v.unbind(-1)
            l,m=hip[:,0:1],hip[:,1:2]
            return self.sequence(torch.stack([a*m-b*l,a*l+b*m,z],-1))
        fd=local_frame(r.F)
        flat=normalize(fd[...,:2])
        horizontal=((.78-fd[...,2].detach().abs())/.18).clamp(0.,1.)
        ankle=local_frame(x[:,15:17]-r.pelvis[:,None]).detach()
        for seconds in (.06,.12,.20,.24,WINDOW):
            n=max(1,round(seconds*self.rate))
            moved=length(ankle[n:]-ankle[:-n])
            quiet=((EXCURSION+.11-moved)/.11).clamp(0.,1.)
            chord=length(fd[n:]-fd[:-n])
            limit=2.*np.sin((33.+220.*n/self.rate)*DEG*.5)
            cost+=(quiet*(torch.relu(chord-limit)/.038).square()).sum()
            # A pair of pitched blades can have opposite horizontal headings
            # even when the full three-dimensional chord is relatively short.
            heading=length(flat[n:]-flat[:-n])
            weight=quiet*horizontal[n:]*horizontal[:-n]
            cost+=(weight*(torch.relu(heading-limit)/.044).square()).sum()
        return cost
    def motion(self,root,stage):
        r=self.rig
        theta=self.refangle+self.share(self.delta)
        raw=r.raw
        tm=self.tm
        # Subtract the instantaneous internal translation; never penalize
        # a global translation as an arm motion.
        x=r.x
        pts=torch.cat([r.head[:,None],x[:,5:17],x[:,23:25]],1)-root[:,None]
        local=raw.clone()
        local[:,self.posids]=pts
        align=self.sequence(spin(local,-theta))
        velocity=align[1:]-align[:-1]
        acc=dyn_diff(align)
        vel=length(velocity)/self.sigma_vel[None]
        curve=length(acc)/self.sigma_acc[None]
        smooth=torch.maximum(tm['rigidity'][1:-1],tm['win'][1:-1])
        inertia=(huber(curve,2.2)*(.53+.82*smooth[:,None])).sum()
        slow=(huber(vel,2.0)*(.19+.47*tm['rigidity'][1:,None])).sum()
        if self.held.numel():
            # The observed shape holds while the skater continues to turn.
            # Limit motion *relative* to that rotation, in m/s at unit scale.
            drift=length(velocity[self.held][:,self.posids])*self.rate/self.s
            slow+=.52*huber(drift/.43,1.9).sum()
            left,right,scale=self.spans
            drift=length((align[right]-align[left])[:,self.posids])/self.s
            slow+=.48*huber(drift/scale[:,None],2.).sum()
        if self.air_hold is not None:
            # During the closed part of a jump both legs turn with the body.
            # Never prescribe a separation or a total number of revolutions.
            pair=x[:,15:16]-x[:,16:17]
            rel=self.sequence(spin(pair,-theta))[:,0]
            j=self.air_hold
            speed=length(rel[j+1]-rel[j])*self.rate/self.s
            slow+=2.4*huber(speed/.48,2.5).sum()
        for leg,a,b,dist,chord in self.boot_pairs:
            ankle=x[:,15+leg]-x[:,16-leg]
            vectors=torch.stack((ankle/self.s,r.F[:,leg],r.U[:,leg]),dim=1)
            aligned=self.sequence(spin(vectors,-theta))
            change=length(aligned[b]-aligned[a])
            slow+=1.4*huber(change[:,0]/dist,2.).sum()
            slow+=.62*huber(change[:,1:]/chord[:,None],2.).sum()
        if self.settled is not None:
            a,b,dist,chord=self.settled
            legs=(x[:,11:17]-x[:,11:13].mean(1,keepdim=True))/self.s
            shape=self.sequence(torch.cat((legs,r.F,r.U),dim=1))
            change=length(shape[b]-shape[a])
            slow+=1.4*huber(change[:,:6]/dist[:,None],2.).sum()
            slow+=.8*huber(change[:,6:]/chord[:,None],2.).sum()
            # A long hold seen by different cameras can drift to conflicting
            # depths even with small adjacent differences. Use a common shape
            # on the capture clock, counting an overlapping exposure only once.
            for j in self.still:
                v=shape[j]
                err=length(v-v.mean(0))
                slow+=huber(err[:,:6]/.015,2.).sum()+.6*huber(err[:,6:]/.066,2.).sum()
        # Also regularize in the world frame when turning slowly.
        glob=length(dyn_diff(self.sequence(local)))/self.sigma_acc[None]
        inertia+=.32*(huber(glob,1.7)*(1.-tm['fast'][1:-1,None])**2).sum()
        if self.refining:
            # A level skate travelling end-on can flip in a single-view solution.
            # Bound sudden *relative* changes, leaving the measured spin untouched.
            fd=self.sequence(spin(r.F,-theta))
            ud=self.sequence(spin(r.U,-theta))
            chord=length(fd[1:]-fd[:-1])*(self.rate/25.)
            inertia+=((torch.relu(chord-.49)/.074).square()).sum()
            inertia+=.60*(huber(length(dyn_diff(fd))/(.138*self.freq),2.4)).sum()
            inertia+=.42*(huber(length(dyn_diff(ud))/(.126*self.freq),2.4)).sum()
        prior=(softlog(length(local-self.start)/self.rawsigma[None],2.55)*self.prior_w).sum()
        phase=(self.delta/.16).square().sum()+(dyn_diff(self.sequence(self.delta))/(.057*self.freq)).square().sum()
        path=self.sequence(root)
        dr=dyn_diff(path)
        # Height is unconstrained by the floor during flight; integrate an
        # approximately parabolic centre trajectory with free launch velocity.
        flight=tm['flight'][1:-1]
        h=tm['xy_noise'][1:-1]*(1.-flight)+flight*.00120*self.freq
        vz=tm['z_noise'][1:-1]*(1.-flight)+flight*self.air_vertical_sigma*self.freq
        g=dr-self.gravity[None]*flight[:,None]
        planar=length(g[:,:2])/h
        vertical=g[:,2]/vz
        track=(planar.square()+huber(vertical,3.1)).sum()
        speed=(path[1:,:2]-path[:-1,:2])*self.rate
        if self.coast is not None:
            # Penalize rapid changes of chord speed without damping a
            # steady turn. The stencil runs on the acquisition clock.
            d,w=self.coast
            chord=length(path[d:,:2]-path[:-d,:2])
            tangential=(chord[d:]-chord[:-d])*(self.rate/d)**2
            track+=(w*(tangential/.60).square()).sum()
        endslow=length(speed)/(.94*self.s)
        track+=(endslow.square()*(tm['win'][1:]**3)*.18).sum()
        track+=(torch.relu(length(speed)-8.6)/.78).square().sum()
        track+=((root-self.anchor)/self.sg).square().sum()*.52
        track+=sum(v.square().sum() for v,i,w in self.controls)*.44
        if self.continuity is not None:
            inertia+=self.continuity(self)
        return inertia+slow+.29*phase+self.joint_motion(),prior,track
    def contacts(self,stage):
        r=self.rig
        # Discrete samples of the rocker allow a pitched toe-pick take-off.
        heights=r.rocker[...,2]/self.s
        h=torch.amin(heights,dim=2)
        self.minh=h*self.s
        sc=[.009,.0042,.0024,.0018][stage]
        cost=(self.plant*huber(h/sc,2.4)).sum()
        if self.form is not None and self.form.clearance is not None:
            cost+=support_gap_cost(h,self.manual,sc)
        cost+=torch.relu(-h/(sc*.7)).square().sum()
        floor=1.-self.flight
        if self.seat is not None:
            floor[self.seat]=0.
            # Infer pelvis roll from the observations. Only the lower hip
            # centre is tied to the cushion of soft tissue above the ice.
            z=r.x[self.seat,11:13,2]/self.s
            cost+=((z.amin(1)-.093)/.009).square().sum()
        if self.hands_only is not None:
            floor*=1.-self.hands_only
        if self.form is not None:floor*=1.-self.form.no_floor
        if self.slide is not None:
            floor*=1.-self.slide.amax(1)
            # On the side of a boot the rail plane is approximately vertical.
            # Keep orientation soft so the rolled boot can still pitch and yaw.
            roll=torch.relu(r.U[...,2].abs()-.16)/.12
            pitch=torch.relu(r.F[...,2].abs()-.15)/.15
            cost+=((roll.square()+pitch.square())*self.side_slide).sum()
            # The upper toe of the boot can brush the ice while the steel
            # stays lifted behind a kneeling skater.
            cost+=((torch.relu(r.F[...,2]+.67)/.11).square()*self.toe_slide).sum()
        # Discourage entry into the contact band without fixing lift height.
        if self.free_margin[0].numel():
            cost+=(torch.relu(.014-h[self.free_margin])/.003).square().sum()
        cost+=((h.amin(1)/sc).square()*floor).sum()*1.04
        cost+=(torch.relu(.008-h.amin(1))/.016).square().mul(self.flight).sum()
        # Rocker and tibia tend to be aligned sideways. Pitch is freer than roll.
        # A regularized edge angle is a model output, not a visible steel contact line.
        pitch=r.F[...,2]
        weight=self.q
        if self.release:weight=.56*weight.square()+.44*self.plant
        flat_weight=weight
        if self.toes is not None:
            # A raised heel contradicts the generic flat-blade skating prior.
            # Keep rocker contact and ankle constraints, allow steeper pitch.
            flat_weight=weight*(1.-self.toes)
            cost+=(huber(torch.relu(pitch+.29)/.083,2.)*self.toes).sum()*1.5
        flat=huber(pitch/.109,1.2)*flat_weight
        cost+=flat.sum()*.50
        if self.refining:
            skating=(1.-self.fast[:,None])*(1.-self.impact[:,None])*flat_weight
            cost+=(softlog(pitch/.048,2.2)*skating).sum()*.95
        up=r.U[...,2]
        min_up=.71
        if self.steep is not None:
            # With a raised heel even an unrolled boot has U_z <= cos(pitch).
            # Allow this loss of height while preserving the lateral tilt prior.
            min_up=.71*(1.-self.steep*(1.-length(r.F[...,:2])))
            cost+=(huber(torch.relu(pitch+.69)/.05,2.)*self.steep).sum()*2.1
        cost+=((torch.relu(min_up-up)/.13).square()*weight).sum()
        side=dot(r.L,r.calf)
        cost+=((side/self.ankle_lateral_sigma).square()*weight).sum()
        ankle=r.x[:,15:17]
        centre=self.sequence(r.middle+(.010*r.gs)*r.F)
        change=centre[1:,:,:2]-centre[:-1,:,:2]
        lf=self.sequence(r.L)
        lat=normalize(lf[1:,:,:2]+lf[:-1,:,:2])
        cq=self.sequence(flat_weight)
        cn=torch.minimum(cq[1:],cq[:-1])
        permitted=cn*((1.-self.tm['fast'][1:])**1.65)[:,None]
        skid=dot(change,lat)*self.rate
        cost+=(huber(skid/.48,1.7)*permitted).sum()*.62
        # Central tangent at the midpoint of the same steel used to report
        # blade_velocity. A squared cross product treats backward glide equally.
        steel=self.sequence(r.rails.mean(2)[...,:2])
        d=max(1,round(.04*self.rate))
        velocity=(steel[2*d:]-steel[:-2*d])*(self.rate/(2*d))
        direction=normalize(self.sequence(r.F[...,:2])[d:-d])
        # The support mask is frozen, but an iterate can briefly stop.
        # Bound the normalization gradient at a stationary steel midpoint.
        tangent=velocity*torch.rsqrt((velocity*velocity).sum(-1,keepdim=True)+.25**2)
        slip=direction[...,0]*tangent[...,1]-direction[...,1]*tangent[...,0]
        # Glide gating uses the pre-fit speed. Switching a discontinuous
        # speed mask inside an L-BFGS line search can stall all frames.
        active=self.glide_weight[d:-d]
        cost+=(active*huber(slip/.13,2.)).sum()*.68
        return cost
    def constraints(self):
        r=self.rig
        total=0.
        for idx,joints,xy in self.still_points:
            drift=length(r.x[idx[:,None],joints,:2]-xy)/self.s
            total+=huber(drift/.014,2.2).sum()
        for ids,leg,dim,sign in self.rail_order:
            heel,tip=self.view.rails[ids,leg,:,dim].unbind(1)
            gap=sign*(heel-tip)/self.view.px_m[ids]
            total+=huber(torch.relu(.018-gap)/.012,2.).sum()*1.8
        if self.support_rails is not None:
            ids,leg,normal=self.support_rails
            total+=3.5*rail_direction_cost(self.view.rails[ids,leg],normal,self.view.px_m[ids],
                                           self.view.E['bladeq'][ids,leg])
        if self.toe_rails is not None:
            # Do not double count strong detections. Read live weights so a
            # steel ablation disables this term along with the endpoints.
            ids,leg,lower,sign=self.toe_rails
            heel,tip=self.view.rails[ids,leg].unbind(1)
            gap=sign*(heel-tip)/self.view.px_m[ids,None]
            q=self.view.E['bladeq'][ids,leg]
            weight=(q/.065).clamp(0,1)*(1.-(q/.5).square()).clamp_min(0)
            total+=1.8*(huber(torch.relu(lower-gap)/.012,2.)*weight[:,None]).sum()
        for ids,near,far,margin in self.occlusions:
            camera=self.view.center[ids]
            gap=length(r.x[ids,far]-camera)-length(r.x[ids,near]-camera)
            total+=depth_order_cost(gap/self.s,margin).sum()
        for ids,leg,sign,straight in self.sweeps:
            # The knee and ankle can fold onto their own image rays despite
            # an excellent 2D fit. No depth magnitude is prescribed.
            camera=self.view.center[ids]
            delta=length(r.x[ids,15+leg]-camera)-length(r.x[ids,11+leg]-camera)
            total+=huber(torch.relu(-sign*delta/self.s)/.039,2.).sum()
            if straight:
                flex=1.-dot(r.femur[ids,leg],r.calf[ids,leg])
                total+=huber(flex/.031,2.).sum()*1.6
        if self.reaching is not None:
            ids,k,sign=self.reaching
            a,b,c=(r.x[ids,k+i] for i in (5,7,9))
            camera=self.view.center[ids]
            delta=(length(c-camera)-length(a-camera))/self.s
            flex=1.-dot(normalize(b-a),normalize(c-b))
            total+=huber(torch.relu(-sign*delta)/.030,2.).sum()
            total+=huber(torch.relu(flex-.03)/.06,2.).sum()*1.8
        if self.lower_crop is not None:
            j,k,edge=self.lower_crop
            total+=2.5*lower_crop_cost(self.view.p[j,k,1],edge,self.view.px_m[j])
        ids,joint=self.confirmed
        if ids.numel():
            gap=length(self.view.p[ids,joint]-self.view.E['uv'][ids,joint])
            sig=torch.sqrt((self.view.px_m[ids]*.021)**2+2.1**2)
            total+=(huber(gap/sig,2.5)*self.view.E['weight'][ids,joint]).sum()*1.65
        # A visible palm grazing the ice constrains height, not the direction
        # of individual fingertips or the amount of load on the hand.
        if self.form is None:
            for ids,joint in self.kneeling:
                total+=huber((r.x[ids,joint,2]/self.s-.057)/.016,2.4).sum()*2.
        for ids,hand in self.hand_ice:
            total+=huber((r.x[ids,23+hand,2]/self.s-.028)/.015,2.4).sum()*2.
            total+=huber((r.x[ids,9+hand,2]/self.s-.075)/.034,2.4).sum()
        for ids,side in self.forearm_ice:
            # The skater can raise the palm while keeping the forearm down.
            total+=huber((r.x[ids,7+side,2]/self.s-.041)/.017,2.4).sum()*2.
            total+=huber((r.x[ids,9+side,2]/self.s-.034)/.018,2.4).sum()
        for ids,leg,shape in self.catches:
            height=(r.x[ids,15+leg,2]-r.x[ids,11+leg,2])/self.s
            low=.54 if shape=='split' else .30
            total+=huber(torch.relu(low-height)/.03,2.5).sum()*2.3
            if shape=='split':
                straight=dot(r.femur[ids,leg],r.calf[ids,leg])
                total+=huber((1.-straight)/.03,2.).sum()*1.5
        for ids in self.shared_grip:
            sep=length(r.x[ids,23]-r.x[ids,24])/self.s
            total+=huber(torch.relu(.055-sep)/.012,1.5).sum()
        for row,(ids,hand,side,typ,radius) in enumerate(self.relations):
            if typ=='palm':
                total+=palm_pair_cost(r.x[ids,23],r.x[ids,24],self.s,radius)
                continue
            wrist=r.x[ids,9+hand]
            palm=r.x[ids,23+hand]
            if typ=='skate':
                if self.wrap_grip:
                    # Distinguish the wrist joint from the base of the finger.
                    # Give both a sliding target on the actual rail chord.
                    a,b=r.rails[ids,side].unbind(1)
                    d=b-a
                    den=dot(d,d).clamp_min(1.e-6)
                    def gap(x):
                        t=(dot(x-a,d)/den).clamp(0.,1.)
                        return length(x-a-t[:,None]*d)/self.s
                    total+=huber((gap(wrist)-radius)/.024,2.3).sum()*1.7
                    total+=grip_reach(gap(palm))
                    if row in self.grip_times:
                        idx,dt=self.grip_times[row]
                        axes=torch.stack([r.F[idx,side],r.L[idx,side],r.U[idx,side]],2)
                        points=torch.stack([r.x[idx,23+hand],r.x[idx,9+hand]],1)
                        local=(points-r.middle[idx,side,None])@axes/self.s
                        total+=grip_motion(local,dt)
                    continue
                target=r.middle[ids,side]
                f=r.F[ids,side]
                closest=target+(.083*self.s)*f*torch.clamp(dot(palm-target,f)/(.083*self.s),-1,1)[:,None]
                distance=length(wrist-closest)/self.s
                total+=huber((distance-radius)/.035,2.3).sum()*1.5
                total+=huber((length(palm-closest)/self.s-.039)/.029,2.6).sum()*1.2
            else:
                target=r.x[ids,RELATION_JOINT[typ]+side]
                if typ=='laces':
                    # An open hand near the vamp, distinct from a steel grip.
                    target=target+(.060*r.F[ids,side]-.012*r.U[ids,side])*self.s
                    gap=length(palm-target)/self.s
                    total+=huber((gap-.046)/.019,2.).sum()*1.8
                if typ=='calf':
                    # The palm can slide along the lower leg during the lift.
                    lower=r.x[ids,15+side]-target
                    t=dot(palm-target,lower)/dot(lower,lower).clamp_min(1.e-6)
                    target=target+lower*t.clamp(.14,.86)[:,None]
                    if self.wrap_grip and self.refining:
                        gap=length(palm-target)/self.s
                        total+=huber((gap-.057)/.014,2.).sum()*1.5
                distance=length(wrist-target)/self.s
                total+=huber((distance-radius)/.039,2.4).sum()*1.24
                total+=huber(torch.relu(length(palm-target)/self.s-.105)/.048,2.3).sum()
        return total
    def forward(self,stage=1,update=False):
        root=self.share(self.root_xyz())
        r=self.rig
        X=r(self.share(self.raw),root)
        self.view.frame(X,self.weak)
        image,shoe,weak=self.view.image_cost(r,stage)
        stiff=[.39,.76,1.25,1.70][stage]
        sizes=r.lengths(stiff,self.shape)
        limits=r.anatomy()
        temporal,prior,track=self.motion(root,stage)
        ice=self.contacts(stage)
        co=self.constraints()
        outline=self.outline.cost(r,update=update) if self.outline is not None else 0.
        terms=dict(px=image,gear=shoe,len=sizes,prior=prior*[2.,1.,.73,.68][stage],angular=limits*.72,pose=temporal,
                   traj=track*[.49,.9,1.,1.1][stage],ice=ice,grasp=co,outline=outline,open=weak)
        if self.form is not None:terms['form']=self.form.loss(r)*[.75,.79,.93,1.][stage]
        return terms
    def capture(self,tag,stage):
        with torch.no_grad():
            terms=self.forward(stage,True)
            r=self.rig
            d=dict(ids=self.ids,xyz=self.np(r.x),F=self.np(r.F),U=self.np(r.U),contact=self.np(self.q),
                   height=self.np(self.minh),root=self.np(self.share(self.root_xyz())),points=self.np(self.view.p),
                   rails=self.np(r.rails),rocker=self.np(r.rocker),
                   blade_uv=self.np(self.view.rails),boot_uv=self.np(self.view.boot),weak=self.np(self.view.weak_camera()),
                   delta=self.np(self.share(self.delta)),angles=self.np(self.refangle+self.share(self.delta)),scale=self.s)
            if self.form is not None:
                d['knee']=self.np(self.form.knee)
                d['extend']=self.np(self.form.extend)
            d.update(self.details)
            assert all(np.isfinite(a).all() for a in d.values())
            for meta_key in ('segment_names','segment_m','gear_names','gear_m','gear_scale','rocker_5pt_m','boot_sections_m'):
                if hasattr(self.B,meta_key):
                    d[meta_key]=getattr(self.B,meta_key)
            d.update(stamp_npz_provenance(self.binding,camera_digest=self.C.camera_digest,step_name=f'ice.fit:{tag}'))
            np.savez(f'work/{tag}.npz',**d)
            return d
    def status(self,epoch,losses,ts):
        print(epoch,'loss',round(float(sum(losses.values()).detach()/self.n),3),
              {k:round(float(v)/self.n,2) for k,v in zip(losses,[a.detach() if torch.is_tensor(a) else a for a in losses.values()])},round(time.perf_counter()-ts,2),flush=True)
    def train(self,tag='fit0',adam=160,counts=(79,99,119),period=20):
        ts=time.perf_counter()
        if adam>0:
            opt=torch.optim.Adam(self.params,lr=.004,fused=self.device=='cuda')
            for step in range(adam):
                opt.zero_grad(set_to_none=True)
                terms=self.forward(0,step%8==0)
                goal=sum(terms.values())/self.n
                goal.backward()
                mult=(step+1)/adam
                opt.param_groups[0]['lr']=.0074*(1.-.88*mult**1.7)
                opt.step()
                if step%40==0 or step==adam-1:self.status('A'+str(step),terms,ts)
            self.capture(tag+'_adam',0)
        for stage,iters in enumerate(counts,1):
            if not iters:continue
            opt=torch.optim.LBFGS(self.params,lr=.88,max_iter=period,history_size=26,line_search_fn='strong_wolfe',tolerance_grad=1.e-7,tolerance_change=1.e-9)
            calls = 0
            actual_steps = 0
            def closure():
                nonlocal calls
                calls += 1
                opt.zero_grad(set_to_none=True)
                terms=self.forward(stage,False)
                goal=sum(terms.values())/self.n
                goal.backward()
                return goal
            previous=None
            for step in range(0,iters,period):
                opt.param_groups[0]['max_iter']=min(period,iters-step)
                before_steps = opt.state[self.params[0]].get('n_iter',0)
                opt.step(closure)
                actual_steps += opt.state[self.params[0]]['n_iter']-before_steps
                with torch.no_grad():
                    terms=self.forward(stage,True)
                    self.status('L%d.%d'%(stage,min(iters,step+period)),terms,ts)
                    current=float(sum(terms.values())/self.n)
                    # Nearest silhouette samples and active contact planes
                    # change the local Hessian. A rejected line search can
                    # otherwise replay the same stale direction forever.
                    if previous is not None and abs(current-previous)<.0003:
                        opt.state.clear()
                    previous=current
            print('fit_stats',tag,stage,actual_steps,calls,flush=True)
            self.capture(tag+f'_s{stage}',stage)
            if stage<len(counts) and self.form is not None and self.form.clearance is not None:
                self.form.clearance.crossings(self.rig)
        return self.capture(tag,len(counts) if any(counts) else 0)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--init',default='initial')
    parser.add_argument('--evidence',default='observations')
    parser.add_argument('--tag',default='fit0')
    parser.add_argument('--adam',type=int,default=174)
    parser.add_argument('--lbfgs',nargs='*',default=[120,145,166],type=int)
    parser.add_argument('--period',type=int,default=24)
    parser.add_argument('--no-outline',action='store_true')
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--release',action='store_true')
    parser.add_argument('--calibrated',action='store_true')
    opt=parser.parse_args()
    device='cuda' if torch.cuda.is_available() and not opt.cpu else 'cpu'
    torch.set_num_threads(6)
    print('device',device,'tag',opt.tag,flush=True)
    # Ablation and sensitivity runs call Problem directly, starting from the
    # fitted solution with its original limb directions.
    problem=Problem(device,opt.init,not opt.no_outline,opt.evidence,opt.release,reseed=True)
    if opt.calibrated:
        problem.view.calibrate_legs()
    problem.train(opt.tag,opt.adam,opt.lbfgs,opt.period)
if __name__=='__main__':main()
