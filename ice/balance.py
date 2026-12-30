"""Extra constraints for the final reconstruction.
Soft regularization for joints, collisions, contact changes and fast angular motion.
No external motion library or frame-specific fitted coordinate is supplied.
"""
from itertools import combinations
import numpy as np
import torch
from .rig import *
from .skeleton import BOOT_SECTIONS,foot_shape,gear_kwargs,boot_sections_arg

def segment_gap(a,b,c,d):
    """Distance between finite 3D segments, batched over frames and pairs.

    Project the closest point on the infinite lines onto the first segment,
    solve on the second, then re-project on the first when an endpoint binds.
    For parallel lines start at the first endpoint. The minimized squared
    distance only needs gradients through the two chosen positions.
    """
    u,v,w=b-a,d-c,a-c
    with torch.no_grad():
        uu,vv,uv=dot(u,u),dot(v,v),dot(u,v)
        uw,vw=dot(u,w),dot(v,w)
        denom=uu*vv-uv.square()
        s=torch.where(denom>1.e-6*uu*vv,(uv*vw-vv*uw)/denom.clamp_min(1.e-16),0.).clamp(0.,1.)
        t=((uv*s+vw)/vv.clamp_min(1.e-12)).clamp(0.,1.)
        s=((uv*t-uw)/uu.clamp_min(1.e-12)).clamp(0.,1.)
    return length(w+s[...,None]*u-t[...,None]*v)


def adjacent_poses(clock,visible):
    """First view of each adjacent physical instant, excluding missing poses."""
    ok=(clock.count>0)&visible[clock.primary]
    pair=np.flatnonzero(ok[:-1]&ok[1:])
    return clock.primary[pair],clock.primary[pair+1]


def leg_fold_cost(span,kneeling,sequence,rate):
    """Avoid a depth flip when the free blade is released near the hip.

    Hip-to-ankle distance ignores translation and whole-body rotation.
    Allow tight kneels. Apply the speed penalty in capture order so that
    a repeated view or a source gap does not create a false acceleration.
    """
    reach=sequence(span)
    speed=(reach[1:]-reach[:-1]).abs()*rate
    folded=torch.relu(.188-.057*kneeling-span)
    return (folded/.003).square().sum()+(torch.relu(speed-3.55)/.4).square().sum()


def torso_cost(trunk,shoulder,pelvis):
    """Limit collapse and reversal of the transverse axes in the torso frame.

    A global lean or inversion is free. A monocular fit can align a nearly
    hidden hip line with the spine or rotate the pelvis through the chest.
    Penalize large departures from transverse alignment and excessive twist
    independently, so sideways spins retain their real inclination.
    """
    t=normalize(trunk)
    l,h=normalize(shoulder),normalize(pelvis)
    tilt=torch.stack([dot(l,t),dot(h,t)],-1)
    twist=dot(ortho(h,t),ortho(l,t))
    return (torch.relu(tilt.abs()-.49)/.047).square().sum()+(torch.relu(.20-twist)/.068).square().sum()


def shank_cost(femur,calf,forward):
    """Discourage a toe turned behind the bend, including tightly folded legs.

    The hip-to-ankle axis becomes poorly conditioned near a full fold.
    Project onto the plane normal to the shank instead. Retain the magnitude
    of the femur projection so an extended knee has no preferred toe yaw.
    """
    back=dot(ortho(forward,calf),femur)
    bend=length(femur-dot(femur,calf)[...,None]*calf)
    return ((torch.relu(back+.50*bend-.13)/.025).square()
            +(torch.relu(back-.08)/.019).square()).sum()


def cuff_cost(upright,forward,contact):
    """Soft shank alignment in the local frame of the skate.

    The boot rolls with a leaning leg. A projected sole facing the camera
    can otherwise be fit by folding the shin nearly onto the toe. Blend
    two soft thresholds and allow more forward flexion under load.
    """
    lean=torch.relu(.89-upright)/.041
    extreme=torch.relu(.767-upright)/.013
    toe=torch.relu(forward-.37)/.09
    return (lean.square()+extreme.square()+(1.-contact)*toe.square()).sum()


def capsule_core(gap,radius):
    """Keep a quadratic inner penalty even for a large overlap.

    A robust outer loss tolerates soft tissue contact. Its bounded gradient
    alone can leave two crossed limbs interlocked under conflicting image
    evidence. Use this for the same pairs at exposures and between them.
    """
    return (torch.relu(.82*radius-gap)/.002).square().sum()


def separating_direction(delta):
    """Choose a common separating plane for two moving segments.

    The four pairwise endpoint differences at both exposures span a convex
    hull containing every intermediate difference. Search its face normals
    and the directions to its edges and vertices for the widest opening.
    An intersection can have zero unsigned distance and no useful gradient.
    """
    x = delta.flatten(1,2).double()
    i,j,k = torch.tensor(list(combinations(range(8),3)),device=x.device).T
    normals = cross(x[:,j]-x[:,i], x[:,k]-x[:,i])
    i,j = torch.tensor(list(combinations(range(8),2)),device=x.device).T
    u = x[:,j]-x[:,i]
    edges = cross(u,cross(x[:,i],u))
    axes = torch.cat((normals,-normals,edges,x),1)
    size = torch.linalg.vector_norm(axes,dim=-1)
    axes = axes / size.clamp_min(1.e-12)[...,None]
    margin = (axes @ x.transpose(1,2)).amin(-1)
    best = margin.masked_fill(size<1.e-12,-torch.inf).argmax(1)
    return axes[torch.arange(len(x),device=x.device),best].to(delta.dtype)


def relative_endpoints(a,b,frames,i,j):
    p,q = a[frames,i[:,None]],b[frames,i[:,None]]
    r,s = a[frames,j[:,None]],b[frames,j[:,None]]
    return torch.stack((p-r,p-s,q-r,q-s),2)


class Clearance:
    """Soft capsule exclusions for crossings, folded arms and catches.

    Joint-centred spheres can miss contacts between their centres. Use the
    full segments, including the length of the blade and the body of the boot.
    Leave hand to boot and hand to calf contact free for actual grips.
    """
    def __init__(self,tensor,clock,visible):
        # Paired labels are the index of the left limb in the stack below.
        trunk,head,arm,fore,palm,thigh,shin,boot,rail=0,1,2,4,6,8,10,12,14
        pairs=[(arm,arm+1,.061),(fore,fore+1,.054),(thigh,thigh+1,.091),
               (shin,shin+1,.072),(boot,boot+1,.080),(rail,rail+1,.015)]
        for i in (0,1):
            j=1-i
            pairs.extend([(fore+i,arm+j,.058),(palm+i,fore+j,.044),
                          (thigh+i,shin+j,.078),(thigh+i,boot+j,.088),
                          (shin+i,boot+j,.075),(thigh+i,rail+j,.065),
                          (shin+i,rail+j,.046),(boot+i,rail+j,.046)])
            for k,radius in ((fore,.027),(palm,.018),(rail,.008),(boot,.038)):
                pairs.extend([(k+i,trunk,.094+radius),(k+i,head,.074+radius)])
        a,b,r=tensor(pairs).T
        self.a,self.b,self.radius=a.long(),b.long(),r
        self.prev,self.cur=(tensor(ix).long() for ix in adjacent_poses(clock,visible))
        # Apply the same exclusions between exposures. A fast arm swing
        # can clear the opposite palm at both ends and cross in between.
        self.phase=tensor(np.arange(1,6)/6.)[:,None,None,None]

        self.planes=None

    @staticmethod
    def segments(r):
        x=r.x
        top=r.head_axes[2]
        sole=r.middle+.075*r.s*r.U
        a=torch.cat([r.pelvis[:,None],(r.head-.021*r.s*top)[:,None],
                     x[:,5:11],x[:,11:15],sole-.055*r.s*r.F,r.rails[:,:,0]],1)
        b=torch.cat([r.chest[:,None],(r.head+.026*r.s*top)[:,None],
                     x[:,7:11],x[:,23:25],x[:,13:17],sole+.101*r.s*r.F,r.rails[:,:,1]],1)
        return a,b

    @torch.no_grad()
    def crossings(self,r):
        """Refresh only between optimizer stages, never inside a line search."""
        a,b=self.segments(r)
        i,j=self.a,self.b
        def sweep(x):
            return torch.lerp(x[self.prev],x[self.cur],self.phase)
        x,y=sweep(a),sweep(b)
        gap=segment_gap(x[:,:,i],y[:,:,i],x[:,:,j],y[:,:,j])/r.s
        row,key=torch.where(gap.amin(0)<.72*self.radius)
        self.planes=None
        if len(row):
            frames=torch.stack((self.prev[row],self.cur[row]),1)
            pair=frames,i[key],j[key]
            axis=separating_direction(relative_endpoints(a,b,*pair))
            self.planes=pair,axis,self.radius[key]

    def cost(self,r):
        a,b=self.segments(r)
        gap=segment_gap(a[:,self.a],b[:,self.a],a[:,self.b],b[:,self.b])/r.s
        depth=torch.relu(self.radius-gap)
        cost=huber(depth/.0065,4.).sum()
        cost+=capsule_core(gap,self.radius)
        if self.planes is not None:
            pair,axis,radius=self.planes
            v=relative_endpoints(a,b,*pair)
            margin=dot(v,axis[:,None,None]).amin(-1)/r.s
            cost+=capsule_core(margin,radius[:,None])
        # A boot can move through a shin and out again between two exposures.
        # Use a smaller clearance on straight chords, which approximate a
        # curved trajectory. These intermediate points are never exported.
        def between(x):
            return torch.lerp(x[self.prev],x[self.cur],self.phase)
        a,b=between(a),between(b)
        i,j=self.a,self.b
        gap=segment_gap(a[:,:,i],b[:,:,i],a[:,:,j],b[:,:,j])/r.s
        depth=torch.relu(.86*self.radius-gap)
        # Preserve the quadrature weight as the time resolution changes.
        shell=huber(depth/.007,3.).sum()
        core=capsule_core(gap,self.radius)
        return cost+(1.5*shell+3.*core)/len(self.phase)


def coast_weights(anchor,camera,motion,clock):
    """Find fast glides with poor longitudinal range information.

    For a pinhole camera near the horizon a one-row change of the ground
    ray displaces the skate by about range**2/(focal * camera height).
    Freeze the weights on the preliminary track, before refining the body.
    """
    from scipy.ndimage import gaussian_filter1d,maximum_filter1d,minimum_filter1d
    rate=clock.rate
    d=max(1,round(.22*rate))
    def ramp(x,start,span):
        return np.clip((x-start)/span,0.,1.)
    xy=anchor[:,:2]
    v=gaussian_filter1d(clock.pack(xy.astype(float)),.15*rate,axis=0,order=1)*rate
    speed=np.linalg.norm(v,axis=1)
    ray=xy-camera.center[:,:2]
    dist=np.linalg.norm(ray,axis=1)
    unit=ray/np.maximum(.1,dist)[:,None]
    along=np.abs((unit*v[clock.take]).sum(1))/np.maximum(.1,speed[clock.take])
    sensitivity=dist**2/(np.maximum(.3,camera.center[:,2])*np.exp(camera.cam[:,3]))
    weak=ramp(sensitivity,.026,.046)*ramp(along,.60,.30)
    possible=camera.valid&(motion.flight==0)&(motion.spin==0)
    for key in ('hand_ice','knee_slide','boot_slide','seated','low_lunge'):
        for a,b,*_ in motion.info.get(key,[]):
            possible[(camera.ids>=a)&(camera.ids<=b)]=False
    # Either half of the stencil can be foreshortened at a cut. Require
    # an uninterrupted glide across the stencil, even on a camera overlap.
    risk=clock.pack(np.where(camera.valid,weak,0.),mean=True)
    weight=maximum_filter1d(risk,2*d+1)*ramp(speed,3.7,1.5)
    weight*=minimum_filter1d(clock.pack(possible.astype(float)),2*d+1)
    return d,weight[d:-d]


def glide_weight(rails,contact,valid,clock):
    """Gliding without an anchored pick, measured on the previous iterate.

    A fast travelling body can pivot on a planted toe. Test the slower of
    the two *blade endpoints* over a short span in acquisition time. Freeze
    the weights within each solve to avoid pulling back the trajectory.
    """
    from scipy.ndimage import minimum_filter1d
    xy=clock.pack(rails[...,:2])
    d=max(1,round(.04*clock.rate))
    n=len(xy)
    t=np.arange(n)
    a,b=np.maximum(t-d,0),np.minimum(t+d,n-1)
    v=np.linalg.norm(xy[b]-xy[a],axis=-1).min(2)*clock.rate/np.maximum(b-a,1)[:,None]
    active=clock.pack(contact*valid[:,None])
    stable=minimum_filter1d(active,2*d+1,axis=0)
    # A brief second toe brush is quite different from the blade carrying
    # a continuous glide. Relax this cue when both contacts are possible.
    reliability=(.33*active+.67*stable)*(1.-.91*active[:,::-1])
    return clock.expand(np.clip((v-.75)/1.55,0.,1.)*reliability)


class Form:
    def __init__(self,p,data):
        self.p=p
        self.clearance=(Clearance(p.tensor,p.clock,p.C.valid|p.C.local_body)
                        if p.M.info.get('segment_clearance') else None)
        s=p.s
        t=p.tensor
        self.contact_refined='touch_conf' in data
        self.knee=t(data['knee'])
        self.extend=t(data['extend'])
        self.no_floor=torch.amin(self.knee,1)
        bs=boot_sections_arg(p.B)
        sec_norm=(bs/s) if bs is not None else BOOT_SECTIONS
        self.shoe_sections=t(sec_norm).T[:,None,None,:]
        self.floor_visible=t(p.C.valid|p.C.local_body)
        _,rails,_=foot_shape(data['xyz'][:,15:17],data['F'],data['U'],s,**gear_kwargs(p.B))
        valid=p.C.valid&(p.M.spin==0)&(p.M.flight==0)
        self.glide=t(glide_weight(rails,p.np(p.q),valid,p.clock))
        if p.toes is not None:self.glide*=1.-p.toes
        self.step=t([.32,.32,.38,.38,.45,.45,.53,.53,.58,.58,.43,.43])*(25./p.rate)
        self.stiff=t([.085,.085,.087,.087,.115,.115,.126,.126,.132,.132,.101,.101])*(25./p.rate)**1.42
        self.spread=t([.133,.133,.147,.147,.165,.165,.217,.217,.251,.251,.201,.201])*(25./p.rate)**1.56
        order=[]
        margin=[]
        # Interior anchor spheres attached to body segments. Allow some overlap
        # along a chain. Test only selected pairs that should not interpenetrate.
        def links(A,B):
            for a,ra in A:
                for b,rb in B:
                    order.append([a,b]);margin.append((ra+rb)*s)
        trunk=[(0,.075),(1,.098),(2,.092),(3,.100)]
        shin=[(4,.042),(6,.038),(8,.042),(10,.046),(12,.042),(14,.037),(16,.036)]
        fore=[(18,.034),(20,.029),(22,.026),(24,.024)]
        def other(pairs):return [(i+1,r) for i,r in pairs]
        links(shin,other(shin))
        links(fore,other(fore))
        links(fore+other(fore),trunk)
        links(fore[1:]+other(fore)[1:],shin[:3]+other(shin)[:3])
        self.pairs=t(order).T.long()
        self.margin=t(margin)
    def collision(self,r):
        x=r.x
        knee=x[:,13:15]
        ankle=x[:,15:17]
        elbow=x[:,7:9]
        wrist=x[:,9:11]
        lower=ankle+(.074*r.F-.070*r.U)*r.s
        foot=ankle+(.126*r.F-.072*r.U)*r.s
        points=torch.cat([r.head[:,None],r.chest[:,None],(.50*r.pelvis+.50*r.chest)[:,None],r.pelvis[:,None],
                          knee,.70*knee+.30*ankle,.34*knee+.66*ankle,ankle,r.boot,lower,foot,
                          elbow,.50*(elbow+wrist),wrist,x[:,23:25]],1)
        a,b=self.pairs
        d=length(points[:,a]-points[:,b])
        return huber(torch.relu(self.margin-d)/(.014*r.s),2.).sum()*.55
    def loss(self,r):
        p=self.p
        x=r.x
        s=r.s
        fem,calf=r.femur,r.calf
        v=normalize(calf+fem)
        pole=ortho(r.F,v)
        knee=x[:,13:15]
        offset=(knee-.5*(x[:,11:13]+x[:,15:17]))/s
        sag=dot(pole,offset)
        side=dot(r.L,offset)
        lateral=dot(r.L,calf)
        elbow=normalize(x[:,5:7]-x[:,7:9])
        wrist=normalize(x[:,7:9]-x[:,9:11])
        palm=normalize(x[:,9:11]-x[:,23:25])
        plate=dot(r.U,calf)
        # Keep extreme extensions soft. A bent knee should roughly match the
        # plane of the skate, even when projection alone admits a mirror pose.
        z=knee[...,2]/s
        rel=torch.relu
        lim=[
            rel(-sag-.015)/.009,
            rel(abs(side)-.046)/.028,
            rel(abs(side)-.089)/.018,
            rel(abs(lateral)-.133)/.071,
            rel(.618-.22*self.knee-plate)/.085,
            rel(-.858-dot(elbow,wrist))/.052,
            rel(-.10-dot(wrist,palm))/.131,
            rel(.042-z)/.006,
            rel(.054-x[:,15:17,2]/s)/.011,
            rel(.023-r.boot[...,2]/s)/.009,
            rel(.019-x[:,9:11,2]/s)/.009,
            rel(.023-x[:,23:25,2]/s)/.009,
            (z-.057)*self.knee/.006,
            (1.-dot(calf,fem))*self.extend/.038,
        ]
        cost=sum(a.square().sum() for a in lim)
        # When the boot lies on its side the steel is no longer the lowest
        # point. Use the support function of each elliptical cross section.
        # A tilted boot may touch the ice without the blade bearing weight.
        height,width,depth,offset=self.shoe_sections
        f,u,l=(axis[...,2:3] for axis in (r.F,r.U,r.L))
        drop=torch.sqrt((width*l).square()+(depth*f).square()+1.e-10)
        shell=r.middle[...,2]/s+(height*u+offset*f-drop).amin(-1)
        toes=x[:,17:23,2].reshape(-1,2,3).amin(-1)/s
        floor=rel(.0015-torch.minimum(shell,toes))
        cost+=((floor/.003).square()*self.floor_visible[:,None]).sum()
        if p.slide is not None:
            cost+=(((shell-.002)/.005).square()*p.slide).sum()
        # Reserve space for the fingers even when a lifted wrist pivots
        # about the palm. The articulated hand pass then fits each digit.
        mcp=x[:,23:25,2]/s
        tips=mcp+.70*(mcp-x[:,9:11,2]/s)
        cost+=((rel(.004-tips)/.006).square()*self.floor_visible[:,None]).sum()
        # Unit-direction changes measured relative to the learned rotation clock.
        # A single bad hand or ankle should not rotate by a half-turn and return.
        ori=torch.cat([fem,calf,elbow,wrist,palm,r.U],1)
        th=p.refangle+p.share(p.delta)
        local=p.sequence(spin(ori,-th))
        vel=local[1:]-local[:-1]
        d=length(vel)
        abrupt=rel(d-self.step)/self.stiff
        accel=length(vel[1:]-vel[:-1])
        cost+=abrupt.square().sum()
        cost+=.36*huber(accel/self.spread,2.).sum()
        cost+=.28*huber(d[:,8:10]*p.rate/(25.*.31),2.1).sum()
        # Smooth excessive changes in the velocity of a loaded blade on the ice.
        walk=p.sequence(r.middle)
        dv=walk[2:]+walk[:-2]-2*walk[1:-1]
        cf=p.sequence(p.q)
        loaded=torch.minimum(cf[:-2],torch.minimum(cf[1:-1],cf[2:]))
        calm=(1.-p.tm['fast'][1:-1])*(1.-p.tm['impact'][1:-1])
        acc=length(dv[...,:2])*p.rate**2
        cost+=.34*(loaded**2*calm[:,None]*huber(acc/11.,2.4)).sum()
        # Preserve the initial roll onto a landing edge. A single travelling
        # blade should not carry a long glide entirely on the pick or tail.
        travel=self.glide*(1.-.80*p.impact[:,None])
        cost+=(travel*(rel(r.F[...,2].abs()-.066)/.055).square()).sum()
        if self.clearance is not None:
            # At a fully folded elbow, the derivative of the cosine angle
            # vanishes. Maintain space for the wrist against its own shoulder
            # and discourage a one-frame contraction along the optical axis.
            span=length(x[:,9:11]-x[:,5:7])/s
            cost+=(rel(.135-span)/.009).square().sum()
            radius=p.sequence(span)
            speed=(radius[1:]-radius[:-1]).abs()*p.rate
            cost+=huber(rel(speed-2.35)/.62,2.).sum()
            # Keep the ankle outside the hip even when a folded shin is
            # hidden by the skirt. Allow extra flexion in a kneeling slide.
            leg_span=length(x[:,15:17]-x[:,11:13])/s
            cost+=leg_fold_cost(leg_span,self.knee,p.sequence,p.rate)
            cost+=torso_cost(r.chest-r.pelvis,x[:,5]-x[:,6],x[:,11]-x[:,12])
            cost+=cuff_cost(plate,dot(r.F,calf),p.q)
            if self.contact_refined:
                cost+=shank_cost(fem,calf,r.F)
            cost+=self.clearance.cost(r)
        return cost+self.collision(r)
