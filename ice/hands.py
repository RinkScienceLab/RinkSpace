"""Articulated hand estimates. They supply detail for replay and can be exported,
but fingers and axial twist are not considered measured biomechanical quantities.

The wrist and third MCP are fixed to the body solution. Fit one twist, flexion
and spread variables to the available whole-body detections and three-dimensional
priors. All video views assigned to one capture time share a configuration.
"""
from pathlib import Path
import numpy as np,sys
from scipy.ndimage import gaussian_filter1d
from .skeleton import *
from .cameras import read
from .ptz import basis,project
from .timeline import load
from .events import read_motion
from .clocking import Clock
from .refine import fitting
from .body import frames,second_order
from .util import write_json

FINGERS=['thumb','index','middle','ring','little']
HAND_NAMES=['wrist']+[f'{f}_{i}' for f in FINGERS for i in (1,2,3,4)]
def _rolling_velocity(C,world_3,clock=None):
    if not getattr(getattr(C,'model',None),'has_rolling_shutter',False):
        return None
    if clock is None:
        return None
    seq=clock.pack(world_3)
    m=len(seq)
    if m<2:
        return np.zeros_like(world_3)
    if m==2:
        dv=(seq[1:2]-seq[0:1])*clock.rate
        v_u=np.concatenate([dv,dv],axis=0)
    else:
        v_mid=(seq[2:]-seq[:-2])*(.5*clock.rate)
        v_u=np.concatenate([(seq[1:2]-seq[0:1])*clock.rate,v_mid,(seq[-1:]-seq[-2:-1])*clock.rate],axis=0)
    return v_u[clock.take]

def reproject(C,V,world,*,clock=None,motion_compensated=False):
    x=world.reshape(len(C.ids),-1,3)
    vel=None if motion_compensated else _rolling_velocity(C,x,clock)
    if hasattr(C,'project'):
        uv=C.project(x,velocity=vel,motion_compensated=motion_compensated)
    else:
        uv=project(x,C.cam[:,None],C.center[:,None])
    w=~C.valid
    if w.any():
        rel=x[w]-center(V.xyz[w],5)[:,None]
        from .cameras import local_basis
        R=local_basis(C)[w,:2].transpose(0,2,1)
        uv[w]=(rel@R)*np.exp(V.weak[w,None,2:])+V.weak[w,None,:2]
    return uv.reshape(*world.shape[:-1],2)

def pixel_axes(C,V):
    p=V.xyz[:,23:25].astype(float)
    return (reproject(C,V,p[:,:,None]+np.eye(3)*.001)-reproject(C,V,p)[:,:,None])/.001
def image_obs(C,V,meas,k):
    n=len(C.ids)
    raw=meas['pts'][:,91:].reshape(n,2,21,2)
    score=meas['score'][:,91:].reshape(n,2,21).clip(0,1)
    a,b=V.points[:,9:11],V.points[:,23:25]
    j=np.arange(n)[:,None]
    d=(norm(raw[:,None,:,0]-a[:,:,None])*.37+norm(raw[:,None,:,9]-b[:,:,None])*.63)/k[:,None,None]
    flip=d[:,0,1]+d[:,1,0]+.027<d[:,0,0]+d[:,1,1]
    ix=np.where(flip[:,None],[[1,0]],[[0,1]])
    pts=raw[j,ix].astype(float)
    score=score[j,ix]
    gap=d[j,[0,1],ix]
    q=score/(1.+(gap[:,:,None]/.068)**2)
    # Two overlapping hands often generate a single repeated detection.
    both=norm(pts[:,0,9]-pts[:,1,9])/k<.017
    q[np.where(both)[0],gap.argmax(1)[both]]*=.18
    return pts,q

def prior(C,V,meas,k,f):
    R=frames(C,meas)
    n=len(C.ids)
    # The radial (thumb-side) hand axis and approximate flexion are the only
    # observations transferred from the generic model here.
    ws=[];rad=[];bend=[]
    for label in ['hmr','hmr_flip','hmr_rot']:
        path=Path('work/'+label+'.npz')
        if not path.is_file():continue
        h=np.load(path)
        joint=h['joints']
        uv=h['uv']
        wrist=uv[:,[54,80]]
        du=norm(wrist-V.points[:,9:11])/k[:,None]
        q=h['conf'][:,None].clip(.0,1.)/(1.+(du/.088)**2)
        ix=np.array([[54,59,63,67,71,60,64,68,72,61,65,69,73]])
        z=joint[:,ix+np.array([[0],[26]])]
        hand=unit(z[:,:,2]-z[:,:,0])@R
        r=unit(z[:,:,1]-z[:,:,4])@R
        q*=np.clip((dot(hand,f)+.18)/1.06,.0,1.)
        ws.append(q)
        rad.append(normals(r,f))
        knuckle=unit(z[:,:,5:9]-z[:,:,1:5])
        nextph=unit(z[:,:,9:13]-z[:,:,5:9])
        bend.append(np.arccos(dot(knuckle,nextph).clip(-1,1)).clip(.0,1.55))
    if not ws:return np.zeros_like(f),np.full((*f.shape[:2],4),.27)
    w=np.stack(ws,2)
    u=np.stack(rad,2)
    d=np.stack(bend,2)
    return (u*w[...,None]).sum(2)/(.44+w.sum(2,keepdims=True)),((d*w[...,None]).sum(2)+.105)/(.40+w.sum(2,keepdims=True))

def finger_shell(x,rails,scale):
    """Soft contact of two digits with a finite blade, in body-scale metres.

    Use phalanges only, not the palm or the wrist. Leave the choice of
    contacting fingers free. A glove has thickness, so centre lines should
    remain a little apart. This models pose, never contact force.
    """
    import torch
    from .rig import length,huber
    hand=x[:,1:].reshape(len(x),5,4,3)
    mid=.5*(hand[:,:,1:]+hand[:,:,:-1])
    points=torch.cat((hand,mid),2)
    base=rails[:,0,None,None,:]
    d=rails[:,1,None,None,:]-base
    rel=points-base
    t=((d*rel).sum(-1,keepdim=True)/d.square().sum(-1,keepdim=True).clamp_min(1.e-8)).clamp(0.,1.)
    # Normalize before the regularized norm so its finite derivative at
    # contact is independent of the skater's scale.
    dist=length((rel-t*d)/scale).amin(dim=2)
    a,b=torch.topk(dist,2,dim=1,largest=False).values.unbind(1)
    # A reviewed, continuous hold can be lost at just one exposure when
    # the robust loss saturates during a fast change in hand orientation.
    missed = (torch.relu(a-.019)/.0016).square()
    return (missed+huber((a-.009)/.005,1.7)+.4*huber(torch.relu(b-.015)/.009,1.7)).sum()


def grasp(V,M,rate):
    goal=np.zeros_like(V.F)
    grip=np.zeros_like(V.F[...,0])
    for lo,hi,hand,dst,sep in M.info['relations']:
        calf=dst.endswith('_calf') and M.info.get('grip_fit')=='wrap'
        if not (calf or dst.endswith('_skate')):continue
        a='LR'.index(hand[0])
        b='LR'.index(dst[0])
        j=(V.ids>=lo)&(V.ids<=hi)
        pos=V.xyz[j,23+a]
        if calf:
            origin=V.xyz[j,13+b]
            lower=V.xyz[j,15+b]-origin
            t=dot(pos-origin,lower)/dot(lower,lower).clip(1.e-6)
            goal[j,a]=unit(origin+lower*t.clip(.14,.86)[:,None]-pos)
            grip[j,a]=.76
            continue
        origin=V.rails[j,b].mean(1)
        fw=V.F[j,b]
        goal[j,a]=unit(origin+fw*dot(pos-origin,fw)[:,None].clip(-.105,.105)-pos)
        grip[j,a]=1.
    return goal,gaussian_filter1d(grip,rate*.05,axis=0)
def twist_candidates(C,V,T,clk,f,src,quality,r0,A,g,amount):
    n=len(C.ids)
    per=20
    phi=np.arange(per)*TAU/per
    ref=np.eye(3)[np.abs(f).argmin(-1)]
    a=unit(np.cross(f,ref))
    b=np.cross(f,a)
    shape=(1,1,per,1)
    radial=a[:,:,None]*np.cos(phi).reshape(shape)+b[:,:,None]*np.sin(phi).reshape(shape)
    sign=np.array([1.,-1.])[None,:,None,None]
    normal=np.cross(f[:,:,None],radial)*sign
    def onto(v):return np.einsum('tspk,tskb->tspb',v*V.scale,A)
    px=np.sqrt((norm(A[:,:,0])**2+norm(A[:,:,1])**2+norm(A[:,:,2])**2)*.5)
    err=.97*(1.-dot(radial,r0[:,:,None]))
    for i,j,dx,dy,dn,tol,power in [(5,17,.054,.008,.0,.011,1.3),(2,9,.039,-.035,.018,.021,.72),
                                    (4,9,.054,.018,.026,.033,.44),(8,20,.069,.015,.01,.023,.61)]:
        view=onto(radial*dx+f[:,:,None]*dy+normal*dn)
        diff=norm(view-(src[:,:,i]-src[:,:,j])[:,:,None])
        z=np.sqrt((tol*px)**2+2.3**2)
        w=quality[:,:,i]*quality[:,:,j]
        err+=power*w[:,:,None]*np.log1p((diff/z[:,:,None])**2)
    err+=1.18*amount[:,:,None]*(1.-dot(normal,g[:,:,None]))
    local=turn(radial.reshape(n,-1,3),-V.angles).reshape(radial.shape)
    state=[]
    for hand in [0,1]:
        x=clk.pack(local[:,hand])
        cost=clk.pack(err[:,hand],True)
        factor=clk.rate/25.
        pl=np.maximum(0,factor*norm(x[1:,None]-x[:-1,:,None])-.83)
        seq=second_order(x/.48,cost,wvel=.42,wacc=.39,transition=(pl/.34)**2,rate=clk.rate)
        state.append(seq)
    j=np.stack(state,1)
    vec=clk.pack(radial)[np.arange(len(j))[:,None],np.array([0,1]),j]
    # Resample radial references on the physical grid at a missing instant.
    return normals(clk.expand(vec),f)

def fit(tag='fit9',output='hands',steps=126):
    import torch
    from .rig import normalize as tu,spin as tturn,length as size,softlog,huber
    torch.set_num_threads(5)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    from .body import read_body
    from .binding import load_project_binding,stamp_npz_provenance
    binding=load_project_binding('.',require=False,entry_point='ice.hands.fit')
    B=read_body() if Path('work/body.npz').is_file() else None
    V=fitting(tag,verify=True);T=load();C=read();M=read_motion();clk=Clock(C,T)
    n=len(C.ids)
    k=np.load('work/track.npz')['scale']*float(V.scale)
    meas=np.load('work/measure.npz')
    pts,q=image_obs(C,V,meas,k)
    f=unit(V.xyz[:,23:25]-V.xyz[:,9:11])
    r0,flex=prior(C,V,meas,k,f)
    g,hold=grasp(V,M,clk.rate)
    factor=clk.rate/25.
    A=pixel_axes(C,V)
    r=twist_candidates(C,V,T,clk,f,pts,q,r0,A,g,hold)
    print('hand data',np.percentile(q.mean(-1),[10,25,50,75,90]).round(3))
    tens=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    indices=tens(clk.take).long()
    K=len(clk.grid)
    s=float(V.scale)
    initial=tens(clk.pack(r))
    forward=tu(tens(clk.pack(f)))
    wrist=tens(clk.pack(V.xyz[:,9:11]))
    MCP=tens(clk.pack(V.xyz[:,23:25]))
    camera=tens(A)
    fx=tens(k)
    probe=tens(pts-pts[:,:,9:10])
    weights=tens(q)**2
    focus=tens(clk.pack(g))
    wraps=[]
    if M.info.get('grip_fit')=='wrap':
        for lo,hi,src,dst,_ in M.info['relations']:
            if not dst.endswith('_skate'):continue
            # Evaluate once per physical sample, even at a cut with two views.
            take=np.flatnonzero((V.ids>=lo)&(V.ids<=hi))
            when,first=np.unique(clk.take[take],return_index=True)
            if len(first):
                wraps.append((tens(when).long(),'LR'.index(src[0]),
                              tens(V.rails[take[first],'LR'.index(dst[0])])))
    grasping=tens(clk.pack(hold))
    # Include every nearby digit, not only annotated hand-ice contacts.
    # Account for the small common rocker correction applied at export.
    near=(C.valid|C.local_body)[:,None]&(V.xyz[:,23:25,2]<.12*s)
    floor_i,floor_h=np.where(clk.pack(near))
    if len(floor_i):
        rocker=foot_shape(V.xyz[:,15:17],V.F,V.U,s,**gear_kwargs(B if B is not None else V))[-1]
        low=rocker[...,2].min((1,2))
        expect=(M.flight==0)&(V.knee.min(1)<.5)&C.valid
        dz=np.where((low<0)|(expect&(low<.005)),-low,0.)
        floor_offset=tens(clk.pack(dz)[floor_i])[:,None]
        touch=np.zeros_like(near)
        for lo,hi,side in M.info.get('hand_ice',[]):
            touch[(C.ids>=lo)&(C.ids<=hi),'LR'.index(side[0])]=True
        on_ice=tens(clk.pack(touch)[floor_i,floor_h])
        floor_i,floor_h=tens(floor_i).long(),tens(floor_h).long()
    axisprior=tens(clk.pack(r0,mean=True))
    flexprior=tens(clk.pack(flex,mean=True))
    sign=tens([1.,-1.])[None,:,None]
    ang=tens(clk.pack(V.angles))
    knuckle=tens([[.0195,-.003,.002],[.0,.0,.0],[-.018,-.004,.0015],[-.035,-.013,.005]])*s
    lengths=tens([[.030,.021,.017],[.033,.023,.018],[.031,.021,.017],[.024,.015,.014]])*s
    abduction=tens([.115,.014,-.073,-.194])
    shift=torch.nn.Parameter(tens(np.zeros((K,2,1))))
    curl=torch.nn.Parameter((flexprior*.59+.023+grasping[...,None]*.59).clip(.02,.86))
    spread=torch.nn.Parameter(tens(np.zeros((K,2,4))))
    thumb=torch.nn.Parameter(tens(np.zeros((K,2,2))))
    parameters=[shift,curl,spread,thumb]
    def positions():
        r=initial*shift.cos()+torch.linalg.cross(forward,initial)*shift.sin()
        r=tu(r-forward*(r*forward).sum(-1,keepdim=True))
        p=torch.linalg.cross(forward,r)*sign
        d=forward[:,:,None];n=p[:,:,None];l=r[:,:,None]
        base=MCP[:,:,None]+knuckle[:,0:1]*l+knuckle[:,1:2]*d+knuckle[:,2:]*n
        u=abduction+spread
        plane=d*u.cos()[...,None]+l*u.sin()[...,None]
        bend=torch.stack([curl*.78,curl*1.79,curl*2.30],-1)
        rod=plane[:,:,:,None]*bend.cos()[...,None]+n[:,:,:,None]*bend.sin()[...,None]
        tips=base[:,:,:,None]+(rod*lengths[...,None]).cumsum(3)
        fingers=torch.cat([base[:,:,:,None],tips],3).flatten(2,3)
        # The thumb has a separate basal rotation and an opposed sweep.
        origin=wrist+(.029*forward+.0185*r+.007*p)*s
        a=.68+thumb[...,0]-.19*grasping
        b=.36+thumb[...,1]+.31*grasping
        digits=[origin]
        for j,length in enumerate([.0305,.027,.021]):
            yaw=a-j*(.17+.21*grasping)
            pitch=b*(1.+.14*j)
            direction=(forward*yaw.cos()[...,None]+r*yaw.sin()[...,None])*pitch.cos()[...,None]+p*pitch.sin()[...,None]
            digits.append(digits[-1]+direction*(length*s))
        x=torch.cat([wrist[:,:,None],torch.stack(digits,2),fingers],2)
        return x,r,p
    def cost():
        x,r,p=positions()
        rel=(x-MCP[:,:,None])[indices]
        im=torch.einsum('thik,thkj->thij',rel,camera)
        err=size(im-probe)/torch.sqrt((fx[:,None,None]*.011)**2+2.25**2)
        visible=(weights*softlog(err,2.65)).sum()*.55
        expectation=.46*flexprior+.087+.61*grasping[...,None]
        lim=torch.relu(-curl-.18)**2+torch.relu(curl-1.18)**2
        anatomy=(lim/.049**2+((curl-expectation)/.48)**2+.55*(spread/.185)**2).sum()
        anatomy+=.84*((thumb/.39).square()+(torch.relu(thumb.abs()-.59)/.083).square()).sum()
        anatomy+=1.1*(1.-(r*axisprior).sum(-1)).sum()
        anatomy+=2.55*(grasping*(1.-(p*focus).sum(-1))).sum()
        anatomy+=.22*(shift/.56).square().sum()
        if len(floor_i):
            z=(x[floor_i,floor_h,1:,2]+floor_offset)/s
            anatomy+=(torch.relu(.008-z)/.0025).square().sum()
            anatomy+=(huber((z.amin(1)-.010)/.011,2.)*on_ice).sum()
        for idx,side,rails in wraps:
            anatomy+=1.2*finger_shell(x[idx,side],rails,s)
        local=tturn(r,-ang)
        v=(local[1:]-local[:-1])*factor
        time=.59*huber(size(v)/.45,2.5).sum()+.81*(torch.relu(size(v)-.68)/.12).square().sum()
        time+=.54*huber(size(v[1:]-v[:-1])*factor/.36,2.).sum()
        z=torch.cat([curl/.31,spread/.17,thumb/.28],2)
        time+=.52*factor**2*(z[1:]-z[:-1]).square().sum()
        time+=.37*factor**4*(z[2:]+z[:-2]-2*z[1:-1]).square().sum()
        return (visible+anatomy+time)/K
    opt=torch.optim.LBFGS(parameters,lr=.94,max_iter=int(steps),line_search_fn='strong_wolfe',
                          tolerance_change=1.e-8,tolerance_grad=1.e-8,history_size=20)
    def closure():
        opt.zero_grad(set_to_none=True)
        v=cost()
        v.backward()
        return v
    loss0=opt.step(closure)
    with torch.no_grad():
        print('hand objective',float(loss0),float(cost()))
        x,r,p=[v[indices].cpu().numpy() for v in positions()]
        uv=reproject(C,V,x,clock=clk)
        assert np.isfinite(x).all()
        conf=q.mean(-1)*np.clip(k[:,None]/205.,.29,1.)
        prov=stamp_npz_provenance(binding,camera_digest=C.camera_digest,step_name=f'ice.hands:{output}')
        np.savez('work/'+output+'.npz',xyz=x,radial=r,normal=p,uv=uv.astype('f'),ids=C.ids,confidence=conf.astype('f'),hold=hold,**prov)
        diff=norm((uv-uv[:,:,9:10])-(pts-pts[:,:,9:10]))
        usable=(q>.65)&(np.arange(21)>0)&(np.arange(21)!=9)
        report=dict(visible_hand_samples=int((conf>.61).sum()),total_hand_samples=conf.size,
                    reliable_finger_proposals=int(usable.sum()),
                    relative_2d_residual_px=np.percentile(diff[usable],[50,90]).tolist() if usable.any() else None,
                    notes='In-sample, wrist and middle MCP from body fit. Curl, spread and thumb parametric. No validation against true finger motion.')
        print(report)
        write_json('work/hand_report.json',report)
if __name__=='__main__':fit(*sys.argv[1:3])
