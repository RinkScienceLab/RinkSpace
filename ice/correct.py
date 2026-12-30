"""Robust initialisation for the final pass. The review layer consists only of
timing and posture relations. Held-out image annotations are never read here.
"""
import numpy as np,sys
from scipy.ndimage import gaussian_filter1d,median_filter,binary_closing,maximum_filter1d
from .refine import fitting,support_posterior
from .body import read_body
from .events import read_motion,review_file
from .phase import ranges
from .cameras import read
from .timeline import load,odd_window
from .ptz import project
from .observations import evidence
from .skeleton import *
from .clocking import Clock
from .util import write_json

def knee_contacts(C,M,T,V,clock=None):
    review=review_file()
    rows=review.get('knee_slide',[])
    w=np.zeros((len(C.ids),2))
    # A long, low, flexed knee is a candidate for direct ice contact.
    # A short lunge can reach a similar height, so keep a separate provenance flag.
    for side in (0,1):
        z=V.xyz[:,13+side,2]/V.scale
        link=unit(V.xyz[:,13+side]-V.xyz[:,15+side])
        thigh=unit(V.xyz[:,11+side]-V.xyz[:,13+side])
        # A straight leg in a split may be this low with no knee support.
        bent=dot(thigh,link)<.9
        mask=(z<.121)&(abs(link[:,2])<.56)&bent&(M.flight==0)&C.valid
        for a,b in ranges(binary_closing(mask,structure=np.ones(odd_window(T.rate,.04),bool))):
            if b-a>=max(5,T.rate*.24):w[a:b,side]=.70
    # A low knee in a split is not a second kneeling leg if that blade
    # carries weight. Share reviewed support across simultaneous exposures.
    from .posture import extra_contacts
    steel=extra_contacts(C.ids,review)
    if hasattr(M,'support'):
        steel |= M.support[:,None]==np.arange(2)
    if clock is not None:
        for leg in range(2):
            steel[:,leg] |= np.isin(clock.take,clock.take[steel[:,leg]])
    w[steel]=0.
    # Suppress only automatic detections around reviewed intervals. Neighbouring
    # slides can be less than 0.4 s apart, in either order in the annotation.
    for a,b,leg in rows:
        w[(T.pts[C.ids]>=T.pts[a]-.4)&(T.pts[C.ids]<=T.pts[b]+.4),'LR'.index(leg)]=0
    for a,b,leg in rows:
        w[(C.ids>=a)&(C.ids<=b),'LR'.index(leg)]=1.
    # A trailing boot can slide on its side while the knee is visibly clear.
    for a,b,leg in review.get('low_lunge',[]):
        w[(C.ids>=a)&(C.ids<=b),'LR'.index(leg)]=0.
    return w

def isolated(v,threshold):
    # A one-image L/R flip lowers both costs under exchange. Reject changes
    # which improve only one of the two trajectories by a small amount.
    wanted=.5*(v[2:]+v[:-2])
    direct=norm(v[1:-1]-wanted)
    flip=norm(v[1:-1,::-1]-wanted)
    return np.flatnonzero((direct.min(1)>threshold)&(flip.sum(1)<direct.sum(1)*.48))+1
def normalise_chain(x,anchor,a,b,L1,L2):
    x[:,a]=x[:,anchor]+unit(x[:,a]-x[:,anchor])*L1
    x[:,b]=x[:,a]+unit(x[:,b]-x[:,a])*L2
    return x
def prepare(tag,init,evid):
    from .binding import load_project_binding,stamp_npz_provenance
    binding=load_project_binding('.',require=False,entry_point='ice.correct.prepare')
    C,M,T,B=read(),read_motion(),load(),read_body()
    V=fitting(tag,verify=True)
    clock=Clock(C,T)
    s=float(V.scale)
    leg_scale=s*float(getattr(B,'leg_ratio',1.))
    bones=getattr(B,'segments',{key:v*(leg_scale if key in ('femur','tibia') else s)
                               for key,v in LENGTHS.items()})
    gkw=gear_kwargs(B)
    gs=float(getattr(B,'gear_scale',s))
    k=np.load('work/track.npz')['scale']*s
    root=V.root.copy()
    q=V.contact.copy()
    x=turn(V.xyz-root[:,None],-V.angles)
    f=turn(V.F,-V.angles)
    u=turn(V.U,-V.angles)
    corrections=[]
    for start,joints in [(9,[7,9,23]),(15,[13,15,17,18,19])]:
        hot=isolated(clock.pack(x[:,start:start+2]),.145*s)
        for t in hot:
            for j in np.flatnonzero(clock.take==t):
                for a in joints:
                    b=a+(1 if a<17 or a>22 else 3)
                    x[j,[a,b]]=x[j,[b,a]]
                if start==15:
                    q[j]=q[j,::-1]
                    if dot(f[j,0],f[j,1])<.65:
                        f[j]=f[j,::-1];u[j]=u[j,::-1]
                corrections.append([int(C.ids[j]),'leg' if start==15 else 'arm'])
    print('detected isolated exchanges',corrections)
    # Suppress sharp single-sample changes before recomputing the assignments.
    for a in [7,8,9,10,13,14,15,16,23,24]:
        seq=clock.pack(x[:,a])
        target=clock.expand(gaussian_filter1d(seq,clock.rate*.0372,axis=0))
        scale=(.045 if a in [7,8,13,14] else .066)*s
        g=np.clip((norm(x[:,a]-target)-scale)/(scale*1.2),0,1)
        x[:,a]+=g[:,None]*(target-x[:,a])
    # Cues for severe occlusion. These guide a re-initialisation; no artificial
    # 2D observation is added, and the subsequent fit remains continuous.
    extension=np.zeros((len(C.ids),2))
    arm_shy=np.zeros_like(extension)
    for a,b,side,mode in review_file().get('limb_review',[]):
        leg='LR'.index(side)
        j=np.flatnonzero((C.ids>=a)&(C.ids<=b))
        if not len(j):continue
        t=(j-j[0]+1)/(len(j)+1)
        if mode=='extend_leg':
            # Preserve the measured femur direction. A leg passing through
            # the optical axis has near-zero image length even in extension.
            extension[j,leg]=1.
            knee=x[j,13+leg]
            hip=x[j,11+leg]
            ankle=x[j,15+leg]
            v=unit(knee-hip)
            direction=unit(.78*v+.22*unit(ankle-hip))
            x[j,15+leg]=knee+direction*bones['tibia']
            u[j,leg]=normals(unit(-direction+u[j,leg]*.33),f[j,leg])
        if mode=='arm_occluded':
            arm_shy[j,leg]=np.sin(t*np.pi)**.5
            for a0 in [7,9,23]:
                anchor=x[:,5+leg]
                rel=x[:,a0+leg]-anchor
                interp=rel[max(0,j[0]-1)]*(1-t[:,None])+rel[min(j[-1]+1,len(x)-1)]*t[:,None]
                x[j,a0+leg]=anchor[j]+interp
    for side in [0,1]:
        normalise_chain(x,5+side,7+side,9+side,bones['upper'],bones['fore'])
        normalise_chain(x,11+side,13+side,15+side,bones['femur'],bones['tibia'])
        hand=unit(x[:,23+side]-x[:,9+side])
        filtered=clock.expand(unit(gaussian_filter1d(clock.pack(hand),clock.rate*.0356,axis=0)))
        palm_len=float(bones['palm']) if 'palm' in bones else s*LENGTHS['palm']
        x[:,23+side]=x[:,9+side]+filtered*palm_len
    # Recreate the boot model and reproject into each original camera.
    world=turn(x,V.angles)+root[:,None]
    if getattr(B,'segments',None) is not None:
        world=enforce_rigid_segments_np(world,B.segments,scale=s)
    F=unit(turn(f,V.angles))
    U=normals(turn(u,V.angles),F)
    dots,steel,profile=foot_shape(world[:,15:17],F,U,s,**gkw)
    world[:,17:23]=dots.reshape(len(x),6,3)
    boot=world[:,15:17]+gs*(F*.024-U*.037)
    def pixels(p,old):
        pts3=p.reshape(len(p),-1,3)
        vel=None
        if C.model.has_rolling_shutter:
            seq_p=clock.pack(pts3)
            vel=clock.expand(np.gradient(seq_p,axis=0)*clock.rate) if len(seq_p)>1 else np.zeros_like(pts3)
        points=C.project(pts3,velocity=vel).reshape(old.shape)
        points[~C.valid]=old[~C.valid]
        return points
    E=evidence(B,M,C,T,pixels(world,V.points),pixels(boot,V.boot_uv),pixels(steel,V.blade_uv))
    for leg in [0,1]:
        ai=[7+leg,9+leg,23+leg]
        E['weight'][:,ai]*=1.-arm_shy[:,leg,None]*.90
        # Downweight false high-confidence proposals attached to the supporting ankle.
        e=norm(pixels(steel,V.blade_uv)[:,leg]-E['blade'][:,leg]).mean(1)/k
        conflict=(e>.165)&(extension[:,leg]>.5)
        E['bladeq'][conflict,leg]*=.026
        E['bootq'][conflict,leg]*=.11
    K=knee_contacts(C,M,T,V,clock)
    q*=1.-maximum_filter1d(K,odd_window(T.rate,.04),axis=0)
    # A bending support under an arched torso is not necessarily a passive leg.
    q=np.where((K[:,::-1]>.5)&(K<.5)&(V.height<.021),np.maximum(q,.79),q)
    q[M.flight>0]=0
    out=dict(ids=C.ids,xyz=world,F=F,U=U,contact=q,weak=V.weak,delta=V.delta,knee=K,extend=extension,
             **stamp_npz_provenance(binding,camera_digest=C.camera_digest,step_name=f'ice.correct:{init}'))
    np.savez('work/'+init+'.npz',**out)
    np.savez('work/'+evid+'.npz',ids=C.ids,**E,
             **stamp_npz_provenance(binding,camera_digest=C.camera_digest,step_name=f'ice.correct:{evid}'))
    write_json('work/posture_review.json',dict(auto_exchange=corrections,
        knee_slide=[dict(start=int(C.ids[a]),end=int(C.ids[b-1]),side='LR'[side],reviewed=bool(K[a,side]>.9))
        for side in [0,1] for a,b in ranges(K[:,side]>.5)]))
if __name__=='__main__':prepare(*sys.argv[1:4])
