"""Competing blade contact configurations in a variable-time film.

The relaxed solve can lift either blade; the constrained pass tests for true
support. Viterbi in *acquisition* order suppresses frame-by-frame flicker.
These scores are indices of image/kinematic agreement, not load measurements.
"""
import numpy as np,sys
from scipy.special import expit,logsumexp
from .refine import fitting
from .timeline import load
from .events import read_motion
from .cameras import read,summarize
from .clocking import Clock
from .skeleton import *
from .phase import ranges
from .util import write_json
STATES=np.array([[0,0],[1,0],[0,1],[1,1]],dtype=float)

def decode(cost,penalty):
    """Most likely state and forward/backward weights for a finite-state chain."""
    n,m=cost.shape
    par=np.zeros((n,m),int)
    v=cost[0].copy()
    f=-cost.copy()
    b=np.zeros_like(cost)
    for i in range(1,n):
        z=v[:,None]+penalty[i-1]
        par[i]=z.argmin(0)
        v=cost[i]+z.min(0)
        f[i]+=np.logaddexp.reduce(f[i-1,:,None]-penalty[i-1],axis=0)
        f[i]-=np.max(f[i])
    path=np.zeros(n,int);path[-1]=v.argmin()
    for i in range(n-2,-1,-1):
        path[i]=par[i+1,path[i+1]]
        b[i]=np.logaddexp.reduce((b[i+1]-cost[i+1])[None]-penalty[i],axis=1)
        b[i]-=np.max(b[i])
    p=f+b
    return path,np.exp(p-logsumexp(p,axis=1,keepdims=True))

def infer(before,loose,E,K,C,T,M,scale):
    V=loose
    m=V.rails.mean(2)
    clk=Clock(C,T)
    dt=1./float(T.rate)
    vel=clk.expand(np.gradient(clk.pack(m),axis=0)/dt)
    lateral=unit(np.stack([-V.F[...,1],V.F[...,0]],-1))
    slip=abs(dot(lateral,vel[...,:2]))
    pitch=abs(V.F[...,2])
    qad=before.contact.copy()
    size=scale[:,None]
    # A freely floating blade at 3 cm could still have been on the ice, due to
    # near-grazing camera geometry. Use image residuals from the constrained fit too.
    ry=(before.blade_uv-E.blade)[:,:,:,1].mean(2)/size
    ry+=.004
    confidence=np.clip(E.bladeq/.83,.0,1.)**2
    # Quality-dependent readout scale for a fine edge line.
    conf=np.sqrt(.009**2+(2.25/size)**2)
    weight=np.sqrt(.018**2+(4./size)**2)
    gap=V.height.clip(-.002,.35)
    score=1.58+1.28*(qad-.80)-1.40*gap/weight
    score-=.53*confidence*np.clip(ry/conf,-1.1,3.)
    # Large lateral speeds are implausible in a glide. Do not enforce this
    # in pirouettes, launches, toe motions or deliberate braking.
    calm=np.clip(1.-np.abs(M.omega)/1.4,0.,1.)[:,None]
    if getattr(M,'info',{}).get('toe_steps'):
        from .posture import toe_steps
        toe=toe_steps(C.ids,M.info)
        calm=calm*(~toe)
        pitch=np.where(toe,0.,pitch)
    score-=.42*calm*np.clip((slip-.52)/.9,0.,2.)
    score-=.49*np.clip((pitch-.17)/.25,0.,2.5)
    score-=.75*np.clip((before.height-.004)/.023,0.,5.)
    score=np.clip(score,-18.,3.)
    # Knees and airborne time are explicit exceptions to blade contact.
    score=np.where(K>.5,-22.,score)
    q,strength=classify(score,K,C,clk,M)
    return q,score,strength

def classify(score,K,C,clk,M,transition=1.,review=True):
    """Decode the full chain. Default parameters are the production fit."""
    joints=clk.pack(score,True)
    step=np.ones(len(clk.grid)-1)
    omega=clk.pack(np.abs(M.omega))
    step*=np.clip(1.-omega[1:]*.21,.46,1.)*1.34
    dist=np.abs(STATES[:,None]-STATES[None]).sum(-1)
    flip=(dist==2).astype(float)*.35
    # A support change has a fixed cost relative to elapsed image evidence.
    penalty=step[:,None,None]*(dist+flip)[None]*(clk.rate/25.)
    if transition!=1.:penalty*=transition
    cost=-(joints@STATES.T)
    off_steel=clk.pack(K).min(1)>.49
    if review and getattr(M,'info',{}).get('boot_slide'):
        from .posture import sliding_boots
        slide=sliding_boots(C.ids,M.info)
        for side in (0,1):
            where=np.unique(clk.take[slide[:,side]])
            off_steel[where]=True
            cost[where]+=STATES[:,side]*500.
    cost[:,0]+=np.where(off_steel,0.,1.e3)
    bad=clk.labels((M.flight>0)|(~C.valid))
    if review and getattr(M,'info',{}).get('hand_support'):
        from .posture import hand_support
        bad[clk.take[hand_support(C.ids,M.info).any(1)]]=True
    if review and getattr(M,'info',{}).get('seated'):
        from .posture import seated
        bad[clk.take[seated(C.ids,M.info)]]=True
    cost[bad]=[0.,1000.,1000.,1000.]
    reviewed=clk.labels(M.support,missing=-1)
    spin=clk.labels(M.spin)
    for side in [0,1]:
        flag=(reviewed==side)&~bad&review
        cost[flag]+=(1.-STATES[:,side])*1.e3
        cost[flag&(spin>0)]+=STATES[:,1-side]*500.
    if review:
        for a,b,leg in getattr(M,'info',{}).get('visible_free',[]):
            where=np.unique(clk.take[(C.ids>=a)&(C.ids<=b)])
            cost[where]+=STATES[:,'LR'.index(leg)]*500.
        from .posture import extra_contacts
        required=extra_contacts(C.ids,getattr(M,'info',{}))
        for leg in (0,1):
            where=np.unique(clk.take[required[:,leg]])
            cost[where]+=(1.-STATES[:,leg])*500.
    # A gap has transitions, but no local contact evidence or reviewed side.
    # In particular, never interpolate a categorical -1/1 pair into side 0.
    cost[clk.count==0]=0.
    cfg,p=decode(cost,penalty)
    active=clk.expand(STATES[cfg]).astype(bool)
    strength=clk.expand(p@STATES)
    q=active*(.68+.32*strength)
    q[~C.valid]=.70
    if review:
        for a,b,leg in getattr(M,'info',{}).get('visible_free',[]):
            q[(C.ids>=a)&(C.ids<=b),'LR'.index(leg)]=0.
    if review and getattr(M,'info',{}).get('boot_slide'):
        q[slide]=0.
    q[K>.49]=0.
    return q,strength
def prepare(fixed='fit8',loose='release',evidence='ev8',target='start9'):
    B=fitting(fixed);V=fitting(loose);E=fitting(evidence)
    C=read();T=load();M=read_motion()
    scale=np.load('work/track.npz')['scale']*float(V.scale)
    q,score,strength=infer(B,V,E,V.knee,C,T,M,scale)
    valid=C.valid&~C.dissolve&(M.flight==0)&(M.spin==0)&(V.knee.max(1)<.5)
    both=valid&(B.height.max(1)<.006)
    report=dict(non_spin_non_air_non_knee_samples=int(np.sum(valid)),
                initial_both_near_ice=int(np.sum(both)),final_both_hypothesis=int(np.sum(valid&(q.min(1)>.5))),
                relaxed_above_20mm=int(np.sum(both&(V.height.max(1)>.02))),
                relaxed_above_50mm=int(np.sum(both&(V.height.max(1)>.05))),
                relaxed_center_change_m=summarize(norm(V.root-B.root)[valid]))
    print(report)
    print('ground scores',np.round(np.percentile(score[valid],[1,10,25,50,75,90,99]),2))
    print('low certainty',((strength[valid]>.20)&(strength[valid]<.8)).sum())
    write_json('work/support_report.json',report)
    d=dict(np.load(f'work/{loose}.npz'))
    d.update(contact=q,touch_score=score,touch_conf=strength,free_height=V.height)
    np.savez(f'work/{target}.npz',**d)
if __name__=='__main__':prepare(*sys.argv[1:5])
