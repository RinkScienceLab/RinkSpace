"""Resolve two-fold depth ambiguity of each skate and reassign image cues.
A pole almost parallel to the line of sight can change sign with practically no
change in image length. Estimate a path over orientation hypotheses before the
next continuous pass. Preserve fast turns using the measured rotation clock.
"""
import numpy as np,sys
from pathlib import Path
from scipy.ndimage import gaussian_filter1d,median_filter,maximum_filter1d
from .body import second_order,read_body
from .events import read_motion
from .timeline import load
from .cameras import read
from .skeleton import *
from .ptz import basis,project,ray
from .observations import evidence
from .initialize import blend,smooth
def fitting(tag,*,verify=False):
    path=Path('work/'+tag+'.npz')
    if verify:
        from .binding import load_project_binding,verify_npz_provenance
        binding=load_project_binding('.',require=False,entry_point=f'ice.refine.fitting:{tag}')
        if binding is not None:
            cam_digest=read().camera_digest if Path('work/cameras.npz').is_file() else None
            verify_npz_provenance(path,binding=binding,expected_camera_digest=cam_digest,entry_point=f'ice.refine.fitting:{tag}')
    with np.load(path) as d:
        data=dict(d)
    if 'gear_m' in data and 'gear_names' in data:
        data['gear']=dict(zip([str(x) for x in data['gear_names'].tolist()],
                              [float(x) for x in data['gear_m'].tolist()],strict=True))
    if 'rocker_5pt_m' in data:
        data['rocker_5pt']=np.asarray(data['rocker_5pt_m'],dtype=np.float64)
    if 'boot_sections_m' in data:
        data['boot_sections']=np.asarray(data['boot_sections_m'],dtype=np.float64)
    if 'gear_scale' in data:
        data['gear_scale']=float(data['gear_scale'])
    return type('Fit',(),data)()
def support_posterior(C,T,M,B,V,E,k):
    def height_delta(pred,obs):
        return (pred[...,1]-obs[...,1])/k[:,None]
    d=height_delta(V.blade_uv.mean(2),E['blade'].mean(2))
    u=height_delta(V.boot_uv,E['boot'])
    q=height_delta(V.points[:,15:17],E['uv'][:,15:17])
    wb=E['bladeq']**2
    wc=E['bootq']**2*.38
    # In the image, an observed contact below the predicted blade lowers the apparent gap.
    h=(V.height+(.8*wb*d+.77*wc*u+.12*q)/(.31+wb+wc)).clip(-.07,1.6)
    h-=np.minimum(0.,h.min(1,keepdims=True))
    z=smooth(h,float(T.rate)*.0164)
    delta=z-z.min(1,keepdims=True)
    prob=np.exp(-.5*(np.maximum(delta-.003,0)/.019)**2)
    w=np.maximum(prob,.36*V.contact)*.82+.18*V.contact
    support=M.support
    w[(support>=0)&(M.spin>0)]=0
    i=np.arange(len(w))
    w[i[support>=0],support[support>=0]]=1.
    w=np.where(w<.07,0,w)
    w[M.flight>0]=0
    w[~C.valid]=.70
    for a,b,leg in M.info.get('knee_slide',[]):
        w[(C.ids>=a)&(C.ids<=b),'LR'.index(leg)]=0.
    if M.info.get('boot_slide'):
        from .posture import sliding_boots
        w[sliding_boots(C.ids,M.info)]=0.
    return w,z
def candidates(B,C,T,M,V,E,contact,k,leg):
    s=float(B.scale)
    gear_m=getattr(B,'gear',None)
    rail_m=float(gear_m['rail']) if gear_m is not None else GEAR['rail']*s
    ankle_back_m=float(gear_m['ankle_back']) if gear_m is not None else .033*s
    ankle_up_m=float(gear_m['ankle_up']) if gear_m is not None else .126*s
    n=len(C.ids)
    F=V.F[:,leg]
    U=V.U[:,leg]
    t=V.xyz
    a=t[:,15+leg];b=t[:,13+leg];h=t[:,11+leg]
    ctr=C.optical_centers(safe=True)
    view=unit(a-ctr)
    screen=unit(view*np.array([1.,1.,0.]))
    R=C.rotation_matrices(safe=True)
    ex=R[:,0]
    ey=R[:,1]
    ez=R[:,2]
    f0=boot_axes(B.xyz)[0][:,leg]
    shin=unit(b-a)
    bend=b-(h+a)*.5
    axis0=unit(h-a)
    lateral=axis(t,11,12)
    # Contact point, not the ankle. Avoid using raw one-frame foot differencing
    # as evidence for a blade reversal.
    centre=a+ankle_back_m*F-ankle_up_m*U
    vv=gaussian_filter1d(centre[:,:2],sigma=float(T.rate)*.0632,order=1,axis=0,mode='nearest')*float(T.rate)
    velocity=np.c_[vv,np.zeros(n)]
    glide=unit(velocity)
    weight=E['bladeq'][:,leg].clip(.0,1.)
    pix=E['blade'][:,leg]
    sep=pix[:,1]-pix[:,0]
    blade=sep/(k[:,None]*(rail_m/s))
    # Deproject observed endpoint difference at the actual ankle range.
    rel=(a-ctr)
    dist=dot(rel,ez)
    sc=k*(C.focal_px(safe=True)/dist.clip(.001))**-1/s
    xy=blade*sc[:,None]
    y=xy[:,1]
    along=ex*xy[:,:1]+ey*xy[:,1:]
    towards=np.sqrt(np.maximum(.0004,1.-dot(along,along)))
    c=contact[:,leg]
    # Four two-sided priors, a constrained tangent, and a freely moving ankle.
    def refl(v):
        return v-2*dot(v,view)[:,None]*view
    def level(v):
        return unit(v*np.array([1.,1.,.005]))
    def image_pitch(v):
        d=level(v)
        dy=dot(d,ey)
        z=np.clip((y-dy)/np.minimum(-.44,ey[:,2]),-.82,.82)
        z*=np.clip(1.-c*.45,.4,1)
        return d*np.sqrt(1.-z*z)[:,None]+UP*z[:,None]
    hh=unit(np.cross(lateral,UP))
    hz=unit(np.cross(lateral,shin))
    choices=[F,refl(F),f0,refl(f0),
             along+towards[:,None]*ez,along-towards[:,None]*ez,
             glide,-glide,image_pitch(glide),image_pitch(-glide),
             level(F),level(refl(F)),image_pitch(hh),hz]
    f=unit(np.stack(choices,1))
    left=unit(np.cross(shin[:,None],f))
    fi=f@R.transpose(0,2,1)
    off=fi[...,:2]-xy[:,None]
    confidence=weight[:,None]**2
    a1=norm(off/np.array([.165,.112]))
    wimg=confidence*1.45*np.log1p(a1**2)
    # Keep a soft toe/heel cue from RTMW in heavily blurred views.
    toe=E['uv'][:,17+3*leg:20+3*leg]
    td=(toe[:,:2].mean(1)-toe[:,2])/(k[:,None]*.167)
    tw=E['weight'][:,17+3*leg:20+3*leg].mean(1)
    rtm=norm(fi[...,:2]-td[:,None])
    wimg+=.70*tw[:,None]**2*np.log1p((rtm/.34)**2)
    cc=c[:,None]
    projected=unit(f[...,:2])
    across=(projected[...,0]*vv[:,None,1]-projected[...,1]*vv[:,None,0])
    # Allow lateral braking, toe taps and rotating entries.
    prior_skid=np.clip(1.-np.abs(M.omega)/2.0,.0,1.)[:,None]*cc
    skid=prior_skid*np.log1p((across/.82)**2)
    pitch=cc*np.log1p((f[...,2]/.145)**2)
    shoulder=dot(hh[:,None],f)
    anat=.63*np.maximum(-.32-shoulder,0.)**2
    depth=dot(shin[:,None],f)
    anat+=6.0*np.maximum(abs(depth)-.82,0.)**2
    knee=dot(bend[:,None],ortho_np(f,axis0[:,None]))
    anat+=np.minimum(3.,(np.maximum(0.,-knee-.014)/.046)**2)
    anat+=np.minimum(3.,(dot(bend[:,None],left)/.078)**2)*.56
    prior=.51*(1-dot(f,f0[:,None]))+.37*(1.-dot(F[:,None],f))
    prior+=.35*(1.-dot(U[:,None],unit(np.cross(f,left))))
    bad=((norm(f)<.7)|(norm(left)<.1))*20.
    cost=wimg+skid+.94*pitch+anat+prior+bad
    # Keep the continuous solution in a tie.
    cost[:,0]-=.37
    cost[~C.valid,1:]+=6
    z=turn(f,-V.angles)
    pair=norm(z[1:,None]-z[:-1,:,None])
    factor=float(T.rate)/25.
    extra=np.minimum(100.,(np.maximum(0.,pair*factor-.49)/.136)**2)
    state=second_order(z/.21,cost,wvel=.88,wacc=1.04,transition=extra,rate=T.rate)
    i=np.arange(n)
    correct=f[i,state]
    vs=turn(correct,-V.angles)
    # Interpolate toward the neighboring hypotheses only at abrupt isolated changes.
    b=unit(smooth(vs,float(T.rate)*.0336))
    alpha=np.clip((norm(vs-b)-.03)/.24,.03,.91)
    vs=unit(blend(vs,b,alpha))
    corrected=turn(vs,V.angles)
    df=norm(corrected-F)
    mix=np.clip((df-.045)/.29,0.,1.)
    forward=unit(blend(F,corrected,mix))
    up=ortho_np(unit(U+.14*shin),forward)
    reverse=dot(up,shin)<0.
    up[reverse]=ortho_np(shin[reverse],forward[reverse])
    return forward,up,state
def ortho_np(v,n):return unit(v-dot(v,n)[...,None]*n)
def pass2(tag='fit0',output='start1',evname='ev1'):
    from .binding import load_project_binding,stamp_npz_provenance
    binding=load_project_binding('.',require=False,entry_point='ice.refine.pass2')
    B,C,M,T=read_body(),read(),read_motion(),load()
    V=fitting(tag,verify=True)
    k=np.load('work/track.npz')['scale']*B.scale
    E=evidence(B,M,C,T,V.points,V.boot_uv,V.blade_uv)
    contact,height=support_posterior(C,T,M,B,V,E,k)
    F=np.zeros_like(V.F);U=np.zeros_like(V.U)
    for side in range(2):
        F[:,side],U[:,side],states=candidates(B,C,T,M,V,E,contact,k,side)
        print('states',np.bincount(states))
    d=turn(F,-V.angles)
    old=turn(V.F,-V.angles)
    step=lambda a:np.rad2deg(np.arccos(dot(a[1:],a[:-1]).clip(-1,1)))
    print('peak relative deg',np.percentile(step(old),[90,99,99.9,100]),np.percentile(step(d),[90,99,99.9,100]))
    print('changed >45°',int(np.sum(dot(F,V.F)<.707)))
    prov_ev=stamp_npz_provenance(binding,camera_digest=C.camera_digest,step_name=f'ice.refine:{evname}')
    prov_out=stamp_npz_provenance(binding,camera_digest=C.camera_digest,step_name=f'ice.refine:{output}')
    np.savez(f'work/{evname}.npz',ids=C.ids,**E,**prov_ev)
    np.savez(f'work/{output}.npz',ids=C.ids,xyz=V.xyz,root=V.root,F=F,U=U,weak=V.weak,delta=V.delta,
             contact=contact,height=height,**prov_out)
if __name__=='__main__':pass2(*sys.argv[1:4])
