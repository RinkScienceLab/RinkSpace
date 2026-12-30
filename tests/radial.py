"""A paired test of the optional joint lens estimate, keeping ground controls,
pixel noise and all held-out observations identical across the three conditions."""
import numpy as np
from .dataset import measure
from ice.anchors import calibrate
from ice.ptz import project,plane
from ice.util import write_json

def run(n=36):
    rng=np.random.default_rng(2419)
    out=dict(models=['zero','estimate','fixed'],cameras=n,
             description='Generated data only. Unknown centre, direction, focal. 24 floor controls. Same 0.5 px SD noise for all three cases. 32 independent markers above the ground. Principal point centred and pixel aspect 1. No evaluation against a physical camera.')
    trials={}
    for name in ('distorted','pinhole'):
        table=[]
        for j in range(n):
            k=rng.uniform(.014,.042)*(-1 if j%3==0 else 1) if name=='distorted' else 0.
            true=np.array([rng.uniform(-1.6,1.6),np.radians(rng.uniform(13,64)),rng.uniform(-.10,.10),
                           np.log(rng.uniform(2300.,8500.)),k])
            pos=np.r_[rng.uniform(-15,15,2),rng.uniform(3.,13.)]
            uv=np.r_[rng.uniform([65.,145.],[1855.,1030.],(20,2)),[[60.,65.],[1860.,83.],[1850.,1000.],[65.,989.]]]
            xyz=plane(uv,true,pos)
            targets=plane(rng.uniform([145.,185.],[1775.,960.],(32,2)),true,pos)
            targets[:,2]=rng.uniform(.12,1.71,len(targets))
            refs=project(targets,true,pos)
            seen=np.c_[xyz,uv+rng.normal(0.,.5,uv.shape)]
            for option,settings in enumerate(({},dict(estimate_k=True),dict(k=k))):
                info={}
                c,v,_=calibrate(dict(frame=j,points=seen),settings,info)
                delta=np.linalg.norm(project(targets,v,c)-refs,axis=-1)
                table.append([option,np.linalg.norm(c-pos),abs(np.exp(v[3]-true[3])-1.),abs(v[-1]-k),
                          np.median(delta),info['distortion_per_px']])
        a=np.array(table)
        trials[name]={}
        for m,mode in enumerate(out['models']):
            r=a[a[:,0]==m,1:]
            trials[name][mode]={title:measure(v)for title,v in zip(
                ['camera_center_m','focal_fraction','k_absolute','heldout_projection_px','k_gain_per_px'],r.T)}
            print(name,mode,np.median(r,axis=0),flush=True)
    out['results']=trials
    assert trials['distorted']['estimate']['heldout_projection_px']['median']<trials['distorted']['zero']['heldout_projection_px']['median']
    blocked=[]
    for corner in ('concentrated','circle','below_count','frontal'):
        pts=uv.copy()
        params=true.copy()
        if corner=='concentrated':pts=(pts-[960.,540.])*.1+[960.,540.]
        if corner=='circle':
            t=np.arange(len(pts))*2*np.pi/len(pts)
            pts=np.c_[960+460*np.cos(t),540+460*np.sin(t)]
        if corner=='below_count':pts=pts[:7]
        if corner=='frontal':params[1]=np.pi/2
        try:calibrate(dict(frame=0,estimate_k=True,points=np.c_[plane(pts,params,pos),pts]),{})
        except ValueError as ex:blocked.append([corner,str(ex)])
    assert len(blocked)==4,blocked
    out['weak_designs_rejected']=blocked
    for focal in (True,False):
        for center in (True,False):
            kv=dict(frame=0,points=np.c_[xyz,uv],estimate_k=True)
            if focal:kv['focal_px']=np.exp(true[3])
            if center:kv['center']=pos
            c,v,_=calibrate(kv,{})
            assert np.max(abs(v-true))<1.e-5 and np.linalg.norm(c-pos)<1.e-5
    print('PASS radial. Known/unknown parameter combinations and weak designs.',flush=True)
    return out
if __name__=='__main__':write_json('work/radial_calibration.json',run())
