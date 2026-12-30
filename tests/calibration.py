"""Closed-form synthetic controls for the calibration equations. No sport reference data."""
from pathlib import Path
import sys,json,math
import numpy as np
from ice.anchors import calibrate,unpack,solve_view
from ice.ptz import project,basis,plane,ray,angles
from ice.util import write_json
def check(trials=80):
    rng=np.random.default_rng(446)
    results=[]
    for i in range(trials):
        cam=np.r_[rng.uniform(-2.95,2.95),rng.uniform(.19,.85),rng.uniform(-.08,.08),
                  np.log(rng.uniform(1550,8100)),rng.uniform(-.012,.042)]
        c=np.r_[rng.normal(0,2,2),rng.uniform(3.,8.)]
        uv=rng.uniform([90,160],[1780,1000],(17,2))
        dirs=ray(uv,cam)
        xyz=c+dirs*rng.uniform(7,30,(len(dirs),1))
        opt={'frame':0,'k':cam[4]}
        mode=i%4
        if mode==0:opt.update(center=c)
        if mode in (1,2):opt.update(focal_px=float(np.exp(cam[3])))
        if mode==2:xyz=c+dirs*15
        opt['points']=np.c_[xyz,uv]
        co,a,e=calibrate(opt,{})
        xx=np.max(abs(np.linalg.norm(xyz-c,axis=-1)/np.linalg.norm(xyz-co,axis=-1)-1.))
        ig=dirs[:,2]<-.1
        ground=plane(uv[ig],cam,c)
        same=np.max(np.abs(uv[ig]-project(ground,cam,c)))
        angle=np.max(np.abs(basis(cam)-basis(a)))
        diff=np.max(abs(np.r_[c-co,cam-a]))
        assert np.linalg.det(basis(a))>.99999 and np.isfinite(ground).all()
        assert same<1.e-6 and angle<1.e-6 and diff<1.e-5 and np.max(e)<1.e-4,(i,cam,a,diff,e.max())
        test,k=angles(uv,np.tile(cam,(len(uv),1)),True)
        h=1.e-6
        finite=np.stack([(angles(uv,np.tile(cam+r,(len(uv),1)))-angles(uv,np.tile(cam-r,(len(uv),1))))/(2*h)
                         for r in np.eye(5)*h],axis=-1)
        der=np.max(abs(finite-k))
        assert der<5.e-8
        results.append([e.max(),xx,same,angle,diff,der])
    a=dict(frame=5,center=[0,-20,6],angles_deg=[-45,10,.1],focal_px=5500.)
    b=dict(a,frame=10,center=[11,-16,8],angles_deg=[45,24,.1],focal_px=2200.)
    ids=np.arange(5,11)
    p,cc,r=solve_view(0,dict(id='hi',type='moving',range=[5,11],anchors=[a,b]),ids)
    assert p.shape==(6,3) and np.allclose(p[0],a['center']) and np.allclose(p[-1],b['center'])
    assert np.all(np.diff(cc[:,3])<0)
    out=dict(type='simulated controls and camera round-trip, exact points only',n=trials,
        maximum=dict(zip(['pnp_px','relative_depth','inverse_project_px','orientation_matrix','parameters_abs','angular_jacobian'],np.max(results,axis=0))))
    print(out)
    return out
if __name__=='__main__':
    rec=check()
    if len(sys.argv)>1:write_json(sys.argv[1],rec)
