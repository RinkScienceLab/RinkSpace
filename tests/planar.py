"""Check known-metric but otherwise uncalibrated coplanar controls.
Generated camera data only. Calibration noise is synthetic, never a claim
about the precision of manual coordinates in the delivered film.
"""
import numpy as np
from ice.ptz import plane,project
from ice.anchors import calibrate,planar_focal
from ice.util import write_json
from .dataset import measure

def check(n=48):
    rng=np.random.default_rng(7395)
    trials=[]
    for i in range(n):
        tilt=np.radians(rng.uniform(15,67))
        angle=rng.uniform(-2.,2.)
        cam=np.r_[angle,tilt,rng.uniform(-.1,.1),np.log(rng.uniform(2450,7300)),rng.uniform(-.012,.029)]
        c=np.r_[np.cos(angle)*8.,np.sin(angle)*8.,rng.uniform(3.,13.)]
        uv=np.vstack([rng.uniform([85,213],[1780,996],(19,2)),
                      [[110,165],[1820,195],[1810,978],[105,955]]])
        x=plane(uv,cam,c)
        ev=rng.uniform([195,230],[1700,910],(18,2))
        test=plane(ev,cam,c)+np.array([0.,0.,.93])
        ref=project(test,cam,c)
        for noise in (0.,.50):
            diag={}
            specs={'k':cam[4],'points':np.c_[x,uv+rng.normal(size=uv.shape)*noise]}
            co,q,e=calibrate(specs,{},diag)
            assert diag['planar'] and not diag['known_focal'] and not diag['known_center']
            df=abs(np.exp(q[3]-cam[3])-1.)
            dc=np.linalg.norm(co-c)
            er=np.linalg.norm(project(test,q,co)-ref,axis=-1)
            trials.append([noise,df,dc,np.median(er),diag['focal_fraction_per_px'],diag['centre_m_per_px']])
            if not noise:assert df<1.e-5 and dc<1.e-4 and max(er)<1.e-3,[df,dc,er]
    # Frontal ceiling camera. Ground-plane-only measurements are rank deficient.
    c=np.array([1.,-3.,14.])
    failures=[]
    for tilt in (90.,89.95,89.99):
        cam=np.r_[0.,np.radians(tilt),.01,np.log(4100.),0.]
        x=plane(uv,cam,c)
        try:calibrate(dict(points=np.c_[x,uv]),{})
        except ValueError as err:failures.append(str(err))
    assert len(failures)==3,failures
    a=np.array(trials);ideal=a[a[:,0]==0];noisy=a[a[:,0]>0]
    assert np.percentile(noisy[:,3],90)<4.
    report=dict(method='Synthetic camera with centred principal point, square pixels and known distortion. 23 metric floor points. Tilt 15–67 degrees. Test points 0.93 m above the floor. No input recording observations used.',
            cases=n,exact_max_relative_focal=float(ideal[:,1].max()),exact_max_centre_m=float(ideal[:,2].max()),
            noise_sd_px=.5,noisy_relative_focal=measure(noisy[:,1]),noisy_centre_m=measure(noisy[:,2]),
            noisy_nonplanar_projection_median_px=measure(noisy[:,3]),degenerate_rejected=failures)
    print(report)
    return report
if __name__=='__main__':write_json('work/planar_calibration.json',check())
