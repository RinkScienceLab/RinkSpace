"""Integration test on a 10-second transformed segment of the supplied recording only.

Usage, after creating a 30 Hz 1280x720 clip from 36.0s and running run.py init:
python -m tests.clip make <folder>
python run.py solve <folder>
python -m tests.clip compare <folder>

This tests a pipeline transfer, not generalisation to a new athlete. Camera controls are
simulated using only four source calibrations. No body, event or support labels copied.
"""
from pathlib import Path
import sys,json,numpy as np
from ice.cameras import read,summarize
from ice.timeline import load
from ice.ptz import project,ray,plane,basis
from ice.util import write_json,probe
START=1080
def make(folder):
    C=read()
    T=load()
    f=folder/'program.json'
    cfg=json.loads(f.read_text('utf8'))
    view=cfg['views'][0]
    assert len(cfg['views'])==1 and view['range']==[0,300]
    cfg['dimensions']=C.dim
    cfg['appearance']=dict(white_boots=True,dark_hair=True)
    rng=np.random.default_rng(702)
    view['center']=C.center[T.idx[START]]
    for a in view['anchors']:
        j=T.idx[START+a['frame']]
        cam,co=C.cam[j],C.center[j]
        uv=np.mgrid[180:1850:390,320:1010:311].T.reshape(-1,2)
        v=ray(uv,cam)
        z=np.where(uv[:,1]<400,1.10,0.)
        depth=np.minimum((z-co[2])/np.minimum(v[:,2],-.02),((14.8-co[1])/v[:,1]))
        x=co+depth[:,None]*v
        a.update(k=float(cam[4]),points=np.round(np.c_[x,uv+rng.normal(0,.27,size=uv.shape)],5))
    write_json(f,cfg)
def compare(folder):
    C=read()
    T=load()
    cfg=json.loads((folder/'program.json').read_text('utf8'))
    A=np.load('results/pose.npz')
    B=np.load(folder/'results/pose.npz')
    camera=read(folder/'work/cameras.npz')
    ids=camera.ids
    j=T.idx[ids+START]
    assert np.array_equal(T.frames[j],ids+START)
    assert np.array_equal(B['repeat'],T.dup[START:START+300])
    u=A['view_to_capture'][j]
    b=B['view_to_capture']
    test=~np.isin(ids,[a['frame'] for a in cfg['views'][0]['anchors']])
    error=project(A['body'][u],camera.cam[:,None],camera.center[:,None])-A['body_uv'][j]
    loc=np.linalg.norm(A['centre'][u]-B['centre'][b],axis=-1)
    unit=np.linalg.norm((A['body'][u]-A['centre'][u,None])-(B['body'][b]-B['centre'][b,None]),axis=-1)
    angle=np.abs(B['roll'][b]-A['roll'][u])
    v=np.abs(B['speed'][b]-A['speed'][u])
    info=json.loads((folder/'results/events.json').read_text('utf8'))
    events=[dict(f0=x['start_frame']+START,f1=x['end_frame']+START,duration=x['duration_s'],code=x['code']) for x in info['flights']]
    g=B['contact'][b]&A['contact'][u]
    result=dict(source_sha256=probe()['sha256'],clip_sha256=cfg['sha256'],source_start=START,frames=300,canvas=[1280,720],
        controls=cfg['views'][0]['anchors'] and sum(~test),withheld=sum(test),clip_effective=len(j),
        projected_same_points_px=summarize(np.linalg.norm(error[test],axis=-1)),
        relative_focal_error=summarize(abs(np.exp(camera.cam[test,3]-C.cam[j[test],3])-1)),
        centre_disagreement_m=summarize(loc),relative_joint_disagreement_m=summarize(unit),
        speed_disagreement_mps=summarize(v),roll_common_support_deg=summarize(angle[g]),
        events=events,source_info='Re-encoded clip from input.mp4. 4 simulated calibration frames with 0.27 px noise, fixed optical centre and distortion at controls from the original solution. No event or support review.',
        scope='Test of software reuse and perturbation; not an independent recording or a ground truth comparison.')
    write_json('work/reusable.json',result)
    print(result)
if __name__=='__main__':{'make':make,'compare':compare}[sys.argv[1]](Path(sys.argv[2]))
