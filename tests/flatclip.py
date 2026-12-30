"""Transfer using sparse noisy coplanar simulated landmarks only.
Same ten-second segment as tests.clip. The control generator reads the supplied
film solution. The standalone jobs themselves get no camera, k, timing, pose,
or action parameters. A comparison with tests.clip is not a controlled ablation.
"""
from pathlib import Path
import json,sys
import numpy as np
from ice.cameras import read,summarize
from ice.timeline import load
from ice.ptz import plane,project
from ice.util import write_json,probe

START=1080
def setup(job):
    C,T=read(),load()
    plan=job/'program.json'
    d=json.loads(plan.read_text('utf8'))
    assert len(d['views'])==1 and d['views'][0]['range']==[0,300]
    d['dimensions']=C.dim
    v=d['views'][0]
    v['estimate_k']=True
    d['appearance'].update(white_boots=True,dark_hair=True)
    rng=np.random.default_rng(94877)
    for r in v['anchors']:
        j=T.idx[START+r['frame']]
        cam=C.cam[j];c=C.center[j]
        grid=np.array(np.meshgrid(np.linspace(64,1856,9),np.linspace(64,1024,17))).T.reshape(-1,2)
        x=plane(grid,cam,c)
        keep=(np.abs(x[:,0])<27.)&(np.abs(x[:,1])<13.)&(np.linalg.norm(project(x,cam,c)-grid,axis=1)<1.e-4)
        grid=grid[keep]
        assert len(grid)>=24
        ix=[np.argmax(np.linalg.norm(grid-[960,540],axis=1))]
        for k in range(23):
            dist=np.linalg.norm(grid[:,None]-grid[ix][None],axis=-1)
            ix.append(np.argmax(dist.min(1)))
        uv=grid[ix]
        r['points']=np.round(np.c_[plane(uv,cam,c),uv+rng.normal(size=uv.shape)*.50],6)
        assert not any(key in r for key in ('center','focal_px','k','angles_deg'))
    write_json(plan,d)
    print('Created',len(v['anchors']),'anchors with 24 ground-only controls each')
def compare(job):
    C,T=read(),load()
    cfg=json.loads((job/'program.json').read_text('utf8'))
    with np.load('results/pose.npz',allow_pickle=False) as f:A=dict(f)
    with np.load(job/'results/pose.npz',allow_pickle=False)as f:B=dict(f)
    V=read(job/'work/cameras.npz')
    u=V.ids
    j=T.idx[START+u]
    assert np.array_equal(T.frames[j],START+u)
    h=~np.isin(u,[a['frame']for a in cfg['views'][0]['anchors']])
    a=A['view_to_capture'][j];b=B['view_to_capture']
    held=np.linalg.norm(project(A['body'][a],V.cam[:,None],V.center[:,None])-A['body_uv'][j],axis=-1)[h]
    centre=np.linalg.norm(A['centre'][a]-B['centre'][b],axis=-1)
    camera=np.linalg.norm(C.center[j]-V.center,axis=-1)
    rel=(A['body'][a]-A['centre'][a,None])-(B['body'][b]-B['centre'][b,None])
    events=json.loads((job/'results/events.json').read_text('utf8'))['flights']
    rows=[dict(f0=x['start_frame']+START,f1=x['end_frame']+START,duration=x['duration_s'])for x in events]
    out=dict(source=probe()['sha256'],segment=cfg['sha256'],frames=len(u),control_frames=int((~h).sum()),held_out=int(h.sum()),
        heldout_point_projection_px=summarize(held.ravel()),centre_m=summarize(centre),camera_m=summarize(camera),
        relative_joint_m=summarize(np.linalg.norm(rel,axis=-1).ravel()),speed_mps=summarize(abs(A['speed'][a]-B['speed'][b])),
        k_absolute=summarize(abs(C.cam[j,4]-V.cam[:,4])),support_mismatches=int(np.sum(A['support'][a]!=B['support'][b])),
        flights=rows,scope='Re-encoded original. 24 synthetic ice-plane landmarks with 0.5 px SD noise in each of 4 frames. Joint centre, orientation, focal and distortion from these ground points. Does not establish true accuracy.')
    print('Held out',out['heldout_point_projection_px'],'centre',out['centre_m'],'flights',rows)
    write_json('work/flatclip.json',out)
if __name__=='__main__':
    {'setup':setup,'compare':compare}[sys.argv[1]](Path(sys.argv[2]))
