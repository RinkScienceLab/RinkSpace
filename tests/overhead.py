"""Reuse trial: 720p @25 Hz, late mixed PTZ and moving overhead shot.
Uses only sparse known camera snapshots from the original fit as controls.
No body, event or support priors are copied from the original solution.
"""
from pathlib import Path
import sys,json
import numpy as np
from ice.util import write_json,probe
from ice.timeline import load
from ice.ptz import project
from ice.cameras import read,summarize
from ice.anchors import interpolate

START=4620
CUT=4911
def setup(job):
    T,C=load(),read()
    path=job/'program.json'
    cfg=json.loads(path.read_text('utf8'))
    b0=T.idx[START];b1=T.idx[CUT]
    assert T.frames[b0]==START and T.frames[b1]==CUT
    assert [v['range'] for v in cfg['views']]==[[0,b1-b0],[b1-b0,len(T.frames)-b0]]
    cfg['dimensions']=C.dim
    cfg['appearance']=dict(white_boots=True,dark_hair=True)
    for view,n,kind,name,lag in zip(cfg['views'],[5,6],['ptz','floor'],['sideA','upperB'],[0,-2]):
        start,stop=view['range']
        anchors=[]
        for f in np.linspace(start,stop-1,n).round().astype(int):
            k=int(b0+f)
            q=C.cam[k]
            anchors.append(dict(frame=int(f),center=C.center[k],angles_deg=np.degrees(q[:3]),focal_px=np.exp(q[3]),k=q[4]))
        view.update(type=kind,id=name,acquisition_offset=lag,anchors=anchors)
    write_json(path,cfg)
    print('Clip with',sum(len(v['anchors']) for v in cfg['views']),'known calibration frames',len(T.frames)-b0,'unique frames')

def load_results(job,with_poses=True):
    T,C=load(),read()
    a=read(job/'work/cameras.npz')
    b0=T.idx[START]
    j=a.ids+b0
    cfg=json.loads((job/'program.json').read_text('utf8'))
    assert len(j)==len(C.ids)-b0
    with np.load('results/pose.npz') as z:A=dict(z)
    u=A['view_to_capture'][j]
    stats=dict(sha256=probe()['sha256'],clip_sha256=cfg['sha256'],start_f=START,cut_f=CUT,rate=25,
              samples=len(j),calibration_frames=sum(len(v['anchors'])for v in cfg['views']),views=[],
              description='Same broadcast, repeated pictures removed and re-encoded to 1280x720 at 25 Hz. 5 known PTZ and 6 moving high-camera snapshots from the original solution, same assumed delay. No event labels, pose edits, support labels, masks, temporal observations or body detections copied. The three custom blade heads are reused.',
              caution='A perturbation and reuse comparison to the original fit, not an independent recording, a blind camera calibration, or an accuracy estimate.')
    for v in cfg['views']:
        L,R=v['range'];ctrl=np.array([r['frame']for r in v['anchors']])
        idx=np.arange(L,R);at=ctrl-L
        x=A['body'][u[idx]]
        q=C.cam[ctrl+b0]
        cen=C.center[ctrl+b0]
        interp=interpolate(at,q,R-L);co=interpolate(at,cen,R-L)
        same=A['body_uv'][j[idx]]
        before=project(x,interp[:,None],co[:,None])
        after=project(x,a.cam[idx,None],a.center[idx,None])
        select=~np.isin(idx,ctrl)
        er=lambda w:summarize(np.linalg.norm(w[select]-same[select],axis=-1))
        info=dict(mode=v['type'],frames=len(idx),withheld=int(select.sum()),interpolation_px=er(before),
                  tracked_px=er(after),same_point_p90_px=er(after)['p90'])
        stats['views'].append(info)
        print('Camera evaluation',info)
    if not with_poses:return stats
    with np.load(job/'results/pose.npz') as z:B=dict(z)
    assert np.array_equal(B['view_to_capture'],u-u.min())
    use=B['primary_source']>=0
    aidx=np.arange(len(B['time']))[use]
    bidx=aidx+int(u.min())
    assert np.all(B['camera_count'][aidx]>0)
    delta=B['centre'][aidx]-A['centre'][bidx]
    joint=B['body'][aidx]-A['body'][bidx]-delta[:,None]
    events=json.loads((job/'results/events.json').read_text('utf8'))
    rows=[dict(start_f=int(C.ids[b0+e['start_frame']]),end_f=int(C.ids[b0+e['end_frame']]),
          turns=e['turns'],peak_rpm=e['peak_rpm'],mean_rpm=e['avg_rpm']) for e in events['spins']]
    stats.update(unique_instants=len(aidx),overlap=int((B['camera_count']>1).sum()),
        centre_m=summarize(np.linalg.norm(delta,axis=-1)),
        speed_mps=summarize(abs(B['speed'][aidx]-A['speed'][bidx])),
        relative_joints_m=summarize(np.linalg.norm(joint,axis=-1)),
        support_mismatch=int((B['support'][aidx]!=A['support'][bidx]).sum()),
        spin_angle_rate_rpm=summarize(60*abs(B['rps'][aidx]-A['rps'][bidx])),detections=rows)
    print('Mixed camera trial',stats['centre_m'],stats['support_mismatch'],rows)
    write_json('work/mixed_clip.json',stats)
    return stats
if __name__=='__main__':
    cmd,folder=sys.argv[1:]
    if cmd=='setup':setup(Path(folder))
    elif cmd in ('cameras','compare'):load_results(Path(folder),cmd=='compare')
    else:raise ValueError(cmd)
