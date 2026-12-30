"""Optional point-trajectory exports for biomechanics packages.

Rows span the reviewed display interval on the acquisition clock.
The companion markers.json identifies every illustrative row.
"""
from pathlib import Path
import numpy as np
from .skeleton import NAMES

FINGER=['wrist']+[name+str(i) for name in ('thumb','index','middle','ring','little') for i in range(1,5)]
def point_set(p):
    labels=['centre','hip_centre','shoulder_mid']+NAMES[:]
    points=[p.root[:,None],p.hip[:,None],p.chest[:,None],p.xyz]
    hands=p.hand_xyz
    for side,c in enumerate('LR'):
        labels.extend([c+'_'+name for j,name in enumerate(FINGER) if j not in (0,9)])
        points.append(hands[:,side,[j for j in range(21) if j not in (0,9)]])
        labels.extend([c+'_'+name for name in ('tail','rear_rocker','mid_rail','fore_rocker','pick')])
        points.append(p.pivot[:,side])
    xyz=np.concatenate(points,axis=1)
    use=np.flatnonzero(p.good)
    start,end=use[0],use[-1]+1
    window=getattr(p,'display_window',None)
    if window:
        start,last=window['u']
        end=last+1
        mask=p.visible[start:end]
    else:
        mask=p.good[start:end]&(p.K.count[start:end]>0)
    if window and not mask.all():
        raise ValueError('Missing pose in display window')
    xyz=xyz[start:end].copy()
    xyz[~mask]=np.nan
    assert len(labels)==len(set(labels))==xyz.shape[1]
    return int(start),labels,xyz

def trc(path,rate,labels,xyz):
    """Times in seconds since the first row. Coordinates in metres."""
    n,k,_=xyz.shape
    with open(path,'w',encoding='ascii',newline='') as stream:
        def line(x):stream.write('\t'.join(map(str,x))+'\r\n')
        line(['PathFileType',4,'(X/Y/Z)',Path(path).name])
        line(['DataRate','CameraRate','NumFrames','NumMarkers','Units','OrigDataRate','OrigDataStartFrame','OrigNumFrames'])
        line([rate,rate,n,k,'m',rate,1,n])
        line(['Frame#','Time']+[s for name in labels for s in (name,'','')])
        line(['','']+[axis+str(i+1) for i in range(k) for axis in 'XYZ'])
        line([])
        for i,row in enumerate(xyz):
            values=[f'{x:.6f}' for x in row.flat] if np.isfinite(row).all() else ['']*(k*3)
            line([i+1,f'{i/rate:.8f}',*values])

def c3d(path,rate,labels,xyz):
    import ezc3d
    n,k,_=xyz.shape
    c=ezc3d.c3d()
    c['parameters']['POINT']['RATE']['value']=[float(rate)]
    c['parameters']['POINT']['LABELS']['value']=labels
    c['parameters']['POINT']['UNITS']['value']=['mm']
    c['parameters']['POINT']['DESCRIPTIONS']['value']=['Video estimate']*k
    # ezc3d serializes NaN XYZ as a point with negative residual. No other
    # residual/camera codes are used, since there were no optical markers.
    points=np.ones((4,k,n))
    points[:3]=xyz.transpose(2,1,0)*1000
    c['data']['points']=points
    c.write(str(path))
    check=ezc3d.c3d(str(path))
    assert check['parameters']['POINT']['LABELS']['value']==labels
    assert abs(check['parameters']['POINT']['RATE']['value'][0]-rate)<.001
    back=check['data']['points'][:3].transpose(2,1,0)*.001
    assert np.array_equal(np.isfinite(back),np.isfinite(xyz))
    return float(np.nanmax(np.abs(back-xyz)))

def exchange(p,folder,include_c3d=True):
    start,labels,xyz=point_set(p)
    trc(folder/'motion.trc',p.hz,labels,xyz)
    report=dict(first_u=start,last_u=start+len(xyz)-1,rows=len(xyz),missing_rows=np.flatnonzero(~np.isfinite(xyz).all((1,2)))+1,
                display_window=p.display_window,
                non_metric_rows=np.flatnonzero(~p.good[start:start+len(xyz)])+1,
                closeup_rows=np.flatnonzero(p.continued[start:start+len(xyz)])+1,
                scope='Rows are 1-based. Exclude non_metric_rows for research.',
                markers=labels,rate_hz=p.hz,trc_units='m',frame_number_origin=1,world_axes='X along long side, Y away, Z up')
    if include_c3d:
        report['c3d_round_trip_max_m']=c3d(folder/'motion.c3d',p.hz,labels,xyz)
        report['c3d_units']='mm'
    return report
