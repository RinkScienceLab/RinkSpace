"""Event metrics from the smoothed body centre, articulated skates and exposure clock.
Keep visual timing, source graphics and inferred kinematics in different fields.
"""
import numpy as np
from scipy.ndimage import median_filter,maximum_filter1d
from scipy.signal import find_peaks
from .kinematics import *
from .recurrence import matches

def span(p,a,b,at=None):
    if at is None:at=(a+b)//2
    f=p.original(a);g=p.original(b);h=p.original(at)
    return dict(u0=int(a),u1=int(b),u=int(at),start_frame=f,end_frame=g,focus_frame=h,
                start_pts_s=float(p.T.pts[f]),end_pts_s=float(p.T.pts[g]),focus_pts_s=float(p.T.pts[h]),
                start_motion_s=float(p.time[a]),end_motion_s=float(p.time[b]),duration_s=float((b-a)/p.hz))
def samples(p,length):return max(1,round(p.hz*length))
def filtered_n(p,length):return max(1,round(p.hz*length))|1
def by_category(a):
    x=np.asarray(a)
    cut=np.r_[0,np.flatnonzero(x[1:]!=x[:-1])+1,len(x)]
    return [(i,j,x[i]) for i,j in zip(cut,cut[1:])]
def compress_short(z,period):
    # Discard a short interior island only if it is surrounded by the same class.
    z=z.copy()
    for a,b,i in by_category(z):
        if a>0 and b<len(z) and b-a<period and z[a-1]==z[b]:z[a:b]=z[a-1]
    return z
def approach(p,start,end,foot=None):
    a=max(0,start);b=min(len(p.time),end)
    if b<=a:return dict(foot=None,edge='n/a',angle_deg=None,direction=0,samples=0,agreement=0)
    sel=np.arange(a,b)
    if foot is None:
        strength=p.touch[sel].astype(float)
        strength*=np.stack([p.preference[sel],1.-p.preference[sel]],-1)*.50+.5
        foot=int(strength.sum(0).argmax())
    sub=sel[p.touch[sel,foot]]
    if not len(sub):return dict(foot=None,edge='n/a',angle_deg=None,direction=0,samples=0,agreement=0)
    state=p.edge[sub,foot]
    use=np.isin(state,[1,2,3])
    counts=np.bincount(state[use],minlength=8)
    best=int(counts.argmax())
    frac=counts[best]/len(sub)
    if counts[best]<min(samples(p,.08),len(sub)) or frac<.43:best=5
    along=p.along[sub,foot]
    direction=int(np.sign(np.median(along))) if np.median(abs(along))>.46 else 0
    incl=sub[abs(p.pitch[sub,foot])<15.]
    return dict(foot='LR'[foot],edge=EDGE[best],angle_deg=float(np.median(p.roll[incl,foot])) if len(incl) else None,
                direction=direction,samples=len(sub),agreement=float(frac),angle_sensitivity_deg=float(np.median(p.roll_delta[sub,foot])))
def contact_pose(p,u):
    s=p.support[u]
    j=0 if s==1 else (1 if s==2 else int(p.preference[u]<.5))
    # A second blade can already be on the ice in the same sample interval.
    # Keep the bilateral contact mode, and use the reviewed last/first skate
    # for boundary-specific quantities instead of a longer-term load proxy.
    reviewed=int(p.M.support[p.K.primary[u]])
    if s==3 and reviewed in (0,1):
        j=reviewed
    return dict(mode=SUPPORT[s],dominant='LR'[j] if s in (1,2,3) else None,knee_deg=p.knee[u,j],
                pitch_deg=p.pitch[u,j],roll_deg=p.roll[u,j],edge=EDGE[p.edge[u,j]],observation_index=p.conf[u,j])

def jumps(p):
    rows=[]
    for n,event in enumerate(p.M.info['flights']):
        a,b=p.um(event['start']),p.um(event['end'])
        if b<=a:continue
        j=np.flatnonzero(p.good[a:b+1])+a
        if not (len(j)>2 and j[0]==a and j[-1]==b):
            raise ValueError('Flight requires measured boundaries and an interior observation')
        h=p.root[j,2]
        dt=(b-a)/p.hz
        interval=float(event['uncertainty_samples'])/p.hz
        apex=int(j[np.argmax(h)])
        flight_height=h-(h[0]+(h[-1]-h[0])*(j-a)/(b-a))
        near=approach(p,a-samples(p,.43),a-samples(p,.09))
        after=approach(p,b+samples(p,.08),b+samples(p,.39))
        land=contact_pose(p,b)
        side=land['dominant']
        leg='LR'.index(side) if side in ('L','R') else 0
        t=np.arange(b,min(b+samples(p,.40)+1,len(p.time)))
        t=t[p.good[t]]
        flex=int(t[np.argmax(p.knee[t,leg])])
        spin=(p.yaw[b]-p.yaw[a])/TAU
        inner=j[1:-1] if len(j)>2 else j
        derived=np.gradient(p.yaw[j],j)*p.hz/TAU
        def median_speed(lo,hi):
            return float(np.median(p.speed[lo:hi][p.good[lo:hi]]))
        clock_bounds=[]
        e=event['uncertainty_samples']
        for off in [a-e,a,a+e]:
            for on in [b-e,b,b+e]:
                if 0<=off<on<len(p.k) and p.good[off] and p.good[on]:clock_bounds.append((p.yaw[on]-p.yaw[off])/TAU)
        hlow=.125*9.80665*max(.0,dt-2*interval)**2
        hhigh=.125*9.80665*(dt+2*interval)**2
        row=dict(**span(p,a,b,apex),category='jump' if event['type']=='rotational' else 'hop',
                 code=event['code'],label=event['name'],score_frame=event['score_frame'],
                 automatic_peak_frame=event['auto_peak'],auto_takeoff=event['auto_takeoff'],auto_landing=event['auto_landing'],
                 timing_reviewed=event['reviewed'],boundary_resolution_s=interval,elapsed_bracket_s=[max(0,dt-2*interval),dt+2*interval],
                 launch=contact_pose(p,a),landing=land,approach=near,exit=after,
                 takeoff_xyz=p.root[a],landing_xyz=p.root[b],
                 entry_speed_mps=median_speed(max(0,a-samples(p,.28)),a+1),
                 exit_speed_mps=median_speed(b,b+samples(p,.25)+1),
                 air_horizontal_m=norm(p.root[b,:2]-p.root[a,:2]),
                 air_path_3d_m=norm(np.diff(p.root[j],axis=0))[np.diff(j)==1].sum(),
                 air_horizontal_mean_mps=norm(p.root[b,:2]-p.root[a,:2])/dt,
                 center_apex_m=h.max(),center_rise_from_launch_m=h.max()-h[0],
                 rise_above_chord_m=flight_height.max(),time_to_apex_s=(apex-a)/p.hz,
                 ballistic_equal_height_m=.125*9.80665*dt*dt,
                 ballistic_timing_bracket_m=[hlow,hhigh],max_lower_blade_clearance_m=p.h[inner].min(1).max(),
                 rotation_turns=float(spin),rotation_bracket_turns=[min(clock_bounds),max(clock_bounds)],
                 rotation_clock_turns=(p.rotation_clock[b]-p.rotation_clock[a])/TAU,
                 shoulder_turns=(np.unwrap(az(p.shoulders[j]))[-1]-az(p.shoulders[a]))/TAU,
                 pelvis_turns=(np.unwrap(az(p.pelvis[j]))[-1]-az(p.pelvis[a]))/TAU,
                 air_average_rps=spin/dt,air_peak_abs_rps=float(np.max(abs(derived))),
                 max_landing_flexion_deg=p.knee[flex,leg],max_flexion_frame=p.original(flex),
                 flexion_change_deg=p.knee[flex,leg]-p.knee[b,leg],camera=p.C.label[p.ic[apex]],
                 local_position_sensitivity_m=float(p.root_delta[j].max()))
        if 'aerial_cycle' in event:row['aerial_cycle']=event['aerial_cycle']
        rows.append(row)
    return rows

# Short descriptive phases based on height, trunk inclination and hand–blade proximity.
POSTURE_NAMES=['直立或衔接','低位蹲转','躯干近水平','抓刀姿态','提刀过头','躯干侧倾','后仰','屈身过渡']
def spin_states(p,i):
    z=np.zeros(len(i),'i')
    flex=np.where(p.support[i]==1,p.knee[i,0],p.knee[i,1])
    pose=p.trunk[i]
    foot=p.rails[i].mean(2)
    high=foot[...,2].max(1)
    arm=p.xyz[i,23:25]
    sep=norm(arm[:,:,None]-foot[:,None]).min((1,2))
    fw=np.cross(p.pelvis[i],UP)
    hd=p.head[i]-p.hip[i]
    lateral=abs(dot(hd,p.pelvis[i]))
    back=dot(hd,fw)
    z[pose>40.]=7
    z[(lateral>.22)&(pose>25.)]=5
    z[(back<-.19)&(pose>20.)]=6
    z[pose>=64.]=2
    z[(flex>82.)&((p.hip[i,2]-.015)/p.s<.575)]=1
    z[(sep<.18)&(high>.47*p.s)]=3
    z[(high>p.head[i,2]+.05)&(sep<.18)&(high>1.16*p.s)]=4
    return compress_short(median_filter(z,filtered_n(p,.21),mode='nearest'),samples(p,.21))

def spins(p,diagnostics=None):
    if diagnostics is None:diagnostics=matches(p)
    records=[]
    for seq,e in enumerate(p.M.info['spins']):
        a,b=p.um(e['start']),p.um(e['end'])
        if b<=a:continue
        j=np.flatnonzero(p.good[a:b+1])+a
        if not (len(j) and j[0]==a and j[-1]==b):
            raise ValueError('Spin requires measured boundaries')
        dt=(b-a)/p.hz
        dturns=(p.yaw[b]-p.yaw[a])/TAU
        rps=smooth(abs(p.rps[j]),.067*p.hz)
        peak=int(j[rps.argmax()])
        modes=spin_states(p,j)
        subset=p.support[j]
        phases=[]
        for i,k,mode in by_category(modes):
            if k-i<samples(p,.12):continue
            l,r=j[i],j[k-1]
            phases.append(dict(**span(p,l,r),name=POSTURE_NAMES[mode],turns=(p.yaw[r]-p.yaw[l])/TAU))
        feet=[]
        for side in [0,1]:
            flag=p.support[a:b+1]==side+1
            for i,k in ranges(flag):
                if k-i<samples(p,.24):continue
                l,r=a+i,a+k-1
                feet.append(dict(**span(p,l,r),side='LR'[side],
                               turns=(p.yaw[r]-p.yaw[l])/TAU,
                               blade_turns=(p.heading[r,side]-p.heading[l,side])/360.))
        feet.sort(key=lambda x:x['u0'])
        foot=np.where(subset==1,0,np.where(subset==2,1,np.where(p.preference[j]>.5,0,1)))
        centre=p.boot[j,foot,:2]
        axis=smooth(centre,.21*p.hz)
        between=axis-axis.mean(0,keepdims=True)
        axis_r=norm(between)
        drift=norm(axis[-1]-axis[0])
        results=next(({k:v for k,v in row.items() if k!='records'} for row in diagnostics if row['code']==e['code']),{})
        record=dict(**span(p,a,b,peak),category='spin',code=e['code'],label=e['name'],score_frame=e['score_frame'],
                    turns=dturns,rotation_clock_turns=(p.rotation_clock[b]-p.rotation_clock[a])/TAU,
                    direction='CCW' if dturns>0 else 'CW',avg_rpm=60.*abs(dturns)/dt,peak_rpm=60.*rps.max(),
                    axis_center_xy_m=axis.mean(0),axis_end_to_end_m=drift,axis_radius_p90_m=np.percentile(axis_r,90),
                    axis_swept_m=norm(np.diff(axis,axis=0))[np.diff(j)==1].sum(),change_foot=len(set(u['side'] for u in feet))>1,
                    mean_trunk_deg=np.mean(p.trunk[j]),lowest_pelvis_m=np.min(p.hip[j,2]),
                    highest_skate_m=np.max(p.rails[j,...,2]),phases=phases,feet=feet,
                    recurrence=results)
        bridges=[x for x in getattr(p,'yaw_bridges',[]) if a<=x['u0']<=x['u1']<=b]
        if bridges:record['yaw_bridges']=bridges
        if 'head_passes' in e:record['head_passes']=e['head_passes']
        records.append(record)
    return records

def episode_summary(p):
    for j in jumps(p):
        print(j['code'],j['start_frame'],j['end_frame'],'time',j['duration_s'],'air_m',round(float(j['air_horizontal_m']),3),
              'dz',round(float(j['center_rise_from_launch_m']),3),'vert',round(float(j['rise_above_chord_m']),3),
              'rot',round(j['rotation_turns'],2),'rpm',round(j['air_average_rps']*60),'approach',j['approach'])
    for s in spins(p):
        print(s['code'],round(s['turns'],2),round(s['avg_rpm']),round(s['peak_rpm']),s['change_foot'],
              'drift',round(s['axis_end_to_end_m'],2),round(s['axis_radius_p90_m'],2),
              [(e['start_frame'],e['end_frame'],e['name'])for e in s['phases']])
if __name__=='__main__':episode_summary(Program())
