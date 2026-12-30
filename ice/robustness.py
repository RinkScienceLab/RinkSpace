"""Summarize paired stress refits on identical shot, support and time definitions."""
from pathlib import Path
import numpy as np
from .stress import CASES
from .kinematics import (Program,roll_angle,ang,az,delta_deg,planar_path,summarize,UP,
                         smooth,TAU,derivative,tilt_pitch)
from .skeleton import axis,unit,norm,mass_weights
from .refine import fitting
from .util import write_json,probe
from .export import table,descriptors,masked
from .technique import jumps

class Trace:
    def __init__(self,p,tag):
        v=fitting(tag)
        k=p.K
        assert np.array_equal(v.ids,p.C.ids)
        self.root=k.pack(v.root.astype(float))
        self.xyz=x=k.pack(v.xyz.astype(float))
        self.heading=unit(k.pack(v.F.astype(float)))
        self.rails=k.pack(v.rails.astype(float))
        self.pitch=tilt_pitch(self.heading)
        self.up=k.pack(v.U.astype(float))
        self.roll=roll_angle(self.heading,self.up)
        self.knee=ang(x[:,11:13]-x[:,13:15],x[:,13:15]-x[:,15:17])
        self.trunk=ang(x[:,5:7].mean(1)-x[:,11:13].mean(1),UP)
        self.xy,_,self.speed,self.dist=planar_path(self.root,p.hz,p.good,.096)
        phi=k.pack(v.angles.astype(float))
        z=.46*axis(x,5,6)+.54*axis(x,11,12)
        self.yaw=phi+np.unwrap(az(z)-phi)
        self.rps=derivative(smooth(self.yaw,p.hz*.073,p.good),p.hz,p.good)/TAU
        self.boot=.5*(self.rails[:,:,0]+self.rails[:,:,1])
        self.v=norm(derivative(smooth(self.boot,p.hz*.031,p.good),p.hz,p.good)[...,:2])
    def effect(self,r):
        return dict(centre_m=norm(self.root-r.root),vertical_m=abs(self.root[:,2]-r.root[:,2]),
              root_relative_m=norm(self.xyz-self.root[:,None]-r.xyz+r.root[:,None]).mean(1),
              speed_mps=np.abs(self.speed-r.speed),trunk_deg=np.abs(self.trunk-r.trunk),
              rpm=np.abs(self.rps-r.rps)*60,
              rail_m=norm(self.rails-r.rails).mean(2),blade_speed_mps=np.abs(self.v-r.v),
              knee_deg=np.abs(self.knee-r.knee),forward_deg=ang(self.heading,r.heading),
              pitch_deg=abs(self.pitch-r.pitch),roll_deg=abs(delta_deg(self.roll,r.roll)))
    def metrics(self,p,case):
        events=[]
        for e in p.M.info['flights']+p.M.info['spins']:
            a,b=p.um(e['start']),p.um(e['end'])
            if b<=a:continue
            j=np.arange(a,b+1)
            row=dict(case=case,code=e['code'],start_frame=int(e['start']),end_frame=int(e['end']),
                turns=(self.yaw[b]-self.yaw[a])/TAU,avg_rpm=abs(self.yaw[b]-self.yaw[a])*60*p.hz/((b-a)*TAU))
            if 'type' in e:
                z=self.root[j,2]
                row.update(rise_m=z.max()-z[0],above_chord_m=np.max(z-np.linspace(z[0],z[-1],len(z))),
                   displacement_m=norm(self.root[b,:2]-self.root[a,:2]))
                # Fit a quadratic with both endpoints fixed. The effective
                # curvature is a within-model diagnostic, never a gravity test.
                t=np.arange(len(j))/p.hz
                g=.5*t*(t[-1]-t)
                row['fitted_vertical_curvature_mps2']=float(g@(z-np.linspace(z[0],z[-1],len(z)))/max(1.e-8,g@g))
            else:row['peak_rpm']=smooth(np.abs(self.rps[j]),.067*p.hz).max()*60
            events.append(row)
        return events

def summary(p,values):
    covered=p.good&(p.K.count>0)
    result={}
    for key,x in values.items():
        m=covered if x.ndim==1 else np.broadcast_to(covered[:,None],x.shape)
        if x.ndim==2 and key!='knee_deg':m=m&p.touch
        result[key]=summarize(x[m])
    return result
def timing_and_mass(p):
    x=p.xyz
    pts=[('base',p.root),('pelvis_only',p.hip),('hip_shoulder_midpoint',.5*p.hip+.5*p.chest)]
    for q in (.90,1.10):
        weights=mass_weights()
        weights[13:17]*=q;weights/=weights.sum()
        pts.append(('distal_leg_x'+str(q),np.einsum('nki,k->ni',x[:,:17],weights)))
    scans=[]
    for name,R in pts:
        _,_,v,dist=planar_path(R,p.hz,p.good,.096)
        flights=[]
        for row in p.M.info['flights']:
            a,b=p.um(row['start']),p.um(row['end'])
            if b<=a:continue
            flights.append(dict(code=row['code'],rise_m=float(np.max(R[a:b+1,2])-R[a,2])))
        scans.append(dict(proxy=name,path_m=dist[-1],peak_mps=np.max(v),flights=flights))
    return scans

def study(folder='results',subset=None):
    out=Path(folder)
    p=Program()
    cases=list(subset) if subset else list(CASES)
    if 'control' not in cases:cases.insert(0,'control')
    if len(cases)!=len(set(cases)) or not set(cases)<=set(CASES):raise ValueError('Use a list of distinct known perturbations')
    reference=Trace(p,'sensitivity_control')
    frozen=Trace(p,'solution')
    records={};rows=[];all_changes=[]
    pitch=[];roll=[];states=[]
    observed=np.flatnonzero(p.good&(p.K.count>0))
    near=[x['approach'] for x in jumps(p)]
    for name in ['published']+cases:
        x=frozen if name=='published' else reference if name=='control' else Trace(p,name if name=='no_steel' else 'sensitivity_'+name)
        change=x.effect(reference)
        if name!='published':
            from .landmarks import sample
            states.append(sample(x,observed))
        result=dict(path_m=x.dist[-1],peak_mps=np.max(x.speed),peak_frame=p.original(int(x.speed.argmax())),effects=summary(p,change))
        records[name]=result
        events=x.metrics(p,name)
        for ev,ob in zip(events,near):
            if not ob['foot']:continue
            i='LR'.index(ob['foot'])
            t=p.um(ev['start_frame'])
            j=np.arange(max(0,t-round(p.hz*.43)),max(0,t-round(p.hz*.09)))
            ids=j[p.touch[j,i]&(abs(x.pitch[j,i])<15)]
            if len(ids):
                ev['approach_side']=ob['foot']
                ev['approach_roll_deg']=np.median(x.roll[ids,i])
        rows.extend(events)
        if name not in ('published','control'):all_changes.append(change)
        pitch.append(x.pitch);roll.append(x.roll)
        print(name,'path',round(x.dist[-1],3),'shift',round(result['effects']['centre_m']['median'],4),
              'roll',round(result['effects']['roll_deg'].get('p90',0.),2))
    if not all_changes:return
    worst={k:np.max([c[k]for c in all_changes],0) for k in all_changes[0]}
    columns=dict(u=p.k,motion_s=p.time,primary_f=np.where(p.frames<0,'',p.frames.astype('U12')),flags=p.flags_acq)
    for key,x in worst.items():
        if x.ndim==1:columns['max_'+key]=masked(x,p.good)
        else:
            for i,c in enumerate('LR'):columns[c+'_max_'+key]=masked(x[:,i],p.good)
    # Limit sign consistency to measurements where the published code chooses an edge.
    rolls=np.stack(roll)
    angles=np.sign(p.roll)[None]*rolls
    sample=p.good[:,None]&(p.K.count>0)[:,None]&p.touch&np.isin(p.edge,[1,2])
    same=(angles>0).all(0)
    resolved=(angles>=7.).all(0)&(np.max(abs(np.stack(pitch)),0)<11.)
    for i,c in enumerate('LR'):
        for title,val in [('min_fitted_roll_deg',np.min(rolls,0)),('max_fitted_roll_deg',np.max(rolls,0)),('always_same_sign',same),
                         ('always_at_least_7deg',resolved)]:
            mask=sample[:,i] if title.startswith('always') else p.good&p.touch[:,i]
            columns[c+'_'+title]=masked(val[:,i],mask)
    table(out/'sensitivity.csv',columns)
    descriptors(out,rows,'event_sensitivity')
    np.savez_compressed('work/sensitivity.npz',**worst,ids=p.k,aligned=sample&same,robust=sample&resolved,sample=sample)
    by_view={}
    for label in np.unique(p.C.label):
        cond=p.good&(p.K.count>0)&(p.C.label[p.ic]==label)
        if cond.any():by_view[str(label)]={k:summarize(x[cond]) for k,x in worst.items() if x.ndim==1}
    all_paths=[records[k]['path_m'] for k in cases]
    event_range={}
    for name in dict.fromkeys(r['code'] for r in rows):
        group=[r for r in rows if r['code']==name]
        measurements={}
        for v in ['turns','rise_m','above_chord_m','displacement_m','approach_roll_deg','avg_rpm','peak_rpm']:
            seq=[r[v] for r in group if v in r]
            if seq:measurements[v]=[min(seq),max(seq)]
        event_range[name]=measurements
    info=dict(sha256=probe()['sha256'],reference='control',cases={k:CASES[k]for k in cases},
       definition='Same initialization, support and timing. Metrics relative to a matched continuation. Values are stress-test deltas, not confidence bounds or measurement precision.',
       observations='Excludes uncovered instants. For leg metrics other than knee, summarizes only the original contact states.',
       path_scenario_range_m=[min(all_paths),max(all_paths)],event_range=event_range,
       variability=summary(p,worst),variability_by_camera=by_view,records=records,
       classified_inside_outside=int(sample.sum()),same_sign_samples=int((sample&same).sum()),
       consistently_beyond_threshold_samples=int((sample&resolved).sum()),proxy_definitions=timing_and_mass(p))
    write_json('work/stress.json',info)
    write_json(out/'validation/stress.json',info)
    if 'control' in cases:
        from .landmarks import store,analyse
        store(out,observed,cases,states)
        analyse(out)
    print('classified',sample.sum(),'stable sign',np.sum(sample&same),'clear',np.sum(sample&resolved))
    return info

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--folder',default='results');ap.add_argument('--subset',nargs='+')
    study(**vars(ap.parse_args()))
