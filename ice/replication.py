"""Frame-level reproducibility diagnostics. Raw alternate poses are subsampled
only in time to their observed exposure range. The alert criteria are review
aids, deliberately separate from the pre-existing measurement screens."""
from pathlib import Path
import json
import numpy as np
from .export import table
from .cameras import summarize
from .util import write_json

TRIALS=['rerun','jump720','spin720']
def norm(v):return np.linalg.norm(v,axis=-1)
def report(root=Path('results')):
    arch=root/'variants.npz'
    if not arch.is_file():return
    with np.load(arch,allow_pickle=False)as z:V=dict(z)
    with np.load(root/'pose.npz',allow_pickle=False)as z:A=dict(z)
    m=json.loads((root/'summary.json').read_text('utf8'))
    assert str(V['sha256'])==m['source']['sha256']
    shape=(len(A['time']),)
    outputs={};records={}
    for name in TRIALS:
        b={k[len(name)+1:]:v for k,v in V.items()if k.startswith(name+'_')}
        u=b['u']
        assert np.all(np.diff(u)>0) and np.all(A['capture_ok'][u]) and np.all(A['camera_count'][u]>0)
        if name=='rerun':assert str(b['sha256'])==str(V['sha256'])
        sample=A['primary_source'][u]
        shift=b['centre']-A['centre'][u]
        jnt=b['body']-A['body'][u]
        blade=norm(b['blade']-A['blade'][u])
        axes=np.degrees(np.arctan2(norm(np.cross(b['forward'],A['forward'][u])),
                    np.sum(b['forward']*A['forward'][u],2)))
        angles=abs((b['roll']-A['roll'][u]+180.)%360.-180.)
        common=b['contact']&A['contact'][u]
        tilt=np.where(common,angles,np.nan)
        knee=abs(b['knee']-A['knee'][u])
        change=A['support'][u]!=b['support']
        center=norm(shift)
        state=(np.isin(A['edge'][u],[1,2]))&(A['edge'][u]!=b['edge'])
        values=dict(centre_m=center,relative_mean_m=norm(jnt-shift[:,None]).mean(1),
             speed_mps=abs(b['speed']-A['speed'][u]),torso_rpm=60*abs(b['rps']-A['rps'][u]),
             L_knee_deg=knee[:,0],R_knee_deg=knee[:,1],
             L_blade_axis_deg=axes[:,0],R_blade_axis_deg=axes[:,1],
             L_contact_roll_deg=tilt[:,0],R_contact_roll_deg=tilt[:,1],
             max_blade_endpoint_m=blade.max((1,2)))
        flag=(center>.1)|(knee.max(1)>25)|(values['speed_mps']>.5)
        risk=((axes>45)|(tilt>15))&common
        records[name]=dict(sha256=str(b['sha256']),count=len(u),first_f=int(sample[0]),last_f=int(sample[-1]),
            support_changed=int(np.sum(change)),edge_changes_from_classified=int(state.sum()),
            review_body=int(flag.sum()),review_common_foot=int(risk.sum()),
            **{k:summarize(v) for k,v in values.items()})
        records[name]['peaks']={k:dict(value=float(np.nanmax(v)),f=int(sample[np.nanargmax(v)]))for k,v in values.items() if np.isfinite(v).any()}
        records[name]['peak_centre_knee_deg']=dict(base=A['knee'][u[center.argmax()]],other=b['knee'][center.argmax()])
        valid=np.zeros(shape,bool);valid[u]=True
        detail=dict(**values,body_alert=flag,L_foot_alert=risk[:,0],R_foot_alert=risk[:,1],
            support_change=change,L_state_change=state[:,0],R_state_change=state[:,1])
        exports=dict(case=[name]*len(u),u=u,primary_f=sample,**detail)
        for k,v in exports.items():outputs.setdefault(k,[]).append(v)
        print(name,len(u),'max',records[name]['peaks']['centre_m'],'body alerts',int(flag.sum()),'support changed',change.sum())
    table(root/'replication.csv',{k:np.concatenate(v)for k,v in outputs.items()})
    out=dict(sha256=m['source']['sha256'],cases=records,
        schema='Each <case>_u in variants.npz indexes the original pose.npz time axis. Other <case>_<field> arrays use the same units, data and axis conventions as field in schema.json. Each <case>_sha256 is the corresponding video digest. Missing exposure instants are omitted. In replication.csv, empty roll difference means no common contact.',
        alert_thresholds='Illustrative review triggers only. Body: centre disagreement >0.10 m, either knee >25 degrees or speed >0.50 m/s. Feet: both models infer contact and either blade direction differs by >45 degrees or roll differs by >15 degrees. No evaluation labels used to change the fitted state.',
        caution='These are differences between models of the same recording. They do not test accuracy. The two 720p trials are shorter re-encodings with sparse camera controls and no event review. These trials change several inputs at once.')
    write_json(root/'validation/replication.json',out)
if __name__=='__main__':report()
