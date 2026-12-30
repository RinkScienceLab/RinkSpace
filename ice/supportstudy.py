"""Decision sensitivity of support and footwork at FIXED geometry and event timing.

The 3D model already embodies support priors. These trials only vary the last
likelihood/decoder and rerun the kinematic rules. A foot above the 14 mm gate
cannot regain contact in this experiment. No new information about blade load.
"""
from copy import copy
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from .contact import classify
from .kinematics import Program
from .steps import analyze,STEP_NAMES
from .export import table
from .util import write_json,probe
# score bias L, R and transition cost multiplier
TRIALS=dict(strict=(-.60,-.60,1.),lenient=(.60,.60,1.),very_strict=(-1.05,-1.05,1.),
            very_lenient=(1.05,1.05,1.),shorter=(0.,0.,.55),longer=(0.,0.,1.7),
            favour_L=(.45,-.45,1.),favour_R=(-.45,.45,1.))
def decode(p,rule=(0.,0.,1.),review=True):
    v=copy(p.V)
    q,c=classify(v.touch_score+np.array(rule[:2]),v.knee,p.C,p.K,p.M,rule[2],review)
    v.contact=q.astype(p.V.contact.dtype)
    v.touch_conf=c
    t=copy(p)
    t.V=v
    if not review:
        # The counterfactual decoder can return blade contact at the edge
        # of a cartwheel or slide. Do not reapply the excluded support labels
        # when deriving the trial's kinematics. Keep production data intact.
        t.M=copy(p.M)
        t.M.info={k:x for k,x in p.M.info.items() if k not in ('hand_support','seated')}
    t.step=p.step.copy();t.phase=p.phase.copy()
    t.boots()
    return t
def match(base,test,tolerance):
    """One-to-one minimum time separation after maximum cardinality."""
    x=np.full(len(base),-1,int)
    for typ in STEP_NAMES:
        for foot in ('L','R',''):
            a,b=([i for i,row in enumerate(items) if row['type']==typ and row['side']==foot]
                 for items in (base,test))
            if not a or not b:continue
            cost=abs(np.subtract.outer([base[i]['u']for i in a],[test[i]['u']for i in b]))
            high=(max(cost.shape)+1)*(tolerance+1)
            ia,ib=linear_sum_assignment(np.where(cost<=tolerance,cost,high))
            for i,j in zip(ia,ib):
                if cost[i,j]<=tolerance:x[a[i]]=b[j]
    return x
def bits(pair):
    return (pair[:,0].astype(int)+2*pair[:,1].astype(int))
def main():
    p=Program()
    orig=decode(p)
    assert np.array_equal(orig.V.contact>.5,p.V.contact>.5)
    assert np.max(abs(orig.V.touch_conf-p.V.touch_conf))<1.e-5
    assert np.array_equal(orig.touch,p.touch) and np.array_equal(orig.edge,p.edge)
    base=analyze(p)['candidates']
    n=len(TRIALS)
    reviewed=np.array([x['in_review_window'] for x in base],bool)
    trial_support=[];trial_raw=[];shifts=[];summaries={}
    valid=p.good&(p.K.count>0)
    ref_decode=p.K.pack(p.V.contact)>.5
    tol=int(np.floor(.16*p.hz+1.e-8))
    def run(t):
        events=analyze(t)['candidates']
        idx=match(base,events,tol)
        shift=np.array([events[j]['u']-r['u'] if j>=0 else np.nan for j,r in zip(idx,base)],float)
        pair=t.K.pack(t.V.contact)>.5
        info=dict(candidates=len(events),in_window=sum(bool(x['in_review_window']) for x in events),
                  matches=int((idx>=0).sum()),matches_in_base_window=int((reviewed&(idx>=0)).sum()),
                  raw_pair_changed=int((np.any(ref_decode!=pair,1)&valid).sum()),
                  accepted_pair_changed=int((np.any(p.touch!=t.touch,1)&valid).sum()))
        return t.touch,pair,shift,info
    for tag,params in TRIALS.items():
        mask,raw,d,info=run(decode(p,params))
        trial_support.append(mask);trial_raw.append(raw);shifts.append(d);summaries[tag]=info
    support=np.stack(trial_support)
    raw=np.stack(trial_raw)
    shifts=np.stack(shifts)
    def agree(array,ref):return np.all(array==ref,2).sum(0)
    votes=agree(support,p.touch);raw_votes=agree(raw,ref_decode)
    rows=dict(u=p.k,f=p.frames,observed=valid,reviewed_side=p.K.labels(p.M.support,-1),base_decoded=bits(ref_decode),
              base_contact=bits(p.touch),decoded_equal=raw_votes,contact_equal=votes,
              L_contact_count=support[:,:,0].sum(0),R_contact_count=support[:,:,1].sum(0))
    for tag,runx in zip(TRIALS,support):rows[tag]=bits(runx)
    root=Path('results')
    table(root/'support_sensitivity.csv',rows)
    stable=np.isfinite(shifts).sum(0)
    rows={key:[x[key] for x in base] for key in ('id','type','side','u','focus_frame','in_review_window')}
    rows.update(match_count=stable,all_matched=stable==n,max_shift_s=np.where(stable,
                np.nan_to_num(abs(shifts)).max(0)/p.hz,np.nan))
    for tag,delta in zip(TRIALS,shifts):rows[tag+'_shift_u']=delta
    table(root/'step_sensitivity.csv',rows)
    def tally(mask):
        return dict(candidates=int(mask.sum()),all_matched=int(((stable==n)&mask).sum()),
                    at_least_half=int(((stable>=n/2)&mask).sum()),
                    match_histogram=np.bincount(stable[mask],minlength=n+1))
    out=dict(source=probe()['sha256'],fixed_geometry_and_timing=True,identical_baseline_decoding=True,
             classification_only=True,params_L_R_transition=TRIALS,tolerance_u=tol,threshold_s=.16,
             count=n,summary=summaries,observed_instants=int(valid.sum()),
             decoded_all_equal=int(((raw_votes==n)&valid).sum()),accepted_all_equal=int(((votes==n)&valid).sum()),
             all_events=tally(np.ones(len(base),bool)),window=tally(reviewed),
             breakdown={k:tally(np.array([r['type']==k for r in base],bool)) for k in STEP_NAMES},
             matched={b['id']:int(x) for b,x in zip(base,stable)})
    if np.any(p.M.support>=0):
        out['separate_no_review_gate']=run(decode(p,review=False))[3]
    write_json(root/'validation/support_sensitivity.json',out)
    print(out['all_events'],out['window'],out['decoded_all_equal'],out['accepted_all_equal'])
if __name__=='__main__':main()
