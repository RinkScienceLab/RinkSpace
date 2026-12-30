"""Paired local sensitivity refits of the already frozen reconstruction.

Each run has the same starting point, contact labels and optimizer budget.
A matched continuation controls for the motion induced by extra iterations.
These are stress tests of plausible modelling changes, not confidence intervals.
"""
from pathlib import Path
import gc,sys,numpy as np
from .util import write_json,probe

CASES={
 'control':'Same objective, continuation from the frozen initialization',
 'no_steel':'Remove the direct endpoint reprojection term',
 'tilt_plus':'Camera down-tilt +1/focal_length radian in each view',
 'tilt_minus':'Camera down-tilt -1/focal_length radian in each view',
 'shoe_plus':'Ankle-to-steel height +8 mm and rail length +12 mm',
 'shoe_minus':'Ankle-to-steel height -8 mm and rail length -12 mm',
 'ankle_relaxed':'Double the lateral tibia/boot alignment scale',
 'ankle_stiff':'Halve the lateral tibia/boot alignment scale',
 'free_z':'Remove the vertical gravity target and use loose vertical smoothness in flight',
 'no_grasp':'Drop reviewed wrist-to-limb and wrist-to-skate relations',
 'shorter':'Segment length targets -1.5 percent',
 'longer':'Segment length targets +1.5 percent',
 'focal_plus':'Focal lengths +0.5 percent',
 'focal_minus':'Focal lengths -0.5 percent',
 'no_outline':'Remove direct silhouette term',
}
def variant(case):
    import torch
    from .fit import Problem
    from .ptz import basis
    q=Problem('cuda' if torch.cuda.is_available() else 'cpu','fit9',case!='no_outline','ev8')
    direction=-1 if case.endswith('minus') else 1
    if case=='no_steel':q.view.E['bladeq'].zero_()
    elif case.startswith('tilt'):
        cm=q.C.cam.copy();cm[:,1]+=direction*np.exp(-cm[:,3])
        q.view.R=q.tensor(basis(cm))
    elif case.startswith('focal'):
        q.view.f=q.view.f*(1+.005*direction)
    elif case.startswith('shoe'):
        q.rig.ankle_up+=direction*.008/q.s
        q.rig.rc=q.rig.rc*(1+direction*.012/(.237*q.s))
    elif case=='ankle_relaxed':q.ankle_lateral_sigma*=2.
    elif case=='ankle_stiff':q.ankle_lateral_sigma*=.50
    elif case=='free_z':
        q.gravity.zero_()
        q.air_vertical_sigma=.017
    elif case=='no_grasp':q.relations.clear()
    elif case in ('shorter','longer'):
        q.rig.dist=q.rig.dist*(.985 if case=='shorter' else 1.015)
    elif case not in ('control','no_outline'):raise ValueError(case)
    return q

def evaluate(cases=CASES,overwrite=False):
    import torch
    torch.set_num_threads(6)
    for name in cases:
        if name not in CASES:raise ValueError(name)
        tag='sensitivity_'+name if name!='no_steel' else name
        path=Path('work',tag+'.npz')
        if not overwrite and path.exists():continue
        print('Sensitivity',name,CASES[name],flush=True)
        p=variant(name)
        p.train(tag,0,(0,160,221),24)
        del p
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    write_json('work/sensitivity_plan.json',dict(source=probe()['sha256'],cases=CASES,
        optimizer=dict(init='fit9',image='ev8',adam=0,lbfgs=[0,160,221],block=24)))

if __name__=='__main__':
    requested=[a for a in sys.argv[1:] if not a.startswith('--')]
    evaluate(requested or CASES,'--redo' in sys.argv)
