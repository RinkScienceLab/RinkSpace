"""Shared vertical correction for the rocker, tilted boots and body markers.
Keep the uncorrected estimates and the magnitude of the correction for audit.
"""
from pathlib import Path
import sys,numpy as np
from .refine import fitting
from .hands import reproject
from .skeleton import *
from .cameras import read,summarize
from .timeline import load
from .events import read_motion
from .clocking import Clock
from .util import write_json
def ground_shift(steel,expect,other):
    """Settle an expected contact only to the first surface touching the ice."""
    bottom=np.minimum(steel,other)
    return np.where((bottom<0)|(expect&(steel<.005)),-bottom,0.)

def solve(tag='fit9',hands='hands',output='solution'):
    from .body import read_body
    from .binding import load_project_binding,stamp_npz_provenance,verify_npz_provenance
    binding=load_project_binding('.',require=False,entry_point='ice.finalize.solve')
    C=read();T=load();M=read_motion();clk=Clock(C,T)
    B=read_body() if Path('work/body.npz').is_file() else None
    V=fitting(tag,verify=True)
    if binding is not None:
        verify_npz_provenance(f'work/{hands}.npz',binding=binding,expected_camera_digest=C.camera_digest,entry_point='ice.finalize.solve')
    s=float(V.scale)
    src_gear=B if B is not None else V
    gkw=gear_kwargs(src_gear)
    bs_arg=boot_sections_arg(src_gear)
    gs=float(getattr(src_gear,'gear_scale',s))
    fields=dict(np.load(f'work/{tag}.npz'))
    w=dict(np.load(f'work/{hands}.npz'))
    dots,_,profile=foot_shape(V.xyz[:,15:17],V.F,V.U,s,**gkw)
    low=profile[...,2].min((1,2))
    expect=(M.flight==0)&(V.knee.min(1)<.5)&C.valid
    if M.info.get('boot_slide'):
        from .posture import sliding_boots
        expect &= ~sliding_boots(C.ids,M.info).any(1)
    from .posture import seated,hand_support
    if M.info.get('seated') or M.info.get('hand_support'):
        other=seated(C.ids,M.info)|hand_support(C.ids,M.info).any(1)
        expect &= ~np.isin(clk.take,clk.take[other])
    other=low
    if M.info.get('segment_clearance'):
        shell=boot_clearance(profile[:,:,2],V.F,V.U,s,boot_sections=bs_arg)
        other=np.minimum.reduce([shell.min(1),dots[...,2].min((1,2)),V.xyz[:,:17,2].min(1),
                                 V.xyz[:,23:25,2].min(1),w['xyz'][...,2].min((1,2))])
        other=np.where(C.valid,other,low)
    adjust=ground_shift(low,expect,other)[clk.match]
    dz=adjust[:,None]*UP
    X=V.xyz.astype('d')+dz[:,None]
    dots,steel,profile=foot_shape(X[:,15:17],V.F,V.U,s,**gkw)
    X[:,17:23]=dots.reshape(len(C.ids),6,3)
    xyz=w['xyz'].astype(float)+dz[:,None,None]
    for x in (X,xyz):
        if not np.isfinite(x).all():raise ValueError('Invalid fitted coordinates')
    fields.update(xyz=X,root=mass(X),height=profile[...,2].min(2),rails=steel,rocker=profile,
                  points=reproject(C,V,X,clock=clk),blade_uv=reproject(C,V,steel,clock=clk),
                  boot_uv=reproject(C,V,X[:,15:17]+(.024*V.F-.037*V.U)*gs,clock=clk),ground_dz=adjust)
    fields.update(stamp_npz_provenance(binding,camera_digest=C.camera_digest,step_name=f'ice.finalize:{output}'))
    w.update(xyz=xyz,uv=reproject(C,V,xyz,clock=clk),
             **stamp_npz_provenance(binding,camera_digest=C.camera_digest,step_name='ice.finalize:fingers'))
    for key in ['xyz','root','height','rails','F','U','rocker']:
        assert np.max(np.abs(fields[key][clk.match]-fields[key]))<2.e-5,key
    np.savez(f'work/{output}.npz',**fields)
    np.savez('work/fingers.npz',**w)
    ok=C.valid&~C.dissolve
    out=dict(before_min_m=float(low[ok].min()),common_shift_mm=summarize(abs(adjust[ok])*1000),
        max_absolute_shift_mm=abs(adjust[ok]).max()*1000,
        after_min_m=fields['height'][ok].min(),fitted_against_floor=int(expect.sum()))
    if M.info.get('segment_clearance'):
        extra=adjust-ground_shift(low,expect,low)[clk.match]
        out.update(other_surface_limited=int(((extra>1.e-6)&ok).sum()),
                   extra_shift_max_mm=float(extra[ok].max()*1000),
                   raw_envelope_min_m=float(other[ok].min()),
                   corrected_envelope_min_m=float((other+adjust)[ok].min()))
    write_json('work/ground.json',out)
    print(out)
if __name__=='__main__':solve(*sys.argv[1:4])
