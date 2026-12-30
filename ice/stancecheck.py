"""Reference-only sample selection for knee extension diagnostics."""
import numpy as np

from .skeleton import unit, dot


def bend(x):
    a = unit(x[:, 11:13]-x[:, 13:15])
    b = unit(x[:, 13:15]-x[:, 15:17])
    return np.rad2deg(np.arccos(np.clip(dot(a,b),-1.,1.)))


def samples(d):
    """Classify camera angle and support once, using the reference only."""
    v = d['source_to_view'][d['primary_source'].clip(min=0)]
    seen = d['capture_ok'] & (d['camera_count'] == 1) & np.isin(d['phase'],[1,5])
    seen &= d['trunk_tilt'] < 20.
    q = d['image_weight'][v,11:17].reshape(-1,3,2).min(1)
    use = seen[:,None] & d['contact'] & (q > .55)
    ray = unit(d['body'][:,15:17]-d['camera_centre'][v,None])
    along = abs(dot(ray,d['forward']))
    limb = unit(d['body'][:,11:13]-d['body'][:,15:17])
    obs = bend(d['image_observation'][v])
    reproj = bend(d['body_uv'][v])
    return dict(side=use & (obs < 7.) & (along < .65) & (abs(dot(limb,ray)) < .32),
                end_on=use & (obs < 6.) & (reproj < 6.) & (along >= .65),
                all_straight=use & (obs < 7.), deep=use & (obs > 45.))


def extension(d, masks):
    flex = bend(d['body'])
    out = {}
    for key, m in masks.items():
        y = flex[m]
        if not len(y):
            out[key] = dict(n=0, above20=0, degrees_p25_p50_p75=None)
            continue
        if not np.isfinite(y).all():
            raise ValueError('Missing reference samples '+key)
        out[key] = dict(n=int(len(y)), above20=int((y>20).sum()),
                        degrees_p25_p50_p75=np.percentile(y,[25,50,75]).tolist())
    return out
