"""Independent multi-timescale motion checks on identical camera clocks.

No candidate positions or velocities select the fast-action reference set.
Only measured single-view frames inside a continuous shot are eligible.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .skeleton import dot, norm, unit
from .smoothness import coordinates, residual, episodes, windows


def read(folder):
    with np.load(folder/'results/pose.npz',allow_pickle=False) as d:
        return {k:d[k] for k in (
            'body','body_uv','blade','forward','up','primary_source','view_to_capture',
            'source_to_view','camera_count','camera_ok','capture_ok','camera_centre',
            'time','phase','contact','knee_ice','image_weight','image_observation','shot')}


def uninterrupted(ok, shot, width):
    if width < 1 or width > len(ok):
        raise ValueError('Invalid time window')
    w = np.lib.stride_tricks.sliding_window_view
    return w(ok,width).all(1) & (np.ptp(w(shot,width),axis=1) == 0)


def changes(d):
    def edge(y):
        return np.flatnonzero((y[1:] != y[:-1]).reshape(len(y)-1,-1).any(axis=1))+1
    return dict(phase=edge(d['phase']), knee=edge(d['knee_ice']), contact=edge(d['contact']))


def ranks(y):
    if not len(y):
        return None
    if not np.isfinite(y).all():
        raise ValueError('Non-finite samples in measured time window')
    return np.percentile(y,[50,95,99,100]).tolist()


def turnbacks(depth, valid, shot, hop, source, threshold=.20):
    """Both legs of a reversal must exceed threshold. Not a ground-truth error label."""
    usable = uninterrupted(valid,shot,2*hop+1)
    delta = depth[hop:]-depth[:-hop]
    left, right = delta[:-hop],delta[hop:]
    amp = np.minimum(abs(left),abs(right))
    u = usable[:,None] & (left*right < 0.) & (amp >= threshold)
    events = []
    for leg in range(2):
        idx = np.flatnonzero(u[:,leg])
        breaks = np.flatnonzero(np.diff(idx) > 1)+1
        for run in np.split(idx,breaks):
            if not len(run):
                continue
            a = run[np.argmax(amp[run,leg])]
            frames = [int(source[i]) for i in [a,a+hop,a+2*hop]]
            events.append(dict(side='LR'[leg], frames=frames, return_cm=float(100*amp[a,leg])))
    return sorted(events,key=lambda e:-e['return_cm'])


def compare(ref, trial):
    for key in ('time','primary_source','view_to_capture','source_to_view','shot',
                'camera_count','camera_ok','capture_ok'):
        if not np.array_equal(ref[key],trial[key]):
            raise ValueError('Unpaired clock: '+key)
    dt = np.diff(ref['time'])
    hz = float(1./np.median(dt))
    if not np.allclose(dt*hz,1.):
        raise ValueError('Irregular acquisition grid')
    src = ref['primary_source']
    v = ref['source_to_view'][src.clip(min=0)]
    ok = (src >= 0) & (v >= 0) & ref['capture_ok'] & ref['camera_ok'][v] & (ref['camera_count'] == 1)
    ok &= np.bincount(ref['view_to_capture'],minlength=len(src)) == 1
    shot = ref['shot'][v]
    masks = {}
    for key, old in changes(ref).items():
        # Include new transitions: a moved boundary cannot evade the check.
        indices = np.union1d(old,changes(trial)[key])
        markers = np.zeros(len(ok),dtype=bool)
        markers[indices] = True
        half = round(.10*hz)
        mask = np.convolve(markers.astype(int),np.ones(2*half+1,int),'same') > 0
        masks[key] = (len(indices),windows(ok,shot) & mask[2:-2])
    poses = dict(before=ref,after=trial)
    out = dict(hz=hz, boundary={}, times={}, fast={})
    for name,d in poses.items():
        stats = {}
        local,world = coordinates(d),coordinates(d,False)
        for kind,(count,mask) in masks.items():
            row = dict(transitions=count, centers=int(mask.sum()))
            for key in ('tip','ankle','knee','wrist','trunk'):
                error = residual(local[key])
                row[key] = dict(mm=ranks(error[mask]), episodes=episodes(error,mask,5.,round(.1*hz)))
            stats[kind] = row
        out['boundary'][name] = stats
        observed = d['body']
        hip = observed[:,11:13]
        ray = unit(hip-ref['camera_centre'][v,None])
        depth = dot(observed[:,15:17]-hip,ray)
        for ms in (100,200,300):
            h = round(ms*.001*hz)
            good = uninterrupted(ok,shot,h+1)
            result = dict(count=int(good.sum()), world_cm={}, local_cm={})
            for key in ('tip','ankle','knee','wrist','trunk'):
                for field,space in [('world_cm',world),('local_cm',local)]:
                    y = space[key]
                    result[field][key] = ranks(100*norm(y[h:]-y[:-h])[good])
            result['depth_reversals'] = turnbacks(depth,ok,shot,h,src)
            glide = ok & np.isin(ref['phase'],[1,5])
            result['glide_depth_reversals'] = turnbacks(depth,glide,shot,h,src)
            x = depth[h:]-depth[:-h]
            result['depth_cm'] = ranks(abs(x[good]*100))
            result['glide_depth_cm'] = ranks(abs(x[uninterrupted(glide,shot,h+1)]*100))
            # Also flag reversal of the hip-relative rink X component for
            # comparison with visually reported motion along the rink axis.
            result['x_reversals'] = turnbacks((observed[:,15:17]-hip)[:,:,0],ok,shot,h,src)
            out['times'].setdefault(str(ms),{})[name] = result

    # Large relative image chords, normalized by the visible torso length.
    # The reference observations (not the reconstructed pose) select samples.
    h = round(.1*hz)
    eligible = uninterrupted(ok,shot,h+1)
    obs = ref['image_observation'][v]
    weight = ref['image_weight'][v]
    trunk = norm(obs[:,5:7].mean(1)-obs[:,11:13].mean(1))
    for key,joint,base in [('ankle',15,11),('wrist',9,5)]:
        def chord(points):
            limb = points[:,joint:joint+2]-points[:,base:base+2]
            return limb[h:]-limb[:-h]
        q = np.minimum(weight[:,joint:joint+2],weight[:,base:base+2])
        keep = eligible[:,None] & (np.minimum(q[h:],q[:-h]) > .55)
        length = (trunk[h:]+trunk[:-h])*.5
        keep &= length[:,None] > 60.
        speed = norm(chord(obs))/np.maximum(1.,length[:,None])
        if not keep.any():
            raise ValueError('Empty reference speed cohort')
        fast = keep & (speed >= np.percentile(speed[keep],90))
        measured = chord(obs)[fast]
        record = dict(n=int(fast.sum()))
        for name,d in poses.items():
            xy = chord(d['body_uv'][v])[fast]
            xyz = chord(d['body'])[fast]
            record[name] = dict(image_ratio=ranks(norm(xy)/np.maximum(1.,norm(measured))),
                                cosine_p10_p50=np.percentile(dot(unit(xy),unit(measured)),[10,50]).tolist(),
                                length_3d_cm=ranks(100*norm(xyz)))
        out['fast'][key] = record
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old',type=Path)
    parser.add_argument('new',type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(read(args.old),read(args.new)),indent=2,allow_nan=False))
