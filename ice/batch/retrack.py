"""Recover a performer outside the central search window, on a reviewed interval."""
import numpy as np
from ice.detect import Detector
from ice.timeline import load
from ice.util import read_many
from . import save
from ice.bg import config


def retrack(first, last, region, min_size=50, min_score=.24, margin=1.0):
    x, y, w, h = region
    if not (0 <= x < x+w <= 1920 and 0 <= y < y+h <= 1080 and 1 <= margin <= 2):
        raise ValueError('Expected full resolution ROI and 1..2 margin')
    t = load()
    ids = t.frames[(t.frames >= first) & (t.frames <= last)]
    net = Detector()
    anchors = []
    for i, im in zip(ids,read_many(ids)):
        k = net.run(im[y:y+h,x:x+w],1.)
        for a,b,u,v,q in k:
            if max(u,v)>min_size and q>=min_score:
                anchors.append([t.idx[i],a+x,b+y,u*margin,v*margin,q])
                break
    z = np.array(anchors)
    if len(z) < .6*len(ids) or np.diff(z[:,0],prepend=t.idx[ids[0]],append=t.idx[ids[-1]]).max()>6:
        raise ValueError('Insufficient redetections, inspect the search window')
    profile = config()
    edits = profile.setdefault('box_edits',{})
    for f in ids:
        box = [round(float(np.interp(t.idx[f],z[:,0],v)),3) for v in z[:,1:].T]
        if t.idx[f] not in z[:,0]:
            box[-1] = 0.
        edits[str(f)] = box
    print(first, last, len(ids), 'observed',len(z),'min',z.min(0),'max',z.max(0))
    save('program.json',profile)


def refresh_rtm():
    """Re-evaluate all 2D RTM variants after a small reviewed crop change.

    The VIT pass must have been started after the correction, or the whole
    2D stage must be redone. Persist both box digests for later verification.
    """
    from pathlib import Path
    from ice import rtm
    from ice.util import get
    from . import load as read, sha
    w = Path('work')
    record = read(w/'jump_roi_record.json')
    seq = load()
    edits = config()['box_edits']
    frames = np.array(sorted(map(int,record['original'])))
    if not set(map(str,frames))<=edits.keys() or record['sha256']!=sha('input.mp4'):
        raise ValueError('Crop edits do not match the source')
    box = np.load(w/'boxes.npy')
    if record['after']!=sha(w/'boxes.npy'):
        raise ValueError('Unexpected boxes')
    j = seq.idx[frames]
    if not np.array_equal(seq.frames[j],frames) or not np.allclose(box[frames],[edits[str(f)] for f in frames]):
        raise ValueError('Changed source boxes')
    before = box.copy()
    for f,k in zip(frames,j):
        before[seq.idx==k] = record['original'][str(f)]
    import io, hashlib
    original = io.BytesIO()
    np.save(original,before)
    if hashlib.sha256(original.getvalue()).hexdigest()!=record['before']:
        raise ValueError('Unrecorded changes in other frames')
    model = rtm.session(str(rtm.asset('models/rtmw3d.onnx')))
    imgs = [get(i) for i in frames]
    log = dict(**record,frames=frames.tolist(),outputs={})
    options = [('rtm',1.25,0,False),('rtm_flip',1.21,0,True),
               ('rtm_rot',1.27,12,False),('rtm_rot2',1.27,-12,True)]
    for tag,pad,angle,flip in options:
        path = w/(tag+'.npz')
        data = dict(np.load(path))
        if not np.array_equal(seq.frames,data['ids']):
            raise ValueError('Changed sample clock')
        previous = sha(path)
        for f,i,im in zip(frames,j,imgs):
            tile,inv = rtm.crop(im,box[f],pad=pad,angle=angle,flip=flip)
            data['pose'][i] = rtm.infer(model,tile,inv,flip)
        if not np.isfinite(data['pose']).all():
            raise ValueError('Invalid 2D results')
        dest = path.with_suffix('.new.npz')
        np.savez(dest,**data)
        dest.replace(path)
        log['outputs'][tag] = dict(previous=previous,sha256=sha(path))
        print(tag,frames,flush=True)
    save('logs/reviewed_crops.json',log)


def confirm_refresh():
    """Update the stage digest only when all changed rows and VIT were processed."""
    from pathlib import Path
    from . import load as read, sha
    w = Path('work')
    state = w/'run_pose2d.json'
    log = read('logs/reviewed_crops.json')
    job = read(state)
    if (job['params']['inputs']['work/boxes.npy']!=log['before']
        or sha(w/'boxes.npy')!=log['after'] or sha('input.mp4')!=log['sha256']
        or [x['step'] for x in job['completed']]!=job['params']['commands']
        or job['completed'][-1]['step'].split()[:2]!=['ice.vit','all']):
        raise ValueError('Unexpected inference stage')
    for k,item in log['outputs'].items():
        if sha(w/(k+'.npz'))!=item['sha256']:
            raise ValueError('Revised frames were changed')
    if Path('logs/pose2d_03_ice.vit.txt').stat().st_ctime_ns<=(w/'boxes.npy').stat().st_mtime_ns:
        raise ValueError('ViT did not start with the new crop')
    job['params']['inputs']['work/boxes.npy'] = log['after']
    job['reviewed_crops_sha256'] = sha('logs/reviewed_crops.json')
    save(state,job)


if __name__=='__main__':
    refresh_rtm()
