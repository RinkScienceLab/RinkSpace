"""Use the video PTS for display, infer a uniform sample clock only for a verified cadence."""
import numpy as np
from .util import probe,write_json


def samples(rate,seconds,minimum=1):
    """Convert a physical interval to a number of sample spacings."""
    return max(minimum,round(float(rate)*seconds))


def odd_window(rate,radius_s):
    """Symmetric filter width, including the centre exposure."""
    return 2*samples(rate,radius_s,0)+1


def acquisition_steps(view,ids,rate):
    """Physical intervals between successive display views within one shot.

    A reviewed [source frame, intervals] changes only the step *ending* at
    that frame. The cut into the next shot has its own offset. This neither
    removes a displayed picture nor inserts a measurement into a missing slot.
    Zero is an explicitly reviewed hold, never inferred from a quiet pose.
    """
    step=np.ones(max(0,len(ids)-1),dtype=int)
    prev=0
    for frame,span in view.get('acquisition_steps',[]):
        j=int(np.searchsorted(ids,frame))
        if (j<=prev or j>=len(ids) or ids[j]!=frame or int(frame)!=frame
                or int(span)!=span or (span!=0 and not 2<=span<=max(6,samples(rate,.24)))):
            raise ValueError('Expected increasing [frame, step] pairs inside a shot, step 0 or >= 2')
        step[j-1]=span
        prev=j
    return step


def cadence(pts,d,fps):
    """Return the repeat mask, sampling frequency and cadence evidence.

    An isolated small difference can be a held pose. Never discard it just
    because the container frame rate is a multiple of a familiar rate.
    """
    pts=np.asarray(pts,dtype=float)
    d=np.asarray(d,dtype=float)
    if (pts.ndim!=1 or d.ndim!=1 or not np.isfinite(fps) or fps<=0 or not np.isfinite(pts).all()
            or len(pts)<2 or len(d)!=len(pts)-1 or not (np.diff(pts)>0).all()
            or not np.isfinite(d).all() or np.any(d<0)):
        raise ValueError('Invalid source clock or inter-frame differences')
    src=np.arange(len(pts))
    dup=np.zeros(len(src),bool)
    tests=[]
    # A motionless excerpt lacks the alternating evidence required to
    # infer a repeat period. Require motion adjacent to candidate repeats.
    if len(src)>=120:
        neighbours=np.maximum(np.r_[d[0],d[:-1]],np.r_[d[1:],d[-1]])
        for period in range(2,16):
            for phase in range(period):
                mask=np.arange(len(d))%period==phase
                moving=mask&(neighbours>.10)
                if moving.sum()<max(8,.55*mask.sum()):continue
                ratio=np.median(d[moving])/(np.median(d[~mask])+1e-6)
                consistent=np.mean(d[moving] < .20*neighbours[moving])
                tests.append((float(ratio+1-consistent),period,phase,float(ratio),float(consistent)))
    if tests and min(tests)[0]<.18:
        # Prefer the fundamental period over a sub-sampled harmonic.
        _,p,offset,r,c=min((z for z in tests if z[0]<.18),key=lambda z:(z[1],z[0]))
        dup[offset+1::p]=True
        rate=round(fps*(p-1)/p,3)
        audit=dict(period=p,repeat_phase=offset+1,ratio=r,consistency=c)
    else:
        rate=fps
        audit={}
    return dup,rate,audit


def cadence_windows(pts,d,fps):
    """Flag local repeat patterns without discarding static or ambiguous frames.

    Keep the original phase convention (the *second* frame of a repeat).
    A mixed broadcast needs review before assuming one global motion clock.
    """
    window=max(120,samples(fps,4.))
    step=samples(fps,1.)
    last=len(pts)-window
    starts=sorted(set(range(0,last+1,step))|({last} if last>=0 else set()))
    repeated=[]
    for start in starts:
        end=start+window
        _,_,rule=cadence(pts[start:end],d[start:end-1],fps)
        if rule:
            phase=(rule['repeat_phase']-1+start)%rule['period']+1
            repeated.append(dict(rule,frames=[start,end],repeat_phase=phase))
    return dict(window_frames=window,stride_frames=step,windows=len(starts),periodic=repeated)


def make_timeline(
    pts,
    *,
    dup=None,
    rate=None,
    time_base=(1, 1000),
    native_pts=None,
    scan_mode='progressive',
    field=None,
    master_f=None,
    source_frame_offset=0,
):
    """Construct a unified Timeline object preserving PTS, time_base, frame/field, f, j, and master_f A."""
    pts_arr = np.asarray(pts, dtype=np.float64)
    n_src = len(pts_arr)
    if dup is None:
        dup_arr = np.zeros(n_src, dtype=bool)
    else:
        dup_arr = np.asarray(dup, dtype=bool)
    if len(dup_arr) != n_src:
        raise ValueError(f'dup length {len(dup_arr)} != pts length {n_src}')
    if dup_arr[0]:
        raise ValueError('First decoded frame cannot be marked as a repeat of a prior frame')
    src = np.arange(n_src, dtype=np.int64)
    unique = src[~dup_arr]
    index = (~dup_arr).cumsum() - 1
    if rate is None:
        rate_val = float((len(unique) - 1) / max(1e-9, float(pts_arr[-1] - pts_arr[0]))) if n_src > 1 else 50.0
    else:
        rate_val = float(rate)
    tb = np.asarray(time_base, dtype=np.int64)
    if tb.shape != (2,) or tb[0] <= 0 or tb[1] <= 0:
        raise ValueError(f'Invalid rational time_base {time_base!r}')
    if native_pts is None:
        scale_tb = float(tb[1]) / float(tb[0])
        nat_pts = np.rint(pts_arr * scale_tb).astype(np.int64)
    else:
        nat_pts = np.asarray(native_pts, dtype=np.int64)
    fld = np.zeros(n_src, dtype=np.int8) if field is None else np.asarray(field, dtype=np.int8)
    mf = np.full(n_src, -1, dtype=np.int64) if master_f is None else np.asarray(master_f, dtype=np.int64)
    duration = np.arange(len(unique), dtype=np.float64) / rate_val if np.any(dup_arr) else pts_arr - pts_arr[0]
    payload = dict(
        pts=pts_arr,
        dup=dup_arr,
        idx=index,
        frames=unique,
        t=duration,
        rate=np.float64(rate_val),
        time_base=tb,
        native_pts=nat_pts,
        scan_mode=np.array(str(scan_mode)),
        field=fld,
        master_f=mf,
        source_frame_offset=np.int64(source_frame_offset),
    )
    return type('Time', (), payload)()


def _parse_time_base(meta):
    raw_tb = meta.get('time_base')
    if isinstance(raw_tb, str) and '/' in raw_tb:
        num, den = raw_tb.split('/', 1)
        n, d = int(num), int(den)
        if n > 0 and d > 0:
            return (n, d)
    elif isinstance(raw_tb, (list, tuple)) and len(raw_tb) == 2:
        n, d = int(raw_tb[0]), int(raw_tb[1])
        if n > 0 and d > 0:
            return (n, d)
    return (1, 1000000)


def build():
    meta=probe()
    with np.load('work/scan.npz') as scan:
        pts,d=scan['pts'],scan['diff']
        native_pts=scan['native_pts'] if 'native_pts' in scan else None
    dup,rate,audit=cadence(pts,d,meta['fps'])
    src=np.arange(len(pts))
    duration=np.arange(np.sum(~dup))/rate if audit else pts
    unique=src[~dup]
    index=(~dup).cumsum()-1
    tb=_parse_time_base(meta)
    if native_pts is None:
        native_pts=np.rint(np.asarray(pts,dtype=np.float64)*(float(tb[1])/float(tb[0]))).astype(np.int64)
    scan_mode=str(meta.get('field_order','progressive') or 'progressive')
    field=np.zeros(len(src),dtype=np.int8)
    print(len(src),len(unique),rate,audit)
    np.savez('work/time.npz',pts=pts,dup=dup,idx=index,frames=unique,t=duration,rate=rate,
             time_base=np.asarray(tb,dtype=np.int64),native_pts=native_pts,
             scan_mode=np.array(scan_mode),field=field)
    write_json('work/cadence.json',dict(audit=audit,source_frames=len(src),effective=len(unique),sample_rate=rate,
               source_fps=meta['fps'],time_base=list(tb),scan_mode=scan_mode,
               max_pts_step_error_s=float(abs(np.diff(pts)-1/meta['fps']).max()),
               median_delta_by_parity=[float(np.median(d[k::2])) for k in (0,1) if len(d)>k],
               min_delta=float(d.min()),exact_thumbnail_repeats=int((d==0).sum()),
               local=cadence_windows(pts,d,meta['fps'])))
def load(file='work/time.npz'):
    with np.load(file) as f:
        data=dict(f)
    n=len(data['pts'])
    data.setdefault('time_base',np.array([1,1000000],dtype=np.int64))
    tb=data['time_base']
    data.setdefault('native_pts',np.rint(np.asarray(data['pts'],dtype=np.float64)*(float(tb[1])/float(tb[0]))).astype(np.int64))
    data.setdefault('scan_mode',np.array('progressive'))
    data.setdefault('field',np.zeros(n,dtype=np.int8))
    data.setdefault('master_f',np.full(n,-1,dtype=np.int64))
    data.setdefault('source_frame_offset',np.int64(0))
    return type('Time',(),data)()
if __name__=='__main__': build()
