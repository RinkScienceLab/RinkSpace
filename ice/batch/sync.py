"""Independent raw image checks of proposed integer overlaps at cuts."""
from pathlib import Path
import numpy as np
from ice.cameras import read
from ice.clocking import Clock
from ice.timeline import load as timeline, samples
from ice.ptz import ray
from ice.util import unit
from ice.bg import config
from . import load, save


def fit_sides(values,take=None):
    """Quadratic on each side of a cut in elapsed, outward-facing time."""
    n=len(values)//2
    if take is None:
        take=np.arange(2*n)
    left,right=take[n-1::-1],take[n:]
    def fit(x,y):
        if len(x)<3 or np.any(np.diff(x)<=0):
            raise ValueError('Need three increasing capture times per side of the cut')
        return np.linalg.pinv(np.column_stack((np.ones(n),x,x*x)))@y
    return fit(left[0]-left,values[n-1::-1]),fit(right-right[0],values[n:])


def shape_gaps(values,scores,gaps,contours=False,take=None):
    """Compare quadratic extrapolations after discounting common image bias.

    Each column is one transverse epipolar coordinate in metres. The
    pre-cut observations come first in chronological order. The incoming
    camera may displace most points together. Preserve a small penalty for
    that displacement to limit spurious matches in a nearly rigid glide.
    """
    a,b=fit_sides(values,take)
    z=np.asarray(gaps)[:,None]*.5
    delta=(b[0]-a[0])-(b[1]-a[1])*z+(b[2]-a[2])*z*z
    bias=np.median(delta,axis=1)
    w=np.mean(scores,axis=0)**2
    w[:5]*=.25  # Avoid counting five correlated face points at full weight.
    if contours:
        w[-2:]*=2.
    residual=np.average(np.minimum(.05,abs(delta-bias[:,None])),axis=1,weights=w+1.e-6)
    cost=residual+.13*abs(bias)
    return dict(samples_each_side=len(values)//2,contours=bool(contours),trial_gap_samples=list(map(int,gaps)),
                common_bias_m=bias.tolist(),residual_m=residual.tolist(),cost_m=cost.tolist(),
                best_gap_samples=int(gaps[cost.argmin()]))


def silhouette_test(c, measurements, seg, i, hz, take=None):
    """Compare both silhouette tangent planes through the camera baseline.

    The extremal epipolar angles match for synchronous, unobstructed images
    even when the two apparent contours are formed by different body points.
    Sample trimming limits stray mask pixels. This is a timing diagnostic,
    never a calibration constraint or an automatic decision to re-time a shot.
    """
    from ice.mask import invert
    n = samples(hz,.16,4)
    if i<n or i+n>len(c.ids) or c.shot[i-n]!=c.shot[i-1] or c.shot[i+n-1]!=c.shot[i] or not c.valid[i-n:i+n].all():
        return
    base = c.center[i]-c.center[i-1]
    mid = measurements['proxy'][i-1].copy()
    mid[2] = .78
    axis = mid-c.center[i-1]
    u = unit(np.cross(base,axis))
    v = unit(np.cross(u,base))
    distance = axis@v
    if not np.isfinite(distance) or distance<.5:
        return
    bounds = []
    for j in range(i-n,i+n):
        xy = np.argwhere(np.unpackbits(seg['masks'][j],axis=-1))[:,::-1]
        if len(xy)<80 or seg['score'][j]<.70:
            return
        pixels = invert(seg['affine'][j],xy)
        if (pixels<1).any() or (pixels>[1918,1078]).any():
            return
        rays = c.ray_directions(pixels,j=j,unit=False)
        denom = rays@v
        if denom.min()<.025:
            return
        bounds.append(np.percentile((rays@u)*distance/denom,[.04,99.96]))
    a,b = fit_sides(bounds,None if take is None else take[i-n:i+n])
    gaps = np.arange(1-samples(hz,.12),2+samples(hz,.12))
    z = gaps[:,None]*.5
    errors = np.abs((a[0]-b[0])-(a[1]-b[1])*z+(a[2]-b[2])*z*z)
    shape=None
    if 'pts' in measurements:
        h=min(n,samples(hz,.14,4))
        idx=np.arange(i-h,i+h)
        r=c.ray_directions(measurements['pts'][idx,:17],j=idx,unit=False)
        if np.min(r@v)>.025:
            values=np.column_stack(((r@u)*distance/(r@v),bounds[n-h:n+h]))
            weights=np.column_stack((measurements['score'][idx,:17],np.full((2*h,2),.79)))
            shape=shape_gaps(values,weights,gaps,contours=True,
                             take=None if take is None else take[idx])
    return dict(trial_gap_samples=gaps.tolist(),boundary_gap_m=errors.tolist(),shape=shape,
                edge_speed_mps=(.5*hz*np.abs(a[1]-b[1])).tolist(),
                best_gap_samples=int(gaps[errors.sum(1).argmin()]))


def overlap_indices(take,i,n):
    """Image pairs that coincide for a hypothetical seam gap of 1 - n."""
    left=take[i-n:i]-take[i-1]
    right=take[i:i+n]-take[i]+1-n
    _,a,b=np.intersect1d(left,right,return_indices=True)
    return a+i-n,b+i


def overlaps():
    c = read()
    d = np.load('work/measure.npz')
    uv,q = d['pts'][:,:17],d['score'][:,:17]
    rays = c.ray_directions(uv,unit=True,safe=True)
    cuts = load('work/clock_report.json')['cuts']
    views = config()['views']
    rows = []
    clock = Clock(c,timeline(),views)
    rate = clock.rate
    horizon = samples(rate,.20)
    seg = None
    if Path('work/seg.npz').is_file():
        with np.load('work/seg.npz') as f:
            if not np.array_equal(c.ids,f['ids']):
                raise ValueError('Silhouettes and camera views use different frames')
            seg = {key:f[key] for key in ('masks','affine','score')}
    proxy = dict(proxy=d['proxy'],pts=uv,score=q)
    for row in cuts:
        i = int(np.searchsorted(c.ids,row['cut'][1]))
        data = []
        limits=(horizon,int((c.shot==c.shot[i-1]).sum()),int((c.shot==c.shot[i]).sum()))
        for n in range(1,min(limits)+1):
            # Compare common points via the shortest distance between rays.
            # A single joint with a swapped label can skew this statistic.
            k,j = overlap_indices(clock.take,i,n)
            if not len(k):
                continue
            u,v = rays[k],rays[j]
            base = c.center[j]-c.center[k]
            direction = unit(np.cross(u,v))
            e = abs(np.einsum('ijk,ik->ij',direction,base))
            w = np.minimum(q[j],q[k])**2
            mean = float(np.average(np.minimum(e,.16),weights=w+.001))
            data.append(dict(n=n,mean_m=mean,median_m=float(np.median(e)),
                             pairs=[list(map(int,p)) for p in zip(c.ids[k],c.ids[j])]))
        rows.append(dict(cut=row['cut'],before=row['from_camera'],after=row['to_camera'],
                         best_local_gap_samples=row['best_local_gap_samples'],
                         configured_gap_samples=row['configured_gap_samples'],
                         uncorrected_residual_m=row['uncorrected_residual_m'],
                         corrected_residual_m=row['corrected_residual_m'],
                         silhouette=silhouette_test(c,proxy,seg,i,rate,clock.take) if seg else None,
                         hypothetical_overlap=data))
        print(row['cut'][1],row['from_camera'],row['to_camera'],row['best_local_gap_samples'],
              row['configured_gap_samples'],np.round([v['mean_m']*1000 for v in data],1).tolist())
    extra={}
    if any(v.get('acquisition_steps') for v in views):
        from .spacing import inspect
        extra['spacing']=inspect(c,rate,views,uv)
    save('work/sync_audit.json',dict(cuts=rows,**extra,
         note='Integer overlap hypotheses are tests only. Weighted joint-ray separations clipped at 16 cm. '
              'The optional shape diagnostic compares extrapolated joints and both contour boundaries. '
              'Errors after removing the median shift are clipped at 5 cm and penalised by 13% of the absolute shift. '
              'Use with the two-sided extrapolation and visual matching, never as calibrated timing truth.',
         configured_offsets=[v.get('acquisition_offset',0) for v in views]))
    return rows


if __name__=='__main__':
    overlaps()
