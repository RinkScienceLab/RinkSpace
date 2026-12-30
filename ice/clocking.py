"""Keep decoded PTS, effective broadcast samples and estimated capture instants distinct.

An optional integer acquisition_offset in a reviewed view profile describes a camera
chain delay. A short overlap contributes both sets of image measurements to one
physical state. No observations are fabricated for skipped capture instants.
"""
from dataclasses import dataclass
import numpy as np
from .bg import config
from .cameras import read
from .timeline import load,samples,acquisition_steps
from .util import write_json,unit
from .skeleton import dot,norm


@dataclass(frozen=True)
class ExposureRecord:
    """Single physical broadcast exposure tied to one frame, PTS, and camera shot."""
    u: int
    j: int
    f: int
    pts_s: float
    native_pts: int | None
    time_base: tuple[int, int]
    shot: int
    view: str
    shot_label: str
    valid: bool
    dissolve: bool
    is_primary: bool
    master_f: int | None = None
    cal_frame: int | None = None


def safe_index(array, idx, name='index'):
    """Index `array` while strictly forbidding negative sentinel indices such as `-1`."""
    arr = np.asarray(array)
    if isinstance(idx, (int, np.integer)):
        i = int(idx)
        if i < 0 or i >= len(arr):
            raise IndexError(f'{name}={i} out of valid range [0, {len(arr)}) (negative sentinel forbidden)')
        return arr[i]
    idx_arr = np.asarray(idx)
    if idx_arr.dtype == bool:
        return arr[idx_arr]
    idx_i = idx_arr.astype(np.int64)
    if np.any(idx_i < 0) or np.any(idx_i >= len(arr)):
        bad = idx_i[(idx_i < 0) | (idx_i >= len(arr))][:5].tolist()
        raise IndexError(f'{name} contains negative/out-of-range sentinel indices {bad} for length {len(arr)}')
    return arr[idx_i]


class Clock:
    def __init__(self,C=None,T=None,views=None):
        C=C if C is not None else read()
        T=T if T is not None else load()
        self._C=C
        self._T=T
        views=config()['views'] if views is None else views
        shift=np.array([int(v.get('acquisition_offset',0)) for v in views])[C.shot]
        self.rate=float(T.rate)
        for i,view in enumerate(views):
            if view.get('acquisition_steps'):
                here=C.shot==i
                steps=acquisition_steps(view,C.ids[here],self.rate)
                shift[here]+=np.r_[0,np.cumsum(steps-1)]
        self.offset=shift
        self._index()

    @classmethod
    def from_view_to_capture(cls, view_to_capture, rate, *, C=None, T=None):
        """Build a Clock directly from an explicit `view_to_capture` (`u` per exposure `j`) table."""
        v2c = np.asarray(view_to_capture, dtype=np.int64)
        if v2c.ndim != 1 or len(v2c) == 0:
            raise ValueError('view_to_capture must be a non-empty 1-D integer array')
        if np.any(v2c < 0):
            raise ValueError('view_to_capture cannot contain negative capture indices')
        other = cls.__new__(cls)
        other._C = C
        other._T = T
        other.rate = float(rate)
        other.offset = v2c - np.arange(len(v2c), dtype=np.int64)
        other._index(explicit_take=v2c)
        return other

    def shifted(self,start,delta):
        """Move the suffix in display order for one-boundary sensitivity tests."""
        if not 0<start<len(self.offset) or delta not in (-1,1):
            raise ValueError('Expected a boundary and a single time step')
        other=type(self).__new__(type(self))
        other._C=getattr(self,'_C',None)
        other._T=getattr(self,'_T',None)
        other.rate=self.rate
        other.offset=self.offset.copy()
        other.offset[start:]+=delta
        other._index()
        return other

    def _index(self, explicit_take=None):
        if explicit_take is None:
            k=(np.arange(len(self.offset),dtype=np.int64)+self.offset)
            k=k-int(k.min())
        else:
            k=np.asarray(explicit_take,dtype=np.int64).copy()
        self.take=k
        m=int(k.max())+1
        n=len(k)
        self.grid=np.arange(m,dtype=np.int64)
        self.seconds=self.grid/self.rate
        self.active=bool(np.any(np.diff(k)!=1) or k[0]!=0)
        self.count=np.bincount(k,minlength=m)
        self.missing=np.flatnonzero(self.count==0)
        self.double=np.flatnonzero(self.count>1)
        covered,first=np.unique(k,return_index=True)
        # Keep interpolation anchors (`primary` / `following`) for numeric `pack()`,
        # while exposing `primary_j` / `primary_f` with explicit `-1` on missing `u`!
        self.left=np.clip(np.searchsorted(covered,self.grid,side='right')-1,0,len(first)-1)
        self.right=np.minimum(self.left+1,len(first)-1)
        self.alpha=(self.grid-covered[self.left])/np.maximum(1,covered[self.right]-covered[self.left])
        self.primary=first[self.left]
        self.following=first[self.right]
        self.primary_j=np.full(m,-1,dtype=np.int64)
        self.primary_j[covered]=first
        C=getattr(self,'_C',None)
        if C is not None and hasattr(C,'ids'):
            self.primary_f=np.full(m,-1,dtype=np.int64)
            self.primary_f[covered]=np.asarray(C.ids,dtype=np.int64)[first]
        else:
            self.primary_f=self.primary_j.copy()
        # Preserve ALL exposures per u in display/exposure order without overwriting!
        buckets=[[] for _ in range(m)]
        for j_idx, u_idx in enumerate(k.tolist()):
            buckets[u_idx].append(j_idx)
        self._exposures_by_u=tuple(tuple(b) for b in buckets)
        self.secondary_by_u={int(u_idx): self._exposures_by_u[int(u_idx)][1:] for u_idx in self.double}
        self.match=self.primary[k]
        self.is_second=self.match!=np.arange(n)
        self.covered=covered

    def exposure_indices(self, u):
        """Return tuple of all exposure indices `j` belonging to capture instant `u`."""
        u_i = int(u)
        if u_i < 0 or u_i >= len(self.grid):
            raise IndexError(f'Capture instant u={u_i} out of range [0, {len(self.grid)})')
        return self._exposures_by_u[u_i]

    def _make_record(self, u_i, j_i, is_prim, C, T):
        f_i = int(safe_index(C.ids, j_i, 'exposure_j'))
        pts_s = float(safe_index(T.pts, f_i, 'delivery_f')) if T is not None else np.nan
        nat_pts = int(safe_index(T.native_pts, f_i, 'delivery_f')) if (T is not None and hasattr(T, 'native_pts')) else None
        tb_raw = getattr(T, 'time_base', (1, 1000000)) if T is not None else (1, 1000000)
        tb = (int(tb_raw[0]), int(tb_raw[1]))
        shot_i = int(safe_index(C.shot, j_i, 'exposure_j'))
        view_s = str(safe_index(C.label, j_i, 'exposure_j'))
        shot_lbl = f'S{shot_i:02d}_{view_s}' if view_s else f'S{shot_i:02d}'
        val_b = bool(safe_index(C.valid, j_i, 'exposure_j'))
        dis_b = bool(safe_index(C.dissolve, j_i, 'exposure_j')) if hasattr(C, 'dissolve') else False
        master_f = None
        cal_f = None
        model = getattr(C, 'model', None)
        if model is not None:
            if hasattr(model, 'master_f'):
                master_f = int(safe_index(model.master_f, j_i, 'exposure_j'))
            if hasattr(model, 'cal_frame'):
                cal_f = int(safe_index(model.cal_frame, j_i, 'exposure_j'))
        elif T is not None and hasattr(T, 'master_f'):
            mf = int(safe_index(T.master_f, f_i, 'delivery_f'))
            if mf >= 0:
                master_f = mf
        return ExposureRecord(
            u=u_i,
            j=j_i,
            f=f_i,
            pts_s=pts_s,
            native_pts=nat_pts,
            time_base=tb,
            shot=shot_i,
            view=view_s,
            shot_label=shot_lbl,
            valid=val_b,
            dissolve=dis_b,
            is_primary=is_prim,
            master_f=master_f,
            cal_frame=cal_f,
        )

    def exposures_for_u(self, u, C=None, T=None):
        """Return all `ExposureRecord`s for `u` (`()` when missing, `(primary, secondary, ...)` when multi-shot)."""
        C_use = C if C is not None else self._C
        T_use = T if T is not None else self._T
        if C_use is None:
            raise ValueError('Camera object C is required to build ExposureRecords')
        js = self.exposure_indices(u)
        if not js:
            return ()
        u_i = int(u)
        p_j = int(self.primary_j[u_i])
        return tuple(self._make_record(u_i, int(j_i), int(j_i) == p_j, C_use, T_use) for j_i in js)

    def primary_record(self, u, C=None, T=None):
        """Return primary `ExposureRecord` for `u`, or `None` when `u` has 0 exposures (never borrows `-1`)."""
        u_i = int(u)
        if u_i < 0 or u_i >= len(self.grid):
            raise IndexError(f'Capture instant u={u_i} out of range [0, {len(self.grid)})')
        p_j = int(self.primary_j[u_i])
        if p_j < 0:
            return None
        C_use = C if C is not None else self._C
        T_use = T if T is not None else self._T
        if C_use is None:
            raise ValueError('Camera object C is required to build ExposureRecord')
        return self._make_record(u_i, p_j, True, C_use, T_use)

    def expand(self,x):
        return x[self.take] if self.active else x
    def pack(self,x,mean=False):
        """Collapse to ordered time. Interpolate missing instants only when requested on a numeric array."""
        if not self.active:return x
        x=np.asarray(x)
        v=x[self.primary].copy()
        if mean:
            for i in self.double:v[i]=np.mean(x[self.take==i],axis=0)
        j=self.missing
        if len(j):
            a=self.alpha[j].reshape((-1,)+(1,)*(x.ndim-1))
            v[j]=x[self.primary[j]]*(1-a)+x[self.following[j]]*a
        return v
    def flight_labels(self,labels,flights):
        """The open interval excludes both blade contacts, even beside a gap."""
        out=self.labels(labels)
        j=self.missing
        if len(j):
            for code,row in enumerate(flights,1):
                off,on=self.take[[row['a'],row['b']]]
                out[j[(off<j)&(j<on)]]=code
        return out

    def labels(self,x,missing=0,*,bridge=False):
        """Map discrete values without inventing a class at a gap.

        Only bridge equal neighbours for continuous intervals like metric
        validity. Evidence attached to an image must always be absent there.
        """
        data=np.asarray(x)
        out=data[self.primary]
        j=self.missing
        if len(j):
            if bridge:
                out[j]=np.where(out[j]==data[self.following[j]],out[j],missing)
            else:
                out[j]=missing
        return out
    def torch_maps(self,tensor):
        if not self.active:
            return (lambda x:x,lambda x:x)
        a=tensor(self.match).long()
        p=tensor(self.primary).long()
        q=tensor(self.following[self.missing]).long()
        j=tensor(self.missing).long()
        w=tensor(self.alpha[self.missing])
        def ordered(x):
            y=x[p]
            if len(self.missing):
                z=torch_lerp(y[j],x[q],w.reshape((-1,)+(1,)*(x.ndim-1)))
                y=y.index_copy(0,j,z)
            return y
        return (lambda x:x[a]),ordered
def torch_lerp(a,b,w):
    return a+(b-a)*w
def diagnostic(C=None,T=None):
    """Compare sub-frame shifts on epipolar planes using the raw source keypoints.
    The coordinate is the ray's intersection in a transverse plane through an
    arbitrary reference on the skater. Same-time correspondences should agree.
    A quadratic is fitted on each side of the cut. Large extrapolations are noisy.
    """
    C=C if C is not None else read()
    T=T if T is not None else load()
    clock=Clock(C,T)
    m=np.load('work/measure.npz')
    uv=m['pts'][:,:17]
    q=m['score'][:,:17]
    records=[]
    for r in np.flatnonzero(np.diff(C.shot)):
        n=samples(clock.rate,.16,4)
        if r<n or r+n+1>=len(q) or not (C.valid[r] and C.valid[r+1]):continue
        i=np.arange(r-n,r+n+2)
        if C.shot[i[0]]!=C.shot[r] or C.shot[i[-1]]!=C.shot[r+1]:continue
        if not C.valid[i].all():continue
        a=C.center[r+1]-C.center[r]
        if norm(a)<.05:continue
        # Pick the better-constrained ground ray (larger elevation above the rink).
        t=r+int(C.center[r+1,2]>C.center[r,2])
        w=m['proxy'][t].copy()
        if not np.isfinite(w).all():continue
        w[2]=.78
        c=C.center[r]
        u=unit(np.cross(a,w-c))
        v=unit(np.cross(u,a))
        ri=C.ray_directions(uv[i],j=i,unit=False)
        denom=dot(ri,v)
        if np.min(abs(denom))<.01:continue
        y=dot(ri,u)/denom*dot(v,w-c)
        near=samples(clock.rate,.08,2)
        wt=q[i[n+1-near:n+1+near]].min(0)**2*np.minimum(1.,abs(y[n+2]-y[n+1])*clock.rate/.4+.2)
        def predict(z,post):
            d=y[n+1:2*n+1] if post else y[1:n+1][::-1]
            p=clock.take[i[n+1:2*n+1] if post else i[1:n+1][::-1]]
            p=p-p[0]
            coeff=np.linalg.pinv(np.column_stack([np.ones(n),p,p*p]))@d
            return coeff[0]+coeff[1]*z+coeff[2]*z*z
        def cost(gap):
            err=abs(predict(.5*gap,False)-predict(-.5*gap,True))
            return float(np.average(err.clip(0,.120),weights=wt+.001))
        radius=samples(clock.rate,.12)
        cand=np.arange(1-radius,1+radius+.01,.25)
        errors=np.array([cost(g) for g in cand])
        gap=clock.take[r+1]-clock.take[r]
        records.append(dict(cut=[C.ids[r],C.ids[r+1]],from_camera=C.label[r],to_camera=C.label[r+1],
                            uncorrected_residual_m=cost(1),best_local_gap_samples=cand[errors.argmin()],
                            configured_gap_samples=gap,corrected_residual_m=cost(gap),trial_gaps=cand,trial_residual_m=errors))
    info=dict(rate=clock.rate,source_frames=len(T.idx),observations=len(clock.take),grid_size=len(clock.grid),
              uncovered_instants=clock.missing,multiview_pairs=[C.ids[clock.take==j] for j in clock.double],
              cuts=records)
    write_json('work/clock_report.json',info)
    for row in records:print(row['cut'],row['best_local_gap_samples'],row['configured_gap_samples'],
        round(row['uncorrected_residual_m'],4),round(row['corrected_residual_m'],4))
    return info
if __name__=='__main__':diagnostic()
