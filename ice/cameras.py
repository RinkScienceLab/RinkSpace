"""Align independently solved cameras with effective video samples, retain provenance."""
import json
import numpy as np
from pathlib import Path
from .ptz import basis,project,ray,angles,plane
from .util import write_json
from .bg import config,groups
from .timeline import load
from .camera_model import (
    CameraModel,
    ChongqingSP26CameraModel,
    AnkaraZF6PubCameraModel,
    LegacyPTZCameraModel,
    MediaSource,
    PixelMapping,
    VenueRevision,
    load_ankara_zf6pub_model,
    load_camera_model_from_archive,
    load_chongqing_sp26_model,
    save_camera_archive,
)
from .binding import load_project_binding, stamp_npz_provenance


class Cameras:
    """Unified camera container exposing both legacy fields and exact `C.model` operations.

    Uncalibrated exposures (`~valid`) are strictly kept as `NaN` in `C.center` and `C.cam`
    (never borrowing nearest frames). Callers needing masked batch evaluation pass `safe=True`
    to `rotation_matrices` / `optical_centers` / `focal_px` and mask results by `C.valid`.
    """

    def __init__(self, data: dict, model: CameraModel | None = None) -> None:
        self.__dict__.update(data)
        self.model = model if model is not None else load_camera_model_from_archive(data)
        self.valid = np.asarray(self.model.valid, dtype=bool)
        # Never borrow nearest frame's camera into uncalibrated exposures!
        self.center = np.asarray(self.model.optical_centers(), dtype=np.float64)
        self.cam = np.asarray(data['cam'], dtype=np.float64).copy()
        self.cam[~self.valid] = np.nan
        self.center[~self.valid] = np.nan
        self.dim = self.model.venue.nominal_dim_m
        self.venue = self.model.venue
        self.media = self.model.media
        self.sessions = self.model.sessions
        self.camera_digest = self.model.digest()

    @classmethod
    def from_model(cls, model: CameraModel, *, local_body=None, local_angles=None) -> "Cameras":
        J = model.n_exposures
        lb = np.zeros(J, dtype=bool) if local_body is None else np.asarray(local_body, dtype=bool)
        la = np.tile([0.0, 0.12, 0.0], (J, 1)) if local_angles is None else np.asarray(local_angles, dtype=np.float64)
        R = model.rotation_matrices()
        f = model.focal_px()
        if isinstance(model, LegacyPTZCameraModel):
            cam_5 = model._cam.copy()
        else:
            from .camera_model import _rot_to_ptz_approx
            k_col = model._k1 if isinstance(model, ChongqingSP26CameraModel) else getattr(model, '_k', None)
            cam_5 = _rot_to_ptz_approx(
                np.nan_to_num(R, nan=0.0),
                np.nan_to_num(f, nan=4000.0),
                None if k_col is None else np.nan_to_num(k_col, nan=0.0),
            )
            cam_5[~model.valid] = np.nan
        data = dict(
            ids=model.ids.copy(),
            cam=cam_5,
            center=model.optical_centers(),
            dim=model.venue.nominal_dim_m,
            label=model.label.copy(),
            shot=model.shot.copy(),
            valid=model.valid.copy(),
            dissolve=model.dissolve.copy(),
            local_body=lb,
            local_angles=la,
            camera_model_kind=np.array(model.kind),
        )
        return cls(data, model=model)

    def rotation_matrices(self, j=None, *, safe=False):
        R = self.model.rotation_matrices(j)
        if not safe:
            return R
        v = self.valid if j is None else self.valid[j]
        eye = np.broadcast_to(np.eye(3), R.shape)
        return np.where(np.asarray(v, dtype=bool)[..., None, None], np.nan_to_num(R, nan=0.0), eye)

    def optical_centers(self, j=None, *, safe=False):
        C = self.model.optical_centers(j)
        if not safe:
            return C
        v = self.valid if j is None else self.valid[j]
        dummy = np.broadcast_to(np.array([0.0, -15.0, 2.0]), C.shape)
        return np.where(np.asarray(v, dtype=bool)[..., None], np.nan_to_num(C, nan=0.0), dummy)

    def focal_px(self, j=None, *, safe=False):
        f = self.model.focal_px(j)
        if not safe:
            return f
        v = self.valid if j is None else self.valid[j]
        return np.where(np.asarray(v, dtype=bool), np.nan_to_num(f, nan=4000.0), 4000.0)

    def safe_cam(self, j=None):
        c = self.cam if j is None else self.cam[j]
        v = self.valid if j is None else self.valid[j]
        dummy = np.broadcast_to(np.array([0.0, 0.12, 0.0, 8.5, 0.0]), c.shape)
        return np.where(np.asarray(v, dtype=bool)[..., None], np.nan_to_num(c, nan=0.0), dummy)

    def project(self, xyz, j=None, *, velocity=None, motion_compensated=False, clip=False, working_coords=True, strict_valid=False):
        return self.model.project(
            xyz,
            j=j,
            velocity=velocity,
            motion_compensated=motion_compensated,
            clip=clip,
            working_coords=working_coords,
            strict_valid=strict_valid,
        )

    def ray(self, uv, j=None, *, unit=True, working_coords=True, strict_valid=False):
        return self.model.ray(uv, j=j, unit=unit, working_coords=working_coords, strict_valid=strict_valid)

    def ray_directions(self, uv, j=None, *, unit=True, working_coords=True, safe=False):
        res = self.model.ray(uv, j=j, unit=unit, working_coords=working_coords, strict_valid=False)
        d = res.direction
        if not safe:
            return d
        dummy = np.broadcast_to(np.array([0.0, 1.0, -0.1]), d.shape)
        return np.where(res.valid[..., None], np.nan_to_num(d, nan=0.0), dummy)

    def undistort_normalized(self, uv, j=None, *, safe=False):
        u = self.model.undistort_normalized(uv, j=j)
        if not safe:
            return u
        return np.where(np.isfinite(u), u, 0.0)

    def plane(self, uv, j=None, z=0.0, axis=2, *, rink_only=False, working_coords=True, strict_valid=False):
        return self.model.plane(uv, j=j, z=z, axis=axis, rink_only=rink_only, working_coords=working_coords, strict_valid=strict_valid)

    def ice_xy(self, uv, j=None, *, rink_only=False, working_coords=True, strict_valid=False):
        if hasattr(self.model, 'ice_xy'):
            return self.model.ice_xy(uv, j=j, rink_only=rink_only, working_coords=working_coords, strict_valid=strict_valid)
        return self.plane(uv, j=j, z=0.0, axis=2, rink_only=rink_only, working_coords=working_coords, strict_valid=strict_valid)[..., :2]

    def ground_risk(self, uv, j=None):
        """Return per-landing-point quality & `depth_trust` (`>0` for weak points, `0` for `~valid`)."""
        if isinstance(self.model, ChongqingSP26CameraModel):
            return self.model.ground_info(uv, j=j)
        sel = slice(None) if j is None else j
        v_mask = np.asarray(self.valid[sel], dtype=bool)
        qw = self.model.quality_weights()[sel]
        uv_arr = np.asarray(uv, dtype=np.float64)
        while qw.ndim < uv_arr.ndim - 1:
            qw = np.expand_dims(qw, axis=-1)
            v_mask = np.expand_dims(v_mask, axis=-1)
        p = self.plane(uv_arr, j=j, z=0.0)
        qual = np.where(~v_mask, 'unavailable', np.where(qw < 0.60, 'weak', np.where(qw < 0.92, 'conditional', 'supported')))
        return {
            'xy_m': p[..., :2],
            'quality': np.broadcast_to(qual, p.shape[:-1]),
            'depth_trust': np.broadcast_to(np.where(v_mask, qw, 0.0), p.shape[:-1]),
        }


def summarize(a):
    a=np.asarray(a)
    a=a[np.isfinite(a)]
    return dict(n=len(a),median=float(np.median(a)),p90=float(np.percentile(a,90)),p95=float(np.percentile(a,95)),p99=float(np.percentile(a,99))) if len(a) else dict(n=0)


def _view_masks_from_program_cfg(T, cfg):
    n = len(T.frames)
    label = np.full(n, '', dtype='<U24')
    shot = np.full(n, -1, 'i')
    closeup = np.zeros(n, bool)
    local_body = np.zeros(n, bool)
    local_angles = np.tile([0.0, 0.12, 0.0], (n, 1))
    for j, v in enumerate(cfg['views']):
        a, b = v['range']
        at = (T.frames >= a) & (T.frames < b)
        if np.any(shot[at] >= 0):
            raise ValueError('Overlapping views')
        label[at] = v['id']
        shot[at] = j
        closeup[at] = v['type'] == 'closeup'
        if 'local_body' in v or 'local_angles_deg' in v:
            if v['type'] != 'closeup':
                raise ValueError('Local projection is for closeups only')
            if 'local_body' in v:
                lo, hi = v['local_body']
                if not a <= lo < hi <= b:
                    raise ValueError('Check local body range')
                local_body[at] = (T.frames[at] >= lo) & (T.frames[at] < hi)
            if 'local_angles_deg' in v:
                angles_local = np.deg2rad(v['local_angles_deg'])
                if angles_local.shape != (3,) or not np.isfinite(angles_local).all():
                    raise ValueError('Invalid local viewing direction')
                local_angles[at] = angles_local
    if (shot < 0).any():
        raise ValueError('Incomplete view configuration')
    trans = np.zeros(n, bool)
    if 'opening_dissolve' in cfg:
        lo, hi = cfg['opening_dissolve']
        trans = (T.frames >= lo) & (T.frames < hi)
    return label, shot, closeup, local_body, local_angles, trans


def register_bound_camera(folder='.', *, camera_spec=None):
    """Register an explicitly bound Chongqing SP26.1 or Ankara zf6pub camera table into `work/cameras.npz`."""
    root = Path(folder).resolve()
    proj = json.loads((root / 'ice-project.json').read_text(encoding='utf-8-sig'))
    spec = camera_spec or proj.get('camera_binding')
    if not isinstance(spec, dict):
        raise ValueError('Missing explicit camera_binding in ice-project.json')
    T = load(root / 'work/time.npz')
    cfg = json.loads((root / 'program.json').read_text(encoding='utf-8-sig'))
    _, shot_cfg, _, local_body, local_angles, trans_cfg = _view_masks_from_program_cfg(T, cfg)
    binding = load_project_binding(root, require=False, entry_point='ice.cameras.register_bound_camera')
    pm = PixelMapping.from_dict(spec.get('pixel_mapping'))
    tb = tuple(int(x) for x in getattr(T, 'time_base', (1, 1000000)))
    media = MediaSource(
        source_sha256=str(proj.get('source_sha256', '')),
        pixel_mapping=pm,
        scan_mode=str(getattr(T, 'scan_mode', 'progressive')),
        time_base=tb,
        first_source_pts=int(T.native_pts[0]) if hasattr(T, 'native_pts') and len(T.native_pts) else 0,
        source_frame_interval=tuple(int(x) for x in spec.get('source_frame_interval', (0, len(T.pts)))),
        calibration_frame_offset=int(spec.get('calibration_frame_offset', 0)),
        added_end_frames=int(spec.get('added_end_frames', 0)),
    )
    kind = spec['kind']
    if kind == 'chongqing_sp26':
        ddir = Path(spec['delivery_dir'])
        if not ddir.is_absolute():
            ddir = (root / ddir).resolve()
        full_model, frame_clock = load_chongqing_sp26_model(
            ddir,
            str(spec['clip']),
            media=media,
            expected_clip_sha256=proj.get('source_sha256') if spec.get('verify_clip_sha256', True) else None,
            expected_delivery_frames=spec.get('expected_delivery_frames'),
            station_override=spec.get('station_override'),
        )
        if not np.array_equal(full_model.ids, T.frames):
            # Slice when running an isolated short-window sample fixture
            idx_j = np.searchsorted(full_model.ids, T.frames)
            if not np.array_equal(full_model.ids[idx_j], T.frames):
                raise ValueError('Timeline effective frames do not match Chongqing SP26.1 non-repeat frames')
            model = full_model.slice_exposures(idx_j)
        else:
            model = full_model
    elif kind == 'ankara_zf6pub':
        cdir = Path(spec['camera_dir'])
        if not cdir.is_absolute():
            cdir = (root / cdir).resolve()
        model, _ = load_ankara_zf6pub_model(
            cdir,
            str(spec['series']),
            delivery_frames=int(spec.get('delivery_frames', len(T.pts))),
            calibration_frame_offset=int(spec.get('calibration_frame_offset', 0)),
            added_end_frames=int(spec.get('added_end_frames', 0)),
            view_to_source=T.frames,
            shot_per_j=shot_cfg,
            dissolve_per_j=trans_cfg,
            media=media,
        )
    else:
        raise ValueError(f'Unsupported bound camera kind {kind!r}')

    prov = stamp_npz_provenance(binding, camera_digest=model.digest(), step_name='ice.cameras')
    info = save_camera_archive(
        root / 'work/cameras.npz',
        model,
        local_body=local_body,
        local_angles=local_angles,
        extra_provenance=prov,
    )
    write_json(root / 'work/camera_stats.json', dict(
        rink_m=model.venue.nominal_dim_m,
        camera_model=model.metadata_dict(),
        valid_exposures=int(model.valid.sum()),
        total_exposures=model.n_exposures,
    ))
    return info


def combine(tag='cal',diagnostics=True):
    proj_path = Path('ice-project.json')
    if proj_path.is_file():
        proj = json.loads(proj_path.read_text(encoding='utf-8-sig'))
        if isinstance(proj.get('camera_binding'), dict):
            return register_bound_camera('.', camera_spec=proj['camera_binding'])
    T=load()
    cfg=config()
    n=len(T.frames)
    center=np.full((n,3),np.nan)
    cam=np.full((n,5),np.nan)
    label,shot,closeup,local_body,local_angles,trans=_view_masks_from_program_cfg(T,cfg)
    stats={}
    for key,blocks in groups().items():
        data=np.load(f'work/{tag}_{key}.npz')
        ids,c,a,dim=(data[k] for k in ('ids','center','cam','dim'))
        assert np.array_equal(ids,np.concatenate(blocks))
        idx=T.idx[ids]
        cam[idx,:a.shape[1]]=a
        if a.shape[1]==4:cam[idx,4]=0
        center[idx]=c
        row=stats[key]=dict(samples=len(idx),focal_px=np.exp(a[:,3]).take([a[:,3].argmin(),a[:,3].argmax()]),center_mean_m=center[idx].mean(0),center_min_m=center[idx].min(0),center_max_m=center[idx].max(0))
        if 'mark_errors' in data:
            row['reference_marks_px']=summarize(np.linalg.norm(data['mark_errors'],axis=-1))
        if diagnostics and Path('work/edge.npy').exists() and c.ndim==1 and key in ('main','low'):
            from .calibrate import edge_input,edge_tilt
            ix,edge=edge_input(key,ids)
            chosen=(edge[:,1]%140==16)&((edge[:,1]>540)|(edge[:,2]>275))&(edge[:,2]>12)
            u=angles(edge[chosen,1:3],a[ix[chosen]])
            e=np.abs(u[:,1]-edge_tilt(u[:,0],c,dim))*np.exp(a[ix[chosen],3])
            row['board_diagnostic_px']=summarize(e)
        print(key,row)
    ok=np.isfinite(cam).all(axis=1)
    if not np.array_equal(ok,~closeup):raise ValueError('Camera not solved on some non-close-up frames')
    if not np.any(ok):raise ValueError('At least one calibrated shot is needed')
    # Do NOT copy nearest camera into ~ok exposures; uncalibrated exposures stay NaN!
    cam[~ok]=np.nan
    center[~ok]=np.nan
    venue=VenueRevision(
        venue_id='legacy_venue',
        version='v1',
        scale_basis='legacy rink dimensions',
        length_m=float(dim[0]),
        width_m=float(dim[1]),
        radii_ne_nw_sw_se_m=(float(dim[2]),)*4,
    )
    media=MediaSource(
        source_sha256='',
        time_base=tuple(int(x) for x in getattr(T,'time_base',(1,1000000))),
    )
    from .camera_model import _build_sessions_from_shots
    sessions=_build_sessions_from_shots(shot,label,ok,'legacy_ptz')
    model=LegacyPTZCameraModel(
        cam=cam,
        center=center,
        venue=venue,
        media=media,
        sessions=sessions,
        ids=T.frames,
        valid=ok,
        dissolve=trans,
        shot=shot,
        label=label,
    )
    binding=load_project_binding('.',require=False,entry_point='ice.cameras.combine')
    prov=stamp_npz_provenance(binding,camera_digest=model.digest(),step_name='ice.cameras')
    save_camera_archive('work/cameras.npz',model,local_body=local_body,local_angles=local_angles,extra_provenance=prov)
    write_json('work/camera_stats.json',dict(rink_m=dim,shots=stats,camera_model=model.metadata_dict()))


def ensure_cameras(C):
    """Ensure `C` is a unified `Cameras` object (adapting bare test `SimpleNamespace` mocks cleanly)."""
    if isinstance(C, Cameras) or hasattr(C, 'ray_directions'):
        return C
    if hasattr(C, 'cam'):
        n = len(C.cam)
    elif hasattr(C, 'center'):
        n = len(C.center)
    else:
        n = len(C.ids)
    ids = np.asarray(getattr(C, 'ids', np.arange(n)), dtype=np.int64)
    valid = np.asarray(getattr(C, 'valid', np.ones(n, dtype=bool)), dtype=bool)
    shot = np.asarray(getattr(C, 'shot', np.zeros(n, dtype=np.int64)), dtype=np.int64)
    label = np.asarray(getattr(C, 'label', np.full(n, 'main', dtype='<U24')), dtype='<U24')
    dissolve = np.asarray(getattr(C, 'dissolve', np.zeros(n, dtype=bool)), dtype=bool)
    dim = np.asarray(getattr(C, 'dim', [60.0, 30.0, 8.5]), dtype=np.float64)
    cam = np.asarray(getattr(C, 'cam', np.tile([0.0, 0.12, 0.0, 8.5, 0.0], (n, 1))), dtype=np.float64)
    center = np.asarray(getattr(C, 'center', np.tile([0.0, -15.0, 2.0], (n, 1))), dtype=np.float64)
    data = dict(
        ids=ids,
        cam=cam,
        center=center,
        dim=dim,
        label=label,
        shot=shot,
        valid=valid,
        dissolve=dissolve,
        local_body=np.asarray(getattr(C, 'local_body', np.zeros(n, dtype=bool)), dtype=bool),
        local_angles=np.asarray(getattr(C, 'local_angles', np.tile([0.0, 0.12, 0.0], (n, 1))), dtype=np.float64),
    )
    return Cameras(data)


def read(file='work/cameras.npz'):
    with np.load(file) as f:
        data=dict(f)
    data.setdefault('local_body',np.zeros_like(data['valid']))
    data.setdefault('local_angles',np.tile([0.,.12,0.],(len(data['ids']),1)))
    return Cameras(data)

def local_basis(C):
    """Optional display orientation of an unregistered view. No position or range."""
    return basis(np.c_[C.local_angles,np.zeros(len(C.ids))])
def tilt_scale(cam,center,px,*,C=None):
    if C is not None and hasattr(C,'plane'):
        xyz=C.plane(px,z=0.0)
        R=C.rotation_matrices(safe=True)
        ctr=C.optical_centers(safe=True)
        depth=np.einsum('...j,...j->...',xyz-ctr,R[...,2,:])
        return xyz,C.focal_px(safe=True)/np.maximum(.2,depth)
    xyz=plane(px,cam,center)
    depth=np.einsum('...j,...j->...',xyz-center,basis(cam)[...,2,:])
    return xyz,np.exp(cam[...,3])/np.maximum(.2,depth)
if __name__=='__main__':combine()
