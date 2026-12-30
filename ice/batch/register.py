"""Fuse calibrated shots using the project's effective sample clock."""
from pathlib import Path
import numpy as np
from ice.timeline import load as timeline, samples
from ice.anchors import validate
from ice.cameras import combine, read, summarize
from . import load, save, sha, venue_dir


SURVEY_NOTES = ('1920 × 1080. Every seventh kickplate column, the flagged inter-shot ray pairs '
                'and the supplied paint probes were excluded from the camera fit. '
                'Ice errors measure distance to projected lines and circles. These are conditional '
                'image diagnostics under the rink prior.')


def anchors(ids, cam, center, moving, rate=25.):
    stride = samples(rate,.16 if moving else 1.)
    for k in np.unique(np.r_[np.arange(0,len(ids),stride),len(ids)-1]):
        row = dict(frame=int(ids[k]),angles_deg=np.rad2deg(cam[k,:3]).round(7).tolist(),
                   focal_px=round(float(np.exp(cam[k,3])),4),k=round(float(cam[k,4]),8))
        if moving:
            row['center'] = center[k].round(7).tolist()
        yield row


def register():
    t = timeline()
    d = load('program.json')
    profile = load('ice-project.json')
    info = load('meta.json')
    clip_sha = sha('input.mp4') if Path('input.mp4').is_file() else profile['source_sha256']
    if not(d['sha256']==info['clip_sha256']==profile['source_sha256']==clip_sha):
        raise ValueError('Project video mismatch')
    if isinstance(profile.get('camera_binding'), dict):
        from ice.cameras import register_bound_camera
        reg_info = register_bound_camera('.', camera_spec=profile['camera_binding'])
        cameras = read()
        assert np.array_equal(cameras.ids, t.frames)
        assert np.isfinite(cameras.center[cameras.valid]).all()
        assert np.isnan(cameras.center[~cameras.valid]).all()
        report = dict(
            views=[],
            sha256=d['sha256'],
            venue_id=cameras.venue.venue_id,
            camera_model=cameras.model.metadata_dict(),
            camera_digest=reg_info['camera_digest'],
            samples=len(t.t),
            valid_samples=int(cameras.valid.sum()),
            dissolve_samples=int(cameras.dissolve.sum()),
            board_px=None,
            floor_px=None,
            notes='Bound external camera calibration table aligned once to effective exposure clock.',
        )
        save('work/camera_test.json', report)
        print('bound camera valid:', report['valid_samples'], 'kind:', cameras.model.kind)
        return
    validate(d,t)
    home = venue_dir(profile['venue_id'])
    ref = load(home/'venue.json')
    if not np.allclose(d['dimensions'],ref['dimensions_m']):
        raise ValueError('Venue changed')
    d['name'] = info['skater_name']+' · '+info['segment_id']
    d['venue_id'] = ref['venue_id']
    d['calibration'] = dict(venue='../../../../venues/'+ref['venue_id']+'/venue.json',
                            observations='results/validation/camera_test.json',
                            full_rate='results/cameras.csv',
                            convention='Anchor angles in degrees. Control priors are [pan, tilt, roll, focal_px, k, Cx, Cy, Cz].')
    records, grouped, boards, ice = [], {}, [], []
    rays,paint = [],[]
    for j,v in enumerate(d['views']):
        a,b = v['range']
        if v['type']=='closeup':
            continue
        moving = v['type'] in ('floor','moving')
        prefix = 'moving' if moving else 'fixed'
        stem = f'work/{prefix}_{a}'
        stats = load(stem+'.json')
        with np.load(stem+'.npz') as data:
            ids,cam,c,dim = (data[k] for k in ('ids','cam','center','dim'))
            if not (np.array_equal(ids,t.frames[(t.frames>=a)&(t.frames<b)]) and
                    np.allclose(dim,d['dimensions']) and np.isfinite(cam).all() and
                    np.isfinite(c).all() and np.all(np.abs(cam[:,1])<np.pi/2) and
                    np.max(np.abs(cam[:,4]))<.15 and np.min(c[...,2])>0 and
                    len(ids)==len(cam)==stats['samples'] and v['id']==stats['id']):
                raise ValueError(f'Inconsistent geometry in shot {j}')
            if not moving:
                v['center'] = c.round(7).tolist()
                if not np.allclose(c,ref['cameras'][v['id']]['center_m'],atol=.001):
                    raise ValueError(f'Unshared camera {j}')
            (ice if moving else boards).append(data['probe_px'])
            if 'ice_px' in data:
                paint.append(data['ice_px'])
                rays.append(data['ray_px'])
        v['anchors'] = list(anchors(ids,cam,c,moving,t.rate))
        grouped.setdefault(v['id'],[]).append((ids,cam,np.broadcast_to(c,(len(ids),3))))
        records.append(dict(shot=j,range=v['range'],anchor_count=len(v['anchors']),**stats))
    for key,rows in grouped.items():
        frames,cam,center = [np.concatenate(z) for z in zip(*rows)]
        np.savez('work/anchor_'+key+'.npz',ids=frames,center=center,cam=cam,dim=d['dimensions'])
    save('program.json',d)
    combine('anchor',False)
    cameras = read()
    assert np.array_equal(cameras.ids,t.frames)
    assert np.isfinite(cameras.center[cameras.valid]).all() and np.isfinite(cameras.cam[cameras.valid]).all()
    assert np.isnan(cameras.center[~cameras.valid]).all()
    report = dict(views=records,sha256=d['sha256'],venue_id=ref['venue_id'],samples=len(t.t),
                  valid_samples=int(cameras.valid.sum()),dissolve_samples=int(cameras.dissolve.sum()),
                  board_px=summarize(np.concatenate(boards)),floor_px=summarize(np.concatenate(ice)) if ice else None,
                  notes=('At 1920 x 1080 px. Every seventh board column and every fourth ice feature ID '
                         'are reserved. Atlas checks use geometrically consistent matches. These are '
                         'conditional image residuals under a rink prior, not independent 3D accuracy.'))
    if paint:
        report.update(heldout_ice_normal_px=summarize(np.concatenate(paint)),
                      heldout_rays_px=summarize(np.concatenate(rays)),
                      notes=SURVEY_NOTES)
    if ref.get('static_adjustment'):
        from .probes import observed_report
        report = observed_report(Path('.'), report)
    save('work/camera_test.json',report)
    print('valid:',report['valid_samples'],'board:',report['board_px'],'ice:',report['floor_px'])


if __name__ == '__main__':
    register()
