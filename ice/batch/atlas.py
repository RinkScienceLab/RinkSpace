"""Build or verify the shared PTZ atlas against the exported camera tracks.

The joint survey gives a starting lens path. The final per-shot adjustment
can move individual frames, especially at cuts and acquisition gaps. Only
the latter path belongs in the lookup atlas and in the ice mosaics.
"""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from ice.ptz import angles, basis, project
from ice.timeline import samples
from ice.util import project_frames, read_many
from . import load, save, series, sha, slug, venue_dir
from .venue import features


STRIDE = 100_000  # Key in the seven-column point table, not a time step.


@dataclass
class Shot:
    folder: Path
    offset: int
    ids: np.ndarray
    camera: np.ndarray


def lens(rotation, focal, distortion):
    """Recover the PTZ convention from world-to-camera matrices."""
    r = np.asarray(rotation, dtype=float)
    cam = np.column_stack((np.arctan2(r[:,2,0], r[:,2,1]),
                           np.arctan2(-r[:,2,2], np.linalg.norm(r[:,2,:2], axis=1)),
                           np.arctan2(-r[:,0,2], -r[:,1,2]), np.log(focal), distortion))
    if not np.isfinite(cam).all() or not np.allclose(basis(cam), r, rtol=0, atol=1.e-6):
        raise ValueError('Invalid exported lens path')
    return cam


def tracks(base, home, venue):
    """Join by clip and original frame IDs. Does not need a work directory."""
    if venue['registration'] != 'surveyed_ptz' or venue['venue_id'] != home.name:
        raise ValueError('A joint PTZ survey is required')
    by_camera = {slug(name): [] for name in venue['cameras']}
    index = venue.get('atlas_index')
    if index is None:
        names = sorted(p.parent.name for p in base.glob('*/meta.json'))
        index = venue['atlas_index'] = {str(i): name for i, name in enumerate(names)}
    if len(set(index.values())) != len(index) or set(index) != set(map(str, range(len(index)))):
        raise ValueError('Duplicate or invalid atlas source index')
    for i, name in index.items():
        p = base / slug(name)
        profile = load(p/'program.json')
        clip = profile['sha256']
        ref = venue['controls'][clip]
        file = (home/ref['file']).resolve()
        if (not file.is_relative_to(home.resolve()) or sha(file) != ref['sha256']
                or profile['venue_id'] != home.name or sha(p/'input.mp4') != clip
                or load(p/'results/schema.json')['source_sha256'] != clip):
            raise ValueError('Survey, clip or export mismatch in '+name)
        with np.load(p/'results/pose.npz') as pose:
            ids, valid = pose['view_to_source'], pose['camera_ok'].astype(bool)
            labels, shot = pose['camera_name'], pose['shot']
            centers = pose['camera_centre']
            cam = lens(pose['camera_R'][valid], pose['camera_focal'][valid], pose['camera_distortion'][valid])
        offset = STRIDE*int(i)
        if (not np.all(np.diff(ids)>0) or ids[0]<0 or ids[-1]>=STRIDE
                or offset+int(ids[-1])>2**24):
            raise ValueError('Source IDs must fit the atlas key exactly')
        for j, view in enumerate(profile['views']):
            a, b = view['range']
            mask = (ids>=a) & (ids<b)
            if not np.array_equal(shot==j, mask) or not np.all(valid[mask] == (view['type']=='ptz')):
                raise ValueError(f'Invalid PTZ interval at {name} {a}')
            if view['type']=='closeup':
                continue
            key = view['id']
            center = venue['cameras'][key]['center_m']
            if (not mask.any() or not np.all(labels[mask]==key)
                    or not np.allclose(centers[mask], center, atol=1.e-6, rtol=0)):
                raise ValueError('Unshared optical center at '+key)
            by_camera[key].append(Shot(p, offset, ids[mask], cam[mask[valid]]))
    for key, shots in by_camera.items():
        ref = venue['cameras'][key]
        if len(shots) != ref['shots'] or sum(len(s.ids) for s in shots) != ref['samples']:
            raise ValueError('Incomplete survey set for '+key)
    return by_camera


def ray_errors(points, shots):
    """Project stored unit bearings through the published lens at each frame."""
    keys = np.concatenate([s.offset+s.ids for s in shots])
    order = np.argsort(keys)
    if len(np.unique(keys)) != len(keys) or not np.isin(points[:,0], keys).all():
        raise ValueError('Missing or ambiguous camera frame in atlas')
    rows = order[np.searchsorted(keys[order], points[:,0])]
    cam = np.vstack([s.camera for s in shots])[rows]
    pan, tilt = points[:,1:3].astype(float).T
    rays = np.column_stack((np.sin(pan)*np.cos(tilt), np.cos(pan)*np.cos(tilt), -np.sin(tilt)))
    err = np.linalg.norm(project(rays, cam, np.zeros(3)) - points[:,3:5], axis=1)
    return err, np.abs(cam[:,3]-points[:,6])


def verify(home, venue, by_camera):
    """Check the complete portable atlas, not only a sample of its keys."""
    results = {}
    for spec in venue['orthomosaics'].values():
        image = (home/spec['image']).resolve()
        if not image.is_relative_to(home.resolve()) or sha(image) != spec['sha256']:
            raise ValueError('Changed orthomosaic')
    for key, shots in by_camera.items():
        spec = venue['cameras'][key]
        path = (home/spec['atlas']).resolve()
        if not path.is_relative_to(home.resolve()) or sha(path) != spec['atlas_sha256']:
            raise ValueError('Changed feature atlas at '+key)
        with np.load(path) as data:
            points = data['features']
            if (points.shape != (spec['atlas_rays'], 7) or not np.isfinite(points).all()
                    or len(np.unique(points[:,0])) != spec['atlas_keyframes']
                    or data['descriptors'].shape != (len(points), 128)):
                raise ValueError('Invalid point table at '+key)
        error, focal = ray_errors(points, shots)
        # Bearings, pixels and log focal lengths were quantized to float32.
        if not (error.max()<.03 and focal.max()<1.e-6):
            raise ValueError('Atlas no longer agrees with the published cameras at '+key)
        results[key] = dict(points=len(points), frames=spec['atlas_keyframes'],
                            rms_px=float(np.sqrt(np.mean(error**2))), max_px=float(error.max()))
    return results


def build_points(path, shots, boxes):
    tasks = []
    for s in shots:
        ids = np.intersect1d(s.ids, np.load(s.folder/'work/keys.npy'))[::4]
        tasks.extend((s, f, s.camera[j]) for f,j in zip(ids, np.searchsorted(s.ids, ids)))

    def one(task):
        s, f, cam = task
        k, desc = features(s.folder/'work/sift'/f'{f}.npz', f, boxes[s.folder], 435)
        ray = angles(k[:,:2], np.broadcast_to(cam, (len(k), 5)))
        points = np.column_stack((np.full(len(k), s.offset+f), ray, k[:,:3], np.full(len(k), cam[3])))
        return points.astype('f'), desc

    points, desc = zip(*read_many(tasks, one))
    table = np.vstack(points)
    np.savez_compressed(path, features=table, descriptors=np.vstack(desc))
    return dict(atlas='orthomosaics/'+path.name, atlas_sha256=sha(path),
                atlas_rays=len(table), atlas_keyframes=len(np.unique(table[:,0])))


def ice_grid(dimensions, resolution):
    length, width, radius = dimensions
    x = np.arange(round(length*resolution), dtype='f')/resolution - length/2
    y = width/2 - np.arange(round(width*resolution), dtype='f')/resolution
    x,y = np.meshgrid(x,y)
    dx = np.maximum(0, np.abs(x)-(length/2-radius))
    dy = np.maximum(0, np.abs(y)-(width/2-radius))
    return np.stack((x,y,np.zeros_like(x)), axis=-1), dx**2+dy**2 < (radius-.06)**2


def ice_image(shots, center, boxes, grid, inside, stride):
    """Inverse-project the rink plane, masking captions, skater and off-ice pixels."""
    center = np.array(center, dtype='f')
    probes = grid[::12,::12]
    total = np.zeros_like(grid)
    counts = np.zeros_like(inside, dtype='f')

    tasks = [(s,j) for s in shots for j in range(0,len(s.ids),stride)]
    def frames():
        from itertools import groupby
        # Preserve accumulation order and close the previous project's
        # decoder before allocating buffers for another clip.
        for folder, group in groupby(tasks, key=lambda row: row[0].folder):
            with project_frames(folder) as source:
                def read(task):
                    s, j = task
                    f = s.ids[j]
                    im = source(f)
                    if im.shape[:2] != (1080, 1920):
                        raise ValueError(f'Expected a full-size image in {folder.name} at {f}')
                    return im, boxes[folder][f, :4], s.camera[j].astype('f')
                yield from read_many(group, read)

    for im, box, cam in frames():
        forward = basis(cam)[2]
        uv = project(probes, cam, center)
        near = np.max(np.abs(uv-[960,540])/[960,540], axis=-1)<1.15
        row,col = np.where(near & ((probes-center)@forward>1.))
        if not len(row):
            continue
        area = np.s_[max(0,12*row.min()-18):12*row.max()+18,
                     max(0,12*col.min()-18):12*col.max()+18]
        pixels = project(grid[area], cam, center).astype('f')
        x,y = np.moveaxis(pixels,-1,0)
        bx,by,bw,bh = box
        hidden = ((np.abs(x-bx)<.53*bw+14) & (np.abs(y-by)<.54*bh+18))
        hidden |= ((x<562)&(y<280)) | ((x>1620)&(y>907))
        valid = inside[area] & ~hidden & ((grid[area]-center)@forward>1.)
        bgr = cv2.remap(im, pixels, None, cv2.INTER_LINEAR)
        # A grid cell near the optical plane can project arbitrarily far
        # outside the frame. Saturate the falloff before raising to a power.
        distance = np.maximum(np.abs(x-960)/960, np.abs(y-540)/540)
        weight = 1 - np.where(valid, distance.clip(0,1), 1.)**6
        weight *= ((bgr.min(axis=2).astype('f')-120)/30).clip(0,1)*np.exp((cam[3]-8.2)*.6)
        total[area] += bgr*weight[:,:,None]
        counts[area] += weight
    return (total/counts.clip(1.e-7)[:,:,None]).clip(0,255).astype('uint8'), counts, len(tasks)


def build(home, venue, by_camera, resolution=40):
    out = home/'orthomosaics'
    out.mkdir(exist_ok=True)
    folders = {s.folder for shots in by_camera.values() for s in shots}
    boxes = {}
    for p in folders:
        if load(p/'work/probe.json')['sha256'] != load(p/'program.json')['sha256']:
            raise ValueError('Unrelated image cache in '+p.name)
        boxes[p] = np.load(p/'work/boxes.npy')
    grid, inside = ice_grid(venue['dimensions_m'], resolution)
    total, density = np.zeros_like(grid), np.zeros_like(inside, dtype='f')
    stride = samples(venue['sample_hz'], .32)
    mosaics = {}

    def record(name, photo, weight, count):
        valid = (weight>.04) & inside
        photo[~valid] = 0
        path = out/(name+'.jpg')
        if not valid.any() or not cv2.imwrite(str(path), photo, [cv2.IMWRITE_JPEG_QUALITY,97]):
            raise ValueError('Empty or unwritable ice mosaic for '+name)
        mosaics[name] = dict(image='orthomosaics/'+path.name, sha256=sha(path),
                             top_left_m=grid[0,0,:2].tolist(), px_per_m=resolution,
                             frames=count, coverage=float(valid[inside].mean()))

    for key, shots in by_camera.items():
        spec = venue['cameras'][key]
        spec.update(build_points(out/(key+'.npz'), shots, boxes))
        cam = np.vstack([s.camera for s in shots])
        focal = np.exp(cam[:,3])
        def spread(x):
            return np.percentile(x,[0,50,100],axis=0).tolist()
        spec.update(focal_px=spread(focal), k=spread(cam[:,4]), roll_deg=spread(np.degrees(cam[:,2])),
                    angles_deg=spread(np.degrees(cam[:,:2])),
                    lens_samples=[[float(np.median(focal[i])),float(np.median(cam[i,4]))]
                                  for i in np.array_split(np.argsort(focal), min(20,len(cam)))])
        im, den, n = ice_image(shots, spec['center_m'], boxes, grid, inside, stride)
        # Suppress glare when merging different incidence angles.
        weight = np.sqrt(den)*((249-im.max(2).astype('f'))/27).clip(.04,1)
        total += im*weight[:,:,None]
        density += weight
        record(key, im, den, n)
        print(key, n, 'exposures,', spec['atlas_rays'], 'rays', flush=True)
    blend = total/density.clip(1.e-7)[:,:,None]
    record('fused', blend.clip(0,255).astype('uint8'), density, sum(m['frames'] for m in mosaics.values()))
    venue['orthomosaics'] = mosaics
    venue['atlas_id_rule'] = '100000 * programme index + zero-based frame'
    venue['atlas_step'] = stride
    venue['atlas_tracks'] = {p.name:sha(p/'results/cameras.csv') for p in sorted(folders)}
    venue['atlas_check'] = verify(home, venue, by_camera)


def audit(base, rebuild=False):
    """Only publish after all cameras in the survey have been rebuilt and tested."""
    home = venue_dir(load(base.parent/'event.json')['venue_id'])
    venue = load(home/'venue.json')
    by_camera = tracks(base, home, venue)
    if rebuild:
        with TemporaryDirectory(dir=home, prefix='.atlas-') as tmp:
            stage = Path(tmp)
            build(stage, venue, by_camera)
            (home/'orthomosaics').mkdir(exist_ok=True)
            for path in (stage/'orthomosaics').iterdir():
                path.replace(home/'orthomosaics'/path.name)
            save(home/'venue.json', venue)
    for shots in by_camera.values():
        for p in {s.folder for s in shots}:
            if sha(p/'results/cameras.csv') != venue['atlas_tracks'][p.name]:
                raise ValueError('Camera track changed in '+p.name)
    return verify(home, venue, by_camera)


if __name__ == '__main__':
    import argparse
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('event')
    parser.add_argument('segment')
    parser.add_argument('--rebuild', action='store_true', help='Regenerate atlas and ice pixels after registration')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(1):
        print(audit(series(args.event, args.segment), args.rebuild))
