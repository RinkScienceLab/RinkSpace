"""Extract portable camera priors, labelled landmarks and a static ray atlas.

Run against a solved, registered source project. Source caches are read only.
Ray descriptors are for background retrieval, never for the athlete or captions.
"""
from pathlib import Path
import numpy as np
import cv2
from ice.ptz import angles, project, basis, CENTER
from ice.rink import wall_xy
from ice.features import mask_points
from ice.util import project_frames, read_many
from . import load, save, sha, venue_dir


def features(path, i, boxes, count=700):
    with np.load(path) as data:
        k, d = data['k'], data['d']
    valid = mask_points(i, k[:,:2], boxes)
    k, d = k[valid], d[valid]
    order = np.argsort(-k[:,3]*np.minimum(k[:,2],10)**.42)
    _, unique = np.unique(np.round(k[order,0])+4000*np.round(k[order,1]),return_index=True)
    indices = order[np.sort(unique)[:count]]
    f = d[indices].astype('f')
    f = np.sqrt(f/np.maximum(1,f.sum(axis=1,keepdims=True)))
    return k[indices],np.minimum(255,np.rint(f*380)).astype('uint8')


def atlas(work, out, ids, cam, boxes):
    samples = np.intersect1d(ids,np.load(work/'keys.npy'))
    info, desc = [], []
    for f in samples:
        k, d = features(work/'sift'/f'{f}.npz',f,boxes,660)
        c = cam[np.searchsorted(ids,f)]
        rays = angles(k[:,:2],np.broadcast_to(c,(len(k),5)))
        info.append(np.column_stack((np.full(len(k),f),rays,k[:,:3],np.full(len(k),c[3]))))
        desc.append(d)
    np.savez_compressed(out,features=np.vstack(info).astype('f'),descriptors=np.vstack(desc))
    print(out.name, len(samples),sum(map(len,desc)),flush=True)


def mosaic(work, dst, ids, cam, center, boxes, bounds, step, res=100):
    x0,y1,x1,y0 = bounds
    x,y = np.meshgrid(np.arange(round((x1-x0)*res))/res+x0,y1-np.arange(round((y1-y0)*res))/res)
    xyz = np.stack([x,y,np.zeros_like(x)],axis=-1).astype('f')
    probes = xyz[::36,::36].reshape(-1,3)
    ix = np.arange(0,len(ids),step)
    p = project(probes[None],cam[ix,None],center)
    inside = np.max(np.abs(p-CENTER)/[960,540],axis=-1)<1.
    ix = ix[inside.mean(1)>.025]
    accum = np.zeros_like(xyz)
    den = np.zeros_like(xyz[:,:,0])
    def frames():
        with project_frames(work.parent) as source:
            yield from read_many(ids[ix], source)
    for j,im in zip(ix,frames()):
        c = cam[j].astype('f')
        uv = project(xyz,c,center).astype('f')
        use = mask_points(ids[j],uv.reshape(-1,2),boxes).reshape(x.shape)
        use &= (xyz-center)@basis(c)[2]>1
        pixels = cv2.remap(im,uv,None,cv2.INTER_LINEAR)
        w = (1.12-np.maximum(abs(uv[:,:,0]-960)/960,abs(uv[:,:,1]-540)/540)**4).clip(0,1)
        w *= use * np.exp((c[3]-8.3)*.9) * np.clip((251.-pixels[:,:,2])*.033,.05,1)
        accum += pixels*w[:,:,None]
        den += w
    photo = np.clip(accum/np.maximum(den[:,:,None],1.e-8),0,255).astype('uint8')
    if not cv2.imwrite(str(dst),photo,[cv2.IMWRITE_JPEG_QUALITY,97]):
        raise OSError(dst)
    return dict(image='orthomosaics/'+dst.name,top_left_m=[x0,y1],px_per_m=res,
                frames=len(ix),coverage=float((den>0).mean()))


def extract(src, venue_id):
    src = Path(src).resolve()
    work = src/'work'
    dst = venue_dir(venue_id)
    ortho = dst/'orthomosaics'
    ortho.mkdir(exist_ok=True,parents=True)
    base,ctrl = load(src/'program.json'),load(src/'control.json')
    probe = load(work/'probe.json')
    cadence = load(work/'cadence.json')
    if base['sha256'] != sha(src/'input.mp4') or base['sha256'] != probe['sha256']:
        raise ValueError('Source and calibration do not match')
    previous = load(dst/'venue.json') if (dst/'venue.json').is_file() else {}
    if previous and previous.get('source_sha256')!=base['sha256']:
        raise ValueError('Choose a separate venue ID for a different source')
    reg = load(work/'registration.json')
    boxes = np.load(work/'boxes.npy')
    info = dict(schema=1,venue_id=venue_id,source_sha256=base['sha256'],
                axes='metres, +X long axis to screen right from main, +Y away from main, +Z up, ice Z=0',
                image_px=[1920,1080],principal_px=[960,540],projection='ice.ptz, radial division per 1e6 px²',
                dimensions_m=[*reg['scale_prior'],reg['corner_radius_m']],wall_top_m=reg['wall_top_m'],
                broadcast_fps=probe['fps'],sample_hz=cadence['sample_rate'],
                repeat_period=cadence['audit'].get('period'),acquisition_offset_unit='effective samples',
                cuts_prior=[{k:v.get(k,0) for k in ('id','type','acquisition_offset')} for v in base['views']],
                cameras={},landmarks_m={},orthomosaics={},
                limitations='Monocular registered geometry under a rink-size prior. The controls are not surveyed truth.')
    for key in ('main','low','wide','overhead'):
        d = np.load(work/f'registered_{key}.npz')
        ids,cam,center = d['ids'],d['cam'],d['center']
        f = np.exp(cam[:,3])
        row = info['cameras'][key] = dict(
            samples=len(ids),type='ptz' if center.ndim==1 else 'moving',
            center_m=np.median(np.broadcast_to(center,(len(ids),3)),axis=0).tolist(),
            focal_px=np.percentile(f,[0,50,100]).tolist(),
            k=np.percentile(cam[:,4],[0,50,100]).tolist(),
            roll_deg=np.percentile(np.degrees(cam[:,2]),[0,50,100]).tolist(),
            angles_deg=np.degrees(np.percentile(cam[:,:2],[0,50,100],axis=0)).tolist())
        if key in ('main','low'):
            row['lens_samples'] = []
            for part in np.array_split(np.argsort(f),18):
                row['lens_samples'].append([float(np.median(f[part])),float(np.median(cam[part,4]))])
            row['atlas'] = f'orthomosaics/{key}.npz'
            atlas(work,dst/row['atlas'],ids,cam,boxes)
            if key=='main':
                info['kickplate_m'] = float(d['kickplate'])
                for m in base['panel_points']:
                    obs = np.asarray(m[key])
                    ii = np.searchsorted(ids,obs[:,0])
                    theta = np.median(angles(obs[:,1:],cam[ii])[:,0])
                    xy = wall_xy(theta,center,d['dim'])[0]
                    info['landmarks_m']['board_'+m['id']] = [*xy.tolist(),float(d['kickplate'])]
        else:
            row['center_extents_m'] = np.percentile(center,[0,100],axis=0).tolist()
            # These are the same control points after the original gauge refinement.
            rows = [(int(i),k,pix) for i,r in ctrl[key].items() for k,pix in r.items()]
            for (frame,k,pix),mark in zip(rows,d['marks'],strict=False):
                if not (mark[0]==frame and np.allclose(mark[-2:],pix)):
                    raise ValueError('Unexpected original mark order')
                info['landmarks_m']['paint_'+k] = mark[1:4].tolist()
        examples = [int(ids[x]) for x in np.linspace(0,len(ids)-1,5,dtype=int)]
        row['references'] = []
        with project_frames(src) as source:
            for i in examples:
                j = np.searchsorted(ids,i)
                file = ortho/f'{key}_{i:05}.jpg'
                original = work/'frames'/f'{i:05}.jpg'
                if original.is_file():
                    file.write_bytes(original.read_bytes())
                else:
                    if not cv2.imwrite(str(file), source(i), [cv2.IMWRITE_JPEG_QUALITY, 97]):
                        raise OSError(file.name)
                row['references'].append(dict(image='orthomosaics/'+file.name,frame=i,
                    angles_deg=np.degrees(cam[j,:3]).tolist(),focal_px=float(f[j]),k=float(cam[j,4]),
                    center_m=(center if center.ndim==1 else center[j]).tolist()))
    d = np.load(work/'registered_main.npz')
    for label,bounds,step in [('center',[-6,8,8,-6],18),('left',[-23,4,-10,-4],5),('right',[10,4,24,-4],9)]:
        info['orthomosaics'][label] = mosaic(work,ortho/f'{label}.jpg',d['ids'],d['cam'],d['center'],
                                              boxes,bounds,step)
        print(label,info['orthomosaics'][label],flush=True)
    # Ground control labels and extra cameras can come from later programs.
    # Rebuilding the base atlases must not discard those measurements.
    if previous:
        info['cameras'] = {**previous['cameras'],**info['cameras']}
        info['landmarks_m'] = {**previous['landmarks_m'],**info['landmarks_m']}
        info = {**previous,**info}
    save(dst/'venue.json',info)
    return info
