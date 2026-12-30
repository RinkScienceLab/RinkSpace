"""Check the default v2 edit and the visible rig on both sides of every shot boundary."""
import argparse
from pathlib import Path
import numpy as np

from .playback import browser, call, until
from ice.batch import load, save, sha
from ice.batch.browser import ready, seek
from ice.batch.comparison import blade_test, blade_samples
from ice.batch.illustration import assets
from ice.batch.integrity import boundary_samples


def run(root, channel='chrome', stills=None, frames=()):
    schema = load(root/'results/schema.json')
    w = schema['display_window']
    first, last = w['clip_frames']
    digest = sha(root/'results/pose.npz')
    record = root/'logs/verification.json'
    check = load(record) if record.is_file() else {}
    samples = set(frames)
    with np.load(root/'results/pose.npz', allow_pickle=False) as pose:
        data = {k:pose[k] for k in ('pts','source_to_view','view_to_capture','camera_count',
                                    'body','hand','rocker','capture_flags')}
        if check.get('outputs', {}).get('pose.npz') == digest and 'axial' in check:
            ordered = blade_test(pose, load(root/'annotations/blades.json'))
            samples.update(blade_samples(check['axial'], ordered))
    if stills:
        stills.mkdir(parents=True, exist_ok=True)
    take = data['view_to_capture'][data['source_to_view']]
    if any(f < 0 or f >= len(take) for f in samples):
        raise ValueError('Requested inspection frame outside the source clip')
    samples.update(boundary_samples(w, take))
    max_error = 0.
    with browser(folder=root/'replay', channel=channel, w=1280, h=800) as page:
        ready(page)
        assert call(page,'return [s.f,media.displayStart,media.displayEnd]') == [first,first,last]
        # Read the rendered geometry. The bottom of the rail sits below z=0.
        boards = np.array(call(page, """
            return Array.from(stage.rink.boards.geometry.attributes.position.array);
        """)).reshape(-1, 3)
        length, width, radius = schema['rink_length_width_radius_m']
        actual_top = float(boards[:, 2].max())
        np.testing.assert_allclose(np.ptp(boards[:, :2], axis=0), [length, width], atol=3.e-6, rtol=0.)
        q = np.maximum(0., abs(boards[:, :2]) - [length/2-radius, width/2-radius])
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), radius, atol=3.e-6, rtol=0.)
        if schema.get('wall_top_m') is not None:
            assert abs(actual_top-schema['wall_top_m']) < 1.e-6
        call(page,"media.v.muted=true; Ice.mode('split'); Ice.camera('follow');")
        ready(page)
        for f in sorted(samples):
            seek(page,f,data)
            u = take[f]
            row = call(page, """
                const b=stage.body, u=s.u;
                const points=q=>q.map(v=>[v.x,v.y,v.z]);
                return {visible:!!(b.g.visible&&b.legs.visible&&b.coat.visible&&a.visible[u]),
                    body:points(b.p),hand:b.handPoints.map(points),rocker:b.steel.map(points),
                    measured:a.good[u],cameras:a.approx[u],flags:a.captureFlags[u],
                    label:!$('worldNote').hidden, index:b.index, lost:stage.gfx.getContext().isContextLost()};
            """)
            assert row['visible'] and not row['lost'] and row['index']==data['source_to_view'][f]
            assert row['cameras']==int(data['camera_count'][u])
            assert row['flags']==int(data['capture_flags'][u])
            assert bool(row['measured'])==bool(row['cameras'])
            if row['flags']&65536:
                assert row['label'] and not row['measured']
            if w.get('board_hold') and w['board_hold']['start_u'] <= u <= w['u'][1]:
                assert call(page, """
                    const r=stage.rink, b=r.reverse;
                    return b.visible&&b.geometry===r.boards.geometry&&b.material.transparent&&
                        b.material.side===THREE.BackSide&&!b.material.depthWrite&&b.material.opacity>0;
                """), ('Invisible near wall at contact', f)
            for name in ('body','hand','rocker'):
                error = abs(np.array(row[name])-data[name][u]).max()
                assert error < .00051, (name,f,error)
                max_error = max(float(error),max_error)
            if stills:
                page.screenshot(path=str(stills/(root.name+'-'+str(f)+'.png')))
        # End of the reviewed window may precede the last sample of the film.
        seek(page, max(first,last-8), data)
        call(page, 'media.play();')
        until(page, f'!Ice.s.playing && Ice.s.f==={last}')
        ready(page)
        call(page, 'media.play();')
        until(page, f'Ice.s.playing && Ice.s.f>={first} && Ice.s.f<{first+12}')
        call(page, 'media.pause(false);')
        seek(page, 0, data)
        seek(page, len(take)-1, data)
    assert digest == sha(root/'results/pose.npz')
    return dict(sha256=sha(root/'input.mp4'),channel=channel,passed=True,
                clip_frames=[first,last],samples=sorted(samples),max_component_error_m=max_error,
                wall_top_m=actual_top,viewer_files=assets(root),pose_sha256=digest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--channel',choices=('chrome','msedge'),default='chrome')
    parser.add_argument('--stills',type=Path)
    parser.add_argument('--frame',type=int,action='append',default=[],
                        help='also inspect this zero-based source frame (repeatable)')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--full', action='store_true',
                        help='also check every source PTS and the full video alongside WebGL at 1x')
    args = parser.parse_args()
    record = run(args.root,args.channel,args.stills,args.frame)
    if args.out:
        save(args.out,record)
    print('PASS',args.root.name,record['channel'],record['clip_frames'],
          len(record['samples']),'samples. Max error (m)',record['max_component_error_m'])
    if args.full:
        # Individual replay checks also work on mixed-scope segments.
        # Leave the segment's publication policy and metadata unchanged.
        from ice.batch.cli import live_checks, playback
        from ice.batch.present import present
        root = args.root.resolve()
        if args.channel == 'chrome':
            live_checks(root)
        playback(root, args.channel)
        present(root, args.channel)
