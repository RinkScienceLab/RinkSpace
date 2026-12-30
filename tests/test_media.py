"""Offline fixtures for interleaved streams and frame-exact cutting."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import av
import numpy as np

from ice.batch import sha
from ice.batch.media import (_restore_delimiters, audio_alignment, decoded_pictures,
                             evidence, no_audio, remux, verify)


def encode(path, *, silent=False):
    """Five closed GOPs, alternating presentation order, non-aligned AAC."""
    with av.open(str(path), 'w') as out:
        v = out.add_stream('libx264', rate=50)
        v.width, v.height = 128, 96
        v.pix_fmt = 'yuv420p'
        v.options = {'x264-params':'keyint=20:min-keyint=20:scenecut=0:bframes=3:b-adapt=0'}
        a = out.add_stream('aac', rate=48000)
        a.layout = 'stereo'
        for i in range(100):
            image = np.full((96,128,3), i*2, dtype='uint8')
            image[:, i:i+12] = 240-i
            f = av.VideoFrame.from_ndarray(image, format='rgb24')
            f.time_base, f.pts = Fraction(1,50), i
            out.mux(v.encode(f))
            t = np.arange(i*960,(i+1)*960)
            tone = np.zeros_like(t) if silent else np.sin(t*2*np.pi*431/48000)
            g = av.AudioFrame.from_ndarray(np.vstack((tone,tone)).astype('f'),format='fltp',layout='stereo')
            g.time_base, g.pts, g.sample_rate = Fraction(1,48000), i*960, 48000
            out.mux(a.encode(g))
        out.mux(v.encode())
        out.mux(a.encode())


def decode(path):
    with av.open(str(path)) as src:
        return [(f.pts*f.time_base,f.to_ndarray(format='gray')) for f in src.decode(video=0)]


def extract_track(source, path, kind):
    with av.open(str(source)) as src, av.open(str(path),'w') as dst:
        stream = getattr(src.streams,kind)[0]
        out = dst.add_stream_from_template(stream,opaque=True)
        for packet in src.demux(stream):
            if packet.pts is not None:
                packet.stream = out
                dst.mux(packet)


@skipUnless('libsvtav1' in av.codecs_available, 'AV1 encoder unavailable')
class VideoOnly(TestCase):
    def test_av1_keeps_temporal_delimiters_and_rejects_other_edits(self):
        with TemporaryDirectory() as d:
            source,clip = (Path(d)/s for s in ('av1.mp4','input.mp4'))
            with av.open(str(source),'w',options={'movflags':'+faststart'}) as out:
                v = out.add_stream('libsvtav1',rate=50)
                v.width,v.height,v.pix_fmt = 128,96,'yuv420p'
                v.options = {'preset':'11','svtav1-params':'lp=1:lookahead=0'}
                for i in range(16):
                    image = np.full((96,128,3),i*10,dtype='uint8')
                    image[:,i:i+10] = 240
                    frame = av.VideoFrame.from_ndarray(image,format='rgb24')
                    frame.time_base,frame.pts = Fraction(1,50),i
                    out.mux(v.encode(frame))
                out.mux(v.encode())
            with av.open(str(source)) as src:
                payloads = [bytes(p) for p in src.demux(video=0) if p.pts is not None]
            # Simulate the optional delimiter on only some packets.
            td = b'\x12\x00'
            packets = [td+p if i%2 and not p.startswith(td) else p for i,p in enumerate(payloads)]
            before = sha(source)
            with self.assertRaises(ValueError):
                _restore_delimiters(source,packets[:-1]+[packets[-1]+b'\x00'])
            self.assertEqual(sha(source),before)
            _restore_delimiters(source,packets)
            remux(source,clip,0,320,audio=None)
            with av.open(str(clip)) as dst:
                self.assertEqual([bytes(p) for p in dst.demux(video=0) if p.pts is not None],packets)
            report = verify(clip,source,None,0,320)
            self.assertTrue(report['video']['identical_payload'])
            self.assertEqual(report['audio'],no_audio())
            self.assertEqual(decoded_pictures(clip,source,0,320)['identical'],16)


@skipUnless({'libx264','aac'} <= av.codecs_available, 'test MP4 encoders unavailable')
class Interleaved(TestCase):
    def test_data_cut_records_decoded_evidence_without_exposing_source_directory(self):
        from unittest.mock import patch
        from ice.batch import load, save
        from ice.batch.cli import media

        with TemporaryDirectory(prefix='ice # ') as directory:
            root = Path(directory)
            source,video = root/'src.mp4',root/'纯视频.mp4'
            encode(source)
            extract_track(source,video,'video')
            lib = root/'library'
            folder = lib/'events/venue/segment/item'
            save(folder/'meta.json',dict(venue_id='venue',validation_scope='data',
                source_broadcast=dict(name=video.name,sha256=sha(video)),
                source_audio=None,source_slice_s=[.4,1.6]))
            with patch('ice.batch.LIBRARY',lib):
                media([folder],None,source=video)
            audio = load(folder/'logs/audio_comparison.json')
            meta = load(folder/'meta.json')
            pictures = load(folder/'logs/decoded.json')
            packets = load(folder/'logs/media.json')
            self.assertIsNone(meta['source_audio'])
            self.assertEqual(audio['status'],'skipped')
            self.assertEqual(pictures['video']['identical'],60)
            self.assertIsNone(evidence(meta,packets,pictures,audio,60))
            for path in [*folder.rglob('*.json'),folder/'logs/mux.txt']:
                self.assertNotIn(root.name,path.read_text(encoding='utf-8'))

    def test_no_audio_is_explicit_and_video_is_still_verified(self):
        with TemporaryDirectory() as d:
            source,video,clip = (Path(d)/s for s in ('source.mp4','video.mp4','input.mp4'))
            encode(source)
            extract_track(source,video,'video')
            remux(video,clip,400,1600,audio=None)
            audit = verify(clip,video,None,400,1600)
            self.assertEqual(audit['audio'],no_audio())
            self.assertEqual(audit['audio']['status'],'skipped')
            self.assertTrue(audit['video']['identical_payload'])
            self.assertEqual(audit['video']['max_abs_pts_error_s'],0)
            picture = decoded_pictures(clip,video,400,1600)
            self.assertEqual(picture['identical'],60)
            digest = sha(video)
            meta = dict(clip_sha256=sha(clip),source_broadcast=dict(sha256=digest),source_audio=None,
                        source_frame_interval=[20,80],source_slice_s=[.4,1.6],source_fps=50.)
            decoded = dict(sha256=sha(clip),source_sha256=digest,video=picture)
            sound = dict(sha256=sha(clip),source_sha256=digest,**no_audio())
            self.assertIsNone(evidence(meta,audit,decoded,sound,60))
            with self.assertRaises(ValueError):
                evidence(meta,audit,decoded,dict(sound,packets=1),60)
            with self.assertRaises(ValueError):
                evidence(meta,audit,dict(decoded,source_sha256='other'),sound,60)
            with self.assertRaises(ValueError):
                evidence(meta,audit,decoded,sound,59)
            for invalid in (.02,float('nan')):
                altered = dict(picture,max_abs_pts_error_s=invalid)
                with self.assertRaises(ValueError):
                    evidence(meta,audit,dict(decoded,video=altered),sound,60)
            with self.assertRaises(ValueError):
                verify(clip,source,None,400,1600)
            with self.assertRaises(ValueError):
                verify(clip,video,None,400,1580)
            with self.assertRaises(ValueError):
                verify(clip,video,source,400,1600)
            with self.assertRaises(ValueError):
                remux(source,clip,400,1600,audio=None)

    def test_silent_track_keeps_repeated_packets_and_has_indeterminate_lag(self):
        with TemporaryDirectory() as d:
            source,clip = (Path(d)/s for s in ('silent.mp4','out.mp4'))
            encode(source,silent=True)
            remux(source,clip,400,1600)
            report = verify(clip,source,source,400,1600)
            self.assertTrue(report['audio']['identical_payload'])
            self.assertEqual(report['audio']['first_source_pts'],(19200//1024)*1024)
            self.assertEqual(report['audio']['max_abs_pts_error_s'],0)
            digest = sha(source)
            meta = dict(clip_sha256=sha(clip),source_broadcast=dict(sha256=digest),
                        source_audio=dict(sha256=digest),source_frame_interval=[20,80],
                        source_slice_s=[.4,1.6],source_fps=50.)
            decoded = dict(sha256=sha(clip),source_sha256=digest,video=decoded_pictures(clip,source,400,1600))
            sound = dict(sha256=sha(clip),source_sha256=digest,**audio_alignment(clip,source,400,1600))
            self.assertIsNone(sound['windows'][0]['delay_samples'])
            self.assertIsNone(evidence(meta,report,decoded,sound,60))
            with self.assertRaises(ValueError):
                verify(clip,source,None,400,1600)

    def test_split_audio_with_reordered_video(self):
        with TemporaryDirectory() as d:
            source,video,audio,clip = (Path(d)/s for s in ('src.mp4','v.mp4','a.m4a','out.mp4'))
            encode(source)
            extract_track(source,video,'video')
            extract_track(source,audio,'audio')
            remux(video,clip,400,1600,audio=audio)
            report = verify(clip,video,audio,400,1600)
            self.assertTrue(all(report[k]['identical_payload'] for k in ('video','audio')))
            self.assertEqual(report['audio']['max_abs_pts_error_s'],0)
            meta = dict(clip_sha256=sha(clip),source_broadcast=dict(sha256=sha(video)),
                        source_audio=dict(sha256=sha(audio)),source_frame_interval=[20,80],
                        source_slice_s=[.4,1.6],source_fps=50.)
            decoded = dict(sha256=sha(clip),source_sha256=sha(video),video=decoded_pictures(clip,video,400,1600))
            sound = dict(sha256=sha(clip),source_sha256=sha(audio),**audio_alignment(clip,audio,400,1600))
            self.assertEqual(evidence(meta,report,decoded,sound,60),0)
            shifted = [dict(w,delay_samples=1) for w in sound['windows']]
            for bad_sound in (dict(sound,samples=sound['samples']-1),dict(sound,windows=shifted),
                              dict(sound,windows=[]),dict(sound,window_samples=1)):
                with self.assertRaises(ValueError):
                    evidence(meta,report,decoded,bad_sound,60)
            for track in ('video','audio'):
                bad = dict(report[track],max_abs_pts_error_s=.02)
                with self.assertRaises(ValueError):
                    evidence(meta,{**report,track:bad},decoded,sound,60)
            with self.assertRaises(ValueError):
                evidence(meta,report,decoded,dict(sound,source_sha256=sha(video)),60)

    def test_cut_has_all_display_frames_and_original_packets(self):
        with TemporaryDirectory(prefix='ice # ') as d:
            orig = Path(d)/'原始.mp4'
            clip = Path(d)/'input.mp4'
            encode(orig)
            with av.open(str(orig)) as src:
                self.assertTrue(src.streams.video[0].codec_context.has_b_frames)
            remux(orig,clip,400,1600)
            report = verify(clip,orig,orig,400,1600)
            self.assertEqual(report['video']['source_frame_interval'],[20,80])
            for track in ('video','audio'):
                self.assertTrue(report[track]['identical_payload'])
                self.assertEqual(report[track]['max_abs_pts_error_s'],0)
            self.assertLess(report['audio']['first_source_pts'],19200)
            audio = audio_alignment(clip,orig,400,1600)
            self.assertEqual(audio['samples'],57600)
            self.assertEqual(audio['sample_rate'],48000)
            self.assertGreater(audio['cosine'],.99)
            self.assertEqual(audio['windows'][0]['delay_samples'],0)
            check = decoded_pictures(clip,orig,400,1600)
            self.assertEqual(check['source_frame_interval'],[20,80])
            self.assertEqual(check['identical'],60)
            with self.assertRaises(ValueError):
                decoded_pictures(clip,orig,400,1580)
            expected = decode(orig)[20:80]
            actual = decode(clip)
            self.assertEqual(len(actual),60)
            for (t,source),(s,result) in zip(expected,actual,strict=True):
                self.assertEqual(t-s,Fraction(2,5))
                np.testing.assert_array_equal(source,result)
            with self.assertRaises(ValueError):
                verify(clip,orig,orig,400,1620)
            with self.assertRaises(ValueError):
                remux(orig,Path(d)/'unaligned.mp4',420,1600)
