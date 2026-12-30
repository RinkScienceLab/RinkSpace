"""Probe, trim and verify original tracks in broadcast presentation time."""
import av
import cv2
import numpy as np
from contextlib import ExitStack
from fractions import Fraction
from heapq import merge
from pathlib import Path
from . import project, save, sha


def no_audio():
    """Only an explicitly absent track can skip comparison."""
    return dict(status='skipped', reason='no_source_audio', packets=0)


def _windows(samples, rate):
    margin = rate//10
    length = min(rate,samples-2*margin)
    if length<=0:
        raise ValueError('The interval is too short for a lag check')
    first = min(2*rate,(samples-length)//2)
    return margin,length,sorted({first,(samples-length)//2,samples-length-first})


def evidence(meta, audit, decoded, sound, frames):
    """Bind packet and decoded comparisons to the same cut and original tracks."""
    clip = meta['clip_sha256']
    video, audio = meta['source_broadcast'], meta['source_audio']
    packets, picture = audit['video'], decoded['video']
    interval = meta['source_frame_interval']
    if (any(x['sha256']!=clip for x in (audit, decoded, sound))
            or decoded['source_sha256']!=video['sha256']
            or sound['source_sha256']!=(video if audio is None else audio)['sha256']
            or audit['source_slice_s']!=meta['source_slice_s']
            or not interval==packets['source_frame_interval']==picture['source_frame_interval']
            or not interval[1]-interval[0]==frames==packets['packets']==picture['decoded']==picture['identical']
            or not packets['identical_payload'] or packets['fps']!=meta['source_fps']):
        raise ValueError('Mismatched source, packet or decoded evidence')
    tolerance = .51*float(Fraction(packets['clip_time_base']))
    if not all(0<=v['max_abs_pts_error_s']<=tolerance for v in (packets,picture)):
        raise ValueError('Video packet or decoded timestamp drift')
    if audio is None:
        if audit['audio']!=no_audio() or any(sound.get(k)!=v for k,v in no_audio().items()):
            raise ValueError('Missing explicit audio skip')
        return None
    if not audit['audio']['identical_payload'] or audit['audio']['packets']<=0 or not sound['windows']:
        raise ValueError('Missing audio comparison')
    if not 0<=audit['audio']['max_abs_pts_error_s']<=.51*float(Fraction(audit['audio']['clip_time_base'])):
        raise ValueError('Audio packet timestamp drift')
    rate = sound['sample_rate']
    start,end = (Fraction(str(t)) for t in audit['source_slice_s'])
    samples = round((end-start)*rate)
    _,length,starts = _windows(samples,rate)
    if (rate<=0 or sound['channels']<1 or sound['samples']!=samples or sound['window_samples']!=length
            or [w['start_s'] for w in sound['windows']]!=[t/rate for t in starts]):
        raise ValueError('Decoded audio does not cover the cut or its comparison windows')
    # A silent reference may have no measurable lag. Keep it distinct from a zero delay.
    delays = [w['delay_samples'] for w in sound['windows'] if w['delay_samples'] is not None]
    if any(lag!=0 for lag in delays):
        raise ValueError('Decoded audio shifted in the selected interval')
    return 0 if delays else None


def survey(video, folder, refs, radius=6, step=.5, cols=5, width=316, name='boundaries'):
    """Contact sheets use actual decoded PTS, including both sides of a cut."""
    folder = project(folder)
    rows = []
    with av.open(str(video)) as src:
        stream = src.streams.video[0]
        stream.thread_type = 'AUTO'
        for t in refs:
            wanted = list(np.arange(t-radius, t+radius+step*.25, step))
            src.seek(max(0, round((t-radius-.1) / stream.time_base)), stream=stream)
            images = []
            for frame in src.decode(stream):
                ts = float(frame.pts * frame.time_base)
                if ts < wanted[0]-.5/float(stream.average_rate):
                    continue
                wanted.pop(0)
                im = frame.reformat(width, round(width*9/16), 'bgr24').to_ndarray()
                label = f'{ts:.3f}   #{round(ts*stream.average_rate)}'
                cv2.rectangle(im, (0,0), (186,21), (0,0,0), -1)
                cv2.putText(im, label, (4,16), cv2.FONT_HERSHEY_SIMPLEX, .52, (80,245,255), 1, cv2.LINE_AA)
                images.append(im)
                if not wanted:
                    break
            while len(images) % cols:
                images.append(np.zeros_like(images[-1]))
            rows.extend(np.hstack(images[k:k+cols]) for k in range(0,len(images),cols))
    out = folder / 'work' / f'{name}.jpg'
    if not cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY,92]):
        raise OSError(out)
    print(out.name,folder.name,flush=True)


def stream_audit(clip, source, start_ms, kind):
    """Compare every compressed packet, including a possible negative AAC preroll."""
    start = Fraction(start_ms,1000)
    with av.open(str(clip)) as dst, av.open(str(source)) as origin:
        a,b = (getattr(c.streams,kind)[0] for c in (dst,origin))
        origin.seek(max(0,round((start-1)/b.time_base)),stream=b)
        packets = origin.demux(b)
        errs, times = [], []
        for p in dst.demux(a):
            if not p.size:
                continue
            if not errs:
                # Consecutive silence packets may be byte-identical. Align the
                # first packet by its clock as well as its payload.
                expected = start+p.pts*p.time_base
                q = next((x for x in packets if x.pts is not None
                          and abs(x.pts*x.time_base-expected)<=a.time_base*Fraction(51,100)
                          and bytes(x)==bytes(p)),None)
                if q is None or abs(q.pts*q.time_base-start)>=.05 or (kind=='video' and not p.is_keyframe):
                    raise ValueError('First packet not on the expected keyframe/audio clock')
                first = q.pts
            else:
                q = next(packets)
            if bytes(p)!=bytes(q):
                raise ValueError(f'{kind}: packet {len(errs)} changed')
            errs.append(float(p.pts*p.time_base-q.pts*q.time_base+start))
            times.append(q.pts*q.time_base)
        if not times:
            raise ValueError(f'No {kind} packets in clip')
        # Packets are in decoding order. A B picture at the end of a GOP
        # may precede the last presentation timestamp by several frames.
        if kind=='video':
            # Millisecond VP9 clocks alternate 33/34 ms. Avoid accumulating
            # an error from a rounded whole-film average over a long broadcast.
            fps = b.average_rate
            if abs(fps-round(fps)) < Fraction(1,1000):
                fps = Fraction(round(fps))
            if b.codec_context.has_b_frames:
                expected = [start+i/fps for i in range(len(times))]
                if max(abs(t-u) for t,u in zip(sorted(times),expected)) > b.time_base:
                    raise ValueError('Non-contiguous video PTS. Choose a closed picture group.')
                end = float(start+len(times)/fps)
            else:
                after = next((p for p in packets if p.pts is not None),None)
                end = float(after.pts*b.time_base if after is not None
                            else times[-1]+(q.duration*b.time_base or 1/fps))
        else:
            end = float((q.pts+q.duration)*q.time_base)
        err = max(map(abs,errs))
        if err>float(a.time_base)*.51 or len(errs)!=a.frames or a.start_time!=0:
            raise ValueError('Packet count or source PTS changed')
        extra = dict(fps=float(fps),source_frame_interval=[round(start*fps),round(start*fps)+len(times)]) if kind=='video' else {}
        return dict(codec=a.codec_context.name,packets=len(errs),identical_payload=True,**extra,
                    source_time_base=str(b.time_base),clip_time_base=str(a.time_base),
                    first_source_pts=first,max_abs_pts_error_s=err,source_end_s=end,
                    mux_duration_s=float(a.duration*a.time_base))


def verify(clip,video,audio,start_ms,end_ms):
    v = stream_audit(clip,video,start_ms,'video')
    with av.open(str(clip)) as dst, av.open(str(video)) as src:
        if len(dst.streams.video)!=1 or len(dst.streams.audio)!=int(audio is not None):
            raise ValueError('Unexpected clip track layout')
        if audio is None and src.streams.audio:
            raise ValueError('Cannot skip an existing audio track')
    a = no_audio() if audio is None else stream_audit(clip,audio,start_ms,'audio')
    if (abs(v['source_end_s']-end_ms/1000)>max(.00001,float(Fraction(v['source_time_base'])))
            or (audio is not None and abs(a['source_end_s']-end_ms/1000)>.024)):
        raise ValueError('Unexpected end time. Use an exclusive video packet timestamp.')
    return dict(sha256=sha(clip),interval='[start,end)',source_slice_s=[start_ms/1000,end_ms/1000],
                video=v,audio=a,method=('Stream copy. Audio can extend up to one packet beyond the last picture.'
                                       if audio is not None else 'Video stream copy. Source has no audio.'))


def decoded_pictures(clip, source, start_ms, end_ms):
    """Verify the actual presentation sequence, including reordered end pictures.

    Decode the source from its beginning without seeking. Compare the native
    planes without chroma or range conversion. Only two frames need be kept.
    """
    start,end = Fraction(start_ms,1000),Fraction(end_ms,1000)
    def pictures(container):
        video = container.streams.video[0]
        video.thread_count = 3
        video.thread_type = 'AUTO'
        for i,f in enumerate(container.decode(video)):
            yield i, f.pts*f.time_base, f
    with av.open(str(source)) as src, av.open(str(clip)) as dst:
        out = pictures(dst)
        count,first,last,error = 0,None,None,0.
        for i,pts,f in pictures(src):
            if pts<start:
                continue
            if pts>=end:
                break
            if first is None:
                first = i
                pixel_format = f.format.name
            row = next(out,None)
            if row is None:
                raise ValueError('Missing decoded picture at source frame '+str(i))
            j,t,g = row
            error = max(error,float(abs(pts-start-t)))
            if (j!=i-first or error>float(g.time_base)*.51 or f.is_corrupt or g.is_corrupt
                    or (f.width,f.height,f.format.name,f.color_range,f.colorspace)!=
                       (g.width,g.height,g.format.name,g.color_range,g.colorspace)
                    or not np.array_equal(f.to_ndarray(),g.to_ndarray())):
                raise ValueError('Decoded picture or timestamp mismatch at source frame '+str(i))
            count += 1
            last = i
        if not count or next(out,None) is not None:
            raise ValueError('Unexpected decoded picture count')
        return dict(decoded=count,identical=count,source_frame_interval=[first,last+1],
                    max_abs_pts_error_s=error,pixel_format=pixel_format)


def _wave(path, start, end):
    """Return PCM sliced by sample PTS, including codec priming."""
    with av.open(str(path)) as v:
        stream = v.streams.audio[0]
        rate = stream.rate
        a,b = round(start*rate),round(end*rate)
        data = np.empty((stream.channels,b-a),np.float32)
        at = a
        for f in v.decode(audio=0):
            t = round(f.pts*f.time_base*rate)
            if t>=b:
                break
            l,r = max(a,t),min(b,t+f.samples)
            if r<=l:
                continue
            if l!=at or f.sample_rate!=rate or f.format.name!='fltp':
                raise ValueError('Decoded audio requires continuous planar float samples')
            data[:,l-a:r-a] = f.to_ndarray()[:,l-t:r-t]
            at = r
        if at!=b:
            raise ValueError('Audio does not cover the entire picture interval')
    return data,rate


def audio_alignment(clip, source, start_ms, end_ms):
    """Compare decoded PCM and report normalized lag at beginning, middle and end.

    Identical compressed AAC or Opus payloads can give slightly different
    floating samples when the decoder starts at a different packet.
    """
    from scipy.signal import correlate
    a,b = Fraction(start_ms,1000),Fraction(end_ms,1000)
    x,hz = _wave(source,a,b)
    y,rate = _wave(clip,0,b-a)
    if hz!=rate or x.shape!=y.shape:
        raise ValueError('Audio sample clocks or channel counts differ')
    def cosine(u,v):
        def dot(c,d):
            return np.einsum('ij,ij->',c,d,dtype=float)
        return float(np.clip(dot(u,v)/(np.sqrt(dot(u,u)*dot(v,v))+1.e-18),-1.,1.))
    err = x-y
    per = np.max(abs(err),axis=0)
    peaks = np.flatnonzero(per>1.e-4)
    windows = []
    margin,length,starts = _windows(len(per),hz)
    for t in starts:
        ref = x[:,t:t+length].astype(float)
        crop = y[:,t-margin:t+length+margin].astype(float)
        energy = np.r_[0.,np.cumsum((crop*crop).sum(0))]
        denom = np.sqrt((ref*ref).sum()*(energy[length:]-energy[:-length]))
        cc = sum(correlate(d,c,mode='valid',method='fft') for c,d in zip(ref,crop))
        cc /= np.maximum(denom,1.e-16)
        lag = int(np.argmax(cc))-margin if denom[margin]>1.e-12 else None
        windows.append(dict(start_s=t/hz,delay_samples=lag,cosine=cosine(ref,crop[:,margin:margin+length]),
                            next_peak=float(np.max(cc[np.arange(len(cc))!=margin]))))
    return dict(samples=len(per),sample_rate=hz,channels=len(x),cosine=cosine(x,y),
                peak_abs_difference=float(per.max()),rms_difference=float(np.sqrt(np.mean(err*err))),
                nonzero=int(np.count_nonzero(per)),last_over_1e_4_s=float(peaks[-1])/hz if len(peaks) else None,
                window_samples=length,windows=windows)


def _restore_delimiters(dst, packets):
    """Restore AV1 temporal delimiters stripped by the MOV muxer.

    Only accept our own single-track faststart layout, with a contiguous
    final mdat, explicit sample sizes and 32-bit chunk offsets. Never assume
    that matching decoded pictures imply matching packet payloads.
    """
    from struct import unpack_from, pack_into
    path = Path(dst)
    data = path.read_bytes()
    def u32(at):
        return unpack_from('>I',data,at)[0]
    def box(start,end,name):
        while start+8<=end:
            size = u32(start)
            if size<8 or start+size>end:
                break
            if data[start+4:start+8]==name:
                return start+8,start+size
            start += size
        raise ValueError('Unexpected video-only MP4 layout')
    mdat,tail = box(0,len(data),b'mdat')
    start,end = 0,mdat-8
    for atom in (b'moov',b'trak',b'mdia',b'minf',b'stbl'):
        start,end = box(start,end,atom)
    sz,s_end = box(start,end,b'stsz')
    co,c_end = box(start,end,b'stco')
    count = len(packets)
    if (tail!=len(data) or u32(sz+4) or u32(sz+8)!=count or sz+12+4*count!=s_end
            or co+8+4*u32(co+4)!=c_end):
        raise ValueError('Unsupported AV1 sample table')
    header = bytearray(data[:mdat])
    offsets = {}
    old = new = mdat
    for i,original in enumerate(packets):
        at = sz+12+4*i
        sample = data[old:old+u32(at)]
        if original!=sample and original!=b'\x12\x00'+sample:
            raise ValueError('AV1 muxer changed more than the temporal delimiter')
        offsets[old] = new
        pack_into('>I',header,at,len(original))
        old += len(sample)
        new += len(original)
    if old!=tail:
        raise ValueError('Unexpected data between video samples')
    if new==old:
        return
    for at in range(co+8,c_end,4):
        pack_into('>I',header,at,offsets[u32(at)])
    pack_into('>I',header,mdat-8,new-mdat+8)
    with path.open('wb') as out:
        out.write(header)
        out.writelines(packets)


def remux(source, dst, start_ms, end_ms, *, audio='embedded'):
    """Copy packets in decoding order. None denotes a video-only input."""
    start, end = Fraction(start_ms,1000), Fraction(end_ms,1000)
    with ExitStack() as stack:
        src = stack.enter_context(av.open(str(source)))
        video = src.streams.video[0]
        originals = [] if audio is None and video.codec_context.codec.canonical_name=='av1' else None
        if audio is None and src.streams.audio:
            raise ValueError('Cannot skip an existing audio track')
        out = stack.enter_context(av.open(str(dst),'w',options={'movflags':'+faststart'}))
        def packets(container,stream):
            container.seek(max(0,round((start-1)/stream.time_base)),stream=stream)
            for packet in container.demux(stream):
                if packet.pts is not None:
                    yield packet
        targets = {'video':out.add_stream_from_template(video,opaque=True)}
        tracks = [packets(src,video)]
        if audio is not None:
            sound = stack.enter_context(av.open(str(source if audio=='embedded' else audio)))
            if not sound.streams.audio:
                raise ValueError('Expected an audio stream')
            track = sound.streams.audio[0]
            targets['audio'] = out.add_stream_from_template(track,opaque=True)
            tracks.append(packets(sound,track))
        started = False
        for packet in merge(*tracks,key=lambda p:p.dts*p.time_base):
            t = packet.pts*packet.time_base
            if packet.dts*packet.time_base>end+1:
                break
            if t>=end:
                continue
            if packet.stream.type=='video':
                if t<start:
                    continue
                if not started and (t!=start or not packet.is_keyframe):
                    raise ValueError('Start must be a video keyframe PTS')
                started = True
                if originals is not None:
                    originals.append(bytes(packet))
            elif t+packet.duration*packet.time_base<=start:
                continue
            shift = round(start/packet.time_base)
            packet.pts -= shift
            packet.dts -= shift
            packet.stream = targets[packet.stream.type]
            out.mux(packet)
        if not started:
            raise ValueError('No pictures in selected interval')
    if originals:
        _restore_delimiters(dst,originals)


def cut(folder,video,audio,start_ms,end_ms):
    import subprocess
    folder = project(folder)
    path = folder/'input.mp4'
    dst = folder/'work/mux.mp4'
    if not path.is_file():
        if (folder/'work/probe.json').exists():
            raise ValueError('An existing job lost its source. Restore its exact original clip first.')
        log = folder/'logs/mux.txt'
        args = ['ffmpeg','-v','error','-ss',f'{start_ms/1000:.3f}','-i',str(video),
                '-ss',f'{start_ms/1000:.3f}','-i',str(audio),'-map','0:v:0','-map','1:a:0',
                '-t',f'{(end_ms-start_ms)/1000:.3f}','-c','copy','-movflags','+faststart',
                '-map_metadata','-1','-y',str(dst)]
        with log.open('w',encoding='utf8') as f:
            with av.open(str(video)) as probe:
                reordered=probe.streams.video[0].codec_context.has_b_frames
            if reordered or audio is None:
                remux(video,dst,start_ms,end_ms,audio=audio)
                print('Packet copy',start_ms,end_ms,file=f)
            else:
                # Never write ffmpeg input paths to a library log.
                result = subprocess.run(args,capture_output=True)
                print('FFmpeg packet copy',start_ms,end_ms,'exit',result.returncode,file=f)
                result.check_returncode()
    audit = verify(path if path.exists() else dst,video,audio,start_ms,end_ms)
    if not path.exists():
        dst.rename(path)
    save(folder/'logs/media.json',audit)
    return audit
