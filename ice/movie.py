"""Render the complete synchronized comparison from the existing local viewer.
Requires requirements-qa, Chrome and FFmpeg. Intermediate frames are resumable
in tmp/render-<fingerprint>. They are never used to solve the motion.
"""
import argparse,base64,hashlib,json,time,subprocess
from pathlib import Path
from fractions import Fraction
import av,cv2
import numpy as np
from .util import write_json

def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def locations(root):
    meta=json.loads((root/'results/summary.json').read_text('utf8'))
    assert sha(root/'input.mp4')==meta['source']['sha256']
    with np.load(root/'results/pose.npz',allow_pickle=False)as z:
        pts=z['pts'];u=z['view_to_capture'][z['source_to_view']]
    names=[Path(__file__).with_suffix('.js')]+sorted(p for p in (root/'replay').glob('*')if p.suffix in ('.js','.css','.html'))
    fingerprint=hashlib.sha256((''.join(map(sha,names))+meta['source']['sha256']).encode()).hexdigest()
    scratch=root/'tmp'/('render-'+fingerprint[:14])
    scratch.mkdir(exist_ok=True,parents=True)
    return pts,u,meta['source']['sha256'],fingerprint,scratch

def render(root,scratch,pts,seq,stills):
    from tests.playback import browser,until
    cv2.setNumThreads(2)
    js=Path(__file__).with_suffix('.js').read_text('utf8')
    start=time.perf_counter()
    order=range(len(pts))if stills is None else stills
    with browser(folder=root/'replay',w=1920,h=1080)as page:
        assert page.evaluate('!Ice.s.fallback && Ice.media.rvfc')
        page.locator('#pickVideo').set_input_files(str((root/'input.mp4').resolve()))
        until(page,'Ice.media.blob && Ice.media.loaded && !Ice.media.v.seeking && Ice.media.waiting===null')
        page.evaluate('()=>{Ice.$("compare").width=1;Ice.media.draw()}')
        page.evaluate(js)
        for i in order:
            target=scratch/f'{i:06d}.jpg'
            stamp=target.with_suffix('.json')
            if stamp.exists()and target.exists() and stills is None:
                data=json.loads(stamp.read_text())
                if sha(target)==data[4]and data[0]==i:continue
            raw,extent,f,ts,u=page.evaluate('f=>window.completeFrame(f)',i)
            assert f==i and abs(pts[f]-ts)<.00011 and u==int(seq[i]) and np.isfinite(extent)
            content=base64.b64decode(raw)
            target.write_bytes(content)
            stamp.write_text(json.dumps([i,ts,u,extent,hashlib.sha256(content).hexdigest()]),encoding='utf8')
            if stills is not None or i%160==0 or i==len(pts)-1:
                print(i,round(ts,4),u,'extent',round(extent,3),'elapsed',round(time.perf_counter()-start,1),flush=True)
    print('Render cache',scratch)

def metadata(root,scratch,pts,seq):
    rows=[]
    for f,t in enumerate(pts):
        path=scratch/f'{f:06d}.jpg'
        data=json.loads(path.with_suffix('.json').read_text('utf8'))
        assert data[0]==f and abs(data[1]-t)<.00011 and data[2]==int(seq[f]) and sha(path)==data[4],f
        rows.append(data[:4])
    assert max(v[3]for v in rows)<1.,'A marker would leave the virtual camera'
    return rows

def audio_info(file):
    h=hashlib.sha256();count=0;first=None;last=None
    with av.open(str(file))as a:
        if not a.streams.audio:return None
        stream=a.streams.audio[0]
        for p in a.demux(stream):
            if p.pts is None:continue
            t=float(p.pts*stream.time_base)
            if first is None:first=t
            last=t;h.update(bytes(p));count+=1
        return dict(codec=stream.codec_context.name,packets=count,packet_sha256=h.hexdigest(),first=first,last=last)

def encode(root,scratch,pts,rows,output,source,fingerprint,crf):
    video=scratch/'visual.mp4'
    mux=scratch/'comparison.mp4'
    with av.open(str(root/'input.mp4'))as inp:
        v=inp.streams.video[0];tb=v.time_base;rate=v.average_rate
        assert pts[0]<.0001 and tb>0 and rate>0
    cv2.setNumThreads(2)
    # Preserve the input timebase for all presentation timestamps.
    fps=Fraction(float(rate)).limit_denominator(1001)
    if abs(float(rate)-round(float(rate)))<.002:fps=Fraction(round(float(rate)),1)
    with av.open(str(video),'w',options={'video_track_timescale':str(tb.denominator)})as out:
        st=out.add_stream('libx264',rate=fps)
        st.width=1920;st.height=1080;st.pix_fmt='yuv420p'
        st.time_base=tb;ctx=st.codec_context;ctx.time_base=tb
        ctx.thread_count=6
        ctx.options={'crf':str(crf),'preset':'fast','g':str(round(float(rate)*2)),
                     'x264-params':'colorprim=bt709:transfer=bt709:colormatrix=bt709'}
        converter=av.video.reformatter.VideoReformatter()
        start=time.perf_counter()
        for i,t in enumerate(pts):
            jpg=(scratch/f'{i:06d}.jpg').read_bytes()
            img=cv2.imdecode(np.frombuffer(jpg,dtype=np.uint8),cv2.IMREAD_COLOR)
            assert img.shape==(1080,1920,3)
            frame=converter.reformat(av.VideoFrame.from_ndarray(img,format='bgr24'),
               format='yuv420p',dst_colorspace=av.video.reformatter.Colorspace.ITU709)
            frame.pts=round(t/tb);frame.time_base=tb
            for packet in st.encode(frame):out.mux(packet)
            if i%500==0:print('Encode',i,round(time.perf_counter()-start,1),flush=True)
        for packet in st.encode():out.mux(packet)
    subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-i',str(video),
        '-i',str(root/'input.mp4'),'-map','0:v:0','-map','1:a:0?','-c','copy','-movflags','+faststart',
        '-video_track_timescale',str(tb.denominator),'-y',str(mux)],check=True)
    return verify(root,mux,scratch,pts,rows,output,source,fingerprint)

def verify(root,mux,scratch,pts,rows,output,source,fingerprint):
    # The original time_base can represent real non-uniform millisecond spacing.
    # Check every emitted timestamp rather than inferring it from a nominal rate.
    decoded=[];pixel_mae=[];contrast=[]
    with av.open(str(mux))as container:
        v=container.streams.video[0]
        assert (v.width,v.height)==(1920,1080)
        for n,frame in enumerate(container.decode(v)):
            decoded.append(float(frame.pts*frame.time_base))
            if n%12==0 or n==len(rows)-1:
                # Downsample the encoded image and the matching pre-encode frame.
                # This guards against a black encode or a stale render cache.
                buf=np.frombuffer((scratch/f'{n:06d}.jpg').read_bytes(),dtype=np.uint8)
                ref=cv2.imdecode(buf,cv2.IMREAD_REDUCED_COLOR_4)
                test=frame.to_ndarray(format='bgr24')
                ref=cv2.resize(ref,(96,54),interpolation=cv2.INTER_AREA)
                test=cv2.resize(test,(96,54),interpolation=cv2.INTER_AREA)
                pixel_mae.append(float(cv2.absdiff(ref,test).mean()))
                contrast.append(float(test.std()))
    assert len(decoded)==len(pts)
    drift=float(np.max(abs(np.asarray(decoded)-pts)))
    assert drift<1.e-5 and max(pixel_mae)<10. and min(contrast)>24.,(drift,max(pixel_mae),min(contrast))
    src=audio_info(root/'input.mp4')
    dst=audio_info(mux)
    if src:
        assert dst and src['packet_sha256']==dst['packet_sha256'],(src,dst)
        assert abs(src['first']-dst['first'])<.00005 and abs(src['last']-dst['last'])<.00005,(src,dst)
    else:assert dst is None
    result=dict(source_sha256=source,video_sha256=sha(mux),frames=len(rows),
        render_fingerprint=fingerprint,max_encoded_pts_difference_s=drift,
        max_render_pts_difference_s=float(np.max(abs(np.array(rows)[:,1]-pts))),
        max_virtual_extent_fraction=max(v[3]for v in rows),
        encoded_picture_checks=len(contrast),downsampled_max_mae=max(pixel_mae),
        resolution=[1920,1080],audio=dst,audio_matches_input=bool(src),
        method='All input frames rendered in original order. Every browser presentation and every decoded output timestamp checked. Audio packets copied without re-encoding. Rendering fidelity only.',
        columns=['frame','source_presented_s','capture_u','max_metric_marker_extent_fraction'],
        samples=rows)
    if output.resolve() in ((root/'input.mp4').resolve(),(root/'output/preview.mp4').resolve()):
        raise ValueError('Choose a separate output file for the comparison movie')
    output.parent.mkdir(exist_ok=True,parents=True)
    mux.replace(output)
    write_json(root/'work/movie_checks.json',result)
    print('PASS',output,len(pts),'PTS',drift,'audio identical',bool(src),'sha256',result['video_sha256'])
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--folder',type=Path,default=Path('.'))
    cli.add_argument('--output',type=Path,default=Path('output/full-replay.mp4'))
    cli.add_argument('--stills',type=int,nargs='+')
    cli.add_argument('--encode-only',action='store_true')
    cli.add_argument('--render-only',action='store_true')
    cli.add_argument('--crf',type=int,default=18)
    args=cli.parse_args()
    root=args.folder.resolve()
    pts,u,source,fingerprint,scratch=locations(root)
    if not args.encode_only:render(root,scratch,pts,u,args.stills)
    if args.stills or args.render_only:return
    rows=metadata(root,scratch,pts,u)
    encode(root,scratch,pts,rows,args.output,source,fingerprint,args.crf)

if __name__=='__main__':main()
