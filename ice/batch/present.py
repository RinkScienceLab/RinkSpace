"""Watch the visible WebGL body and the native video in the same presentation.

Test each decoded frame while the app plays at 1x. If the browser coalesces
presentation callbacks, record the gaps and separately seek their exact PTS.
Do not alter the viewer's callback order or synthesize any display frames.
"""
from tests.playback import browser, call
from . import load, save, sha
from .browser import ready
from .illustration import assets


def proof(rec,clip,files,count,channel):
    """Accept missed callbacks only when each missing frame was checked by seek."""
    gap = rec['seek_rechecks']
    quality = rec.get('video_quality')
    if quality is not None and not 0<=quality['dropped']<=quality['total']:
        raise ValueError('Invalid playback quality counters')
    if 'timeline_seconds' in rec and not (rec['timeline_seconds']>0 and rec['playback_seconds']>0):
        raise ValueError('Missing playback timing')
    if (not rec['passed'] or rec['mismatches'] or rec['channel']!=channel
            or rec['sha256']!=clip or rec['viewer_files']!=files or rec['mode']!='split'
            or rec['rate']!=1 or rec['callbacks']<=0 or rec['checked']!=count
            or rec['first_pass']+len(gap)!=count or sorted(set(gap))!=gap
            or any(not 0<f<count for f in gap) or not 0<=rec['max_pts_error_s']<.00011
            or rec['first_pass']>rec['callbacks']+1 or rec['first_frame_seek']!=0
            or not 0<rec['calibrated_frames']<=count):
        raise ValueError('Full WebGL playback record missing, stale or inconsistent')


WATCH = r"""async limit=>{
  const {s,a,media,stage,nearest}=Ice, v=media.v;
  if(!media.rvfc || !stage.gfx || v.seeking || s.mode!=='split')throw Error('Cannot test the visible WebGL rig');
  const gl=stage.gfx.getContext(), n=limit || s.n, seen=new Uint8Array(n);
  let callbacks=0,maxError=0,visible=0,repairs=[],prev=-1,repeat=0;
  const before=v.getVideoPlaybackQuality?.();
  const started=performance.now();
  function same(points,data,k){
    for(const p of points){
      if(p.x!==data[k++] || p.y!==data[k++] || p.z!==data[k++])return false;
    }
    return true;
  }
  function inspect(f,pts){
    const b=stage.body, j=a.idx[f], u=a.take[j], error=Math.abs(pts-a.ts[f]);
    if(error>=.00011 || !Number.isFinite(error) || s.f!==f || s.j!==j || s.u!==u ||
       media.lastDraw!==f || media.lastPresented!==f || b.index!==j || v.seeking ||
       media.waiting!==null || media.failed || !b.g.visible || !b.coat.visible ||
       b.legs.visible!==!!(a.visible?.[u]||a.valid[j]||a.localBody?.[j]) || stage.gfx.info.render.calls<1 || gl.isContextLost() ||
       !stage.el.clientWidth || !document.getElementById('compare').clientWidth)
      throw Error('Video/3D mismatch '+JSON.stringify([f,s.f,s.j,s.u,b.index,media.lastDraw,media.lastPresented,pts]));
    if(!same(b.p,a.xyz,j*75))throw Error('Body markers at '+f);
    for(let k=0;k<2;k++){
      if(!same(b.steel[k],a.steel,j*30+k*15))throw Error('Blade markers at '+f);
      if(!same(b.handPoints[k],a.hands,j*126+k*63))throw Error('Hand markers at '+f);
    }
    if(!seen[f] && a.valid[j])visible++;
    seen[f]=1;maxError=Math.max(error,maxError);
  }
  inspect(0,media.pts);
  await new Promise((resolve,reject)=>{
    let id,done=false;
    const timeout=setTimeout(()=>finish(Error('Playback stalled at '+s.f)),(a.ts[n-1]+25)*1000);
    function finish(e){
      if(done)return;
      done=true;clearTimeout(timeout);v.cancelVideoFrameCallback(id);
      v.removeEventListener('ended',end);media.pause(false);
      if(e)reject(e);else resolve();
    }
    const end=()=>finish();
    function tick(now,meta){
      try{
        if(v.playbackRate!==1)throw Error('Unexpected playback rate '+v.playbackRate);
        const f=nearest(meta.mediaTime);
        if(f>=n){finish();return}
        if(f<prev)throw Error('Presentation went backwards from '+prev+' to '+f);
        inspect(f,meta.mediaTime);
        if(f===prev)repeat++;
        prev=f;callbacks++;
        if(f===n-1){finish();return}
        id=v.requestVideoFrameCallback(tick);
      }catch(e){finish(e)}
    }
    v.addEventListener('ended',end);
    id=v.requestVideoFrameCallback(tick);
    media.rate(1);media.play(true);
  });
  const seconds=(performance.now()-started)/1000;
  // Snapshot native playback counters before the individual seek tests.
  // A skipped presentation callback alone is not a decoder drop.
  const after=v.getVideoPlaybackQuality?.();
  const quality=after&&before?{total:after.totalVideoFrames-before.totalVideoFrames,
                               dropped:after.droppedVideoFrames-before.droppedVideoFrames}:null;
  const audio=v.webkitAudioDecodedByteCount??null;
  for(let i=0;i<n;i++)if(!seen[i])repairs.push(i);
  for(const f of repairs){
    media.seek(f,true);
    const start=performance.now();
    while(media.waiting!==null || media.lastPresented!==f || v.seeking){
      if(performance.now()-start>3500)throw Error('Could not revisit '+f);
      await new Promise(r=>setTimeout(r,5));
    }
    inspect(f,media.pts);
  }
  const graphicsError=gl.getError();
  if(graphicsError || !seen.every(x=>x===1))throw Error('Incomplete WebGL coverage '+graphicsError);
  return {checked:n,first_pass:n-repairs.length,first_frame_seek:0,callbacks,
    callback_repetitions:repeat,seek_rechecks:repairs,calibrated_frames:visible,
    max_pts_error_s:maxError,mismatches:0,playback_seconds:seconds,
    timeline_seconds:a.ts[n-1]-a.ts[0],video_quality:quality,audio_decoded_bytes:audio};
}"""


def present(p,channel,limit=0):
    before = assets(p)
    m = load(p/'meta.json')
    count = m['metrics_summary']['source_frames']
    digest = sha(p/'input.mp4')
    if digest!=m['clip_sha256'] or not 0<=limit<=count:
        raise ValueError('Unexpected film or frame count')
    print('playing',p.name,channel,limit or count,flush=True)
    with browser(folder=p/'replay',channel=channel,w=1440,h=900) as page:
        ready(page)
        call(page,"media.v.muted=true; Ice.camera('follow'); Ice.mode('split');")
        ready(page)
        if call(page,'return d.profile.sha256')!=digest or call(page,'return s.n')!=count:
            raise ValueError('Video and replay differ')
        call(page,'media.seek(0,true);')
        ready(page)
        result = page.evaluate(WATCH,limit)
        result['browser'] = page.evaluate('navigator.userAgent')
    if (assets(p)!=before or result['checked']!=(limit or count) or result['mismatches']
            or result['max_pts_error_s']>=.00011 or result['callbacks']==0):
        raise ValueError('Incomplete 3D presentation audit')
    result.update(sha256=digest,channel=channel,viewer_files=before,
                  mode='split',camera='follow',rate=1,viewport=[1440,900],passed=True,
                  scope=('First picture by seek, then native playback at 1x. '
                         'Check presented PTS, source and capture indices, WebGL body pose index, '
                         '25 body points, 42 hand points, 10 blade points and leg visibility. '
                         'The visible body includes close-up continuations. Gaps are retested by seek.'))
    if not limit:
        proof(result,digest,before,count,channel)
        save(p/f'logs/present_{channel}.json',result)
    print(p.name,channel,result['first_pass'],'on initial pass,',len(result['seek_rechecks']),
          'revisited,',result['checked'],'exact, max error',result['max_pts_error_s'],flush=True)
    return result
