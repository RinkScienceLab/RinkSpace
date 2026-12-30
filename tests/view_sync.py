"""Check presentation-time state and 3D camera math on the local playback page."""
from pathlib import Path
import sys,argparse,json
from .playback import browser,call,seek,until

RUN=r"""async ([first,last,rate])=>{
  const {s,d,a,media,nearest}=Ice;
  const v=media.v;
  if(!media.rvfc)throw Error("Missing video frame callbacks");
  let frames=[],diffs=[],mismatches=[];
  const begin=performance.now();
  return await new Promise((resolve,reject)=>{
    const token=setTimeout(()=>reject(Error("Playback stalled at "+s.f)),18000);
    const finished=()=>{
      clearTimeout(token);
      media.pause(false);
      const t=(performance.now()-begin)*.001;
      const f=frames;
      const skipped=diffs.reduce((u,n)=>u+Math.max(0,n-1),0);
      const elapsed=(a.ts[f.at(-1)]-a.ts[f[0]]);
      resolve({fps_requested:rate*d.profile.fps,elapsed_wall_s:t,elapsed_source_s:elapsed,
        first:f[0],last:f.at(-1),presented:f.length,skipped_between_callbacks:skipped,largest_step:Math.max(...diffs),
        mismatches,actual_rate:elapsed/t});
    };
    const inspect=(now,meta)=>{
      let f=nearest(meta.mediaTime);
      if(f<first){v.requestVideoFrameCallback(inspect);return;}
      // This callback runs after the player's callback for the same presentation.
      // Compare to the independently sampled mediaTime, not to currentTime.
      const j=a.idx[f],u=a.take[j];
      const correct=f===s.f&&s.j===j&&s.u===u&&media.lastDraw===f&&Math.abs(meta.mediaTime-a.ts[f])<.00011;
      if(!correct)mismatches.push([f,s.f,media.lastDraw,j,s.j,u,s.u,meta.mediaTime]);
      if(frames.length)diffs.push(f-frames.at(-1));
      frames.push(f);
      if(f>=last)finished();else v.requestVideoFrameCallback(inspect);
    };
    v.requestVideoFrameCallback(inspect);
    media.rate(rate);media.play();
  });
}"""

def replay(folder,out,channel):
    with browser(folder=folder,channel=channel,w=1440,h=900)as page:
        state=dict(sha256=call(page,'return d.profile.sha256'),browser=page.evaluate('navigator.userAgent'),
           scope='Local 1440x900 desktop headless playback. Counts only callbacks actually presented. Skipping is possible under load. Test does not compare with the unknown camera acquisition clock.')
        segments=[(60,154,'inset','follow',1.),(824,930,'split','follow',1.),
                  (1032,1095,'fusion','broadcast',.75),(1448,1532,'inset','side',1.),
                  (2215,2310,'split','top',1.),(2390,2465,'inset','rink',1.),
                  (4292,4376,'split','feet',.5),(4850,4980,'inset','follow',1.)]
        allrows=[]
        for i,(begin,end,mode,cam,rate)in enumerate(segments):
            call(page,f"Ice.camera('{cam}');Ice.mode('{mode}');")
            seek(page,begin)
            until(page,'Ice.media.lastPresented===Ice.s.f')
            row=page.evaluate(RUN,[begin,end,rate])
            row.update(mode=mode,cam=cam,rate=rate)
            print(i,mode,cam,row['presented'],'skipped',row['skipped_between_callbacks'],'mismatches',len(row['mismatches']),flush=True)
            allrows.append(row)
            assert row['presented']>8
        state['realtime']=allrows
        state['callback_count']=sum(k['presented'] for k in allrows)
        state['skips']=sum(k['skipped_between_callbacks']for k in allrows)
        state['mismatches']=sum(len(k['mismatches'])for k in allrows)
        # A second projection route goes through the actual THREE.PerspectiveCamera
        # matrix. It compares all 25 body points, 42 finger and 4 blade endpoints.
        state['camera_roundtrip_px']=call(page,r"""
          Ice.mode('fusion');
          const old=[s.j,s.u],items={body:[],blade:[],hand:[]};
          const v=new THREE.Vector3();
          for(let j=0;j<a.ids.length;j++){
            if(!a.valid[j])continue;
            s.j=j;s.u=a.take[j];stage.aim();stage.cam.updateMatrixWorld(true);
            const k=a.cameras[14*j+13];
            const add=(p,i,pix,m,out)=>{
              v.fromArray(p,3*i).project(stage.cam);
              let x=v.x*960,y=-v.y*540;
              const t=2/(1+Math.sqrt(Math.max(.01,1-4*k*(x*x+y*y)*1e-6)));
              out.push(Math.hypot(x*t+960-pix[m*2],y*t+540-pix[m*2+1]));
            };
            for(let i=0;i<25;i++)add(a.xyz,j*25+i,a.projected,j*25+i,items.body);
            for(let i=0;i<42;i++)add(a.hands,j*42+i,a.handuv,j*42+i,items.hand);
            for(let i=0;i<4;i++)add(a.steel,j*10+[0,4,5,9][i],a.steeluv,j*4+i,items.blade);
          }
          [s.j,s.u]=old;stage.render();
          const result={};
          for(const [name,errs] of Object.entries(items)){
            if(!errs.every(Number.isFinite))throw Error(name+' nonfinite projection');
            errs.sort((a,b)=>a-b);
            result[name]={n:errs.length,median:errs[Math.floor(.5*errs.length)],p99:errs[Math.floor(.99*errs.length)],max:errs.at(-1)};
          }
          return result;
        """)
        print('Camera validation:',state['camera_roundtrip_px'])
        out.write_text(json.dumps(state,indent=2),encoding='utf8')
        assert state['mismatches']==0,state['mismatches']
        assert max(v['p99']for v in state['camera_roundtrip_px'].values())<1.
        print('PASS',state['callback_count'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--folder',default='replay')
    ap.add_argument('--out',type=Path,default=Path('work/view_sync.json'))
    ap.add_argument('--channel',default='chrome')
    replay(**vars(ap.parse_args()))
