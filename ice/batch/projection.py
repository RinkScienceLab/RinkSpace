"""Step the relocated player in fusion mode and read back the rendered mesh.

This checks synchronization and viewport math. It is a comparison between
two representations of the same reconstruction, not an estimate of anatomy.
"""
import numpy as np
from tests.playback import browser, call
from . import sha
from .browser import ready
from .illustration import assets


POINTS = {'body':25,'hand':42,'blade':4}


CHECK = r"""async ([ids,reference])=>{
  const {a,s,stage,media}=Ice, v=media.v, gl=stage.gfx.getContext();
  const w=gl.drawingBufferWidth,h=gl.drawingBufferHeight,k=Math.min(w/1920,h/1080);
  const rgba=new Uint8Array(w*h*4),rows=[];
  const point=new THREE.Vector3();
  for(const [index,f] of ids.entries()){
    const start=performance.now();
    media.seek(f,true);
    while(media.waiting!==null || v.seeking || media.lastPresented!==f){
      if(performance.now()-start>3500)throw Error('Timed out at '+f);
      await new Promise(resolve=>setTimeout(resolve,5));
    }
    const j=a.idx[f],u=a.take[j], dt=Math.abs(media.pts-a.ts[f]);
    if(!(dt<.00011) || s.f!==f || s.j!==j || s.u!==u || media.lastDraw!==f ||
       stage.body.index!==j || s.mode!=='fusion' || stage.movie!==!!a.valid[j] ||
       !stage.el.clientWidth || gl.isContextLost() || media.failed)
      throw Error('Pose, video or camera mismatch at '+f);
    let count=0,miss=[],errors=[];
    const ref=reference[index];
    if(a.valid[j]){
      if(!stage.body.g.visible || getComputedStyle(stage.el).visibility!=='visible' ||
         !(+getComputedStyle(stage.el).opacity>0))throw Error('Hidden overlay at '+f);
      // Read the drawing buffer synchronously after rendering the same frame.
      stage.render();
      // Compare the live camera and radial pass at the presented frame
      // with the unquantized, separately stored projections in pose.npz.
      const radial=stage.vals.k.value;
      let col=0;
      const check=(src,base,n,map)=>{
        let square=0,peak=0;
        for(let i=0;i<n;++i){
          point.fromArray(src,3*(base+(map?map[i]:i))).project(stage.cam);
          const x=point.x*960,y=-point.y*540;
          const t=2/(1+Math.sqrt(1-4*radial*(x*x+y*y)*1e-6));
          const err=Math.hypot(x*t+960-ref[col++],y*t+540-ref[col++]);
          if(!(err<1))throw Error('Camera projection at '+f+' point '+(col/2-1)+' differs by '+err+'px');
          peak=Math.max(peak,err);square+=err*err;
        }
        errors.push([square,peak]);
      };
      check(a.xyz,25*j,25);
      check(a.hands,42*j,42);
      check(a.steel,10*j,4,[0,4,5,9]);
      const xy=[];
      let left=w,right=0,top=0,bottom=h;
      for(let i=5;i<=16;++i){
        const off=2*i;
        const x=Math.floor(w/2+(ref[off]-960)*k);
        const y=Math.floor(h/2-(ref[off+1]-540)*k);
        if(!(x>=0&&x<w&&y>=0&&y<h))continue;
        xy.push([i,x,y]);
        left=Math.min(left,x);right=Math.max(right,x);
        bottom=Math.min(bottom,y);top=Math.max(top,y);
      }
      count=xy.length;
      if(!count)throw Error('No visible joints at '+f);
      left=Math.max(0,left-2);bottom=Math.max(0,bottom-2);
      const bw=Math.min(w,right+3)-left,bh=Math.min(h,top+3)-bottom;
      gl.readPixels(left,bottom,bw,bh,gl.RGBA,gl.UNSIGNED_BYTE,rgba);
      if(gl.getError())throw Error('WebGL readback error at '+f);
      for(const [i,x,y] of xy){
        let found=false;
        for(let xx=Math.max(x-2,left);xx<Math.min(x+3,left+bw);xx++)
          for(let yy=Math.max(y-2,bottom);yy<Math.min(y+3,bottom+bh);yy++)
            if(rgba[4*((yy-bottom)*bw+xx-left)+3]>30)found=true;
        if(!found)miss.push(i);
      }
      if(miss.length===count)throw Error('Mesh not at projected locations at '+f);
    }
    rows.push([f,j,u,dt,count,miss,errors]);
  }
  return rows;
}"""


def proof(rec,clip,files,count,channel,valid):
    """Validate coverage and the joint accounting, including every miss."""
    camera=rec.get('projected_vs_pose_px',{})
    if set(camera)!=set(POINTS) or any(
            camera[key]['count']!=n*valid or
            not 0<=camera[key]['rms']<=camera[key]['max']+1e-9 or
            not 0<=camera[key]['max']<1 for key,n in POINTS.items()):
        raise ValueError('Incomplete or incorrect live camera projection')
    missed=rec['missed_frame_joints']
    total=rec['projected_joints']
    ids=[q[0] for q in missed]
    if (not rec['passed'] or not rec['complete'] or rec['mode']!='fusion'
            or rec['mismatches'] or rec['webgl_errors'] or rec['js_errors'] or rec['remote_requests']
            or rec['sha256']!=clip or rec['viewer_files']!=files or rec['channel']!=channel
            or rec['tested']!=count or rec['calibrated']!=valid or not 0<valid<=count
            or not 0<=rec['max_pts_error_s']<.00011 or not valid<=total<=12*valid
            or ids!=sorted(set(ids)) or any(not 0<=f<count for f in ids)
            or any(not a or len(set(a))!=len(a) or min(a)<5 or max(a)>16 for _,a in missed)
            or total-sum(len(a) for _,a in missed)!=rec['joints_near_mesh']
            or rec['joints_near_mesh']<valid):
        raise ValueError('Incomplete or incorrect overlay and seek record')


def scan(p,channel,ids=None):
    """Check actual seeks and mesh locations against the published pose indices."""
    files=assets(p)
    clip=sha(p/'input.mp4')
    with np.load(p/'results/pose.npz',allow_pickle=False) as pose:
        pts=pose['pts']
        view=pose['source_to_view']
        motion=pose['view_to_capture'][view]
        valid=pose['camera_ok'][view].astype(bool)
        uv=np.concatenate([pose[key+'_uv'].reshape(len(pose['camera_ok']),2*n)
                           for key,n in POINTS.items()],axis=1)[view]
        uv[~valid]=0
        if not np.isfinite(uv).all():
            raise ValueError('Non-finite published projections')
    frames=list(range(len(pts))) if ids is None else list(map(int,ids))
    calibrated=projected=0
    misses=[]
    squared=np.zeros(len(POINTS))
    maximum=np.zeros(len(POINTS))
    max_error=0.
    with browser(folder=p/'replay',channel=channel,w=1440,h=900) as page:
        ready(page)
        call(page,"media.v.muted=true;Ice.camera('broadcast');Ice.mode('fusion');")
        ready(page)
        if call(page,'return d.profile.sha256')!=clip or call(page,'return s.n')!=len(pts):
            raise ValueError('Different video in player')
        ua=page.evaluate('navigator.userAgent')
        for offset in range(0,len(frames),80):
            targets=frames[offset:offset+80]
            rows=page.evaluate(CHECK,[targets,uv[targets].tolist()])
            for i,(f,j,u,error,n,absent,errors) in zip(targets,rows,strict=True):
                if (i!=f or j!=view[f] or u!=motion[f] or bool(n)!=valid[f] or error>=.00011):
                    raise ValueError(f'Incorrect frame at {i}')
                if len(errors)!=(len(POINTS) if valid[f] else 0):
                    raise ValueError(f'Missing camera comparison at {i}')
                if errors:
                    sums,peaks=np.asarray(errors).T
                    squared+=sums
                    maximum=np.maximum(maximum,peaks)
                if absent:
                    misses.append([i,absent])
                calibrated+=int(n>0)
                projected+=n
                max_error=max(max_error,error)
            if offset%400==0 or offset+len(rows)==len(frames):
                print(p.name,channel,'fusion',offset+len(rows),'/',len(frames),'misses',len(misses),flush=True)
    if assets(p)!=files or sha(p/'input.mp4')!=clip:
        raise ValueError('Player changed during fusion verification')
    projection={key:dict(count=n*calibrated,rms=float(np.sqrt(sq/max(1,n*calibrated))),max=float(peak))
                for (key,n),sq,peak in zip(POINTS.items(),squared,maximum,strict=True)}
    return dict(sha256=clip,viewer_files=files,channel=channel,browser=ua,mode='fusion',
                projected_vs_pose_px=projection,
                viewport=[1440,900],tested=len(frames),complete=ids is None,calibrated=calibrated,
                max_pts_error_s=max_error,mismatches=0,webgl_errors=0,js_errors=0,remote_requests=0,
                projected_joints=projected,joints_near_mesh=projected-sum(len(x) for _,x in misses),
                missed_frame_joints=misses,passed=True,
                method='Seek each source PTS with video and WebGL overlay visible. Check indices against '
                       'pose.npz. In calibrated views project all 71 points via the live camera and '
                       'compare with pose.npz in original pixels. Read a clipped 5x5 window at each in-frame joint '
                       '5 through 16, using the alpha threshold 30/255. Uncalibrated views have no overlay.')
