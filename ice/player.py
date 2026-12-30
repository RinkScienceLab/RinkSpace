"""Make a local script package. No XHR, web server, CDN or remote content required."""
from pathlib import Path
import base64,json,argparse
import numpy as np,cv2
from .kinematics import Program,EDGE,EDGE_ZH,PHASE_ZH,SUPPORT_ZH,FLAGS,smooth
from .skeleton import NAMES
from .ptz import basis
from .util import probe

def json_able(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def readj(path,default=None):
    path=Path(path)
    return json.loads(path.read_text('utf8')) if path.exists() else default

def binary(x):
    return base64.b64encode(x).decode('ascii')

class Binary:
    def __init__(self):
        self.arrays={}
    def __call__(self,name,x,factor=0):
        a=np.asarray(x)
        if not np.isfinite(a).all():raise ValueError('nonfinite '+name)
        if factor:
            b=np.rint(factor*a)
            if b.max(initial=0)<=255 and b.min(initial=0)>=0:
                a=b.astype('u1')
            elif b.max(initial=0)<=32767 and b.min(initial=0)>=-32768:
                a=b.astype('<i2')
            else:a=b.astype('<i4')
        else:a=a.astype('<f4')
        self.arrays[name]=[str(a.dtype),factor or 1,binary(a.tobytes())]

def trace_body(add):
    seg=Path('work/seg.npz')
    if not seg.exists():return
    d=np.load(seg)
    paths=[];stops=[0]
    for mask,m in zip(np.unpackbits(d['masks'],axis=-1),d['affine']):
        loops=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        if len(loops):
            x=cv2.approxPolyDP(max(loops,key=cv2.contourArea),1.12,True)[:,0]
            paths.extend(x)
        stops.append(len(paths))
    add('isoline',np.asarray(paths),1)
    add('isostart',stops,1)
    add('isomap',d['affine'][:,[0,0,1],[0,2,2]])

def variants(p,data,add,folder):
    """World geometry of alternative solutions, registered to observed capture instants."""
    meta={}
    seen=p.good&(p.K.count>0)
    def pack(name,title,u,field,add=add):
        ix=np.zeros(len(p.k),int)
        ix[u]=np.arange(len(u))+1
        assert np.count_nonzero(ix)==len(u) and seen[u].all()
        shape=np.concatenate([field('body'),field('blade').reshape(len(u),4,3)],axis=1)
        delta=field('centre')-p.root[u]
        joint=np.linalg.norm(field('body')-p.xyz[u]-delta[:,None],axis=2)
        knee=field('knee')-p.knee[u]
        velocity=field('speed')-p.speed[u]
        stat=np.c_[np.linalg.norm(delta,axis=1)*100,joint.mean(1)*100,velocity,knee,field('support')]
        alerts=(stat[:,0]>10.)|(abs(knee).max(1)>25.)|(abs(velocity)>.5)
        add(name+'Idx',ix,1)
        add(name+'XYZ',shape,1000)
        add(name+'Stats',stat)
        add(name+'Alert',alerts,1)
        meta[name]=dict(label=title,count=len(u),worst=int(p.frames[u[stat[:,0].argmax()]]))
    if (data/'automatic/pose.npz').exists():
        with np.load(data/'automatic/pose.npz',allow_pickle=False)as f:
            u=np.flatnonzero(seen)
            pack('automatic','未复核骨架',u,lambda k:f[k][u])
    if (data/'variants.npz').exists():
        with np.load(data/'variants.npz',allow_pickle=False)as f:
            if str(f['sha256'])!=probe()['sha256']:raise ValueError('Wrong variants')
            pack('rerun','全片复算',f['rerun_u'],lambda k:f['rerun_'+k])
            pair=['jump720_','spin720_']
            cat=lambda k:np.concatenate([f[prefix+k]for prefix in pair])
            pack('clip','720p 片段',cat('u'),cat)
    if (data/'refits.npz').exists():
        from .landmarks import TITLES
        with np.load(data/'refits.npz',allow_pickle=False)as f:
            cases=f['case'].tolist()
            assert str(f['source_sha256'])==probe()['sha256']
            u=f['u']
            assert np.array_equal(u,np.flatnonzero(seen))
            states={k:f[k]for k in ('body','blade','centre','speed','knee','roll')}
        i=cases.index('control')
        points=np.concatenate([states['body'],states['blade'].reshape(len(cases),len(u),4,3)],axis=2)
        directory=folder/'refits'
        directory.mkdir(exist_ok=True)
        for n,c in enumerate(cases):
            key='refit_'+c
            title,description=TITLES[c]
            arrays=Binary()
            pack(key,title,u,lambda k:p.support[u] if k=='support' else states[k][n],arrays)
            shift=states['centre'][n]-states['centre'][i]
            gap=np.linalg.norm(points[n]-points[i]-shift[:,None],axis=2)
            roll=abs((states['roll'][n].astype(float)-states['roll'][i]+180.)%360.-180.)
            arrays(key+'Paired',np.c_[100*np.linalg.norm(shift,axis=1),gap.argmax(1),100*gap.max(1),roll])
            meta[key].update(refit=c,description=description)
            delivery=dict(source=probe()['sha256'],key=key,arrays=arrays.arrays)
            (directory/(key+'.js')).write_text('Ice.variants.receive('+
                json.dumps(delivery,separators=(',',':'),allow_nan=False)+');\n',encoding='utf8')
    return meta

def boundary_data(p,data,add):
    from .kinematics import ang
    obj=readj(data/'validation/boundary.json')
    if not obj:return None
    with np.load('work/boundary_fits.npz',allow_pickle=False)as z:
        assert str(z['sha256'])==obj['sha256']==probe()['sha256']
        u=p.K.take[z['idx']]
        X=z['xyz'].astype(float)
        B=z['rails'].reshape(len(X),len(u),4,3)
        body=np.concatenate([X,B],axis=2)
        delta=z['root']-p.root[u]
        absolute=np.linalg.norm(delta,axis=2)
        relative=np.linalg.norm(X-p.xyz[u]-delta[:,:,None],axis=3).mean(2)
        joint=ang(X[:,:,11:13]-X[:,:,13:15],X[:,:,13:15]-X[:,:,15:17])-p.knee[u]
        inferred=(z['contact']>.5)&(z['height']<.014)
        support=inferred[...,0].astype('i')+2*inferred[...,1].astype('i')
        for event in obj['events']:
            for trial in event['trials']:
                air=(u>trial['launch_u'])&(u<trial['landing_u'])
                support[trial['case'],air]=4
        arr=np.stack([absolute*100,relative*100,joint[...,0],joint[...,1],support],axis=-1)
        ix=np.zeros(len(p.k),int)
        ix[u]=np.arange(len(u))+1
        assert np.count_nonzero(ix)==len(u)
        add('trialIdx',ix,1)
        add('trialXYZ',body,1000)
        add('trialStats',arr)
        return dict(n=len(u),events=obj['events'])
def view_data(p,add):
    T,K,C,V,E,H=p.T,p.K,p.C,p.V,p.E,p.H
    add('ts',T.pts,1000000)
    add('idx',T.idx,1)
    add('ids',C.ids,1)
    add('shot',C.shot,1)
    add('take',K.take,1)
    add('frames',p.frames,1)
    add('valid',p.observed,1)
    if C.local_body.any():add('localBody',C.local_body,1)
    add('flags',p.flags,1)
    add('box',p.box[:,:4],4)
    add('xyz',K.expand(p.xyz),1000)
    add('hands',K.expand(p.hand_xyz),1000)
    # A millimetre grid rounds the steel through the ice on deep edges.
    # V2 keeps the measured rigid transforms and contact samples as floats.
    add('fwd',K.expand(p.F),0 if p.display_window else 30000)
    add('up',K.expand(p.U),0 if p.display_window else 30000)
    add('steel',K.expand(p.pivot),0 if p.display_window else 1000)
    add('projected',V.points,8)
    add('steeluv',V.blade_uv,8)
    add('handuv',H.uv,8)
    add('points',E.uv,4)
    add('weights',E.weight,250)
    add('blades',E.blade,4)
    add('bladeQ',E.bladeq,250)
    add('quality',np.column_stack([p.body_q,p.foot_q,H.confidence]),250)
    add('range',p.m_per_px.clip(0.,9999.))
    add('cameras',np.column_stack([C.optical_centers(safe=True),C.rotation_matrices(safe=True).reshape(len(C.ids),9),
                                   C.focal_px(safe=True),np.nan_to_num(C.cam[:,4],nan=0.0)]))
    add('cue',np.column_stack([p.pose_error[:,5:17].mean(1),p.nrm_residual]))
    add('root',p.root,1000)
    add('center',p.center,1000)
    add('phase',p.phase,1)
    add('contact',p.support,1)
    add('edge',p.edge,1)
    add('travel',p.dir,1)
    add('roll',p.roll,100)
    add('pitch',p.pitch,100)
    add('knee',p.knee,100)
    add('elbow',p.elbow,100)
    add('height',np.maximum(0.,p.h),1000)
    add('touch',p.touch,1)
    add('bspd',p.blade_speed,1000)
    add('blade3',p.blade_speed3,1000)
    add('conf',p.edge_q,250)
    add('touchQ',p.pcontact,250)
    add('delta',p.fd,10)
    add('rollDelta',p.roll_delta,10)
    add('footPath',p.ice_length,1000)
    add('trunk',p.trunk,100)
    add('spin',p.rps*60,10)
    add('speed',p.speed,1000)
    add('dist',p.distance,1000)
    add('vz',p.vz,1000)
    add('velocity',p.v,1000)
    add('shift',p.root_delta,10000)
    add('good',p.good,1)
    add('approx',p.camera_count,1)
    add('viewCount',K.count,1)
    add('captureFlags',p.flags_acq,1)
    add('visible',p.visible,1)
    add('follow',smooth(p.root,p.hz*.15,p.visible),1000)
    add('facing',p.face_heading,10)
    add('tip',p.boot,1000)
    add('yaw',p.yaw)
    if Path('work/edge_test.npz').is_file():
        with np.load('work/edge_test.npz') as t:
            if not np.array_equal(p.C.ids,t['ids']):raise ValueError('Different edge test duration')
            add('mirrored',t['alternate_uv'],16)
            add('leverage',t['shift'],100)
            add('shoeUV',V.boot_uv,16)
    path=Path('work/sensitivity.npz')
    if path.exists() and Path('work/stress.json').exists():
        with np.load(path) as sens:
            if not np.array_equal(p.k,sens['ids']):raise ValueError('Different duration of sensitivity experiment')
            add('stressCentre',sens['centre_m'],10000)
            add('stressSpeed',sens['speed_mps'],1000)
            for name in ['roll','forward','knee']:
                add('stress'+name.title(),sens[name+'_deg'],100)
            add('edgeState',sens['sample'].astype('i')+sens['aligned']+sens['robust'],1)
    trace_body(add)

def build(data='results',folder='replay',source='../input.mp4',rel='../results',start=None):
    data=Path(data)
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    p=Program()
    meta=probe()
    event=readj(data/'events.json')
    report=readj(data/'summary.json')
    if report['source']['sha256']!=meta['sha256']:raise ValueError('Different analysis and video')
    views=readj('program.json')['views']
    labels=list(map(lambda v:v['id'],views))
    charts=[]
    # These source mosaics belong to the provided camera profile only.
    if not p.display_window and meta['sha256']=='252f213a0aa3189f5b6df93698f63194588c4b641b41fd4d7e7d1dfc1dd199a4':
        for name,area in [('floor_mid',[-6.2,8.2,7.,-6.8]),('floor_left',[-22.8,2.5,-11.8,-3.]),('right',[10,3.5,26,-4.5])]:
            path=Path('work',name+'.jpg')
            if path.is_file():
                charts.append([area,'data:image/jpeg;base64,'+binary(path.read_bytes())])
        if start is None:start=135
    if start is None:
        start=p.display_window['clip_frames'][0] if p.display_window else int(report['metrics']['first_metric_frame'])
    add=Binary()
    checks={'variants':variants(p,data,add,folder)}
    if (bounds:=boundary_data(p,data,add)):checks['boundary']=bounds
    checks['curvature']=(data/'flight_curvature.csv').is_file()
    if (support:=readj(data/'validation/support_sensitivity.json')):
        if support['source']!=meta['sha256']:raise ValueError('Step audit belongs to another film')
        checks['supportStudy']={k:support[k] for k in ('count','matched','window','tolerance_u','threshold_s')}
    if (screen:=readj(data/'validation/selection.json')):
        checks['screen']=screen['summary']
    for key in ['spot_report','overlap_check','ground','clock_report','cadence','event_check','sampling_study']:
        x=readj(data/f'validation/{key}.json')
        if x is None:continue
        if key=='overlap_check':x.pop('records',None)
        checks[key]=x
    if (study:=readj(data/'validation/review_effect.json')):
        if study['sha256']!=meta['sha256']:raise ValueError('Ablation belongs to another recording')
        with np.load(data/'automatic/pose.npz',allow_pickle=False) as alt:
            assert np.array_equal(p.C.ids,alt['view_to_source']) and np.array_equal(p.K.take,alt['view_to_capture'])
            assert np.all(alt['review_support']==-1)
        checks['auto']={k:study[k]for k in ('support_mismatch','observed','path_auto_m','examples')}
    if (audit:=readj(data/'validation/contact_checks.json')):
        if audit['source']!=meta['sha256']:raise ValueError('Contact audit belongs to another movie')
        checks['disputes']={str(v['frame']):('side' if v['same_side'] is False else 'touch')
                            for v in audit['records'] if v['associated'] and
                            (v['same_side'] is False or not v['only_visible_lower'])}
    if (sensitivity:=readj('work/stress.json')):
        assert sensitivity['sha256']==meta['sha256']
        checks['stress']={k:sensitivity[k]for k in ('cases','path_scenario_range_m','classified_inside_outside',
                         'same_sign_samples','consistently_beyond_threshold_samples')}
    if event['steps']['sequence'] and not p.M.info.get('step_review'):
        zone=event['steps']['sequence']
        p.step[zone['u0']:zone['u1']+1]=True
        p.phase[p.step&(p.phase==1)]=5
    view_data(p,add)
    payload=dict(version=2,display_window=p.display_window,video=source,output=rel,start=start,profile=meta,labels=labels,
         fps=p.hz,dim=p.C.dim,scale=p.s,step=p.M.info['step_review'],report=report,events=event,checks=checks,
         names=NAMES,phaseNames=PHASE_ZH,edgeCodes=EDGE,edgeNames=EDGE_ZH,supportNames=SUPPORT_ZH,flags=FLAGS,
         charts=charts,blocks=add.arrays,hasScene=(data/'motion.glb').is_file(),hasC3D=(data/'motion.c3d').is_file())
    if p.display_window:
        from .footwear import viewer_shell
        payload['bootShell']=viewer_shell(p)
    path=folder/'data.js'
    path.write_text('window.ICE_DATA='+json.dumps(payload,default=json_able,separators=(',',':'),
                    allow_nan=False,ensure_ascii=False)+';\n',encoding='utf8')
    print(path,f'{path.stat().st_size/1024**2:.1f} MiB, {len(add.arrays)} arrays')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name,default in [('data','results'),('folder','replay'),('source','../input.mp4'),('rel','../results')]:
        parser.add_argument('--'+name,default=default)
    parser.add_argument('--start',type=int)
    build(**vars(parser.parse_args()))
