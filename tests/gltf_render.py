"""Use the standard glTF loader (test-only npm install). All paths are virtual
resources fulfilled by Playwright from disk. No server is started.
"""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys,json,numpy as np
from .playback import until

PAGE='''<!doctype html><html><head><meta charset="utf-8">
<link rel="icon" href="data:,">
<script type="importmap">{"imports":{"three":"/three.module.js"}}</script>
<style>body{margin:0;background:#152333}canvas{display:block}</style>
</head><body><script type="module">
import * as T from 'three';
import {GLTFLoader} from '/loaders/GLTFLoader.js';
const renderer=new T.WebGLRenderer({antialias:true});
renderer.setSize(1280,720);renderer.setClearColor(0x172535,1);
document.body.appendChild(renderer.domElement);
const data=await new GLTFLoader().loadAsync('/motion.glb');
const scene=data.scene,clip=data.animations[0];
const mixer=new T.AnimationMixer(scene);
mixer.clipAction(clip).setLoop(T.LoopOnce).play().clampWhenFinished=true;
const amb=new T.HemisphereLight(0xedf5ff,0xfff6ed,1.85);
const light=new T.DirectionalLight(0xffffff,2.2);
light.position.set(-4,7,5);scene.add(amb,light);
const pt=new T.Vector3();
window.pose=([t,k])=>{
 mixer.setTime(t);
 scene.updateMatrixWorld(true);
 renderer.render(scene,data.cameras[k]);
 const state={};
 for(const m of ['L_hip','L_wrist','R_ankle','L_pick','R_tail','centre','R_little4']){
    state[m]=scene.getObjectByName(m).getWorldPosition(pt).toArray();
 }
 return {points:state,draws:renderer.info.render.calls,triangles:renderer.info.render.triangles,camera:data.cameras[k].name};
};
window.done={duration:clip.duration,n:clip.tracks.length,cameras:data.cameras.length};
</script></body></html>'''
def run(root=Path('.')):
    base=root/'work/glcheck/node_modules/three'
    res=root/'results'
    shots=root/'tmp/glb';shots.mkdir(parents=True,exist_ok=True)
    docs={'/three.module.js':base/'build/three.module.js','/loaders/GLTFLoader.js':base/'examples/jsm/loaders/GLTFLoader.js',
          '/utils/BufferGeometryUtils.js':base/'examples/jsm/utils/BufferGeometryUtils.js','/motion.glb':res/'motion.glb'}
    errors=[];start='http://127.0.0.1:56778'
    def local(route):
        key=route.request.url.removeprefix(start)
        if key=='/':return route.fulfill(status=200,body=PAGE,content_type='text/html')
        if key not in docs:
            errors.append(key)
            return route.abort()
        route.fulfill(status=200,path=docs[key],content_type='model/gltf-binary' if key.endswith('glb')else'text/javascript')
    info=json.loads((res/'scene.json').read_text('utf8'))
    with np.load(res/'pose.npz')as p:
        A=dict(p)
    samples=[135,649,866,1241,1502,1622,2259,2712,2883,3972,4364,4909,5008,5144]
    name=info['marker_names']
    T=(res/'motion.trc').read_text('ascii').splitlines()[6:]
    trc=np.array([[float(x) if x else np.nan for x in row.split('\t')[2:]] for row in T]).reshape(-1,len(name),3)
    worst=0.
    with sync_playwright() as p:
        cl=p.chromium.launch(channel='chrome',headless=True,args=['--disable-background-networking','--no-first-run'])
        page=cl.new_page(viewport={'width':1280,'height':720})
        page.route('**/*',local)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        page.goto(start+'/')
        until(page,'!!window.done')
        stats=page.evaluate('window.done')
        assert stats['n']==info['channels'] and stats['cameras']==2
        for i in samples:
            j=A['source_to_view'][i];u=int(A['view_to_capture'][j]);k=u-info['first_u']
            # GLB accessors are Float32, use the serialized sample time at keys.
            time=float(np.float32(k/info['rate_hz']))
            q=page.evaluate('q=>window.pose(q)',[time,0])
            assert q['camera']=='Follow' and q['draws']>100
            for key,pos in q['points'].items():
                delta=trc[k,name.index(key)]-np.array(pos)[[0,2,1]]*[1.,-1.,1.]
                worst=max(worst,float(np.linalg.norm(delta)))
            if i in [135,866,1502,2883,3972,5008]:
                page.screenshot(path=str(shots/f'frame_{i}.png'))
        q=page.evaluate('q=>window.pose(q)',[1.5,1])
        assert q['camera']=='Overview'
        page.screenshot(path=str(shots/'overview.png'))
        cl.close()
    if errors:raise RuntimeError(errors)
    assert worst<.00002,worst
    stats.update(frames=samples,marker_positions=7*len(samples),max_glb_vs_trc_m=worst,
                 source_sha256=info['source_sha256'],viewer='THREE.GLTFLoader r160, Chromium headless')
    (root/'work/gltf_render.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print('PASS',stats)
if __name__=='__main__':run()
