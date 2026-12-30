"""Offline overlay, comparison data and differences at each observable instant."""
from .playback import browser,call,until,seek
from .controls import stable
from pathlib import Path
import argparse,json
import numpy as np

def compare(page,root):
    with np.load(root/'results/pose.npz',allow_pickle=False) as data:A=dict(data)
    with np.load(root/'results/automatic/pose.npz',allow_pickle=False)as data:B=dict(data)
    with np.load(root/'results/variants.npz',allow_pickle=False)as data:V=dict(data)
    assert str(V['sha256'])==json.loads((root/'results/summary.json').read_text('utf8'))['source']['sha256']
    stats={}
    for name in ('automatic','clip','rerun'):
        if name=='automatic':
            u=np.flatnonzero(A['capture_ok']&(A['camera_count']>0))
            get=lambda k:B[k][u]
        else:
            sets=['jump720_','spin720_'] if name=='clip' else ['rerun_']
            get=lambda k:np.concatenate([V[q+k] for q in sets])
            u=get('u')
        js=call(page,"""const out=[];for(let t=0;t<a.frames.length;t++){
          let q=Ice.variants.active('%s',t);if(!q)continue;
          out.push([t,q.i,q.shift,q.relative,q.speed,q.kneeL,q.kneeR,q.support,+q.attention,
                    q.values[q.base+2],q.values[q.base+86]]);
        }return out;"""%name)
        delta=get('centre')-A['centre'][u]
        centre=np.linalg.norm(delta,axis=1)
        rel=np.linalg.norm(get('body')-A['body'][u]-delta[:,None],axis=2).mean(1)
        knee=get('knee')-A['knee'][u]
        sp=get('speed')-A['speed'][u]
        alerts=(centre>.1)|(abs(knee).max(1)>25)|(abs(sp)>.5)
        exp=np.c_[u,np.arange(len(u)),100*centre,100*rel,sp,knee,get('support'),alerts,get('body')[:,0,2],get('blade')[:,1,1,2]]
        err=abs(np.array(js)-exp).max(0)
        # Web stats use the float64 solution before the reference NPZ rounds to float32.
        assert np.all(err[2:4]<.0002) and np.all(err[:2]==0) and np.all(err[4:9]<2.e-5) and np.all(err[9:]<.000501),(name,err)
        stats[name]=dict(n=len(u),alerts=int(alerts.sum()),xyz_rounding_m=float(err[-2:].max()),worst=int(A['primary_source'][u[centre.argmax()]]))
    return stats

def run(root,stills=None):
    opts='?f=5101&mode=split&cam=side&audit=clip&panel=quality&a=5085&b=5120'
    with browser(folder=root/'replay',url=opts)as p:
        def snap(key):
            if stills:p.screenshot(path=str(stills/('variant_'+key+'.png')))
        def verify(key,f):
            stable(p)
            until(p,'!document.getElementById("altLayer").hidden')
            values=call(p,"""const t=Ice.variants.active(),el=$('altLayer'),c=el.getContext('2d');
                const rgba=c.getImageData(0,0,el.width,el.height).data;
                let n=0;for(let i=3;i<rgba.length;i+=4)if(rgba[i]>30)n++;
                return [s.variant,s.f,t?.shift,n,$('variantLabel').innerText,$('frameCheck').innerText.includes(t.label)];""")
            assert values[:2]==[key,f] and values[3]>60 and '中心差'in values[4] and values[5],values
        def choose(k):
            p.click('#layers')
            p.select_option('#variant',k)
            p.click('#closeLayers')
        stable(p);verify('clip',5101)
        assert call(p,'return Ice.variants.active().shift')>27
        snap('clip')
        stats=compare(p,root)
        seek(p,2222)
        assert p.is_visible('#variantJump') and not p.is_visible('#altLayer')
        assert '此处无对照' in p.inner_text('#variantText')
        p.click('#variantJump');verify('clip',stats['clip']['worst'])
        assert not call(p,'return s.loop')
        p.click('#variantClose')
        assert not p.is_visible('#variantLabel') and not p.is_visible('#altLayer')
        choose('automatic')
        seek(p,2705);verify('automatic',2705);snap('jump')
        for x in ['source','fusion','split','inset','model']:
            p.click('button[data-mode="'+x+'"]')
            until(p,'Ice.s.mode==="'+x+'"')
            if x in ['source','fusion']:
                assert not p.is_visible('#altLayer')
                p.locator('#hold').hover()
                p.mouse.down()
                assert not p.is_visible('#variantLabel')
                p.mouse.up()
                assert p.is_visible('#variantLabel')
            else:verify('automatic',2705)
            if x=='fusion':snap('fusion')
        seek(p,2527);choose('rerun');verify('rerun',2527)
        p.keyboard.press('7');verify('rerun',2527)
        seek(p,2)
        assert not p.is_visible('#altLayer') and p.is_visible('#variantJump')
        p.click('#variantJump');verify('rerun',stats['rerun']['worst'])
        for w,h in [(1280,720),(915,540),(708,842),(390,844)]:
            p.set_viewport_size({'width':w,'height':h})
            p.wait_for_timeout(100)
            verify('rerun',2527)
            view=p.locator('#viewer').bounding_box()
            label=p.locator('#variantLabel').bounding_box()
            assert view['x']<=label['x'] and label['x']+label['width']<=view['x']+view['width'],(view,label)
            if w==390:snap('small')
        p.click('#variantClose')
    print('PASS',stats)
    (root/'work/variant_checks.json').write_text(json.dumps(stats,indent=2),'utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--stills',type=Path)
    run(**vars(parser.parse_args()))
