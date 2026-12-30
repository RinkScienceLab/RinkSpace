"""Exercise lazy offline loading, all refit coordinates and paired readouts."""
from pathlib import Path
import argparse,base64,json
import numpy as np
from .playback import browser,call,seek,until
from .controls import stable

def read(page,key):
    encoded=page.evaluate("""key=>{
        const x=Ice.a[key],v=new Uint8Array(x.buffer,x.byteOffset,x.byteLength);
        let s='';for(let i=0;i<v.length;i+=16000)s+=String.fromCharCode(...v.subarray(i,i+16000));
        return [x.constructor.name,btoa(s)];
    }""",key)
    dtype={'Float32Array':'<f4','Int16Array':'<i2','Int32Array':'<i4','Uint8Array':'u1'}[encoded[0]]
    return np.frombuffer(base64.b64decode(encoded[1]),dtype)

def verify(root,stills,channel):
    r=root/'results'
    with np.load(r/'refits.npz',allow_pickle=False)as z:B=dict(z)
    with np.load(r/'pose.npz',allow_pickle=False)as z:A=dict(z)
    cases=B['case'].tolist()
    u=B['u']
    i=cases.index('control')
    key='refit_'+cases[1]
    first=int(A['primary_source'][u[len(u)//2]])
    opts=f'?f={first}&cam=side&mode=split&panel=quality&audit={key}'
    stats={}
    with browser(root/'replay',channel,1440,950,url=opts)as p:
        stable(p)
        finish="!!Ice.variants.active() && !Ice.variants.status() && !document.getElementById('altLayer').hidden"
        until(p,finish)
        assert call(p,"return s.variant")==key
        assert len(call(p,"return Object.keys(a).filter(k=>k.startsWith('refit_')&&k.endsWith('XYZ'))"))==1
        assert len(cases)==p.locator('#variant optgroup option').count()
        for n,name in enumerate(cases):
            key='refit_'+name
            p.click('#layers')
            p.select_option('#variant',key)
            p.click('#closeLayers')
            until(p,finish)
            assert call(p,"return s.variant")==key
            p.evaluate("()=>Ice.emit('panel')")
            panel=p.locator('#frameCheck').inner_text()
            assert '支撑假设固定' in panel
            assert ('局部最大差' in panel)==(name!='control')
            xyz=read(p,key+'XYZ').reshape(len(u),29,3)
            frames=read(p,key+'Idx')
            paired=read(p,key+'Paired').reshape(len(u),5)
            nums=read(p,key+'Stats').reshape(len(u),6)
            assert np.array_equal(np.flatnonzero(frames),u)
            assert np.array_equal(frames[u],np.arange(1,len(u)+1))
            def shape(c):return np.concatenate([B['body'][c],B['blade'][c].reshape(-1,4,3)],axis=1)
            err=abs(xyz-shape(n)).max()
            assert err<.000503
            shift=B['centre'][n]-B['centre'][i]
            gap=np.linalg.norm(shape(n)-shape(i)-shift[:,None],axis=2)
            roll=abs((B['roll'][n].astype(float)-B['roll'][i]+180.)%360.-180.)
            expected=np.c_[100*np.linalg.norm(shift,axis=1),gap.argmax(1),100*gap.max(1),roll]
            assert np.max(abs(expected-paired))<.00004
            delta=B['centre'][n]-A['centre'][u]
            ref=np.c_[np.linalg.norm(delta,axis=1)*100,
                      np.linalg.norm(B['body'][n]-A['body'][u]-delta[:,None],axis=2).mean(1)*100,
                      B['speed'][n]-A['speed'][u],B['knee'][n]-A['knee'][u],A['support'][u]]
            assert abs(ref-nums).max()<.0003,(name,abs(ref-nums).max(0))
            peak=int(A['primary_source'][u[np.argmax(paired[:,2])]])
            seek(p,peak)
            until(p,finish)
            if stills and name in ('no_steel','shoe_plus','tilt_minus','control'):
                stills.mkdir(exist_ok=True,parents=True)
                p.screenshot(path=str(stills/f'refit_{name}.png'))
            stats[name]=dict(samples=len(u),position_components=xyz.size,max_rounding_m=float(err),
                max_paired_difference=float(abs(expected-paired).max()),largest_relative_change_f=peak)
        p.click('#variantClose')
        assert not p.is_visible('#variantLabel') and not p.is_visible('#altLayer')
    total=sum(x['position_components']for x in stats.values())
    print('PASS',len(cases),'refit sets,',total,'components')
    (root/'work/refit_checks.json').write_text(json.dumps(stats,indent=2),'utf8')

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path('.'))
    cli.add_argument('--stills',type=Path)
    cli.add_argument('--channel',default='chrome')
    verify(**vars(cli.parse_args()))
