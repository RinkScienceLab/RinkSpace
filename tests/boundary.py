"""Match every boundary table cell to the exported CSV and the rendered alternate pose."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from .playback import browser,call,until,seek
from .controls import stable

def run(root,stills=None):
    summary=json.loads((root/'results/validation/boundary.json').read_text('utf8'))
    with open(root/'results/boundary_refits.csv',encoding='utf-8-sig')as f:
        table={(r['code'],int(r['case'])):r for r in csv.DictReader(f)}
    with np.load(root/'work/boundary_fits.npz',allow_pickle=False)as z:V=dict(z)
    with np.load(root/'results/pose.npz',allow_pickle=False)as z:A=dict(z)
    url='?f=2702&mode=split&cam=side&event=3Lz&trial=9'
    result=dict(trials=0,cells=0,links=0,poses=0)
    with browser(folder=root/'replay',url=url) as p:
        stable(p)
        assert call(p,"return s.f===2702 && s.variant==='trial' && Ice.variants.active()?.i>=0")
        assert p.is_visible('[data-trial="9"][aria-pressed=true]')
        if stills:p.screenshot(path=str(stills/'boundary.png'))
        for i,ev in enumerate(summary['events']):
            p.evaluate('code=>Ice.panel.select(Ice.events.find(e=>e.code===code))',ev['code'])
            stable(p)
            settings=p.locator('#timingMetric option').evaluate_all('opts=>opts.map(x=>x.value)')
            assert len(settings)==7
            for key in settings:
                p.select_option('#timingMetric',key)
                cells=p.locator('#timingCells button').evaluate_all('els=>els.map(x=>[+x.dataset.trial,x.innerText])')
                assert sorted(j for j,x in cells)==list(range(9))
                factor=100 if key in ['center_rise_m','chord_rise_m']else 1
                for k,text in cells:
                    row=table[(ev['code'],k)]
                    if not row[key]:assert text=='—'
                    else:assert abs(float(text)-factor*float(row[key]))<.05001,(key,text,row[key])
                    result['cells']+=1
            for r in ev['trials']:
                k=r['case']
                p.click(f'[data-trial="{k}"]')
                stable(p)
                assert p.is_visible('#altLayer')
                assert call(p,'return Ice.variants.sets.trial.row.case')==k
                # Check all alternate markers in this window and the active support.
                for col in [0,1]:
                    f=r['takeoff_f' if col==0 else 'landing_f']
                    p.locator('#timingSummary [data-frame]').nth(col).click()
                    stable(p)
                    q=call(p,"""const t=Ice.variants.active();return {f:s.f,case:Ice.variants.sets.trial.row.case,
                      support:t.support,shift:t.shift,xyz:Array.from(t.values.subarray(t.base,t.base+87))};""")
                    assert q['f']==f and q['case']==k
                    j=A['source_to_view'][f];u=A['view_to_capture'][j]
                    loc=np.flatnonzero(V['idx']==j)[0]
                    expected=np.r_[V['xyz'][k,loc].ravel(),V['rails'][k,loc].ravel()]
                    assert np.max(np.abs(expected-q['xyz']))<.000502
                    dif=np.linalg.norm(A['centre'][u]-V['root'][k,loc])*100
                    assert abs(float(dif)-q['shift'])<.0002
                    assert q['support']in [0,1,2,3]
                    result['links']+=1;result['poses']+=1
                result['trials']+=1
            p.click('#variantClose')
            assert not p.is_visible('#altLayer') and not p.is_visible('#variantLabel')
        p.set_viewport_size({'width':440,'height':848})
        p.click('[data-trial="7"]')
        assert call(p,'return $("timingCells").scrollWidth<=$("timingCells").clientWidth+1')
        seek(p,153)
        assert p.is_visible('#variantJump')
        p.click('#variantJump');stable(p)
        assert p.is_visible('#altLayer')
        if stills:p.screenshot(path=str(stills/'boundary_mobile.png'))
    assert len(table)==result['trials']
    print('PASS',result)
    (root/'work/boundary_checks.json').write_text(json.dumps(result,indent=2),'utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--stills',type=Path)
    run(**vars(parser.parse_args()))
