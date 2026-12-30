"""Generate candidate shot ranges and a private contact sheet for a new source."""
import sys,shutil
from pathlib import Path
import numpy as np
from .timeline import load
from .util import probe,write_json,sheet
from .bg import config
from .anchors import validate,calibrate

def template():
    meta=probe();T=load()
    n=len(T.pts)
    # Treat nearby false cuts as one candidate; human camera review is still needed.
    bounds=[0]
    for f in meta['cuts']:
        f=int(T.frames[T.idx[f]])
        if f>=bounds[-1]+8 and n-f>=8:bounds.append(f)
    bounds.append(n)
    plan=dict(name='Local skating analysis',generic=True,sha256=meta['sha256'],
              dimensions=[60.,30.,8.5],appearance=dict(white_boots=False,dark_hair=False),views=[])
    chosen=[]
    for i,(a,b) in enumerate(zip(bounds,bounds[1:])):
        ids=T.frames[(T.frames>=a)&(T.frames<b)]
        points=ids[np.unique(np.linspace(0,len(ids)-1,min(4,len(ids))).round().astype(int))]
        chosen.extend(points)
        plan['views'].append(dict(id=f'cam{i+1}',type='ptz',range=[a,b],acquisition_offset=0,
                                 anchors=[dict(frame=int(j),points=[]) for j in points]))
    dst=Path('program.json')
    if not dst.exists():write_json(dst,plan)
    d=Path('review');d.mkdir(exist_ok=True)
    for a in range(0,len(chosen),24):
        sheet(chosen[a:a+24],cols=3,w=480,name='shots_%02d'%(a//24))
    write_json('review/frames.json',dict(width=1920,height=1080,frames=T.frames,source=meta['sha256']))
    src=Path(__file__).with_name('controls.html')
    if src.is_file():
        shutil.copyfile(src,d/'controls.html')
        import json
        (d/'movie.js').write_text('const FRAMES='+json.dumps(T.frames.tolist())+';\nconst DEFAULTS='+json.dumps(plan,ensure_ascii=True)+';\n',encoding='utf8')
    print('Check the proposed cuts, scale and anchors in program.json before solving.')
def check():
    d=config();T=load()
    validate(d,T)
    for v in d['views']:
        if v['type']=='closeup':continue
        anchors=v.get('anchors',[])
        if not anchors and v['type']!='static':raise ValueError('Missing camera controls')
        for a in anchors or [dict(frame=v['range'][0])]:
            if not v['range'][0]<=a['frame']<v['range'][1] or T.dup[a['frame']]:raise ValueError('Invalid frame')
            c,cam,err=calibrate(a,v)
            print(v['id'],a['frame'],'xyz',c.round(3),'f_px',round(np.exp(cam[3]),2),'median',np.median(err) if len(err) else 'fixed')
if __name__=='__main__':
    if '--check' in sys.argv:check()
    else:template()
