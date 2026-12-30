"""Paired diagnostic projections over exact, source-only boot observations."""
import base64,csv,math
from pathlib import Path
import cv2,numpy as np
from .charts import svg,line,dot,link,text

def extract(source,target_s):
    import av
    with av.open(str(source)) as a:
        v=a.streams.video[0]
        v.thread_type='AUTO'
        offset=next(a.decode(v)).pts
        ts=round(offset+target_s/float(v.time_base))
        a.seek(max(0,ts-1),stream=v)
        for frame in a.decode(v):
            if abs(frame.pts-ts)<=max(1,.001/float(v.time_base)):
                im=frame.to_ndarray(format='bgr24')
                if im.shape[:2]!=(1080,1920):
                    im=cv2.resize(im,(1920,1080),interpolation=cv2.INTER_AREA if im.shape[1]>1920 else cv2.INTER_CUBIC)
                return im
            if frame.pts>ts:break
    return None

def examples(folder,A):
    with (folder/'edge_observability.csv').open(encoding='utf-8-sig',newline='') as stream:
        choices=[r for r in csv.DictReader(stream) if r['classified']=='1' and
                 float(r['boot_observation_index'])>=.50 and float(r['ankle_observation_index'])>=.50]
    if not choices:return ''
    choices.sort(key=lambda r:float(r['steeldiff_px']))
    panels=[]
    for q in (.10,.50,.90):
        r=choices[round((len(choices)-1)*q)]
        f=int(r['source_frame'])
        fr=extract(folder.parent/'input.mp4',A['pts'][f])
        if fr is None:continue
        def points(term):
            return np.array([[float(r[n+'_'+term+'_'+c+'_px'])for c in 'xy'] for n in ('tail','pick','boot','ankle')])
        a=points('original')
        b=points('mirror')
        extremes=np.vstack((a,b));x,y=extremes.min(0);X,Y=extremes.max(0)
        span=int(math.ceil(max(42,(X-x)*.82,(Y-y)*1.27)))
        if span>530 or min(x,y)<0 or X>=1920 or Y>=1080:continue
        w=2*span;h=int(round(span*1.24))
        c=max(0,min(1920-w,round((x+X-w)*.5)))
        d=max(0,min(1080-h,round((y+Y-h)*.5)))
        crop=fr[d:d+h,c:c+w]
        ok,png=cv2.imencode('.png',crop)
        if not ok:continue
        H=h*288/w
        plot=f'<image width="288" height="{H:.3f}" preserveAspectRatio="none" href="data:image/png;base64,{base64.b64encode(png).decode()}"/>'
        for v,mirror in ((a,False),(b,True)):
            z=(v-[c,d]+.5)*(288/w)
            color='#ffdc42' if mirror else ('#ff633e' if r['side']=='L' else '#14bfff')
            coords=lambda y:' '.join('%.2f,%.2f'%tuple(t) for t in y)
            path='M'+coords(z[:2])+'M'+coords([z[:2].mean(0),z[2],z[3]])
            dashed='stroke-dasharray="5 4"' if mirror else ''
            for ink,sw in [('#051e38',4.),(color,2.1)]:
                plot+=f'<path d="{path}" fill="none" stroke="{ink}" stroke-width="{sw}" {dashed}/>'
            for i in (2,3):
                plot+=f'<circle cx="{z[i,0]:.2f}" cy="{z[i,1]:.2f}" r="{i+1.5}" fill="{color}" stroke="#0a2640" stroke-width="1.3"/>'
        lbl=('左刀'if r['side']=='L' else '右刀')+'　'+('外刃' if r['edge']=='outside'else'内刃')+'倾向'
        title=f'#{f}　{lbl}'
        jump=link(f,'split','feet')+'&amp;audit=roll'
        panels.append(f'<a class="sample" href="{jump}">'+svg(288,int(math.ceil(H)),title,plot)+
           f'<b>{title}</b><small>刀端 {float(r["steeldiff_px"]):.2f} px · 鞋身 {float(r["boot_shift_px"]):.1f} px</small></a>')
    return '<div class="examples">'+''.join(panels)+'</div>' if panels else ''
