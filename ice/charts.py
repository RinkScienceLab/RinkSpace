"""Inline, printable SVGs calculated from the exported arrays."""
import math
from html import escape
import numpy as np

PALETTE={'jump':'#c44c2d','hop':'#a16e12','spin':'#6a55aa','sequence':'#176cb7'}
STEP={'transfer':'换脚','cross':'交叉换脚','turn':'前后转向','pivot':'支点转向','series':'连续转体','change':'换刃','toe':'刀齿支撑','kneel':'跪滑'}
STEP_COLORS=['#2f8786','#3a7197','#ed855d','#ccab62','#7867a5','#0b9585','#cb5e5e','#284158']

def link(f,mode='split',cam=None):
    return f'../replay/index.html?f={int(f)}&amp;mode={mode}'+(f'&amp;cam={cam}' if cam else '')
def svg(w,h,title,content):
    return f'<svg class="plot" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}"><title>{escape(title)}</title>{content}</svg>'
def text(x,y,value,size=13,fill='#435b6e',anchor='middle',bold=False):
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" text-anchor="{anchor}" font-size="{size}" font-weight="{660 if bold else 450}">{escape(str(value))}</text>'
def line(x,y,u,v,color='#d6e1e7',width=1):
    return f'<path d="M{x:.1f},{y:.1f}L{u:.1f},{v:.1f}" stroke="{color}" stroke-width="{width}" fill="none"/>'
def path(x,y,color,width=1.9,fill='none'):
    points=' '.join(f'{a:.2f},{b:.2f}' for a,b in zip(x,y))
    return f'<polyline points="{points}" stroke="{color}" fill="{fill}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>'
def dot(x,y,r,c):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}" stroke="#fff" stroke-width="1.25"/>'
def intervals(a):
    m=np.diff(np.r_[0,np.asarray(a,int),0])
    return zip(np.where(m>0)[0],np.where(m<0)[0])

def rink(A,dim,events):
    w,h=718,380
    L,W,R=dim
    scale=min((w-42)/L,(h-42)/W)
    centre=np.array([w*.5,h*.5-5])
    p=A['trajectory']*[scale,-scale]+centre
    width,height=L*scale,W*scale
    l=(w-width)/2;t=centre[1]-height/2
    wall=f'<rect x="{l}" y="{t}" width="{width}" height="{height}" rx="{R*scale}"'
    marks=[]
    for k in np.arange(-int(L//10)*5,int(L//10)*5+.1,5):marks.append(line(w*.5+k*scale,t,w*.5+k*scale,t+height,'#bfd4dc' if k==0 else '#d9e8ea'))
    for k in np.arange(-int(W//10)*5,int(W//10)*5+.1,5):
        y=centre[1]-k*scale
        marks.append(line(l,y,l+width,y,'#bfd4dc' if k==0 else '#d9e8ea'))
    marks.append(line(centre[0],t+height-10,centre[0],t+height-2,'#c65230',5))
    speed=A['speed']
    scale_max=max(.01,float(np.nanmax(speed)))
    palette=np.array([[27,77,142],[0,145,129],[220,88,36]])
    bins=32
    strokes=[[]for _ in range(bins)]
    groups=[]
    for a,b in intervals(A['capture_ok']&(A['camera_count']>0)):
        for i in range(a,b-1):
            x,y=p[i];u,v=p[i+1]
            strokes[min(bins-1,round(speed[i]/scale_max*(bins-1)))].append(f'M{x:.1f},{y:.1f}L{u:.1f},{v:.1f}')
    for i,items in enumerate(strokes):
        q=2*i/(bins-1);k=int(q>.9999);u=q-k
        color='#%02x%02x%02x'%tuple(np.rint((1-u)*palette[k]+u*palette[k+1]).astype(int))
        groups.append(f'<path d="{"".join(items)}" stroke="{color}" fill="none" opacity=".91" stroke-width="2.15" stroke-linecap="round"/>')
    bg=wall+' fill="#f3f9fa"/><clipPath id="rink">'+wall+'/></clipPath><g clip-path="url(#rink)">'+''.join(marks)+'</g>'
    bg+=''.join(groups)+wall+' fill="none" stroke="#9eb7c2" stroke-width="2"/>'
    labels=[];used=[]
    for i,evt in enumerate(events):
        x,y=p[evt['u']]
        if not np.isfinite(x+y):continue
        col=PALETTE[evt['category']]
        f=evt['focus_frame']
        # Co-located takeoff/landing and spin labels should both remain clickable.
        options=[(x,y)]+[(x+r*np.cos(t),y+r*np.sin(t))for r in (26,35,46,62) for t in np.arange(8)*np.pi/4]
        u,v=next(((u,v) for u,v in options if 17<u<w-17 and 14<v<h-24 and
                all(np.hypot(u-a,v-b)>25 for a,b in used)),(x,y))
        used.append((u,v))
        leader=(line(x,y,u,v,col,1.4)+dot(x,y,3,col)) if (x,y)!=(u,v) else ''
        labels.append(f'<a href="{link(f)}"><title>#{f} {escape(evt["label"])}</title>'+
                      leader+dot(u,v,11,col)+text(u,v+4.5,i+1,12,'white',bold=True)+'</a>')
    key=text(21,h-4,'每格 5 m',12,anchor='start')+text(w-24,h-4,f'X →   {L:g} m',12,anchor='end')
    key+=text(w/2,h-4,'主机位所在长边',12)
    return svg(w,h,'冰面中心轨迹，按速度着色，圆点与下方动作编号对应',bg+''.join(labels)+key)

def timing(A,events):
    W,H=1010,208
    t=A['time'];v=A['speed'];top=max(1,np.ceil(np.nanmax(v)))
    l,r,a,b=42,W-16,52,H-28
    x=l+(r-l)*t/max(.001,t[-1])
    y=b-v*(b-a)/top
    groups=[]
    for k in (0,.5,1):
        h=b-(b-a)*k
        groups+= [line(l,h,r,h),text(l-9,h+4,f'{k*top:g}',13,anchor='end')]
    groups.append(text(9,22,'m/s',13,anchor='start'))
    for q in np.linspace(0,t[-1],min(9,1+int(np.ceil(t[-1]/1.75)))):
        xx=l+(r-l)*q/t[-1]
        groups.append(text(xx,H-6,f'{int(round(q))//60:02d}:{int(round(q))%60:02d}',13))
    for i,vv in enumerate(events):
        x0,x1=x[vv['u0']],x[vv['u1']]
        col=PALETTE[vv['category']]
        k=max(2,x1-x0)
        yy=14+18*(i%2)
        groups.append(f'<a href="{link(vv["focus_frame"])}"><title>{escape(vv["label"])}</title><rect x="{x0:.2f}" y="{a-9}" width="{k:.2f}" height="{b-a+9}" fill="{col}" opacity=".08"/>'+
                        line(x0,a-9,x0+k,a-9,col,3)+line(x[vv['u']],a-9,x[vv['u']],yy+6,col,.9)+text(x[vv['u']],yy+3,i+1,13,col,bold=True)+'</a>')
    for c,d in intervals(A['capture_ok']&(A['camera_count']>0)):
        groups.append(path(np.r_[x[c],x[c:d],x[d-1]],np.r_[b,y[c:d],b],'none',0,'#d6edeb'))
        groups.append(path(x[c:d],y[c:d],'#08756d',1.8))
    peak=np.nanargmax(v)
    groups.append(dot(x[peak],y[peak],4,'#113b50'))
    return svg(W,H,'估计采样时间与水平速度，动作编号可跳转至对应回放',''.join(groups))

def flight_graph(A,items):
    w,h=300,142
    axis=''
    maximum=max([.05]+[r['center_rise_from_launch_m']for r in items])
    max_h=math.ceil(maximum*10)/10
    panel=[]
    for row in items:
        idx=slice(row['u0'],row['u1']+1)
        z=A['centre'][idx,2].astype(float)
        if not np.isfinite(z).all():continue
        t=np.linspace(21,w-14,len(z))
        v=110-(z-z[0])*85/max_h
        g=line(21,110,w-14,110)+line(21,25,w-14,25)+line(t[0],v[0],t[-1],v[-1],'#6c8496',1.4)
        for x,y in zip(t,v):
            if len(v)<24:g+=dot(x,y,3.3,'#dc7150')
        j=int(np.argmin(v))
        g+=path(t,v,'#be4b2c',2.1)+dot(t[j],v[j],4,'#14394f')
        g+=text(21,14,'+'+f'{max_h:.1f}'+' m',11,anchor='start')+text(21,132,'0 s',12,anchor='start')+text(w-14,132,f'{row["duration_s"]:.2f} s',12,anchor='end')
        panel.append('<a class="jumpplot" href="'+link(row['focus_frame'],'split','side')+'"><b>'+escape(row['code'])+'</b>　'+
                     f'{100*row["center_rise_from_launch_m"]:.0f} cm'+svg(w,h,'相对离冰点的中心高度',g)+'</a>')
    return '<div class="jumpplots">'+''.join(panel)+'</div>'

def footwork(A,events,seq):
    w,h=1020,116
    i,j=(seq['u0'],seq['u1']) if seq else (0,len(A['speed'])-1)
    l,r=64,w-10
    gx=lambda u:l+(u-i)/max(1,j-i)*(r-l)
    items=[]
    for foot in [0,1]:
        y=40+28*foot
        items.append(text(l-10,y+17,['左刀','右刀'][foot],14,anchor='end'))
        code=A['edge'][i:j+1,foot]
        cuts=np.r_[0,np.where(np.diff(code)!=0)[0]+1,len(code)]
        for a,b in zip(cuts,cuts[1:]):
            color=['#ebedef','#2e82b1','#ce653c','#abc7cc','#d9a42c','#6c7a84','#ebedef','#885c9d'][code[a]]
            x=gx(i+a)
            f=int(A['primary_source'][min(j,i+a)])
            if f<0:continue
            items.append(f'<a href="{link(f,"split","feet")}"><rect x="{x:.2f}" y="{y}" width="{max(.5,gx(i+b)-x):.2f}" height="22" fill="{color}"/></a>')
    for x in events:
        if not i<=x['u']<=j:continue
        px=gx(x['u'])
        col=STEP_COLORS[list(STEP).index(x['type'])]
        items.append(f'<a href="{link(x["focus_frame"],"split","feet")}"><title>#{x["focus_frame"]} {escape(x["label"])}</title>'+
                     line(px,29,px,37,col,1.7)+dot(px,22 if x['type'] in ('transfer','cross') else 12,5,col)+'</a>')
    for k in np.linspace(i,j,7):
        items.append(text(gx(k),109,f'{A["time"][round(k)]:.1f}',12,anchor='end' if k==j else 'middle'))
    return svg(w,h,'接冰用刃时间轴，横坐标为估计拍摄时间（秒）', ''.join(items))

def spin_plot(A,event):
    from .kinematics import smooth
    i,j=event['u0'],event['u1']
    hz=float(1/np.median(np.diff(A['time'])))
    t=np.arange(i,j+1)
    rate=60*smooth(np.abs(A['rps'][t].astype(float)),.067*hz)
    left,right=51,758
    x=np.linspace(left,right,len(t))
    maxrpm=math.ceil(max(30.,float(np.nanmax(rate)))/50.)*50.
    y=109-84*rate/maxrpm
    content=line(left,25,right,25)+line(left,67,right,67)+line(left,109,right,109)
    for h,q in [(25,maxrpm),(67,maxrpm/2),(109,0)]:
        content+=text(40,h+4,f'{q:g}',13,anchor='end')
    k=int(np.argmax(rate))
    content+=path(np.r_[x[0],x,x[-1]],np.r_[109,y,109],'none',0,'#ece9f6')+path(x,y,'#6b55a8',2)
    content+=dot(x[k],y[k],4,'#6b55a8')
    content+=text(max(110,min(699,x[k])),y[k]-8,f'{rate[k]:.0f} rpm',14,'#6b55a8',bold=True)
    for f,q in enumerate(np.linspace(0,event['duration_s'],5)):
        content+=text(left+.25*f*(right-left),144,f'{q:.2f} s',13,anchor='end' if f==4 else 'start' if f==0 else 'middle')
    # Distinct colours are tied to the skater's own left and right feet.
    for item in event['feet']:
        a,b=x[item['u0']-i],x[item['u1']-i]
        c='#c65535'if item['side']=='L'else '#187ca8'
        content+=line(a,117,b,117,c,6)
    # Ground path of the smoothed selected support blade, in a local 1:1 view.
    L=A['blade'][t].mean(axis=2)[:,:,:2]
    foot=A['axis_foot'][t]-1 if 'axis_foot' in A else np.where(A['support'][t]==1,0,1)
    points=smooth(L[np.arange(len(t)),foot].astype(float),hz*.21)
    if np.isfinite(points).all():
        m=(points.max(0)+points.min(0))/2
        scale=98./max(.5,np.max(np.ptp(points,axis=0)))
        x,y=(np.array([902,64])+[scale,-scale]*(points-m)).T
        content+=line(790,14,790,135)+path(x,y,'#14867b',2.45)
        content+=dot(x[0],y[0],5,'#126d62')+dot(x[-1],y[-1],5,'#c55036')
        length=.5 if scale<245 else .2
        half=scale*length/2
        content+=line(902-half,128,902+half,128,'#435b6e',2)+text(902,144,f'{length:g} m',12)
    return f'<a class="spinplot" href="{link(event["focus_frame"],"split","top")}">'+svg(1010,151,'转速、左右支撑区间及支撑刀局部轨迹',content)+'</a>'

def audit_graph(A,B,V,anchor,flight):
    """Two solutions from one camera, then in the plane spanned by Z and view depth.
    Use the main fit's camera for both. Do not use the alternative trial's crop."""
    j=A['source_to_view'][anchor]
    u=A['view_to_capture'][j]
    i=int(np.flatnonzero(V['spin720_u']==u)[0])
    T=np.stack([A['body'][u],V['spin720_body'][i]])
    D=(T-A['camera_centre'][j])@A['camera_R'][j].T
    xy=D[:,:,:2]*A['camera_focal'][j]/D[:,:,2:]
    k=2/(1+np.sqrt(np.maximum(.01,1-4e-6*A['camera_distortion'][j]*(xy**2).sum(-1))))
    uv=xy*k[...,None]+[960.,540.]
    np.testing.assert_allclose(uv[0],A['body_uv'][j],atol=.002,rtol=0.)
    depth=A['camera_R'][j,2,:2]
    depth=depth/max(1.e-6,np.linalg.norm(depth))
    side=np.stack([T[:,:,:2]@depth,-T[:,:,2]],axis=2)
    d_pix=np.median(np.linalg.norm(uv[0]-uv[1],axis=1))
    d_3d=np.median(np.linalg.norm(T[0]-T[1],axis=1))
    colors=['#087e76','#a13b83']
    out=[]
    def card(x,w,title):
        out.append(f'<rect x="{x}" y="0" width="{w}" height="226" rx="10" fill="#f2f6f9"/>')
        out.append(text(x+w/2,23,title,14,bold=True))
    for n,(pos,label,measure) in enumerate([(uv,'同一转播机位',f'点间距中位数 {d_pix:.2f} px'),
                                           (side,'从侧面观察',f'三维点间距中位数 {100*d_3d:.1f} cm')]):
        x=223*n
        card(x,214,f'#{anchor}  ·  {label}')
        low=pos.min((0,1));high=pos.max((0,1))
        pts=(pos-(low+high)/2)*min([186,148]/np.maximum(1.e-6,high-low))+[x+107,111]
        for m,(points,c) in enumerate(zip(pts,colors)):
            out.append('<g'+(' stroke-dasharray="4.2 3.3"'if m else '')+'>')
            for ix in [[3,4],[5,6,12,11,5],[9,7,5],[6,8,10],[11,13,15,17,19,15],[12,14,16,20,22,16]]:
                out.append(path(*points[ix].T,c,2.4))
            out.append(path(*np.stack([points[3:5].mean(0),points[5:7].mean(0)]).T,c,2.4))
            out.append('</g>')
            for r in [5,6,9,10,11,12,13,14,15,16]:
                out.append(dot(*points[r],2.55,c))
        out.append(text(x+107,213,measure,13))
    # Real capture samples on a common time axis. Vertical lines mark launch definitions.
    card(446,454,flight['code']+'  ·  身体中心离冰面的高度（米）')
    def capture(f):return int(A['view_to_capture'][A['source_to_view'][f]])
    starts=[capture(flight[s+'_frames'][0])for s in ('base','auto')]
    ends=[capture(flight[s+'_frames'][1])for s in ('base','auto')]
    seq=np.arange(max(0,min(starts)-5),min(len(A['time']),max(ends)+6))
    f=A['primary_source'][seq]
    z=np.stack([q['centre'][seq,2]for q in (A,B)])
    lo=math.floor(z.min()*5)/5;hi=math.ceil(z.max()*5)/5
    X=lambda i:493+(i-seq[0])*386/(len(seq)-1)
    Y=lambda h:185-144*(h-lo)/(hi-lo)
    for h in np.arange(lo,hi+.01,.2):
        out.extend([line(493,Y(h),879,Y(h)),text(485,Y(h)+4,f'{h:.1f}',12,anchor='end')])
    for t in np.linspace(0,len(seq)-1,5).round().astype(int):
        out.append(text(X(seq[t]),207,'#'+str(f[t]),12))
    for m,c in enumerate(colors):
        out.append('<g'+(' stroke-dasharray="5 4"'if m else '')+'>')
        out.append(path(X(seq),Y(z[m]),c,2.6))
        out.append('</g>')
        i=starts[m];h=z[m,i-seq[0]]
        out.extend([line(X(i),185,X(i),Y(h),c,1.5),dot(X(i),Y(h),4.8,c)])
    return svg(900,226,'转播投影、侧视差异与起跳边界敏感性',''.join(out)),d_pix,d_3d
