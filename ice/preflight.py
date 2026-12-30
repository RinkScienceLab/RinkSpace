"""Review calibration anchors without running neural networks or tracking.
Images are local frame-cache references. The overlays are SVG in one HTML file.
"""
from pathlib import Path
from html import escape as esc
from itertools import groupby
import numpy as np
from .anchors import calibrate,validate,points
from .timeline import load,samples
from .ptz import project,basis
from .bg import config
from .util import write_json
from .cameras import summarize

def lines(dim):
    l,w,r=dim
    h=l/2;k=w/2
    for a,b,half,longitudinal in [(h,k,h,False),(k,h,k,True)]:
        for p in np.arange(-int(half//2),int(half//2)+1)*2.:
            delta=max(0.,abs(p)-a+r)
            reach=b-r+np.sqrt(max(0.,r*r-delta*delta))
            t=np.linspace(-reach,reach,max(10,round(reach*5)))
            x,y=np.full_like(t,p),t
            if longitudinal:x,y=y,x
            yield ('axis' if p==0 else 'grid'),np.c_[x,y,0.*t]
    for corner in range(4):
        theta=np.linspace(corner*np.pi/2,(corner+1)*np.pi/2,65)
        x,y=[1.,-1.,-1.,1.][corner]*(h-r),[1.,1.,-1.,-1.][corner]*(k-r)
        u=x+r*np.cos(theta)
        v=y+r*np.sin(theta)
        yield 'rim',np.c_[u,v,u*0]
        stop=[[-x,k],[-h,-y],[-x,-k],[h,-y]][corner]
        yield 'rim',np.linspace([u[-1],v[-1],0.],[*stop,0.],121)

def overlay(c,q,dim,a):
    h=['<svg viewBox="0 0 1920 1080" aria-hidden="true">']
    for kind,x in lines(dim):
        good=(x-c)@basis(q)[2]>.25
        xy=project(x,q,c) if good.all() else np.where(good[:,None],project(np.where(good[:,None],x,c+basis(q)[2]),q,c),0.)
        good&=np.all((xy>[-800.,-800.])&(xy<[2720.,1880.]),axis=1)
        for visible,block in groupby(range(len(x)),lambda i:bool(good[i])):
            if not visible:continue
            pix=xy[list(block)]
            if len(pix)<2:continue
            t=' '.join(f'{u:.1f},{v:.1f}'for u,v in pix)
            h.append(f'<polyline class="{kind}" points="{t}"/>')
    if 'points'in a:
        p,marks=points(a)
        pred=project(p,q,c)
        for i,((x,y),(u,v)) in enumerate(zip(marks,pred)):
            h.append(f'<circle r="10" cx="{x:.1f}" cy="{y:.1f}"/><path d="M{u-7:.1f},{v:.1f}h14M{u:.1f},{v-7:.1f}v14"/><text x="{x+11:.1f}" y="{y-10:.1f}">{i+1}</text>')
    return ''.join(h)+'</svg>'

HEAD="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self' file:">
<title>冰场标定预检</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1450px;padding:22px 3vw 46px;background:#0b151f;color:#e8f4fa;font:15px/1.65 'Segoe UI','Microsoft YaHei',sans-serif}
header,aside{max-width:900px}h1{font-size:26px;margin:0}h2{margin:35px 0 5px;border-bottom:1px solid #36485b}
h3{font-size:17px;margin:8px 0}span,p,aside{color:#adc5d5}p{margin:6px 0 12px}b,a{color:#7de6ce}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,550px),1fr));gap:18px}
article{background:#132433;border:1px solid #32485b;border-radius:14px;padding:14px;min-width:0}
figure{position:relative;overflow:hidden;width:100%;margin:12px 0}img,svg{display:block;width:100%}
svg{position:absolute;inset:0;pointer-events:none;fill:none;stroke-linejoin:round}
svg .grid{stroke:#145883;stroke-width:1.8;opacity:.7}svg .axis{stroke:#bf4c40;stroke-width:4}svg .rim{stroke:#05e8d7;stroke-width:5}
svg circle{stroke:#ffe477;stroke-width:3.5}svg path{stroke:#dd1f59;stroke-width:4}
text{font-weight:700;font-size:23px;stroke:#20303b;stroke-width:5;paint-order:stroke;fill:white}
summary,label{cursor:pointer}input{accent-color:#73e1ce}input:checked~section svg{visibility:hidden}
details{margin:6px 0}pre{white-space:pre-wrap;font:14px/1.6 Consolas,monospace}small{color:#ffc172}a{overflow-wrap:anywhere}
</style>
<header><h1>冰场标定预检</h1>
<p>青线为场地边界，蓝线为 2 米网格，红线为场地两条中轴线。黄圈为输入地标，红十字为三维地标投影到画面的拟合位置。单击图片可查看缓存原图。</p>
<aside>此页使用各标定帧独立求得的相机参数。检查边界、尺度与地标分布，再运行连续跟踪。点位残差小仍可能有尺度或深度偏差。灵敏度按每个图像坐标独立扰动 1 像素做一阶估算，假定地标与主点已知。仅启用联合估计的帧会调整径向畸变系数。</aside>
<p><a href="controls.html">回到标定编辑器</a>　<a href="preflight.json">导出参数与诊断</a></p></header>"""

def render(a,v,d):
    f=a['frame']
    info={}
    c,q,err=calibrate(a,v,info)
    path=f'../work/frames/{f:05d}.jpg'
    result=dict(frame=f,center=c,angles_deg=np.degrees(q[:3]),focal_px=np.exp(q[3]),k=q[4],
                residuals_px=err,stats=summarize(err),**info)
    desc=f'输入相机参数，焦距 {np.exp(q[3]):.1f} px'
    if len(err):
        desc=f'{len(err)} 点 · 残差中位数 {np.median(err):.2f} px · 最大 {err.max():.2f} px'
    h=f'<article><h3>#{f}　<span>{desc}</span></h3><a href="{path}"><figure><img loading="lazy" src="{path}" alt="原片第 {f} 帧">{overlay(c,q,d,a)}</figure></a>'
    h+=f'<div>相机位置 <b>({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) m</b>　焦距 <b>{np.exp(q[3]):.1f} px</b></div>'
    if info:
        fchange='固定' if info['known_focal'] else f'{info["focal_fraction_per_px"]:.2%}'
        cchange='固定' if info['known_center'] else f'{info["centre_m_per_px"]*100:.1f} cm'
        change=f'±{info["distortion_per_px"]:.4f} / px' if info['estimate_k'] else '固定'
        h+=f'<p>每像素灵敏度　机位中心 {cchange}　焦距 {fchange}<br>径向畸变系数 k　{q[4]:.5f}（{change}）</p>'
        if info['centre_m_per_px']>.2 or info['focal_fraction_per_px']>.03 or np.max(err)>6:
            h+='<small>几何约束较弱或有较大残差。建议增加分散的地标并检查离群点。</small>'
        h+='<details><summary>查看每个地标的残差</summary><pre>'+'  '.join(f'{i+1} → {r:.2f}px'for i,r in enumerate(err))+'</pre></details>'
    return h+'</article>',result

def main():
    d,T=config(),load()
    validate(d,T)
    pages=[HEAD]
    review=Path('review')
    review.mkdir(exist_ok=True)
    rows=[]
    for i,v in enumerate(d['views']):
        mode=v['type']
        start,end=v['range']
        pages.append(f'<h2>{i+1:02}　{esc(v["id"])} · {esc(mode)}　<span>#{start} – #{end-1}</span></h2>')
        if mode=='closeup':
            pages.append('<p>特写区间不参与场地标定。</p>')
            continue
        a=sorted(v.get('anchors',[]),key=lambda x:x['frame'])
        if not a and mode=='static':a=[dict(frame=start)]
        if not a:raise ValueError('Missing controls for '+v['id'])
        frames=np.array([x['frame']for x in a])
        ids=T.frames[(T.frames>=start)&(T.frames<end)]
        if not np.isin(frames,ids).all() or len(np.unique(frames))!=len(frames):raise ValueError('Check anchor frames in '+v['id'])
        if mode=='static'and len(a)!=1:raise ValueError('Static cameras need just one anchor')
        if mode in ('moving','floor'):
            spacing=np.diff(np.searchsorted(ids,frames))
            if frames[0]!=ids[0] or frames[-1]!=ids[-1] or np.max(spacing,initial=0)>v.get('max_gap',samples(T.rate,2.4 if mode=='floor' else .24)):
                raise ValueError('Add both endpoint controls and respect max_gap for '+v['id'])
        pages.append(f'<input type="checkbox" id="v{i}"><label for="v{i}">隐藏标定线</label><section>')
        block=dict(id=v['id'],range=v['range'],type=mode,anchors=[])
        for anchor in a:
            h,info=render(anchor,v,d['dimensions'])
            pages.append(h)
            block['anchors'].append(info)
            print(v['id'],info['frame'],info['stats'])
        pages.append('</section>')
        if mode=='ptz' and len(a)>1:
            c=np.array([t['center']for t in block['anchors']])
            spread=np.max(np.linalg.norm(c-np.median(c,axis=0),axis=1))
            block['center_spread_m']=float(spread)
            pages.append(f'<p>各帧独立求得的相机中心到中位位置的最大距离为 {spread:.3f} m。</p>')
            if spread>v.get('max_center_spread_m',.75):pages.append('<small>机位差异超过设定上限，请复核地标与固定机位假设。</small>')
        rows.append(block)
    if not rows:raise ValueError('At least one calibrated view is required')
    write_json(review/'preflight.json',dict(sha256=d['sha256'],dimensions=d['dimensions'],views=rows))
    (review/'preflight.html').write_text('\n'.join(pages)+'</html>',encoding='utf8')
    print('Review', (review/'preflight.html').resolve())

if __name__=='__main__':main()
