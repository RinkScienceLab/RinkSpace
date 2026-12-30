"""Numerically check heatmap bins, point selection and replay deep links."""
import json, argparse
from pathlib import Path
from urllib.parse import urlsplit,parse_qs
import numpy as np
from playwright.sync_api import sync_playwright
from .playback import until
from ice.util import write_json
from ice.landmarks import analysis

def run(root,stills,channel):
    result=root/'results'
    with np.load(result/'refits.npz',allow_pickle=False)as f:B=dict(f)
    with np.load(result/'pose.npz',allow_pickle=False)as f:A=dict(f)
    diff,stats=analysis(A,B)
    u=B['u']
    fields=['max_relative_m','max_m','depth_component_m','transverse_component_m']
    url=(result/'stability.html').resolve().as_uri()
    if stills:stills.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as engine:
        browser=engine.chromium.launch(headless=True,channel=channel,args=['--disable-background-networking','--no-first-run'])
        p=browser.new_page(viewport=dict(width=1450,height=954))
        errors=[];views=[];checked=0;points=0;go={}
        def stop(route):
            errors.append(route.request.url)
            route.abort()
        p.route('http://**',stop);p.route('https://**',stop)
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.on('console',lambda e:errors.append(e.text)if e.type=='error'else None)
        p.goto(url)
        until(p,'document.documentElement.dataset.ready==="true"')
        def snap(k):
            if stills:p.screenshot(path=str(stills/f'stability_{k}.png'),full_page=True)
        def selection(expected=None):
            nonlocal points
            i,k,b,v,ref=p.evaluate("[at,node,mode,document.getElementById('peakVal').innerText,document.getElementById('jump').getAttribute('href')]")
            if expected is not None:assert (i,k)==expected,(expected,i,k)
            x=diff[fields[b]][i,k]
            assert abs(float(v.split()[0])-x*100)<.0052,(v,x)
            params=parse_qs(urlsplit(ref).query)
            name=diff['max_relative_case'if b==0 else'max_case'][i,k]
            assert params['audit']==['refit_'+name] and int(params['f'][0])==A['primary_source'][u[i]]
            assert p.locator('body').get_attribute('data-case')==name
            points+=1
            go.setdefault(name,ref)
        def bins():
            nonlocal checked
            l,h,size,span,winner,b=p.evaluate('[lo,hi,unit,scale,Array.from(hitmap),mode]')
            ids=np.arange(l,h+1)
            col=np.floor((u[ids]-u[l]).astype(float)*size/span).astype(int)
            assert (col>=0).all() and col.max()<size
            x=abs(diff[fields[b]]).astype('f')
            expected=np.full((size,x.shape[1]),-1,dtype='f')
            np.maximum.at(expected,col,x[ids])
            ix=np.array(winner).reshape(expected.shape)
            assert np.array_equal(ix<0,expected<0)
            assert np.array_equal(np.where(ix<0,-1.,x[ix,np.arange(x.shape[1])]),expected)
            checked+=expected.size
        snap('start')
        for b,k in enumerate(fields):
            p.locator('#mode button').nth(b).click()
            p.click('#peak')
            x=abs(diff[k]).astype('f')
            i,n=np.unravel_index(np.argmax(x),x.shape)
            selection((i,n))
            bins()
            p.select_option('#window','2')
            bins()
            p.select_option('#point','14')
            p.click('#rowPeak')
            l,h=p.evaluate('[lo,hi]')
            t=l+int(np.argmax(x[l:h+1,14]))
            selection((t,14))
            p.click('#columnPeak');selection((t,int(x[t].argmax())))
            p.select_option('#window','0')
        for w in [1920,1440,1080,970,819,680,530,390,320]:
            p.set_viewport_size(dict(width=w,height=853))
            until(p,'Math.floor(document.getElementById("heat").clientWidth)===w')
            info=p.evaluate("""()=>({overflow:document.documentElement.scrollWidth-innerWidth,
                plot:canvas.clientWidth,narrow:[...document.querySelectorAll('select,button,aside,aside>div')]
                .filter(e=>e.scrollWidth-e.clientWidth>2).map(e=>[e.tagName,e.scrollWidth,e.clientWidth,e.innerText.slice(0,20)])})""")
            assert info['overflow']<2 and info['plot']>260 and not info['narrow'],(w,info)
            views.append(dict(viewport=w,**info))
            bins()
            p.locator('#heat').scroll_into_view_if_needed()
            # Browser mouse events are integer screen pixels even when the
            # grid's CSS layout has a fractional left margin.
            target=p.evaluate("""()=>{const r=canvas.getBoundingClientRect(),k=25;
                 const x=Math.round(r.left+L+unit*dx/3),c=Math.floor((x-r.left-L)/dx);
                 return [x,Math.round(r.top+T+(k+.5)*dy),hitmap[c*rows+k],k]}""")
            p.mouse.click(target[0],target[1])
            selection((target[2],target[3]))
            p.locator('#heat').press('ArrowRight')
            selection((target[2]+1,target[3]))
            if w==390:snap('mobile')
        p.set_viewport_size(dict(width=1380,height=870))
        p.goto(url+'?f='+str(A['primary_source'][u[-2]])+'&point=L_pick')
        until(p,'document.documentElement.dataset.ready==="true"')
        selection((len(u)-2,26))
        p.click('#next');selection((len(u)-1,26))
        p.locator('#heat').press('Home');selection((0,26))
        p.select_option('#window','8')
        bins()
        snap('window')
        for val in p.locator('a').evaluate_all('items=>items.map(x=>x.getAttribute("href"))'):
            assert not urlsplit(val).scheme and (result/urlsplit(val).path).is_file()
        for k,link in list(go.items())[:5]:
            target=urlsplit(link)
            p.goto((result/target.path).resolve().as_uri()+'?'+target.query)
            f=int(parse_qs(target.query)['f'][0])
            try:until(p,'document.documentElement.dataset.ready==="true" && Ice.media.loaded && !Ice.media.v.seeking && Ice.media.waiting===null && Ice.media.lastPresented===Ice.s.f && !!Ice.variants.active()')
            except TimeoutError:
                print(link,p.evaluate('[Ice.s.f,Ice.media.lastPresented,Ice.media.lastDraw,Ice.media.pts,Ice.media.waiting,Ice.s.variant]'))
                raise
            actual=p.evaluate('[Ice.s.f,Ice.media.lastPresented,Ice.variants.active().refit]')
            assert actual==[f,f,k],(actual,f,k)
        browser.close()
    assert not errors,errors
    result=dict(views=views,selection_checks=points,bin_checks=checked,links=list(go.values())[:5])
    print('PASS',points,'points',checked,'buckets',len(views),'views',len(result['links']),'links')
    write_json(root/'work/stability_checks.json',result)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path('.'));cli.add_argument('--stills',type=Path)
    cli.add_argument('--channel',default='chrome')
    run(**vars(cli.parse_args()))
