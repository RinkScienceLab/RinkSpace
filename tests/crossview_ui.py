"""Check case data, visibility controls and actual jumps to both cameras."""
from pathlib import Path
import argparse,json,csv
from urllib.parse import urlsplit,parse_qs
from playwright.sync_api import sync_playwright
from .playback import until
from ice.util import write_json

def check(root,stills,layout,channel):
    if stills:stills.mkdir(exist_ok=True,parents=True)
    base=(root/'results/crossview.html').resolve() if layout is None else layout.resolve()
    cases=[];views=[];examples=[]
    def snap(label):
        if stills:page.screenshot(path=str(stills/f'cross_{label}.png'),full_page=True)
    errors=[];marks=0
    with sync_playwright() as engine:
        browser=engine.chromium.launch(headless=True,channel=channel,args=['--disable-background-networking','--no-first-run'])
        page=browser.new_page(viewport=dict(width=1440,height=960))
        def stop(route):
            errors.append(route.request.url)
            route.abort()
        page.route('http://**',stop);page.route('https://**',stop)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('console',lambda e:errors.append(e.text) if e.type=='error' else None)
        page.goto(base.as_uri())
        until(page,'document.documentElement.dataset.ready==="true"')
        assert page.locator('#moments button').count()==4
        assert 'NaN' not in page.locator('body').inner_text()
        snap('start')
        links=[]
        for i,n in enumerate([10,10,4,4]):
            page.locator('#moments button').nth(i).click()
            assert page.locator('#records tr').count()==n
            assert page.locator('image').count()==2
            assert page.locator('svg .obs').count()==n*2
            frames=[]
            for b in (0,1):
                url=page.locator('#go'+str(b)).get_attribute('href')
                frames.append(int(parse_qs(urlsplit(url).query)['f'][0]))
                links.append(url)
            for j in range(n):
                page.select_option('#landmark',str(j))
                row=page.locator('#records tr.chosen').inner_text().split('\t')
                vals=page.evaluate("[...['err0','err1','gap']].map(k=>document.getElementById(k).textContent.split(' ')[0])")
                assert row[1:4]==vals,(row,vals)
                cases.append(dict(frames=frames,landmark=page.locator('body').get_attribute('data-marker'),values=vals))
                marks+=1
            page.locator('#records button').first.click()
            assert page.locator('#landmark').input_value()=='0'
            page.locator('#img0 [data-pt="2"]').dispatch_event('click')
            assert page.locator('#landmark').input_value()=='2'
            page.click('#before');page.click('#both')
            assert page.locator('#before').get_attribute('aria-pressed')=='false'
            page.click('#bare')
            assert page.locator('#img1 circle').count()==0
            page.click('#bare');page.click('#zoom');page.click('#rays')
            assert page.locator('#img1 svg image').evaluate('e=>e.width.baseVal.value')==1080
            space=page.locator('#space')
            space.focus();space.press('ArrowLeft')
            box=space.bounding_box()
            x,y=box['x']+50,box['y']+150
            start=space.locator('text').first.text_content()
            page.mouse.move(x,y);page.mouse.down();page.mouse.move(x+120,y+30,steps=5);page.mouse.up()
            assert start!=space.locator('text').first.text_content()
            if i==3:snap('local')
            page.click('#reset')
        assert marks==28
        for width in [1920,1440,1080,963,830,680,559,390,330,320]:
            page.set_viewport_size(dict(width=width,height=817))
            info=page.evaluate("""()=>({overflow:document.documentElement.scrollWidth-innerWidth,
             width:document.querySelector('#img0').clientWidth,
             elements:[...document.querySelectorAll('button,select,figcaption,.key')].filter(e=>e.scrollWidth-e.clientWidth>2).map(e=>e.textContent)})""")
            assert info['overflow']<2 and info['width']>121 and not info['elements'],(width,info)
            views.append(dict(viewport=width,**info))
            if width==390:snap('mobile')
        if layout is None:
            rows=list(csv.DictReader((root/'results/crossview.csv').open(encoding='utf-8-sig')))
            assert len(rows)==marks*2
            for case in cases:
                for i,frame in enumerate(case['frames']):
                    [r]=[row for row in rows if int(row['target_frame'])==frame and row['name']==case['landmark']]
                    assert abs(float(r['held_error_px'])-float(case['values'][i]))<=.0501
                    assert abs(float(r['mono_gap_m'])*100-float(case['values'][2]))<=.0501
            for u in page.locator('a').evaluate_all('els=>els.map(e=>e.getAttribute("href"))'):
                assert not urlsplit(u).scheme and (base.parent/urlsplit(u).path).is_file(),u
            page.set_viewport_size(dict(width=1420,height=910))
            page.goto(base.as_uri()+'?frame=4911&point=L_wrist')
            until(page,'document.documentElement.dataset.ready==="true"')
            assert page.locator('body').get_attribute('data-pair')=='2'
            assert page.locator('body').get_attribute('data-marker')=='L_wrist'
            for url in links:
                u=urlsplit(url)
                f=int(parse_qs(u.query)['f'][0])
                page.goto((base.parent/u.path).resolve().as_uri()+'?'+u.query)
                until(page,'document.documentElement.dataset.ready==="true" && Ice.media.loaded && Ice.media.waiting===null && Ice.s.f===Ice.media.lastPresented')
                assert page.evaluate('Ice.s.f')==f
                examples.append(f)
        browser.close()
    assert not errors,errors
    print('PASS',marks,'points',len(views),'layouts',examples)
    if layout is None:write_json(root/'work/crossview_checks.json',dict(cases=cases,views=views,links=examples))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path('.'))
    cli.add_argument('--stills',type=Path)
    cli.add_argument('--layout',type=Path)
    cli.add_argument('--channel',default='chrome')
    check(**vars(cli.parse_args()))
