"""Exercise only our local, standalone point editor in an isolated Chromium context."""
import json,sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from .playback import until

def check(folder):
    page_file=Path(folder,'review/controls.html').resolve()
    with sync_playwright() as engine:
        browser=engine.chromium.launch(headless=True,channel='chrome',args=['--disable-background-networking','--no-first-run'])
        page=browser.new_page(viewport=dict(width=1480,height=930))
        page.route('http://**',lambda r:r.abort())
        page.route('https://**',lambda r:r.abort())
        page.goto(page_file.as_uri())
        until(page,'loaded===0')
        page.fill('#X','-3');page.fill('#Y','8.75')
        cv=page.locator('#scene')
        w,h=[cv.bounding_box()[k] for k in ('width','height')]
        cv.click(position={'x':w*.5,'y':h*.6})
        assert page.locator('#list div').count()==1,page.locator('#note').inner_text()
        page.check('#fitK')
        page.locator('#fitK').blur()
        page.keyboard.press('ArrowRight')
        until(page,'loaded===1')
        page.click('#addFrame');cv.hover()
        page.mouse.wheel(0,-510);until(page,'zoom>2')
        cv.click(position={'x':w*.35,'y':h*.3})
        assert page.locator('#list div').count()==1
        page.click('#reset')
        with page.expect_download() as req:page.click('#download')
        obj=req.value
        doc=json.loads(obj.path().read_text('utf8'))
        assert obj.suggested_filename=='program.json'
        assert doc['views'][0]['anchors'][0]['estimate_k'] is True
        pos=doc['views'][0]['anchors'][0]['points'][0]
        assert pos[:3]==[-3,8.75,0] and abs(pos[3]-960)<3 and abs(pos[4]-648)<3,pos
        page.set_input_files('#file',obj.path())
        until(page,'loaded===0')
        assert page.locator('#list div').count()==1
        assert page.is_checked('#fitK')
        page.click('#list button')
        assert page.locator('#list div').count()==0
        print('PASS calibration editor. Add/zoom/select/download/reload/remove.',pos)
        sub=page_file.with_name('preflight.html')
        if sub.is_file():
            page.goto(sub.as_uri())
            cases=json.loads(sub.with_suffix('.json').read_text('utf8'))['views']
            n=sum(len(x['anchors']) for x in cases)
            assert page.locator('article').count()==n
            assert page.locator('figure svg').count()==n
            assert page.locator('svg .grid').count()>n*3
            page.evaluate("document.querySelectorAll('img').forEach(e=>e.loading='eager')")
            until(page,"[...document.images].every(x=>x.naturalWidth===1920)")
            assert page.locator('svg circle').count()==sum(len(a['residuals_px']) for x in cases for a in x['anchors'])
            page.screenshot(path=str(page_file.with_name('preview.png')))
            page.locator('input').first.check()
            assert not page.locator('svg').first.is_visible()
            for w in (1440,980,390):
                page.set_viewport_size(dict(width=w,height=830))
                assert page.evaluate('document.documentElement.scrollWidth-innerWidth')<3
            print('PASS preflight',len(cases),'cameras',n,'controls')
        browser.close()

if __name__=='__main__':check(sys.argv[1])
