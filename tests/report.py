"""Check local report links, export from the same HTML with print styles and inspect text."""
from pathlib import Path
from urllib.parse import urlparse,parse_qs,unquote
import argparse,json,subprocess,shutil
from playwright.sync_api import sync_playwright
from .playback import until

def run(root=Path('.'),channel='chrome',skip_print=False,smoke=False):
    root=root.resolve()
    src=root/'results/analysis.html'
    folder=root/'tmp/pdfs'
    folder.mkdir(parents=True,exist_ok=True)
    info=json.loads((root/'results/summary.json').read_text('utf8'))
    errors=[]
    check={'source':info['source']['sha256']}
    with sync_playwright() as engine:
        client=engine.chromium.launch(channel=channel,headless=True,args=['--no-first-run','--disable-background-networking'])
        page=client.new_page(viewport=dict(width=1280,height=1000),device_scale_factor=1)
        page.route('http://**',lambda r:r.abort())
        page.route('https://**',lambda r:r.abort())
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(src.as_uri())
        audit=(src.parent/'validation/replication.json').exists() and (src.parent/'validation/review_effect.json').exists()
        assert page.locator('main section').count()==(10 if audit else 9)
        body=page.locator('body').inner_text()
        assert '三维' in body and all(s not in body for s in ['nan','undefined','None','NaN'])
        page.screenshot(path=str(folder/'report.png'))
        views=[]
        for w,h in [(1280,1000),(1000,740),(810,930),(390,840),(330,740)]:
            page.set_viewport_size(dict(width=w,height=h))
            overflow=page.evaluate('document.documentElement.scrollWidth-innerWidth')
            assert overflow<3,(w,overflow)
            views.append(dict(w=w,h=h,overflow=overflow))
        check['report_viewports']=views
        page.set_viewport_size(dict(width=1344,height=840))
        links=page.locator('a').evaluate_all('list=>list.map(x=>x.getAttribute("href"))')
        frames=[];static=[];nav=[]
        for href in links:
            parts=urlparse(href)
            assert not parts.scheme and not parts.netloc,href
            if parts.fragment:
                assert page.locator(href).count()==1,href
                nav.append(href)
                continue
            p=(src.parent/unquote(parts.path)).resolve()
            assert p.is_relative_to(root) and p.is_file(),href
            args=parse_qs(parts.query)
            if 'f' in args:
                f=int(args['f'][0])
                assert 0<=f<info['source']['frames'],href
                frames.append((f,href))
            else:static.append(href)
        check.update(frame_links=len(frames),static_links=len(static),unique_frames=len(set(k for k,_ in frames)))
        print('Report links',len(frames),len(static))
        if not smoke:
            examples=[]
            even=list(range(0,len(frames),max(1,len(frames)//10)))[:10]
            even.extend(i for i,(_,s) in enumerate(frames) if ('audit=' in s or 'trial=' in s) and i not in even)
            for ix in even:
                f,href=frames[ix]
                page.goto(src.parent.joinpath(urlparse(href).path).resolve().as_uri()+'?'+urlparse(href).query)
                until(page,'document.documentElement.dataset.ready==="true" && Ice.media.loaded && Ice.media.waiting===null && Ice.media.lastPresented===Ice.s.f')
                state=page.evaluate('[Ice.s.f,Ice.s.mode,Ice.s.cam,Ice.media.pts]')
                assert state[0]==f,(f,state)
                assert state[1]==parse_qs(urlparse(href).query)['mode'][0]
                if 'audit=roll' in href:
                    assert page.evaluate('Ice.s.sourceRoll&&Ice.s.crop==="feet"&&!!Ice.a.mirrored')
                    page.screenshot(path=str(folder/f'roll-{f}.png'))
                elif 'audit=' in href:
                    key=parse_qs(urlparse(href).query)['audit'][0]
                    assert page.evaluate('Ice.s.variant')==key and page.evaluate('!!Ice.variants.active()')
                    assert page.is_visible('#altLayer') and page.is_visible('#variantLabel')
                elif 'trial=' in href:
                    assert page.evaluate('Ice.s.variant==="trial" && !!Ice.variants.active()')
                examples.append(state)
            check['tested_targets']=examples
            page.goto(src.as_uri())
        if not skip_print:
            from pypdf import PdfReader
            target=root/'output/pdf/Skating-Analysis.pdf';target.parent.mkdir(exist_ok=True,parents=True)
            # Use reader-independent text and no absolute workstation hyperlinks.
            page.emulate_media(media='print')
            page.evaluate("""()=>{
              document.querySelectorAll('a').forEach(el=>el.removeAttribute('href'));
              const foot=document.querySelector('footer');
              foot.innerHTML=foot.innerHTML.replace('点击图表与帧号可打开相应位置。','可在同包的 HTML 报告中点击图表和帧号定位回放。');
            }""")
            footer="""<div style="width:100%;margin:0 11mm;color:#5b7080;font:9px Segoe UI,Microsoft YaHei,sans-serif;display:flex;justify-content:space-between">
            <span>花样滑冰　/　单路转播运动分析</span><span><span class="pageNumber"></span>　/　<span class="totalPages"></span></span></div>"""
            page.pdf(path=str(target),format='A4',prefer_css_page_size=True,display_header_footer=True,
                     margin={'top':'12mm','bottom':'12mm','left':'11mm','right':'11mm'},tagged=True,
                     footer_template=footer,header_template='<span></span>',print_background=True,outline=True)
            pdf=PdfReader(target)
            content=[p.extract_text() for p in pdf.pages]
            assert '运动轨迹' in content[0] and '三维' in content[0]
            assert not any('/Annots' in p and len(p['/Annots']) for p in pdf.pages)
            check['pdf_chars']=[len(x)for x in content]
            print('PDF',target.name,len(pdf.pages),'pages',check['pdf_chars'])
            for i,t in enumerate(content):
                (folder/f'page{i+1}.txt').write_text(t,encoding='utf8')
            if shutil.which('pdftoppm'):
                subprocess.run(['pdftoppm','-png','-r','105',str(target),str(folder/'page')],check=True)
        client.close()
    if errors:raise RuntimeError(errors)
    (root/'work/report_checks.json').write_text(json.dumps(check,indent=2),encoding='utf8')
    print('PASS')
if __name__=='__main__':
    flags=argparse.ArgumentParser()
    flags.add_argument('--root',type=Path,default=Path('.'));flags.add_argument('--skip-print',action='store_true')
    flags.add_argument('--channel',default='chrome');flags.add_argument('--smoke',action='store_true')
    run(**vars(flags.parse_args()))
