"""Check the rendered trace markers, statuses, actual original PTS and player links."""
from pathlib import Path
import argparse,csv,json
from urllib.parse import urlsplit,parse_qs
from playwright.sync_api import sync_playwright
from .playback import until

def run(root,stills,channel,smoke):
    base=(root/'results/arcs.html').resolve()
    if stills:stills.mkdir(parents=True,exist_ok=True)
    with (base.parent/'blade_arcs.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
    summary=json.loads((base.parent/'validation/arcs.json').read_text('utf8'))
    by_key={(int(x['frame']),x['side']):x for x in rows}
    links=[];views=[];errors=[];checked=[]
    with sync_playwright()as client:
        b=client.chromium.launch(headless=True,channel=channel,args=['--disable-background-networking','--no-first-run'])
        p=b.new_page(viewport=dict(width=1440,height=950))
        def block(route):
            errors.append(route.request.url);route.abort()
        p.route('http://**',block);p.route('https://**',block)
        p.on('pageerror',lambda e:errors.append(str(e)+e.stack))
        p.on('console',lambda e:errors.append(e.text) if e.type=='error' else None)
        def snap(label):
            if stills:p.screenshot(path=str(stills/f'arc_{label}.png'),full_page=True)
        def sample():
            state=p.evaluate('({...document.documentElement.dataset})')
            if not state.get('frame'):
                assert not p.is_visible('#watch')
                return
            try:until(p,'document.documentElement.dataset.frame===document.documentElement.dataset.still&&!document.querySelector("#film").seeking&&document.querySelector("#loading").hidden',5)
            except TimeoutError:
                snap('error')
                print(p.evaluate('[{...document.documentElement.dataset},document.querySelector("#film").currentTime,document.querySelector("#loading").textContent]'),errors)
                raise
            st=p.evaluate('({...document.documentElement.dataset})')
            r=by_key[int(st['frame']),st['side']]
            assert abs(float(r['pts_s'])-float(st['pts']))<.00011,(r,st)
            div=p.locator('body').inner_text()
            assert 'NaN' not in div and 'undefined' not in div
            assert p.locator('#cases tr').count()==(6 if int(r['fit'])else 1)
            assert p.locator('#f').input_value()==r['frame']
            href=p.locator('#watch').get_attribute('href')
            q=parse_qs(urlsplit(href).query)
            assert q['f']==[r['frame']]
            assert q['cam']==[dict(L='left',R='right')[r['side']]]
            if int(r['fit']):assert q['a'][0]==r['window_begin_f'] and q['b'][0]==r['window_end_f']
            checked.append(dict(frame=int(st['frame']),side=st['side'],pts_s=st['pts'],group=r['comparison']))
            return href
        p.goto(base.as_uri())
        until(p,'document.documentElement.dataset.ready==="true"')
        sample();snap('first')
        assert p.evaluate('D.records.length')==len(rows)
        assert p.locator('#examples button').count()==len(summary['disagreements'])
        for i,(f,s)in enumerate(summary['disagreements']):
            p.locator('#examples button').nth(i).click()
            href=sample()
            assert (checked[-1]['frame'],checked[-1]['side'])==(f,s)
            if i==0 or f in(2490,3588):snap(str(f))
            if i<1 or not smoke:links.append(href)
        for group in ('fit','compared','agree','sensitive','unclassified','unavailable','all'):
            p.select_option('#group',group);sample()
            n=len(rows)if group=='all'else summary['fits'][1]if group=='fit'else summary['compared']if group=='compared'else summary['counts'][group]
            assert int(p.locator('#position').inner_text().split('/')[-1])==n
            if group=='unavailable':snap('absent')
        for key in ('overlay','basis','raw'):
            p.click('#'+key);assert p.locator('#'+key).get_attribute('aria-pressed')=='false'
            p.click('#'+key);assert p.locator('#'+key).get_attribute('aria-pressed')=='true'
        p.select_option('#group','compared')
        for bias in ('pixel3_ok','pixel6_ok','weak',''):
            p.select_option('#bias',bias);sample()
            n=sum(r['comparison']in['agree','disagree']and(not bias or (not int(r['pixel6_ok'])if bias=='weak'else int(r[bias])))for r in rows)
            assert int(p.locator('#position').inner_text().split('/')[-1])==n
        if rows:
            for side in ('L','R',''):
                p.select_option('#side',side);sample()
            p.select_option('#group','all')
            p.click('#next');sample()
            p.click('#back');sample()
            p.fill('#f',str(rows[0]['frame']));p.press('#f','Enter')
            sample()
            p.click('#ribbon',position=dict(x=650,y=25))
            sample()
        for w in (1920,1440,1150,1110,946,800,701,656,600,390,330,320):
            p.set_viewport_size(dict(width=w,height=871));p.wait_for_timeout(95)
            width=p.evaluate('document.documentElement.scrollWidth-innerWidth')
            if w==390:snap('mobile')
            assert width<2,(w,width)
            views.append([w,width])
        p.set_viewport_size(dict(width=1440,height=920))
        if rows:
            f,s=summary['disagreements'][0]if summary['disagreements']else (rows[0]['frame'],rows[0]['side'])
            p.goto(base.as_uri()+f'?f={f}&side={s}')
            until(p,'document.documentElement.dataset.ready==="true"')
            sample()
            assert int(checked[-1]['frame'])==int(f) and checked[-1]['side']==s
        print('Matches',len(rows),'rows,',len(checked),'presented frames,',len(views),'layouts',flush=True)
        for url in links:
            ref=urlsplit(url)
            q=parse_qs(ref.query)
            p.goto((base.parent/ref.path).resolve().as_uri()+'?'+ref.query)
            until(p,'document.documentElement.dataset.ready==="true"&&Ice.media.loaded&&Ice.media.waiting===null&&Ice.media.lastPresented===Ice.s.f')
            state=p.evaluate('[Ice.s.f,Ice.s.cam,Ice.s.loop,Ice.s.sourceRoll]')
            assert state==[int(q['f'][0]),q['cam'][0],True,True],state
        b.close()
    assert not errors,errors
    print('PASS',len(links),'blade jumps')
    if not smoke:(root/'work/arc_checks.json').write_text(json.dumps(dict(browser=channel,frames=checked,views=views,links=links),indent=2),'utf8')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path('.'));cli.add_argument('--stills',type=Path)
    cli.add_argument('--channel',default='chrome');cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
