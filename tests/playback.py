"""Automated checks of the local desktop viewer. Uses an isolated, headless profile.
No network or existing browsing data. The optional full pass decodes every frame.
Run from the project root after 'python -m ice.player'.
"""
from pathlib import Path
import sys,json,time,argparse
import numpy as np
from playwright.sync_api import sync_playwright
from contextlib import contextmanager

def until(page,fn,timeout=12):
    start=time.perf_counter()
    while not page.evaluate('()=>('+fn+')'):
        if time.perf_counter()-start>timeout:raise TimeoutError(fn)
        page.wait_for_timeout(25)

@contextmanager
def browser(folder='replay',channel='chrome',w=1440,h=900,url='',software=False):
    with sync_playwright() as p:
        options=['--disable-background-networking','--no-first-run','--disable-background-timer-throttling']
        if software:options.extend(['--use-angle=swiftshader','--enable-unsafe-swiftshader'])
        client=p.chromium.launch(channel=channel or None,headless=True,args=options)
        errors=[]
        page=client.new_page(viewport={'width':w,'height':h},device_scale_factor=1)
        page.on('pageerror',lambda e:errors.append(str(e)+e.stack))
        page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        def offline(route):
            errors.append('Remote URL '+route.request.url)
            route.abort()
        page.route('http://**',offline);page.route('https://**',offline)
        try:
            page.goto(Path(folder,'index.html').resolve().as_uri()+url)
            until(page,'document.documentElement.dataset.ready==="true"')
            until(page,'Ice.media.failed|| (Ice.media.loaded && !Ice.media.v.seeking && Ice.media.waiting===null)')
            yield page
        finally:
            client.close()
            if errors:raise RuntimeError(errors)

def call(page,js):return page.evaluate('()=>{const {a,d,s,$,media,stage}=Ice;'+js+'}')
def seek(page,i):
    call(page,'media.pause(false);media.seek(%d);'%i)
    until(page,'Ice.media.waiting===null&&!Ice.media.v.seeking')
    f=call(page,'return [s.f,media.lastDraw]')
    assert f==[i,i],f

COMPARE=r"""async ids=>{
  const {a,d,s,media:m}=Ice;
  const issues=[],delays=[];
  let exact=0,seen=0,maxError=0;
  for(const f of ids){
    const start=performance.now();
    m.seek(f,true);
    while(m.waiting!==null||m.lastPresented!==f||m.v.seeking) {
      if(performance.now()-start>1200)break;
      await new Promise(resolve=>setTimeout(resolve,6));
    }
    const ts=m.pts;
    const dt=ts-a.ts[f];
    maxError=Math.max(maxError,Math.abs(dt));
    const j=a.idx[f],u=a.take[j];
    if(m.lastPresented===f && !m.v.seeking && m.waiting===null && m.lastDraw===f &&
       s.f===f && s.j===j && s.u===u && Math.abs(dt)<.00011)exact++;
    else issues.push([f,s.f,m.lastDraw,m.lastPresented,ts,a.ts[f],m.waiting,j,s.j,u,s.u]);
    delays.push(performance.now()-start);
    seen++;
  }
  return {exact,seen,issues,delays,maxError};
}"""
def pts_check(page,out,full):
    assert call(page,'return media.rvfc&&media.loaded&&!s.fallback')
    n=call(page,"Ice.mode('source');s.sourceBones=false;return s.n")
    if full:ids=list(range(n))
    else:
        gen=np.random.default_rng(913029)
        key=call(page,'return Ice.events.flatMap(x=>[x.start_frame,x.end_frame,x.focus_frame]).concat(d.profile.cuts)')
        ids=np.unique(np.r_[0,n-1,gen.integers(0,n,128),key]).astype(int).tolist()
        gen.shuffle(ids)
    times=[];seen=correct=0;errors=[];max_error=0.
    start=time.perf_counter()
    for k in range(0,len(ids),80):
        rec=page.evaluate(COMPARE,ids[k:k+80])
        correct+=rec['exact'];seen+=rec['seen']
        errors+=rec['issues'];times+=rec['delays']
        max_error=max(max_error,rec['maxError'])
        info=dict(browser=page.evaluate('navigator.userAgent'),video_sha256=call(page,'return d.profile.sha256'),
                  complete=seen==len(ids),all_frames=full,targets=len(ids),tested=seen,exact_pts=correct,
                  errors=errors,tolerance_s=.00011,max_pts_error_s=max_error,criterion='presented source frame, decoded PTS, requested frame, overlay frame and pose frame agree after seeking',
                  median_settle_ms=float(np.median(times)),p95_settle_ms=float(np.percentile(times,95)),
                  elapsed_s=time.perf_counter()-start)
        out.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
        print(f'{seen} / {len(ids)}   exact {correct}    median {np.median(times):.0f}ms    elapsed {time.perf_counter()-start:.1f}s',flush=True)
        if len(errors)>8:raise RuntimeError(errors[:5])
    if errors:raise RuntimeError(errors[:5])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--full',action='store_true')
    ap.add_argument('--folder',default='replay')
    ap.add_argument('--channel',default='chrome')
    ap.add_argument('--result',default='work/browser_pts.json')
    args=ap.parse_args()
    with browser(folder=args.folder,channel=args.channel) as page:
        pts_check(page,Path(args.result),args.full)
