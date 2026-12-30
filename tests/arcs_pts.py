"""Check every contact in the visual blade audit by stepping the real UI."""
import argparse,json,csv
from pathlib import Path
from playwright.sync_api import sync_playwright
from .playback import until

CHECK=r"""async (list) => {
 const $=id=>document.getElementById(id),state=document.documentElement.dataset;
 let n=0,dt=0;
 for (const [f,side,t] of list) {
   const start=performance.now();
   for (;;) {
     if(state.frame===String(f)&&state.still===String(f)&&state.side===side&&$('loading').hidden&&!$('film').seeking)break;
     if(performance.now()-start>3000)return {n,dt,error:{frame:f,side,t,state:{...state},time:$('film').currentTime,caption:$('loading').textContent}};
     await new Promise(res=>setTimeout(res,9));
   }
   const shift=Math.abs(Number(state.pts)-t);
   if(!isFinite(shift)||shift>.00011)return {n,dt,error:{frame:f,t,shift}};
   dt=Math.max(shift,dt);
   n++;
   $('next').click();
 }
 return {n,dt};
}"""
def run(root,channel,out):
    base=root.resolve()/'results'
    errors=[]
    with (base/'blade_arcs.csv').open(encoding='utf-8-sig')as src:
        seq=[[int(r['frame']),r['side'],float(r['pts_s'])]for r in csv.DictReader(src)]
    if not seq:print('No contacts to test');return
    status=dict(channel=channel,source=json.loads((base/'summary.json').read_text('utf8'))['source']['sha256'],
        tested=0,total=len(seq),unique_frames=len(set(x[0]for x in seq)),max_delta_s=0.,complete=False,errors=errors)
    with sync_playwright()as engine:
        client=engine.chromium.launch(channel=channel,headless=True,args=['--disable-background-networking','--no-first-run'])
        p=client.new_page(viewport=dict(width=1260,height=860))
        def offline(r):
            errors.append(r.request.url);r.abort()
        p.route('http://**',offline);p.route('https://**',offline)
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.goto((base/'arcs.html').as_uri()+f'?f={seq[0][0]}&side={seq[0][1]}')
        until(p,'document.documentElement.dataset.ready==="true"')
        for i in range(0,len(seq),100):
            passed=p.evaluate(CHECK,seq[i:i+100])
            status['tested']+=passed['n']
            if 'error'in passed:errors.append(passed['error'])
            status['max_delta_s']=max(status['max_delta_s'],passed['dt'])
            status['complete']=status['tested']==len(seq) and not errors
            out.write_text(json.dumps(status,indent=2),'utf8')
            print(status['tested'],'/',len(seq),status['max_delta_s'],flush=True)
            if errors:raise RuntimeError(errors)
        client.close()
    assert status['complete']
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path('.'));cli.add_argument('--channel',default='chrome')
    cli.add_argument('--out',type=Path,default=Path('work/arc_pts.json'))
    run(**vars(cli.parse_args()))
