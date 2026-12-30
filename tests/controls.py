"""Check input, playback modes, data panel, projection consistency and portability."""
from .playback import *
from urllib.parse import urlsplit
from urllib.request import url2pathname
def actual_view(page):
    return call(page,'return [s.f,s.j,s.u,a.ts[s.f],media.lastPresented,media.pts,media.waiting]')

def stable(page):
    until(page,'Ice.media.waiting===null && !Ice.media.v.seeking && Ice.media.lastPresented===Ice.s.f',timeout=5)
    return actual_view(page)
def run(page,stills=None,full=True):
    result={}
    def snap(name):
        if stills:page.screenshot(path=str(stills/(name+'.png')))
    assert call(page,'return media.loaded')
    assert not call(page,'return s.fallback')
    start=stable(page)
    snap('initial')
    result['initial']=start
    pip=page.locator('#movie')
    original=pip.bounding_box()
    handle=page.locator('#movieHeader')
    q=handle.bounding_box()
    page.mouse.move(q['x']+35,q['y']+12);page.mouse.down()
    page.mouse.move(q['x']-120,q['y']-85,steps=4);page.mouse.up()
    moved=pip.bounding_box()
    assert original['x']-moved['x']>135 and original['y']-moved['y']>80
    handle.dblclick(position={'x':35,'y':14})
    assert abs(pip.bounding_box()['x']-original['x'])<1
    result['pip_movable']=True
    # The compact viewer stores vertices to the nearest millimetre, projections to 1/8px.
    result['render_projection']=call(page,"""
      let e=[],scores=[];
      for(let j=0;j<a.ids.length;j++){
        if(!a.valid[j])continue;
        for(let k=0;k<25;k++){
          const i=j*25+k;
          const uv=Ice.project(j,a.xyz[3*i],a.xyz[3*i+1],a.xyz[3*i+2]);
          if(!uv)throw Error('behind the camera');
          e.push(Math.hypot(uv[0]-a.projected[2*i],uv[1]-a.projected[2*i+1]));
        }
      }
      e.sort((x,y)=>x-y);
      return {count:e.length,median:e[e.length>>1],p99:e[Math.floor(e.length*.99)],max:e[e.length-1]};
    """)
    assert result['render_projection']['p99']<1
    for i in range(1,9):
        page.keyboard.press(str(i))
        assert call(page,'return s.cam')==['','follow','rink','top','feet','left','right','broadcast','side'][i]
        if i in (2,5,7):snap('camera_'+str(i))
    page.keyboard.press('1')
    result['cameras']=8
    clip=page.locator('#stage').bounding_box()
    x,y=(clip['x']+clip['width']/2,clip['y']+clip['height']/2)
    prev=call(page,'return stage.p.yaw')
    page.mouse.move(x,y);page.mouse.down();page.mouse.move(x+105,y+51,steps=3);page.mouse.up()
    assert abs(call(page,'return stage.p.yaw')-prev)>.35
    page.mouse.wheel(0,-133);until(page,'Ice.stage.p.zoom<.95')
    page.keyboard.press('r')
    assert call(page,'return stage.p.zoom')==1
    for v in ('split','source','fusion','model','inset'):
        page.click('button[data-mode="'+v+'"]')
        assert call(page,'return s.mode')==v
    result['layouts']=5
    page.click('#layers')
    for v in ('bones','both','figure'):page.click('button[data-model="'+v+'"]')
    for v in ['sourcePoints','sourceOutline','sourceHands','sourceRink','showCentre','showArrows']:
        page.check('input[data-option="'+v+'"]')
    if call(page,'return !!a.mirrored'):
        page.check('[data-option="sourceRoll"]')
        assert call(page,'return s.sourceRoll')
        if full:
            seek(page,4364)
            assert call(page,'return [1,2].includes(a.edge[2*s.u])||[1,2].includes(a.edge[2*s.u+1])')
        page.uncheck('[data-option="sourceRoll"]')
        result['roll_counterfactual']=True
    page.click('#closeLayers')
    page.click('#crop')
    assert call(page,"return s.crop")=='body'
    page.click('#crop')
    snap('tracking')
    page.click('#crop')
    for val in ['edge','height','knee','roll','quality','air','blade','spin','speed']:
        page.select_option('#metric',val)
        assert call(page,'return s.metric')==val
    result['metrics']=9
    page.click('#frame')
    page.fill('#location','00:00.000');page.keyboard.press('Enter')
    assert stable(page)[0]==0
    page.keyboard.press('End')
    assert stable(page)[0]==call(page,'return s.latest')
    page.keyboard.press('Home')
    assert stable(page)[0]==0
    if full:
        seek(page,135)
        page.keyboard.press('ArrowRight')
        assert stable(page)[:3]==[136,113,113]
        page.keyboard.press('Alt+ArrowRight')
        assert stable(page)[0]==137
        page.keyboard.press('ArrowLeft')
        assert stable(page)[0]==136
        page.select_option('#stepping','motion')
        seek(page,2259)
        page.click('#next')
        assert stable(page)[0]==2263
        page.keyboard.press('ArrowLeft')
        assert stable(page)[0]==2259
        seek(page,2421)
        page.click('#next')
        assert stable(page)[0]==2423
        seek(page,4911)
        page.keyboard.press('ArrowRight')
        assert stable(page)[0]==4910
        result['stepping']='repeat, two overlaps and gap verified'
    page.click('button[data-panel="events"]')
    page.click('.item[data-entry]');stable(page)
    page.click('[data-action="focus"]')
    assert call(page,'return Ice.strip.t1-Ice.strip.t0')<call(page,'return d.profile.duration')
    page.click('#chartFull')
    page.click('[data-action="play"]')
    until(page,'Ice.s.playing&&Ice.s.loop&&Ice.media.waiting===null')
    t=call(page,'return [s.begin,s.end]')
    page.wait_for_timeout(2080)
    page.keyboard.press('Space')
    state=stable(page)
    assert t[0]<=state[0]<=t[1],state
    result['loop']=t
    page.click('#clearLoop');assert not call(page,'return s.loop')
    page.click('[data-list]');page.click('[data-group="steps"]')
    if full:
        page.select_option('#stepFilter','turn')
        page.click('.item[data-entry]')
        stable(page)
        if call(page,'return !!d.checks.supportStudy'):
            assert '再次检出' in page.locator('#eventPanel').inner_text()
            result['support_study']=True
        snap('step')
        page.click('[data-list]');page.click('[data-group="main"]')
        page.click('[data-entry="FCSp4"]');stable(page);snap('spin')
        page.click('[data-action="next"]');stable(page)
        page.click('[data-list]');page.click('[data-entry="StSq4"]');stable(page)
        page.click('[data-steps="window"]')
        assert page.locator('.item').count()==56
        result['step_list']=56
        count=call(page,"""
          let n=0;const p=$('eventPanel'),u=s.selected;
          for (const x of [...Ice.events,...Ice.steps]){
            Ice.panel.select(x);if(!p.querySelector('h3')||/NaN|undefined/.test(p.innerText))throw Error(x.id||x.code);
            n++;
          }
          return n;
        """)
        result['detail_pages']=count
        stable(page)
    page.click('button[data-panel="quality"]')
    assert page.locator('#frameCheck').count()==1
    if full and call(page,'return !!d.checks.disputes'):
        for i in (1220,3713,3717,5053):
            seek(page,i);stable(page)
            assert '单帧抽查有分歧' in page.locator('#frameCheck').inner_text()
        result['disputes']=4
    if full and call(page,'return !!a.edgeState'):
        i=call(page,'const u=a.edgeState.findIndex(x=>x>0&&x<3);return a.frames[Math.floor(u/2)]')
        seek(page,i);stable(page)
        assert '阈值敏感' in page.locator('#frameCheck').inner_text()
        assert '用刃对参数敏感' in page.locator('#frameCheck').inner_text()
        result['weak_edge_example']=i
        snap('sensitivity')
    page.click('#files')
    assert page.locator('#modal[open]').count()==1
    snap('downloads')
    result['file_links']=page.locator('#modalBody a').count()
    for uri in page.locator('#modalBody a').evaluate_all('links=>links.map(a=>a.href)'):
        url=urlsplit(uri)
        assert url.scheme=='file' and Path(url2pathname(url.path)).is_file(),uri
    page.keyboard.press('Escape')
    page.click('#help');assert page.locator('#modal[open]').count()==1
    page.click('#closeModal')
    page.click('button[data-panel="data"]')
    result['viewports']=[]
    for w,h in [(1920,1080),(1440,900),(1280,720),(1024,768),(390,844)]:
        page.set_viewport_size({'width':w,'height':h});page.wait_for_timeout(170)
        overflow=call(page,"""return {
        width:document.body.scrollWidth-window.innerWidth,
        transport:document.querySelector('.transport').scrollWidth-document.querySelector('.transport').clientWidth,
        figure:$('stage').clientWidth,chart:$('cursor').clientHeight,panel:$('dataPanel').scrollHeight-$('dataPanel').clientHeight
        }""")
        assert overflow['width']<2 and overflow['transport']<4 and overflow['figure']>175 and overflow['chart']>40,overflow
        result['viewports'].append(dict(viewport=[w,h],**overflow))
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--folder',default='replay')
    ap.add_argument('--stills',default=None)
    ap.add_argument('--out',default='work/controls.json');ap.add_argument('--channel',default='chrome')
    args=ap.parse_args()
    stills=Path(args.stills) if args.stills else None
    if stills:stills.mkdir(exist_ok=True,parents=True)
    with browser(folder=args.folder,channel=args.channel) as page:
        out=run(page,stills,call(page,'return s.n===5145&&!!d.checks.spot_report'))
    print(out)
    Path(args.out).write_text(json.dumps(out,indent=2),encoding='utf8')
