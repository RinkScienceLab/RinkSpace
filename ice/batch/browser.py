"""Traverse the offline library in an isolated headless desktop browser."""
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit, parse_qs, unquote
from playwright.sync_api import sync_playwright
import numpy as np
from tests.playback import call, until
from . import LIBRARY, load, save, sha


def test_catalog(page,expected):
    page.evaluate("Promise.all([...document.images].map(i=>{i.loading='eager';return i.decode()}))")
    page.evaluate("document.querySelectorAll('details').forEach(e=>e.open=true)")
    topics = page.locator('#topic option').count()
    for width in (1440,1024,768,390,360):
        page.set_viewport_size(dict(width=width,height=930))
        for i in range(topics):
            page.select_option('#topic', str(i))
            assert page.locator('[data-topic]:visible tr[data-refit]:visible').count() == expected
            assert page.evaluate("""() => [...document.querySelectorAll(
                '#refit,#refit table,#refit tbody tr,#refit td,#refit .refit-bar'
            )].every(el=>el.scrollWidth<=el.clientWidth+1)""")
        layout = page.evaluate("""() => [
          document.documentElement.scrollWidth,
          [...document.querySelectorAll('[data-item]')].filter(x=>x.scrollWidth>x.clientWidth+1).length,
          document.querySelectorAll('[data-item]').length,
          [...document.images].every(x=>x.naturalWidth>0)]""")
        if layout!=[width,0,expected,True]:
            raise ValueError(f'Unexpected layout at {width}: {layout}')
    page.set_viewport_size(dict(width=1440,height=930))
    if topics:
        page.select_option('#topic','0')
    page.evaluate("document.querySelectorAll('details').forEach(e=>e.open=false)")
    page.fill('#query','no-such-skater-xyz')
    assert page.is_visible('#empty')
    page.fill('#query','')
    if page.locator('#sort').count():
        for key in ['speed','duration','path','order']:
            page.select_option('#sort',key)
            values = page.locator('[data-item]').evaluate_all('(rs,k)=>rs.map(r=>+r.dataset[k])',key)
            assert values==sorted(values,reverse=key!='order')
    if page.locator('#jump-pick').count():
        page.locator('#compare summary').click()
        for i in range(page.locator('#jump-pick option').count()):
            page.select_option('#jump-pick',str(i))
            ids = page.locator('[data-element]:visible tbody tr:visible').evaluate_all(
                    '(rs)=>rs.map(r=>r.dataset.for)')
            assert ids
            title = page.locator(f'article[data-slug="{ids[0]}"] h3').inner_text()
            page.fill('#query',title)
            assert page.locator('[data-element]:visible tbody tr:visible').count()>=1
            page.fill('#query','')
        page.select_option('#jump-pick','0')
        page.locator('#compare summary').click()


def catalog_queries(page,catalog):
    """Check combined searches and aliases, including slugs shared by events."""
    items = [(event['event_id'],row) for event in catalog['events'] for s in event['segments']
             for row in s['programs']]
    def poster(row):
        return row['links'].get('replay',row['links']['meta'])
    refit = page.locator('#refit')
    if refit.count():
        refit.locator('summary').click()
        for topic in range(3):
            page.select_option('#topic', str(topic))
            assert page.locator('[data-topic]:visible [data-refit]:visible').count() == len(items)
        page.select_option('#topic', '0')
    def query(words):
        page.fill('#query',words)
        selected = set(page.locator('[data-item]:visible a.photo').evaluate_all(
            '(rs)=>rs.map(a=>a.getAttribute("href"))'))
        if refit.count():
            assert selected == set(page.locator('[data-topic]:visible [data-refit]:visible')
                                   .evaluate_all('(rows)=>rows.map(r=>r.dataset.refit)'))
        return selected
    rates = {(key,r['rate_hz']) for key,r in items if r.get('rate_hz')}
    for key,hz in sorted(rates):
        expected = {poster(r) for event,r in items if key==event and r.get('rate_hz')==hz}
        assert expected==query(f'{key} {hz:g} Hz')
    aliases = {name for _,r in items for name in r.get('aliases',[])}
    for name in aliases:
        expected = {poster(r) for _,r in items if name==r['skater_name'] or name in r.get('aliases',[])}
        assert expected<=query(name)
    selectors = 0
    if page.locator('#event-pick, #event-choices').count():
        def pick(key):
            if page.locator('#event-pick').count():
                page.select_option('#event-pick',key)
            else:
                page.locator(f'#event-choices input[value="{key}"]').check()
        for event in catalog['events']:
            key = event['event_id']
            pick(key)
            assert query('')=={poster(r) for name,r in items if key==name}
            selectors += 1
        pick('')
        assert query('')=={poster(r) for _,r in items}
    page.fill('#query','')
    if refit.count():
        refit.locator('summary').click()
    return len(rates)+len(aliases)+selectors


def ready(page):
    until(page,'document.documentElement.dataset.ready==="true" && Ice.media.loaded && '
               '!Ice.media.v.seeking && Ice.media.waiting===null && Ice.media.lastPresented===Ice.s.f',22)
    assert call(page,'return !!(media.rvfc && !media.failed && !s.fallback && stage.cam)')


def test_reader(page):
    if not page.locator('#batch-report').count():
        return 0
    page.locator('a[href="#batch-report"]').click()
    page.wait_for_selector('#batch-report[open] .audit-table')
    chapters = page.locator('#chapter option').count()
    page.select_option('#chapter',index=chapters-1)
    until(page,"location.hash.slice(1)===document.getElementById('chapter').value")
    assert page.locator('#batch-report [download]').get_attribute('href')=='BATCH_REPORT.md'
    assert page.locator('#batch-report table').count()>0
    page.locator('#batch-report a[href="#main"]').click()
    until(page,"location.hash==='#main'")
    page.locator('#batch-report summary').click()
    return chapters


def check_stream(page,data,flight):
    """Exercise the native AV decoder and app callback in both browsers."""
    from tests.view_sync import RUN
    margin = max(1, round(.4/np.median(np.diff(data['pts']))))
    first = max(0,flight['start_frame']-margin)
    last = min(len(data['pts'])-1,flight['end_frame']+margin)
    call(page,"media.v.muted=true;Ice.mode('split');Ice.camera('follow');")
    seek(page,first,data)
    sample = page.evaluate(RUN,[first,last,1.])
    if sample['mismatches'] or sample['presented']<5:
        raise ValueError('Playback callback did not follow decoded video')
    count = call(page,'return media.v.webkitAudioDecodedByteCount')
    if count is not None and count<=0:
        raise ValueError('No native audio decoding')
    return dict(first=first,last=last,code=flight['code'],presented=sample['presented'],
                skipped=sample['skipped_between_callbacks'],mismatches=len(sample['mismatches']),
                audio_decoded_bytes=count)


def seek(page,f,data):
    call(page,f'media.pause(false);media.seek({int(f)},true);')
    until(page,f'Ice.media.waiting===null&&!Ice.media.v.seeking&&Ice.media.lastPresented==={int(f)}')
    return check_frame(page,f,data)


def check_frame(page,f,data):
    v = call(page,'return [s.f,media.lastDraw,media.lastPresented,s.j,s.u,media.pts]')
    j = int(data['source_to_view'][f])
    u = int(data['view_to_capture'][j])
    target = [int(f)]*3+[j,u]
    if v[:5]!=target or abs(v[5]-data['pts'][f])>=.00011:
        raise ValueError(f'Presentation mismatch: {v}, intended {target}')
    return abs(v[5]-data['pts'][f])


def check_blade_layers(page):
    """Exercise the blade lines, depth and optional centre on a caught skate."""
    return call(page,r"""
      const t=stage.trails;
      const saved={showCentre:s.showCentre,showArrows:s.showArrows,limbs:s.limbs,model:s.model};
      const mode=s.mode,cam=s.cam,f=s.f,states=[];
      if(!a.valid[s.j])throw Error('Blade view requires a calibrated frame');
      try {
        Ice.mode('split');
        s.showCentre=s.showArrows=s.limbs=true;
        for(const [view,model,occlude,count] of [
          ['follow','figure',true,16],['feet','figure',true,16],
          ['left','figure',false,8],['right','figure',false,8],
          ['follow','both',false,16],['follow','bones',false,16]]){
          s.model=model;Ice.camera(view);stage.render();
          const markers=t.centreDots.mesh;
          if(!t.cue.visible || !markers.visible || markers.count!==3 || markers.material.depthTest ||
             !t.links.mesh.visible || t.links.mesh.count!==count ||
             t.links.mesh.material.depthTest!==occlude || t.dots.mesh.material.depthTest!==occlude ||
             stage.body.index!==s.j || s.f!==f || stage.gfx.getContext().getError())
            throw Error('Inconsistent blade layer at '+[f,view,model]);
          states.push([view,model]);
        }
        s.showCentre=false;s.model='figure';stage.render();
        if(t.centreDots.mesh.visible||t.centreLinks.mesh.visible)throw Error('Centre did not hide');
        Ice.mode('fusion');stage.render();
        if(t.cue.visible)throw Error('Blade layer in source projection');
      } finally {
        Object.assign(s,saved);Ice.camera(cam);Ice.mode(mode);stage.render();
      }
      return {frame:f,states};
    """)


def check_overlay(page):
    """Read the real transparent pass and test the source projection in its viewport."""
    result = call(page,r"""
      Ice.mode('fusion');
      stage.render();
      const canvas=stage.el;
      if(!stage.movie || !a.valid[s.j] || stage.body.index!==s.j ||
         getComputedStyle(canvas).visibility!=='visible' || !(+getComputedStyle(canvas).opacity>0))
        throw Error('Hidden fusion view at '+s.f);
      const gl=stage.gfx.getContext(),w=gl.drawingBufferWidth,h=gl.drawingBufferHeight;
      const rgba=new Uint8Array(w*h*4);
      gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,rgba);
      const k=Math.min(w/1920,h/1080);
      let count=0,hit=0,pixels=0;
      for(let i=3;i<rgba.length;i+=4)if(rgba[i]>30)pixels++;
      for(let i=5;i<=16;i++){
        const j=(25*s.j+i)*2;
        const x=Math.floor(w/2+(a.projected[j]-960)*k);
        const y=Math.floor(h/2-(a.projected[j+1]-540)*k);
        if(x<0 || x>=w || y<0 || y>=h)continue;
        count++;
        let inside=false;
        for(let xx=Math.max(0,x-2);xx<=Math.min(x+2,w-1);++xx)
          for(let yy=Math.max(0,y-2);yy<=Math.min(y+2,h-1);++yy)
            if(rgba[4*(w*yy+xx)+3]>30)inside=true;
        if(inside)hit++;
      }
      return {frame:s.f,width:w,height:h,opaque_pixels:pixels,projected_joints:count,
              joints_near_mesh:hit,webgl_error:gl.getError()};
    """)
    if (result['webgl_error'] or not 0<result['opaque_pixels']<result['width']*result['height']
            or not result['joints_near_mesh']):
        raise ValueError(f'Invalid WebGL projection: {result}')
    return result


def check_title(page,name,widths):
    if not page.title().startswith(name) or page.locator('.brand h1 b').inner_text()!=name:
        raise ValueError('Program identity mismatch in the viewer')
    assert page.locator('.brand h1 a').get_attribute('href')=='../results/analysis.html'
    labels = call(page,'return d.labels.map(k=>[k,Ice.viewNames[k]])')
    for key,label in labels:
        if key in ('main','right','left','close') and not label:
            raise ValueError('Missing camera label '+key)
    for width in widths:
        page.set_viewport_size(dict(width=width,height=930))
        if page.evaluate("""() => {
            const b=document.querySelector('.brand h1 b');
            return document.documentElement.scrollWidth>window.innerWidth ||
                   b.scrollWidth>b.clientWidth+1;
        }"""):
            raise ValueError(f'Viewer title overflow in {name} at {width}px')
    page.set_viewport_size(dict(width=1440,height=930))


def check_downloads(page,folder):
    """The files dialog builds its list at runtime, outside the static link scan."""
    page.locator('#files').click()
    page.wait_for_selector('#modal[open] .downloads a')
    refs = page.locator('#modal .downloads a').evaluate_all(
        "items=>items.map(a=>a.getAttribute('href'))")
    found = set()
    for target in refs:
        url = urlsplit(target)
        path = (folder/'replay'/unquote(url.path)).resolve()
        if (url.scheme or url.netloc or url.path.startswith(('/','\\')) or '\\' in url.path
                or not path.is_relative_to(folder/'results') or not path.is_file()):
            raise ValueError(f'Broken download in {folder.name}: {target}')
        found.add(path.relative_to(folder/'results').as_posix())
    expected = {'analysis.html','pose.npz','schema.json','events.json','motion.glb','motion.trc',
                'motion.c3d','body.csv','source_frames.csv','hands.csv','skates.csv',
                'jumps.csv','spins.csv','steps.csv','glides.csv','spin_phases.csv','spin_feet.csv'}
    if expected-found:
        raise ValueError(f'Missing viewer downloads: {expected-found}')
    page.locator('#closeModal').click()
    return len(found)


@contextmanager
def portable_copy(base):
    """Exercise local URLs under a non-ASCII prefix with a space and '#'."""
    import shutil
    from tempfile import TemporaryDirectory
    from .links import check
    relative = base.relative_to(LIBRARY)
    def skip_cache(folder,names):
        return {'work'} if 'work' in names and (Path(folder)/'ice-project.json').is_file() else set()
    with TemporaryDirectory(prefix='冰场 迁移 # ') as temp:
        dest = Path(temp).resolve()/'节目库'
        shutil.copytree(LIBRARY,dest,ignore=skip_cache)
        if any(p.parent.joinpath('work').exists() for p in dest.glob('events/*/*/*/ice-project.json')):
            raise ValueError('A work tree was included in the relocated copy')
        check(dest)
        yield dest/relative


def relocated(base,channel='chrome',selected=None):
    """Test a real cache-free copy. Retain only the test records in the source."""
    with portable_copy(base) as copy:
        return journey(copy,channel,selected,save_to=base)


def relocated_video(base,folders,channel,action):
    """Repeat full-frame checks using only the files shipped with the library."""
    from .projection import scan
    from .present import present
    from .illustration import assets
    with portable_copy(base) as copy:
        for folder in folders:
            p=copy/folder.name
            if action=='browser':
                rec=scan(p,channel)
                tag='fusion'
            elif action=='present':
                rec=present(p,channel)
                tag='parallel'
            else:
                raise ValueError(action)
            if (rec['viewer_files']!=assets(folder) or rec['sha256']!=sha(folder/'input.mp4')
                or (p/'work').exists() or sha(p/'results/pose.npz')!=sha(folder/'results/pose.npz')):
                raise ValueError('Portable and original publications differ')
            rec.update(relocated_without_work=True,transport='file',pose_sha256=sha(folder/'results/pose.npz'))
            save(folder/f'logs/{tag}_copy_{channel}.json',rec)


def journey(base,channel='chrome',selected=None,*,save_to=None):
    from .illustration import assets
    root = base.parents[2]  # events/<event>/<segment>
    catalog = load(root/'catalog.json')
    group = load(base/'segment.json')
    prefix = base.relative_to(root).as_posix()
    library = (root/'index.html').as_uri()
    segment = (base/'index.html').as_uri()
    issues = []
    requests = set()
    with sync_playwright() as client:
        engine = client.chromium.launch(channel=channel,headless=True,
                args=['--no-first-run','--disable-background-networking','--disable-background-timer-throttling'])
        page = engine.new_page(viewport=dict(width=1440,height=930),device_scale_factor=1)
        def fail(request):
            if request.resource_type=='media' and request.failure=='net::ERR_ABORTED':
                return  # Range request cancelled on a seek or navigation.
            issues.append([request.failure,urlsplit(request.url).path.split('/')[-1]])
        def block(route):
            issues.append(['network',urlsplit(route.request.url).hostname])
            route.abort()
        page.route('http://**',block)
        page.route('https://**',block)
        page.on('pageerror',lambda err:issues.append(['JS',str(err)]))
        page.on('console',lambda m:issues.append(['console',m.text]) if m.type=='error' else None)
        page.on('requestfailed',fail)
        page.on('response',lambda res:issues.append(['HTTP',res.status]) if res.status>=400 else None)
        page.on('request',lambda req:requests.add(req.url) if req.url.startswith('file:') else None)
        page.goto(library)
        test_catalog(page,catalog['program_count'])
        searches = catalog_queries(page,catalog)
        page.locator(f'[data-to="segment"][href="{prefix}/index.html"]').click()
        page.wait_for_url(segment)
        test_catalog(page,group['program_count'])
        chapters = test_reader(page)
        if chapters:
            page.goto(segment)
        ua = page.evaluate('navigator.userAgent')
        for row in group['programs']:
            key = row['slug']
            if selected and key not in selected:
                continue
            p = base/key
            with np.load(p/'results/pose.npz') as arrays:
                data = {name:arrays[name] for name in ('pts','view_to_capture','source_to_view')}
            events = load(p/'results/events.json')
            rec = dict(browser=ua,sha256=row['clip_sha256'],channel=channel,transport='file',
                       viewer_files=assets(p),
                       library_sha256=sha(root/'index.html'),segment_sha256=sha(base/'index.html'),
                       relocated_without_work=save_to is not None,
                       report_chapters=chapters,catalog_queries=searches,
                       catalog_order=group['segment_id'],viewport_widths=[1440,1024,768,390,360],
                       route=['../' * len((p/'logs').relative_to(root).parts)+'index.html',
                              '../../index.html','../replay/index.html','../results/analysis.html'],
                       replay_sha256=sha(p/'replay/data.js'),analysis_sha256=sha(p/'results/analysis.html'))
            selector = f'[data-slug="{key}"]'
            page.fill('#query',row['skater_name'])
            assert page.is_visible(selector)
            page.locator(selector+' [data-to="replay"]').click()
            page.wait_for_url((p/'replay/index.html').as_uri())
            ready(page)
            assert call(page,'return d.profile.sha256')==row['clip_sha256']
            assert call(page,'return s.n===a.ts.length&&media.v.videoWidth===1920&&media.v.videoHeight===1080')
            if not row['mirror']:
                check_title(page,row['skater_name'],rec['viewport_widths'])
            rec['viewer_downloads'] = check_downloads(page,p)
            # Check every decoded source time and both index mappings in the active viewer.
            mapped = call(page,'return [Array.from(a.ts),Array.from(a.idx),Array.from(a.take)]')
            for field,arr in zip(('pts','source_to_view','view_to_capture'),mapped):
                assert len(arr)==len(data[field]) and np.max(np.abs(np.array(arr)-data[field]))<(.00011 if field=='pts' else 1.e-8)
            rec['checked_index_count'] = len(mapped[0])
            main = [e for e in events['flights'] if e['category']=='jump']
            if main:
                rec['playback'] = check_stream(page,data,max(main,key=lambda x:x['duration_s']))
            frames = {0,len(mapped[0])-1}
            overlay_frames = {e['focus_frame'] for e in main+events['spins']}
            for v in load(p/'program.json')['views']:
                a,b = v['range']
                frames.update([a,b-1])
            for e in events['flights']+events['spins']:
                frames.update(e[k+'_frame'] for k in ('start','focus','end'))
                for bridge in e.get('yaw_bridges',[]):
                    frames.update(bridge['anchors'])
                    mid = (bridge['start_frame']+bridge['end_frame'])//2
                    frames.add(mid)
                    overlay_frames.add(mid)
                    assert call(page,f'return !!(a.flags[a.idx[{mid}]] & 32768)')
            modes = [('split','follow'),('fusion','broadcast'),('inset','top'),('split','feet')]
            diffs = []
            rec['mesh_projections'] = []
            for i,f in enumerate(sorted(frames)):
                mode,cam = modes[i%len(modes)]
                call(page,f"Ice.camera('{cam}');Ice.mode('{mode}');")
                diffs.append(float(seek(page,f,data)))
                if f in overlay_frames:
                    rec['mesh_projections'].append(check_overlay(page))
            if not row['mirror'] and (p/'annotations/review.json').is_file():
                holds=load(p/'annotations/review.json').get('pose_relations',[])
                catch=next(((a+b)//2 for a,b,_,dest,_ in holds if dest.endswith('_skate')),None)
                if catch is not None and call(page,'return !!stage.trails?.bladeMaterial'):
                    seek(page,catch,data)
                    if call(page,'return !!a.valid[s.j]'):
                        rec['blade_layers']=check_blade_layers(page)
            if len(rec['mesh_projections'])!=len(overlay_frames):
                raise ValueError('Incomplete projection coverage')
            rec.update(presented=len(diffs),max_pts_error_s=max(diffs),modes=[m[0] for m in modes])
            page.goto(segment)
            page.locator(selector+' [data-to="analysis"]').click()
            page.wait_for_url((p/'results/analysis.html').as_uri())
            page.evaluate('Promise.all([...document.images].map(x=>x.decode()))')
            text = page.locator('body').inner_text()
            if any(term in text for term in ('NaN','undefined','Infinity')):
                raise ValueError(f'Invalid displayed value in {key}')
            rec['report_sections'] = page.locator('main section').count()
            assert rec['report_sections']>=4
            frame_link = page.locator('a[href*="replay/index.html?f="]').first
            target = int(parse_qs(urlsplit(frame_link.get_attribute('href')).query)['f'][0])
            frame_link.click()
            ready(page)
            check_frame(page,target,data)
            rec['deep_link_frame'] = target
            if 'visual' in row['links']:
                page.goto((p/'results/validation/visual/index.html').as_uri())
                rec['visual_sheets'] = page.evaluate("Promise.all([...document.images].map(i=>{i.loading='eager';return i.decode()})).then(x=>x.length)")
                assert rec['visual_sheets']>0
                links = page.locator('details a[href*="replay/index.html?f="]')
                assert links.count()==row['review_summary']['positions']
                page.locator('details summary').first.click()
                target = int(parse_qs(urlsplit(links.first.get_attribute('href')).query)['f'][0])
                links.first.click()
                ready(page)
                check_frame(page,target,data)
                assert call(page,"return s.mode==='fusion'")
                rec['visual_link_frame'] = target
            page.goto((p/'results/arcs.html').as_uri())
            until(page,'document.documentElement.dataset.ready==="true"')
            rec['arc_rows'] = page.evaluate('D.records.length')
            assert rec['arc_rows']>0
            page.goto(segment)
            page.locator(selector+' details summary').click()
            assert page.locator(selector+' details table').count()==2
            rowlink = page.locator(selector+' details table a').first
            target = int(parse_qs(urlsplit(rowlink.get_attribute('href')).query)['f'][0])
            rowlink.click()
            ready(page)
            check_frame(page,target,data)
            rec['jump_link_frame'] = target
            page.goto(segment)
            compare = page.locator(f'#compare tr[data-for="{key}"]')
            if compare.count():
                page.locator('#compare summary').click()
                selection = compare.first.locator('xpath=ancestor::*[@data-element]').get_attribute('data-element')
                page.select_option('#jump-pick',selection)
                link = compare.first.locator('th a')
                target = int(parse_qs(urlsplit(link.get_attribute('href')).query)['f'][0])
                link.click()
                ready(page)
                check_frame(page,target,data)
                rec['comparison_link_frame'] = target
                page.goto(segment)
            if issues:
                raise RuntimeError(issues[:10])
            rec.update(js_errors=0,failed_resources=0,remote_requests=0,passed=True)
            test = 'journey' if save_to is None else 'relocated'
            save((save_to or base)/key/f'logs/{test}_{channel}.json',rec)
            print(key,channel,rec['checked_index_count'],'indices,',rec['presented'],'presented frames,',rec['report_sections'],'sections',flush=True)
        engine.close()
    if issues:
        raise RuntimeError(issues[:10])
    print('offline navigation PASS',channel,len(requests),'unique local requests')
