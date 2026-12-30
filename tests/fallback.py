"""No WebGL, absent video, selecting a matching original and opening uncertainty."""
from .playback import *
import shutil,tempfile

def run(folder=Path('.'),out=Path('work/fallback.json'),channel='chrome'):
    data={};errors=[]
    base=folder/'tmp';base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base)as dirname, sync_playwright()as p:
        view=Path(dirname)/'replay'
        shutil.copytree(folder/'replay',view)
        opts=['--disable-background-networking','--no-first-run','--disable-webgl']
        client=p.chromium.launch(channel=channel,headless=True,args=opts)
        page=client.new_page(viewport={'width':1350,'height':835},device_scale_factor=1)
        page.on('pageerror',lambda e:errors.append(str(e)+e.stack))
        page.route('http://**',lambda r:r.abort());page.route('https://**',lambda r:r.abort())
        page.goto((view/'index.html').resolve().as_uri())
        until(page,'document.documentElement.dataset.ready==="true" && Ice.media.failed')
        assert call(page,'return s.fallback && stage instanceof Ice.Fallback && !$("backup").hidden')
        data.update(sha256=call(page,'return d.profile.sha256'),canvas2d=True,no_movie=True,browser=page.evaluate('navigator.userAgent'))
        assert page.locator('#pickButton').is_visible()
        start=call(page,'return s.f')
        page.keyboard.press('Space')
        until(page,'Ice.s.f>'+str(start+8))
        page.keyboard.press('Space')
        data['offline_start_end']=[start,call(page,'return s.f')]
        page.keyboard.press('Home')
        assert call(page,'return s.f')==0
        assert '无测量' in page.locator('#dataPanel').inner_text()
        assert page.locator('#speedN').inner_text()=='—'
        data['no_metric_at_open']=True
        page.keyboard.press('End')
        assert call(page,'return s.f===s.latest')
        for k in range(1,9):page.keyboard.press(str(k))
        data['fallback_cameras']=8
        page.keyboard.press('1')
        page.locator('#pickVideo').set_input_files(dict(name='different.mp4',mimeType='video/mp4',buffer=b'not the recording'))
        until(page,'Ice.media.failed&&document.getElementById("notice").textContent.includes("不一致")')
        data['mismatch_rejected']=True
        page.locator('#pickVideo').set_input_files(str((folder/'input.mp4').resolve()))
        until(page,'!!Ice.media.blob&&Ice.media.loaded&&!Ice.media.failed&&Ice.media.waiting===null',timeout=20)
        data['reload_blob']=True
        call(page,"Ice.mode('split')")
        seek(page,866)
        until(page,'Ice.media.lastPresented===866')
        assert call(page,'return s.u===a.take[a.idx[866]]')
        page.screenshot(path=str(base/'fallback.png'))
        call(page,"Ice.mode('fusion')")
        seek(page,1480)
        until(page,'Ice.media.lastPresented===1480')
        data['checked_presentations']=[866,1480]
        client.close()
    if errors:raise RuntimeError(errors)
    out.write_text(json.dumps(data,indent=2),encoding='utf8')
    print('PASS',data)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--folder',type=Path,default=Path('.'))
    ap.add_argument('--out',type=Path,default=Path('work/fallback.json'))
    ap.add_argument('--channel',default='chrome')
    run(**vars(ap.parse_args()))
