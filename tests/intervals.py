"""Compare interactive interval summaries and downloads with native exported arrays."""
import csv,io,json,argparse
from pathlib import Path
import numpy as np
from .playback import browser,until,call

def compare(a,first,last,bridge):
    j=a['source_to_view'][first:last+1]
    used=np.unique(a['view_to_capture'][j])
    u=np.arange(used[0],used[-1]+1)
    available=a['camera_count'][u]>0
    gaps=a.get('view_count',a['camera_count'])[u]==0
    include=np.isin(u,used)
    valid=a['capture_ok'][u] & available & include
    adj=valid[1:]&valid[:-1]
    ds=np.diff(a['distance'][u])
    peak=a['speed'][u][valid&available]
    h=a['yaw_unwrapped'][u]
    return dict(pairs=int(adj.sum()),valid=int(valid.sum()),rows=int(((include|gaps) if bridge else valid).sum()),peak=float(peak.max()) if len(peak)else None,
             turns=float(np.diff(h)[adj].sum()/(2*np.pi)),path=float(ds[adj].sum()),
             active=int((valid&available).sum()),duplicates=int(a['repeat'][first:last+1].sum()),
             overlap=len(np.unique(j))-len(used),missing=int(gaps.sum()))

def run(root,stills,channel='chrome'):
    with np.load(root/'results/pose.npz')as f:a=dict(f)
    s=json.loads((root/'results/summary.json').read_text('utf8'))
    m=s['metrics']
    rng=np.random.default_rng(3914);records=[]
    n=m['source_frames']
    ranges=[[0,n-1],[0,0],[n-1,n-1]]
    if n==5145:ranges.extend([[55,99],[857,875],[2258,2262],[2419,2425],[3117,4652],[4909,4914],[9,10],[135,136]])
    ranges.extend(np.sort(rng.integers(0,n,(75,2)),1).tolist())
    schedule=a['view_to_capture'][a['source_to_view']]
    cuts=np.flatnonzero((np.diff(schedule)!=1)&~a['repeat'][1:])+1
    # Cross each gap or overlap and clip the first and last affected views.
    for f in cuts:
        ranges.extend([[max(0,int(f)-4),min(n-1,int(f)+3)],[int(f)-1,int(f)]])
    schema=json.loads((root/'results/schema.json').read_text('utf8'))
    with browser(folder=root/'replay',channel=channel) as p:
        reports=p.evaluate("""ranges=>ranges.flatMap(([f,t])=>[true,false].map(b=>{
          const z=Ice.intervals.analyze(f,t,b);
          return {f,t,b,path:z.ds,active:z.anchors.length,rows:z.list.length,peak:z.peak?Ice.a.speed[z.peak.u]:null,
            turns:z.turn,span:z.span,valid:z.data.length,missing:z.missing,overlap:z.overlap,duplicates:z.dup};
        }))""",ranges)
        for row in reports:
            ref=compare(a,row['f'],row['t'],row['b'])
            for k in ('active','rows','valid','missing','overlap','duplicates'):assert row[k]==ref[k],(k,row,ref)
            assert abs(row['span']*m['rate_hz']-ref['pairs'])<1.e-6
            assert abs(row['path']-ref['path'])<.0035,(row,ref)
            assert abs(row['turns']-ref['turns'])<.0001,(row,ref)
            if row['peak'] is not None:assert abs(row['peak']-ref['peak'])<.0006
            records.append((abs(row['path']-ref['path']),abs(row['turns']-ref['turns'])))
        p.keyboard.press('d')
        assert p.locator('#modal.interval').is_visible()
        assert p.locator('#rangeChart').is_visible()
        if stills:p.screenshot(path=str(stills/'whole_range.png'))
        f,t=(857,875)if n==5145 else (int(n*.35),int(n*.65))
        p.fill('#rangeIn',str(f));p.fill('#rangeOut',str(t))
        p.click('#rangeEdit button[type=submit]')
        assert call(p,'return [s.begin,s.end]')==[f,t]
        assert p.locator('#rangeChart').is_visible()
        if stills:p.screenshot(path=str(stills/'jump_range.png'))
        p.click('#rangeSave',trial=True)
        with p.expect_download() as req:p.click('#rangeSave')
        obj=req.value
        rows=list(csv.DictReader(io.StringIO(obj.path().read_text('utf-8-sig'))))
        assert obj.suggested_filename==f'skating_{f}-{t}.csv'
        expected=compare(a,f,t,True)
        assert len(rows)==expected['rows']
        assert sum(r['interpolated']=='1' for r in rows)==expected['missing']
        for row in rows:
            u=int(row['u'])
            if schema['version']>=2:
                assert int(row['camera_count'])==a['camera_count'][u]
                assert int(row['view_count_total'])==a['view_count'][u]
                assert int(row['closeup'])==bool(a['capture_flags'][u]&65536)
                if not a['camera_count'][u]:
                    assert row['included']=='0' and not row['speed_mps'] and not row['centre_x_m']
            if 'interpolation' in schema and row['interpolated']=='1':
                assert not row['source_frames_in_range'] and not row['first_selected_pts_s']
                for side in 'LR':
                    for col in ('contact','edge','edge_index'):
                        assert row[side+'_'+col]==''
            if row['included']=='1':
                assert abs(float(row['speed_mps'])-a['speed'][u])<.0006
                assert abs(float(row['R_knee_deg'])-a['knee'][u,1])<.0051
        p.click('.rangePeaks button:first-child')
        until(p,'Ice.media.waiting===null&&Ice.media.lastPresented===Ice.s.f')
        assert f<=call(p,'return s.f')<=t
        p.click('#interval')
        p.click('#rangeWatch')
        until(p,'Ice.s.playing&&Ice.s.loop&&Ice.media.waiting===null')
        p.wait_for_timeout(1000);p.keyboard.press('Space')
        until(p,'!Ice.s.playing&&Ice.media.waiting===null')
        assert f<=call(p,'return s.f')<=t
        p.click('#interval');p.click('#rangeReset')
        p.uncheck('#rangeBridge');assert call(p,'return [s.begin,s.end]')==[0,n-1]
        for w,h in [(1280,720),(1024,768),(760,768),(390,844),(330,730)]:
            p.set_viewport_size(dict(width=w,height=h))
            for target in ['#modalBody','#graphBar','.transport']:
                diff=p.locator(target).evaluate('e=>e.scrollWidth-e.clientWidth')
                assert diff<3,(target,w,diff)
        p.keyboard.press('Escape')
    return dict(source=s['source']['sha256'],channel=channel,tests=len(records),transitions=len(cuts),
                download_gaps=expected['missing'],max_distance_difference_m=max(x for x,_ in records),
                max_turn_difference=max(z for _,z in records),download_interval=[f,t],download_rows=len(rows),loop=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path('.'));cli.add_argument('--stills',type=Path)
    cli.add_argument('--channel',default='chrome',choices=('chrome','msedge'))
    cli.add_argument('--out',type=Path)
    args=cli.parse_args()
    out=run(args.root,args.stills,args.channel)
    print(out)
    (args.out or args.root/'work/intervals.json').write_text(json.dumps(out,indent=2),'utf8')
