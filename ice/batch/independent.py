"""Evidence tables for independently cut films sharing one surveyed venue.

The per-batch notes contain editorial judgements. The tables are always rebuilt
from the clip-bound publication, including the pre-adaptation measurements.
"""
from . import load, sha, venue_dir
from .report import local, link, frame, num, md_table, pair


def held_dispersion(data,ranges):
    """Compare all editions in the same final, reviewed spin windows."""
    import numpy as np
    from ..skeleton import turn
    x=data['body'].astype(float)
    centered=x-x[:,11:13].mean(1,keepdims=True)
    rel=turn(centered,-data['yaw_unwrapped'].astype(float))
    source=data['primary_source']
    rows=[]
    for lo,hi in ranges:
        good=(source>=lo)&(source<=hi)&data['capture_ok']&(data['camera_count']>0)
        if good.sum()<2:
            raise ValueError('Missing reviewed spin observations')
        spread=np.linalg.norm(np.std(rel[good],axis=0),axis=1)
        rows.append(dict(frames=[lo,hi],samples=int(good.sum()),
                         **{name:float(1000.*spread[k:k+2].max())
                            for name,k in [('elbow_mm',7),('wrist_mm',9),('ankle_mm',15)]}))
    return rows


def slide_heights(data,review):
    """Recheck the same reviewed knee and boot intervals on each edition."""
    import numpy as np
    from .qa import boot_heights
    ids=data['view_to_source']
    h=1000.*boot_heights(data)
    rows=[]
    for cue in ('knee_slide','boot_slide'):
        for a,b,side,*_ in review.get(cue,[]):
            j=np.flatnonzero((ids>=a)&(ids<=b)&data['camera_ok'])
            u=np.unique(data['view_to_capture'][j])
            if not len(u):
                continue
            z=h[u,'LR'.index(side)]
            if not np.isfinite(z).all():
                raise ValueError('Non-finite reviewed boot heights')
            rows.append(dict(cue=cue,side=side,frames=[a,b],samples=len(u),
                             min_mm=float(z.min()),median_mm=float(np.median(z)),max_mm=float(z.max())))
    return rows


def revision(pose, review, manifest, title, *, held=(), contact_review=None):
    """Re-measure an archived solve with the same diagnostics as the publication."""
    import numpy as np
    from .qa import numerical, segment_distance
    r = load(review)
    m = local(manifest,r['sha256'])
    if m['pose_sha256']!=sha(pose) or m['review_sha256']!=sha(review):
        raise ValueError('Pose and annotations do not match the archived review')
    with np.load(pose,allow_pickle=False) as f:
        data = dict(f)
    # The switch here only enables the diagnostic on old fits.
    check,_ = numerical(data,dict(r,segment_clearance=True))
    x = data['body'].astype(float)
    hip = x[:,11:13].mean(1)
    chest = x[:,5:7].mean(1)
    blade = data['blade'].astype(float)
    gap = segment_distance(blade[:,:,0],blade[:,:,1],hip[:,None],chest[:,None]).min(1)
    u = data['primary_source']
    steps = data['capture_ok'] & (data['camera_count']>0) & (u>=0)
    low = int(np.argmin(np.where(steps,gap,np.inf)))
    elbows=data['elbow'].max(1)
    bent=int(np.argmax(np.where(steps,elbows,-1.)))
    probes = check['views']['separation']
    floor = check['views'].get('floor',{})
    pairs = check['possible_exchanges']
    fingers = check['grips']
    return dict(title=title,sha256=r['sha256'],pose_sha256=m['pose_sha256'],
                review_sha256=m['review_sha256'],manifest_sha256=sha(manifest),
                n=int(steps.sum()),separation=probes,floor=floor,
                elbow=dict(peak_deg=float(elbows[bent]),frame=int(u[bent]),
                           over_155=int(np.sum(steps&(elbows>155.)))),
                held=held_dispersion(data,held),interframe=check['views']['interframe'],
                slides=slide_heights(data,contact_review) if contact_review else [],
                body_rms_pct=check['views']['body RMS % box'],possible_exchanges=pairs,
                rail_to_trunk=dict(minimum_mm=float(1000*gap[low]),frame=int(u[low]),
                                   below_100mm=int(np.count_nonzero(steps&(gap<.1)))),
                grips=[dict(hand=g['hand'],boot=g['boot'],range=g['range'],
                            n=g['finger_to_rail_m']['n'],above_25mm=g['above_25mm'],
                            maximum_mm=g['maximum_finger_gap_mm']) for g in fingers])


def limb_comparison(before,after,review):
    """Fixed image targets from the edition preceding a new posture review.

    The capture mapping must match, so no movement from clock corrections
    is attributed to a posture change. Compare only the original detector's
    retained points. Angles use all registered views in the interval.
    """
    import numpy as np
    def read(path):
        with np.load(path,allow_pickle=False) as pose:
            return {k:pose[k] for k in ('view_to_source','view_to_capture','camera_ok','knee','elbow',
                    'body_uv','image_observation','image_weight')}
    old,new=read(before),read(after)
    for k in ('view_to_source','view_to_capture','camera_ok'):
        if not np.array_equal(old[k],new[k]):
            raise ValueError('Limb comparison needs matching view clocks')
    ids=new['view_to_source']
    windows=[(a,b,s,'leg',mode) for a,b,s,mode in review.get('limb_review',[])
             if mode in ('extend_near','extend_far','lift_far')]
    windows.extend((a,b,s,'arm',mode) for a,b,s,mode in review.get('limb_review',[])
                   if mode in ('reach','reach_far','reach_near'))
    windows.extend((a,b,s,limb,'outline') for a,b,s,limb in review.get('outline_omissions',[]))
    rows=[]
    for a,b,side,limb,mode in windows:
        i='LR'.index(side)
        point=(9 if limb=='arm' else 15)+i
        j=np.flatnonzero((ids>=a)&(ids<=b)&new['camera_ok'])
        if not len(j):
            continue
        keep=j[old['image_weight'][j,point]>.43]
        target=old['image_observation'][keep,point]
        def stats(data):
            q={}
            if len(keep):
                err=np.linalg.norm(data['body_uv'][keep,point]-target,axis=1)
                q.update(p90_px=float(np.percentile(err,90)),peak_px=float(err.max()),
                         peak_frame=int(ids[keep[err.argmax()]]))
            angle=data['knee' if limb=='leg' else 'elbow'][data['view_to_capture'][j],i]
            q.update(max_flex_deg=float(angle.max()),most_bent=int(ids[j[angle.argmax()]]))
            return q
        rows.append(dict(frames=[a,b],side=side,limb=limb,mode=mode,views=len(j),
                         target_frames=ids[keep].tolist(),before=stats(old),after=stats(new)))
    return dict(before_sha256=sha(before),after_sha256=sha(after),rows=rows)


def limb_table(p,history,comparison):
    edition=next((r['title'] for r in history[:-1]
                  if r['pose_sha256']==comparison['before_sha256']),None)
    if not edition or comparison['after_sha256']!=history[-1]['pose_sha256']:
        raise ValueError('Mismatched limb comparison in '+p.name)
    rows=[]
    names=dict(extend_far='远侧伸展',extend_near='近侧伸展',lift_far='后抬',outline='轮廓缺失',
               reach='展臂',reach_far='远侧展臂',reach_near='近侧展臂')
    for rec in comparison['rows']:
        a,b=rec['frames']
        part=dict(leg='踝',arm='腕')[rec['limb']]
        n=len(rec['target_frames'])
        def change(key):
            if key not in rec['before']:
                return '—'
            return ' → '.join(num(rec[k][key],1) for k in ('before','after'))
        rows.append((frame(p.name,a)+'–'+frame(p.name,b),names[rec['mode']]+' · '+rec['side']+part,
                     f"{n} / {rec['views']}",change('p90_px'),change('peak_px'),change('max_flex_deg')))
    yield md_table(['帧段','复核部位','观测 / 画面','P90 px','峰值 px','最大屈膝或屈肘 °'],rows)
    yield (f'局部复查取{edition} → 本版，采集时钟相同。表中投影距离固定使用{edition}权重大于 0.43 的'
           '腕或踝检测，分母为标定画面数。以伸直为零度，取该腿屈膝或该臂屈肘的最大值，含遮挡画面。'
           '肢体伸展和遮挡复核参与求解，表中变化只说明与原检测和动作关系的相容性。')


def revisions(p,visual):
    path = p/'logs/revisions.json'
    log = local(path,visual['sha256'])
    history = log['records']
    if (not history or any(h['sha256']!=visual['sha256'] for h in history)
        or history[-1]['pose_sha256']!=visual['pose_sha256']
        or history[-1]['review_sha256']!=visual['review_sha256']
        or history[-1]['manifest_sha256']!=sha(p/'results/validation/visual/manifest.json')):
        raise ValueError('Outdated revision comparison in '+p.name)
    rows = []
    for d in history:
        count = sum(len(x) for x in d['possible_exchanges'].values())
        floor = d['floor']
        bottom = ' / '.join(num(floor[k]['minimum_mm'],1) if k in floor else '—' for k in ('hand','boot'))
        rail = d['rail_to_trunk']
        n = sum(g['n'] for g in d['grips'])
        missed = sum(g['above_25mm'] for g in d['grips'])
        rows.append((d['title'],count,bottom,num(d['separation']['rail']['minimum_mm'],1),
                     num(rail['minimum_mm'],1),f'{missed} / {n}',pair(d['body_rms_pct'])))
    yield md_table(['重算对照','换侧提示','手 / 靴最低 mm','双刀最近 mm','刀与躯干轴最近 mm',
                    '指刀间距超 25 mm / 手帧','投影偏差 %'],rows)
    yield (f"按相同方法重算{link(p.name,'各轮记录','logs/revisions.json')}。换侧提示统计去除躯干转向后，"
           '若调换左右会显著缩短相邻时刻位移的踝、膝、腕和肘对。手帧按每只握刀手分别累计。'
           '躯干轴连接肩中点和髋中点。投影偏差是肩至踝的加权像素均方根误差除以人物框长边，'
           '给出中位数和 P90。观测筛选可能随修订变化，各项均用于发现几何异常。')
    if len(history)>1 and all('elbow' in item for item in history[-2:]):
        a,b=(item['elbow'] for item in history[-2:])
        yield (f"以 {history[-2]['title']} 为参照，屈肘超过 155° 的有效时刻由 {a['over_155']} 变为 {b['over_155']} 个，"
               f"最大值由 {num(a['peak_deg'],1)}°（{frame(p.name,a['frame'])}）变为 "
               f"{num(b['peak_deg'],1)}°（{frame(p.name,b['frame'])}）。"
               "每个时刻取左右较大值。155° 是查找前臂与上臂近乎重合的复查阈值。")
    swept=history[-1].get('interframe')
    if swept and len(history)>1:
        reference=next((item for item in reversed(history[:-1])
                        if any(r['below'] for r in item['interframe'].values())),history[0])
        prev=reference['interframe']
        labels=dict(thigh_shin='大腿与对侧小腿',shin_rail='小腿与对侧刀身',boot='双鞋底轴',rail='双刀')
        def interval(rec):
            a,b=rec['frames']
            return frame(p.name,a)+'–'+frame(p.name,b)
        yield md_table(['帧间检查',reference['title']+'最近区间','本版最近区间','最近 mm','阈值 mm','低于阈值的区间'],[
            (labels[key],interval(prev[key]),interval(r),
             num(prev[key]['minimum_mm'],1)+' → '+num(r['minimum_mm'],1),num(r['threshold_mm'],0),
             str(prev[key]['below'])+' → '+str(r['below'])) for key,r in swept.items()])
        yield ('相邻且都有画面的有效采集时刻之间，按直线把关节和鞋刀轴线的端点分成八等份，'
               '连同两端共检查九个位置。双鞋底轴取刀架上方的纵向短线。取最近一次有提示的旧版，无提示时取首轮。'
               f"表内为{reference['title']} → 本版，"
               '每段每项只计一次。直线近似可能低估弧线运动的间距，只用于定位需回看的交叉动作。')
    if log.get('limb_comparison'):
        yield from limb_table(p,history,log['limb_comparison'])
    if history[-1].get('slides') and len(history)>1:
        rows=[]
        initial=history[-2]
        for prev,cur in zip(initial['slides'],history[-1]['slides'],strict=True):
            if any(cur[k]!=prev[k] for k in ('frames','cue','side','samples')):
                raise ValueError('Different slide comparison windows')
            a,b=cur['frames']
            kind='跪滑' if cur['cue']=='knee_slide' else '靴面贴冰'
            rows.append((frame(p.name,a)+'–'+frame(p.name,b),kind+' · '+cur['side'],cur['samples'],
                         *(num(prev[k],1)+' → '+num(cur[k],1) for k in ('min_mm','median_mm','max_mm'))))
        yield md_table(['原帧段','动作与侧别','时刻数','最低 mm','中位 mm','最高 mm'],rows)
        yield (f"取本版标注的跪滑和靴面贴冰区间，比较{initial['title']} → 本版。"
               '只计有场地标定的采集时刻，按刀弧中央截面还原靴壳最低点，负值表示模型进入冰面。'
               '跪滑时靴子可以抬起，只有可确认的接触段另加贴冰约束。这些间隙受鞋形假设影响。')
    held=history[-1].get('held',[])
    if held:
        ranges=load(p/'annotations/review.json')['held_spin']
        if any([row['frames'] for row in item['held']]!=ranges for item in history):
            raise ValueError('Spin comparison changed windows in '+p.name)
        rows=[]
        for initial,final in zip(history[0]['held'],held):
            a,b=final['frames']
            rows.append((frame(p.name,a)+'–'+frame(p.name,b),final['samples'],
                         *(num(initial[k],0)+' → '+num(final[k],0)
                           for k in ('elbow_mm','wrist_mm','ankle_mm'))))
        yield md_table(['旋转持姿帧段','本版时刻数','肘 mm','腕 mm','踝 mm'],rows)
        yield ('取末版标注所有持姿区间，对照首轮 → 本版。按主画面帧号选有标定观测的采集时刻，'
               '减去髋中点并消除躯干偏航，合并三轴方差后开方，两侧取较大值。'
               '离散度会受真实换姿、侧倾和躯干角度影响。持姿约束本身也会减小离散度，不能将其当作定位精度。')


def sources(base,programs):
    rows,hashes,notes,clock,decoded = [],[],[],[],[]
    for m in programs:
        s,name,key = m['slug'],m['skater_name'],m['clip_sha256']
        p = base/s
        media = local(p/'logs/media.json',key)
        cut = load(p/'meta.json')['cut_review']
        src = m['source_broadcast']
        vid,aud = media['video'],media['audio']
        a,b = m['source_slice_s']
        l,r = m['source_frame_interval']
        c = load(p/'results/validation/cadence.json')
        stats = m['metrics_summary']
        if (src!=m['source_audio'] or cut['sha256']!=key or media['source_slice_s']!=[a,b]
            or vid['source_frame_interval']!=[l,r] or not (vid['identical_payload'] and aud['identical_payload'])
            or not (vid['packets']==r-l==c['source_frames']==stats['source_frames'])
            or c['effective']!=stats['effective_samples'] or c['sample_rate']!=stats['rate_hz']):
            raise ValueError('Inconsistent mux or cadence evidence in '+s)
        if (p/'logs/decoded.json').is_file():
            images = local(p/'logs/decoded.json',key)
            pcm = local(p/'logs/audio_comparison.json',key)
            v = images['video']
            if (not images['source_sha256']==pcm['source_sha256']==src['sha256']
                or not v['decoded']==v['identical']==r-l or v['source_frame_interval']!=[l,r]
                or pcm['samples']!=round((b-a)*pcm['sample_rate'])):
                raise ValueError('Decoded media mismatch in '+s)
            lags = ' / '.join('—' if w['delay_samples'] is None else str(w['delay_samples']) for w in pcm['windows'])
            decoded.append((link(s,name,'logs/decoded.json'),v['pixel_format'],v['identical'],
                            num(v['max_abs_pts_error_s']*1.e6,2),link(s,pcm['sample_rate'],'logs/audio_comparison.json'),
                            num(pcm['cosine'],8),num(pcm['rms_difference'],8),lags))
        first,last = cut['first_motion_source_s'],cut['finish_source_s']
        if not a<=first<last<b:
            raise ValueError('Action outside clip in '+s)
        codec = {'libdav1d':'AV1','h264':'H.264'}.get(vid['codec'],vid['codec'])
        errors = ' / '.join(num(q['max_abs_pts_error_s']*1.e6,2) for q in (vid,aud))
        rows.append((link(s,name,'logs/media.json'),codec+' / '+aud['codec'].upper(),f'[{a:.2f}, {b:.2f})',
                     f'[{l}, {r})',num(first-a)+' / '+num(b-last),f"{r-l} / {aud['packets']}",errors))
        hashes.append((link(s,src['name'],'meta.json'),src['sha256'],key))
        endpoints = ' / '.join(frame(s,round(t*vid['fps'])) for t in (first-a,last-a))
        notes.append(f"- **{name}**　起动和收势约在 {endpoints} 帧。"+cut['note'])
        windows = c['local']
        clock.append((link(s,name,'results/validation/cadence.json'),num(c['source_fps']),num(c['sample_rate']),
                      f"{len(windows['periodic'])}/{windows['windows']}",
                      num(1.e6*c['max_pts_step_error_s'],5),c['exact_thumbnail_repeats'],
                      num(c['min_delta'],3),' / '.join(num(q,3) for q in c['median_delta_by_parity']),
                      c['source_frames']-c['effective']))
    yield '## 片源与剪辑边界'
    yield ('每套节目均从各自的原始文件取画面和音轨。按原文件 PTS 和零起帧号给出左闭右开区间，'
           '其余表格均用切片内帧号。以可独立解码的关键帧起切，保留起姿、收势和余音，剔除热身、慢放和等分画面。'
           '音视频压缩载荷逐包相同。时间差取移除切片起点后的最大绝对差，音频保留跨边界的整包。')
    yield md_table(['原始封装记录','视频 / 音频','源秒','源帧','前 / 后余量 s','视 / 音包','视 / 音 PTS 差 µs'],rows)
    yield '\n'.join(notes)
    yield md_table(['源文件与元数据','源 SHA-256','切片 SHA-256'],hashes)
    if decoded:
        yield md_table(['解码核对','色彩平面','完全相同帧','PTS 差 µs','音频 Hz','波形余弦相似度',
                        '音频均方根差','分窗偏移 / 采样点'],decoded)
        yield ('从原片第 0 帧顺序解码，按显示顺序比较全部亮度、色度样本和色彩标志。'
               '音频按画面区间比较浮点波形。各取片头附近、中段、片尾附近一秒，'
               '在前后 100 毫秒内做能量归一化互相关。压缩包一致时，解码起点不同仍可能影响浮点输出。'
               '这项核对只测切片前后的变化，无法判断原转播自身的音画时差。')
    yield '## 采样、运动时钟与交换格式'
    yield md_table(['采样记录','fps','Hz','周期窗 / 总数','步长最大误差 µs','相同缩略图对','最小差','奇偶两组中位差','去除帧数'],clock)
    yield ('比较相邻缩略图的平均绝对像素差，检查周期性低差值和奇偶交替。'
           '静止起姿可以产生很小的帧差，不能仅据此判为重复。'
           '原片帧、去除周期重复后的视图和按采集偏移合并的运动时刻分别计数。'
           '两路画面在切换时可能对应同一运动时刻，这些视图仍逐帧留在回放中。')


def timing(base,programs):
    rows = []
    for m in programs:
        s = m['slug']
        d = local(base/s/'results/validation/invariants.json',m['clip_sha256'])['timing']
        rows.append((link(s,m['skater_name'],'results/validation/invariants.json'),d['repeat_frames'],
                     num(1.e6*d['source_pts_max_cfr_deviation_s'],5),num(d['velocity_max_component_error_mps'],7),
                     d['checked_turn_intervals'],num(d['max_turn_difference'],8)))
    yield md_table(['独立重算','重复帧','PTS 最大偏离 µs','速度分量最大差 m/s','跳旋区间','最大圈差'],rows)
    yield ('由交付数组按连续有效区重新求轨迹差分和累积路程，按首末采集时间核验腾空时长，'
           '按解缠方位差核验空中转数和旋转圈数。表内差值反映代码与导出精度的一致性。'
           'TRC、C3D 和 GLB 的时间轴按运动时钟核验，原片定位则按显示时间戳核验。')


def spacing(base,programs):
    """Join motion diagnostics to the final camera schedule and data checks."""
    from statistics import median
    rows,details=[],[]
    for m in programs:
        name,key=m['slug'],m['clip_sha256']
        p=base/name
        path=p/'logs/spacing.json'
        if not path.is_file():
            continue
        record=local(path,key)
        cache=local(p/'logs/cache_check.json',key)
        stats=local(p/'results/validation/invariants.json',key)
        program=load(p/'program.json')
        shots=program['views']
        audit=load(p/'results/validation/sync_audit.json')['spacing']
        if (record['program_sha256']!=sha(p/'program.json')
            or record['tested_intervals']!=audit['tested_intervals']
            or record['candidates']!=audit['candidates']
            or len(record['checks'])!=len(audit['checks'])
            or record['double_instants']!=stats['overlap_instants']
            or record['missing_instants']!=len(stats['missing_instants'])):
            raise ValueError('Changed camera spacing in '+name)
        first,last=cache['first_per_shot'],cache['last_per_shot']
        sample=set()
        for a,b in cache['ranges']:
            sample.update(range(a,min(b,a+first)))
            sample.update(range(max(a,b-last),b))
        if (cache['ranges']!=[s['range'] for s in shots] or not cache['passed']
            or cache['source_sha256']!=m['source_broadcast']['sha256']
            or cache['checked']!=len(sample)):
            raise ValueError('Unverified prepare cache in '+name)
        steps=[pair for shot in shots for pair in shot.get('acquisition_steps',[])]
        outlines=local(p/'results/validation/program_review.json',key)['spacing_outlines']
        if steps!=[[r['frame'],r['step']] for r in outlines]:
            raise ValueError('Unverified silhouette windows in '+name)
        ratios={r['frame']:r['ratio'] for r in outlines}
        checks=record['checks']
        if steps!=[[x['frames'][1],x['step']] for x in checks if x['step']>1]:
            raise ValueError('Reported steps do not match project in '+name)
        for x,y in zip(checks,audit['checks']):
            a,b=x['frames']
            if (any(x[k]!=v for k,v in y.items()) or not {a,b}<=sample):
                raise ValueError('Changed flow diagnostics or unchecked cache in '+name)
            details.append((m['skater_name'],frame(name,a)+'–'+frame(name,b),num(x['typical_motion_px']),
                            num(x['background_ratio']),num(x['body_ratio']),num(ratios.get(b)),x['step'],
                            len(x['missing_instants']),x['flow_matches'],
                            num(x['original_median_px'])+' → '+num(x['flow_median_px'])))
        def med(k):
            values=[x[k] for x in checks if x[k] is not None]
            return num(median(values),3) if values else '—'
        rows.append((link(name,m['skater_name'],'logs/spacing.json'),
                     link(name,cache['checked'],'logs/cache_check.json'),record['tested_intervals'],
                     record['candidates'],link(name,len(steps),'results/validation/program_review.json'),
                     sum(n-1 for _,n in steps),record['missing_instants'],
                     record['double_instants'],med('original_median_px')+' → '+med('flow_median_px')))
    if not rows:
        return
    yield '### 镜内采集间隔'
    yield ('显示时间戳等距，少数镜内相邻画面的位移明显增大。回到原文件，从首帧连续解码，取每个镜头的首尾窗口，'
           '按建库时的参数重新生成 4:4:4 JPEG，和缓存逐字节比较。表内按帧号去重，覆盖下列每一对画面。')
    yield md_table(['时钟记录','缓存核验帧','镜内间隔','候选','采用','镜内跨过','全片空缺','全片重合','配准偏差 px'],rows)
    yield ('镜内跨过按单个镜头跳过的时刻数求和，切镜时其他机位可补回一部分。全片空缺和重合按合并后'
           '没有画面或有多幅画面的采集时刻计。短空缺仅用相邻状态连接，不计入观测，不提供支撑脚证据。'
           '单帧定位、播放和音频均沿用原 PTS。')
    yield ('在有场地特征的镜头内，按画面中央平移和半径 560 像素处的变焦量计算背景运动。'
           '把当前位移投影到邻步平均位移上求倍数，首末步用同侧两步。扣除同一背景变换，按相同方法取 17 个人体点的中位倍数。'
           '邻步参考量超过 2.3 像素、背景超过 1.55 倍且人体超过 1.45 倍时列为候选。两项共用变换，'
           '并非独立证据。加速、相机抖动、低速和姿态变化均可能影响判断，所用步数是整数估计。')
    yield ('另以人物轮廓交叉检查。两幅分割外轮廓互取最近距离，计算 75 分位，除以同镜头前后各至多三步的中位数。'
           '这一列不使用相机变换或关键点。转体、遮挡、分割抖动或画面中相对静止都可能改变倍数，不能直接换算成步数。')
    yield md_table(['节目','相邻帧','邻步 px','背景倍数','人体倍数','轮廓倍数','步数','空缺','匹配点','配准偏差 px'],details)
    yield ('比较调整前后两次相机解对同一批静态背景匹配点的像素偏差。逐对取中位数，汇总表再取各对的中位数。'
           '匹配点参与了配准，这一变化只反映拟合一致性，无法证明推定的间隔与现场曝光时间完全相同。')


def motion_diagnostics(base,programs):
    timing,turns=[],[]
    for m in programs:
        s=m['slug']
        p=base/s
        stats=local(p/'results/validation/timing_sensitivity.json',m['clip_sha256'])
        if stats.get('per_interval'):
            for key,title in [('cut','切镜'),('spacing','镜内')]:
                rows=[row for row in stats['rows'] if row['kind']==key]
                if not rows:
                    continue
                ids={tuple(r['cut_frames']) for r in rows}
                if (len(rows)!=2*len(ids)
                    or {(tuple(r['cut_frames']),r['change_samples']) for r in rows}
                       !={(i,step) for i in ids for step in (-1,1)}
                    or any(r['scenario_gap']!=r['baseline_gap']+r['change_samples'] for r in rows)):
                    raise ValueError('Incomplete timing perturbations in '+s)
                worst=max(rows,key=lambda r:r['max_speed_change_mps'])
                timing.append((link(s,m['skater_name'],'results/validation/timing_sensitivity.json'),title,len(ids),
                               frame(s,worst['cut_frames'][1]),worst['change_samples'],frame(s,worst['frame_at_max']),
                               num(worst['max_speed_change_mps'],3),
                               num(max(abs(r['scenario_path_m']-r['baseline_path_m']) for r in rows),3)))
        spins=load(p/'results/events.json')['spins']
        for e in spins:
            r=e.get('recurrence',{})
            if not r.get('matches'):
                continue
            turns.append((link(s,m['skater_name'],'results/validation/recurrence.json'),e['code'],
                          frame(s,e['focus_frame']),num(e['rotation_clock_turns']),num(e['turns']),
                          r['matches'],num(r['rotation_at_return']['median'],3),
                          num(100*r['share_within_015'],1)))
    if timing:
        yield '### 间隔误差对速度的影响'
        yield ('固定三维位置，只改变一处切口或长间隔。该处及之后的画面统一提前或推迟一个采样，'
               '保留其余间隔，重算重叠、插值、平滑和差分。只测试两侧都有场地标定的位置。'
               '列出各类前后约 0.4 秒内速度差最大的情形，末列单独取该类所有试算的最大全程路程差。'
               '未重做运动拟合，不能把这些差值理解成真实测量误差的上界。')
        yield md_table(['节目','类型','位置数','后帧','改动步数','差异最大帧','速度差 m/s','路程差 m'],timing)
    if turns:
        yield '### 旋转与图像周期'
        yield md_table(['轮廓记录','旋转','峰值帧','转动时钟圈','肩髋圈','相似画面对','转角中位数 圈','一圈 ±0.15 占比 %'],turns)
        yield ('对同一镜头内各帧的归一化轮廓寻找相似峰，选帧不读模型角度。再按采集时钟对照两帧之间的肩髋转角，'
               '统一以旋转方向为正。相似对会重叠，不能用对数代替圈数。对称姿态可能半圈便相似，'
               '换手和换姿时也可能需两圈才相似。转动时钟来自旋转相位估计，肩髋圈来自解缠的身体横轴，'
               '末端动作和倾身会使二者有差异。')


def survey(base,group,notes):
    v = load(venue_dir(group['venue_id'])/'venue.json')
    path = group['venue'].rsplit('/',1)[0]
    length,width,radius = v['dimensions_m']
    yield '## 场馆与相机'
    yield from notes['survey']
    yield (f"绝对尺度以 {length:g} × {width:g} 米为先验。固定长度放开宽度时估计为 {num(v['width_sensitivity_m'])} 米。"
           f"联合求得圆角半径 {num(radius,3)} 米，蓝色上沿中心距冰面 {num(v['wall_top_m'],3)} 米。"
           "这些都是模型估计。若场地整体尺寸按同一比例变化，长度和速度也按相同比例变化，时间不变。")
    rows = []
    for key,station in v['cameras'].items():
        rows.append((link(path,key,v['orthomosaics'][key]['image']),station['shots'],station['samples'],
                     ' / '.join(num(x,3) for x in station['center_m']),
                     ' / '.join(num(x,0) for x in station['focal_px']),
                     ' / '.join(num(x) for x in station['roll_deg']),station['atlas_rays']))
    yield md_table(['正射图','镜头','视图','相机中心 X / Y / Z m','焦距 px','滚转 °','图谱特征'],rows)
    fused = v['orthomosaics']['fused']
    yield ('焦距和滚转按最小值、中位数及最大值列出。原点在冰面中心，长轴正向在主视角朝右，场宽正向远离主机位。'
           +link(path,'融合正射图',fused['image'])+
           f"以每米 {fused['px_per_m']} 像素融合 {fused['frames']:,} 帧，场内有值面积占 {100*fused['coverage']:.3f}%。"
           "已遮去技术栏、计时器和选手区域，黑色代表缺测。覆盖面积不能代表标定精度。")
    rows = []
    for m in group['programs']:
        s = m['slug']
        c = local(base/s/'results/validation/camera_test.json',m['clip_sha256'])
        checks = [c[k] for k in ('board_px','heldout_ice_normal_px','heldout_rays_px')]
        rows.append((link(s,m['skater_name'],'results/validation/camera_test.json'),len(c['views']),
                     c['valid_samples'],c['samples']-c['valid_samples'],
                     *(f"{pair(q)} ({q['n']:,})" for q in checks),num(checks[1]['p99'])))
    yield md_table(['留出记录','已配准镜头','可定位帧','局部帧','围板 px (点)','冰线法向 px (点)',
                    '同机位射线 px (点)','冰线 P99 px'],rows)
    yield from notes['residuals']
    if 'atlas_check' in v:
        from .atlas import audit
        result = audit(base)
        yield '### 静态特征图谱与成品相机'
        yield ('每个特征点保存节目编号、原片帧号、静态射线方向及来源像素。'
               '按帧号读取姿态文件中的旋转矩阵、焦距和畸变，将图谱射线投回原画面。'
               '这里检查机位、帧号和相机版本能否对应，误差主要来自浮点存储。'
               '场地几何的精度仍需看上面的留出记录。')
        yield md_table(['机位','关键帧','静态点','回投 RMS px','最大差 px'],[
            (link(path,k,v['cameras'][k]['atlas']),r['frames'],r['points'],num(r['rms_px'],5),num(r['max_px'],5))
            for k,r in result.items()])
        first = group['programs'][0]['slug']
        log = 'logs/atlas_reconciliation.json'
        if (base/first/log).is_file():
            rec = load(base/first/log)
            if rec['venue_sha256']!=sha(venue_dir(group['venue_id'])/'venue.json'):
                raise ValueError('Changed atlas since the last reconciliation')
            old = rec['before']['cameras']
            key = max(old,key=lambda k:old[k]['max_px'])
            peak = old[key]
            athlete = next(p['skater_name'] for p in group['programs'] if p['slug']==peak['program'])
            count = sum(row['over_one_px'] for row in old.values())
            yield (f"镜内间隔复核后部分镜头的配准发生变化。初版图谱有 {count:,} 个点相差超过 1 像素，"
                   f"最大差为 {num(peak['max_px'])} 像素，出现在 {key} 机位"
                   +link(peak['program'],f"{athlete} 第 {peak['largest']} 帧",f"replay/index.html?f={peak['largest']}")+
                   '。保留特征点的来源帧、位置、尺度及描述子，按最终相机重建射线和正射图。'+link(first,'逐机位对照',log))


def endpoint_review(p,digest):
    """Verify that a second reading only changed the heel/pick direction."""
    a=p/'annotations'
    protocol=local(a/'blade_protocol.json',digest)
    for key,stem in [('original_annotation','blades_first_read'),('test_annotation','blades_test'),
                     ('annotation','blades')]:
        if sha(a/(stem+'.json'))!=protocol[key+'_sha256']:
            raise ValueError('Changed endpoint annotations in '+p.name)
    old=load(a/'blades_first_read.json')
    final=load(a/'blades_test.json')
    test={k:r for k,r in load(a/'blades.json').items() if r['subset']=='test'}
    changed=protocol['direction_review']['reversed_indices']
    if len(set(changed))!=len(changed):
        raise ValueError('Duplicate direction review')
    for index in changed:
        d=old[str(index)]
        d['heel'],d['pick']=d['pick'],d['heel']
    if old!=final or final!=test:
        raise ValueError('The direction review changed other labels in '+p.name)
    return len(changed),local(a/'frozen_first_read.json',digest)['models']['frozen'][-1]


def strata_rows(p,m,test):
    data=test['visibility']
    for kind,labels in [('strata',{'low':'低','middle':'中','high':'高'}),
                        ('clarity',{'clear':'清晰','partial':'部分可辨'})]:
        blocks=data[kind]
        total=sum(blocks[k]['usable'] for k in labels)
        if total!=test['models']['frozen'][-1]['test_usable']:
            raise ValueError('Visibility split changed in '+p.name)
        for key,label in labels.items():
            row=blocks[key]
            span='—' if not row['crops'] else num(row['low'],1)+'–'+num(row['high'],1)
            first,last=(row['models'][name] for name in ('frozen',test['selected']))
            counts=lambda var: str(first[var])+' → '+str(last[var])
            yield (link(p.name,m['skater_name'],'results/validation/blade_transfer.json'),label,span,
                   f"{row['usable']} / {row['crops']}",counts('confident'),
                   pair(first['endpoint_px']),pair(last['endpoint_px']),
                   counts('unresolved_high')+f" / {row['unresolved']}" if row['unresolved'] else '—')


def adaptation(base,group,notes):
    yield '## 冰刀检测与场馆适配'
    yield from notes['blades']
    trials,rows,directions,visibility,regions = [],[],[],[],[]
    for m in group['programs']:
        s,digest = m['slug'],m['clip_sha256']
        p = base/s
        test = local(p/'results/validation/blade_transfer.json',digest)
        ref = local(p/'annotations/frozen_before_adaptation.json',digest)
        original = ref['models']['frozen'][-1]
        selected = test['selected']
        candidate = test['models'][selected][-1]
        if (p/'logs/proposal_comparison.json').is_file():
            check=local(p/'logs/proposal_comparison.json',digest)
            reg=sha(p/'annotations/blade_proposals.npz')
            steps=local(p/'logs/spacing.json',digest)
            if (not reg==test.get('proposals_sha256')==check['source_proposals_sha256']
                or check['program_sha256']!=sha(p/'program.json')
                or check['before_cameras_sha256']!=steps['before_sha256']
                or check['cameras_sha256']!=steps['cameras_sha256']
                or set(check['inference'])!={'frozen',selected}):
                raise ValueError('Changed blade proposals in '+s)
            for model,files in check['inference'].items():
                arrays=files['identical_arrays']
                if (files['before_sha256']!=files['after_sha256']
                    or not all(k in arrays for k in ('ids','proposal','extent','uv','confidence','raw'))
                    or any(shape[0]!=m['metrics_summary']['effective_samples'] for shape in arrays.values())):
                    raise ValueError('Detector inputs or predictions changed in '+s)
            regions.append((link(s,m['skater_name'],'logs/proposal_comparison.json'),
                            link(s,reg[:12],'annotations/blade_proposals.npz'),
                            ' / '.join(k+' '+v['after_sha256'][:12] for k,v in check['inference'].items())))
        repeated = test['models']['frozen'][-1]
        if (ref['test_crops']!=test['test_crops'] or ref['valid_views']!=test['valid_views']
                or any(repeated[k]!=original[k] for k in ('test_usable','test_confident','test_unresolved'))
                or pair(repeated['test']['endpoint_px'])!=pair(original['test']['endpoint_px'])):
            raise ValueError('Pre-adaptation test changed in '+s)
        rows.append((link(s,m['skater_name'],'annotations/frozen_before_adaptation.json'),
                     f"{candidate['test_usable']} / {test['test_crops']}",
                     ' → '.join(num(100*t['one_confident'],1) for t in (original,candidate)),
                     pair(original['test']['endpoint_px']),pair(candidate['test']['endpoint_px']),
                     pair(test['test_projection']['endpoint_px']),
                     ' → '.join(str(t['unresolved_high']) for t in (original,candidate))+
                     f" / {candidate['test_unresolved']}"))
        if (p/'annotations/frozen_first_read.json').is_file():
            n,initial=endpoint_review(p,digest)
            steps=initial,original,candidate
            directions.append((link(s,m['skater_name'],'annotations/frozen_first_read.json'),n,
                               *(pair(v['test']['endpoint_px']) for v in steps),
                               ' → '.join(str(v['test']['reversals']) for v in steps)))
        if 'visibility' in test:
            visibility.extend(strata_rows(p,m,test))
        if selected=='frozen':
            continue
        spec = load(venue_dir(group['venue_id'])/'weights'/(selected+'.json'))
        src = spec['sources'][s]
        if (src['clip_sha256']!=digest or src['protocol_sha256']!=sha(p/'annotations/blade_protocol.json')
                or spec['recommended']!=selected):
            raise ValueError('Blade training record mismatch in '+s)
        before,after = (spec['validation'][k][s] for k in ('frozen','candidate'))
        trials.append((link(s,m['skater_name'],'annotations/blade_protocol.json'),src['usable'],
                       f"{after['usable']} / {after['crops']}",num(min(src['gaps_s'].values())),
                       pair(before['endpoint_px']),pair(after['endpoint_px']),
                       num(before['score'])+' → '+num(after['score'])))
    if trials:
        yield md_table(['训练协议','训练可辨','验证可辨 / 总数','组间最短 s','验证原始 px','验证适配 px','验证损失'],trials)
    yield md_table(['冻结记录','测试可辨 / 总数','覆盖 %','原始 px','选用 px','成品三维投影 px','不可辨中高置信'],rows)
    yield ('覆盖指有标定且非叠化的帧中至少一个候选置信度超过 0.45。像素差保留刀尾与刀齿顺序，'
           '按权重至少 0.5 的全部可辨裁片统计，未按模型置信度过滤。末列只在完全不可辨样本中统计，'
           '高置信意味着误检风险。与拟合投影的差按最近中点关联高置信候选，与留出标注误差分开列出。')
    if directions:
        yield md_table(['初读记录','调向数','冻结对初读 px','冻结对复读 px','选用对复读 px','疑似尾齿反向数'],directions)
        yield ('调向数按标注复核计，程序逐条比对初读和复读，确认只交换了同一对端点的先后。'
               '疑似反向指互换预测端点后，平均误差减少超过裁片宽度的 4%。三项依次对应表内三个误差列。'
               '冻结模型对两版标注的差体现方向判断的影响，不计入训练收益。')
    if visibility:
        yield md_table(['测试明细','分组','灰度跨度','可辨 / 总数','高置信数','冻结 px','选用 px','不可辨中高置信'],visibility)
        yield ('在原尺寸缓存图中裁到画面边界，用未经增强的灰度 P95 减 P05 衡量局部对比度，'
               '按每片内部排序三等分。该值也受衣服、标线和背景影响，无法单独识别雾气。'
               '另依人工权重在可辨样本中分清晰和部分可辨两组，两种分法有重叠。各组取样在权重选定前固定，'
               '此处分组在选定后计算。高置信数计入组内全部裁片，末列分母只含权重为零的裁片，'
               '权重不足 0.5 且非零的样本不参与端点误差和末列统计。')
    if regions:
        yield md_table(['配准调整前后','固定裁片摘要','两轮相同的输出摘要'],regions)
        yield ('估计镜内采集间隔后重新配准。固定检测裁片的中心和跨度，在同一图像缓存上重新运行两组模型。'
               '逐数组比对原始输出、端点和置信度等，结果完全相同。表内显示 SHA-256 前 12 位，记录中给出完整摘要。')
    yield from notes.get('blade_limits',[])


def intro(base,group,notes):
    programs = group['programs']
    frames = sum(m['metrics_summary']['source_frames'] for m in programs)
    positions = sum(m['review_summary']['positions'] for m in programs)
    checked = sum(m['review_summary']['distinct_frames'] for m in programs)
    jumps = sum(m['metrics_summary']['rotational_jumps'] for m in programs)
    yield f"# {group['event_name']} · {group['name']} {notes.get('title','')}"
    yield '[全库入口](../../../index.html)　·　[同场对照](index.html)　·　[机器可读汇总](segment.json)　·　[场馆参数]('+group['venue']+')'
    yield (f"本组新建 **{len(programs)} 套**，共 **{frames:,} 帧**，逐套核对 {jumps} 次计周跳跃。"
           f"视觉图集检查 {positions:,} 个位置，按原片帧号去重后为 {checked:,} 帧。表中帧号可直接定位到该画面。")
    yield from notes.get('highlights',[])
    rows = []
    for m in programs:
        s,d = m['slug'],m['metrics_summary']
        rows.append((link(s,m['skater_name'],'results/analysis.html'),d['source_frames'],d['effective_samples'],
                     d['capture_instants'],d['metric_observed'],num(d['horizontal_path_m']),num(d['speed_mean_mps']),
                     num(d['peak_speed_mps'])+' @ '+frame(s,d['peak_frame']),pair(d['source_view_errors_px']),
                     d['screened']['velocity'],d['screened']['edge_screen']))
    yield md_table(['节目','原帧','视图','采集时刻','有标定观测','路程 m','均速 m/s','峰值 m/s @ f',
                    '图像残差 px','速度通过','用刃通过'],rows)
    yield ('路程取平滑后的加权身体中心的水平轨迹，含旋转和腾空。图像残差比较高权重观测和模型投影。'
           '除另有说明外，成对的误差数字依次为中位数和 90 分位，像素按 1920 × 1080 画面计。'
           '速度筛选按时刻计，用刃筛选按单脚时刻计。选中的样本仍受尺度、相机、遮挡和姿态先验影响。')
    yield from sources(base,programs)
    yield from notes['engine']
    yield from timing(base,programs)
    yield from spacing(base,programs)
    yield from notes.get('timing_limits',[])
    yield from motion_diagnostics(base,programs)
    yield from survey(base,group,notes)
    yield from adaptation(base,group,notes)


def repeat_playback(base,group):
    """Show all retained full playback passes for an identical viewer."""
    from .illustration import assets
    from .present import proof
    rows=[]
    for p in group['programs']:
        key=p['slug']
        root=base/key
        files=assets(root)
        for channel,title in [('chrome','Chrome'),('msedge','Edge')]:
            for tag,where in [('present','原目录'),('parallel_copy','搬迁')]:
                previous=sorted((root/'logs').glob(f'{tag}_{channel}_*.json'))
                last=root/f'logs/{tag}_{channel}.json'
                if not last.is_file() and not previous:
                    continue
                if previous and sha(previous[-1])==sha(last):
                    previous.pop()
                for i,path in enumerate([*previous,last],1):
                    run=load(path)
                    proof(run,p['clip_sha256'],files,p['metrics_summary']['source_frames'],channel)
                    if tag=='parallel_copy' and (not run['relocated_without_work'] or run['transport']!='file'
                            or run['pose_sha256']!=sha(root/'results/pose.npz')):
                        raise ValueError('Incorrect relocation record in '+key)
                    q=run.get('video_quality') or {}
                    rows.append((link(key,p['skater_name'],'logs/'+path.name),title,where,i,
                                 num(run.get('timeline_seconds'),3),num(run['playback_seconds'],3),
                                 run['first_pass'],len(run['seek_rechecks']),run['mismatches'],
                                 num(run['max_pts_error_s']*1.e6,2),q.get('dropped','—'),q.get('total','—')))
    if rows:
        yield '### 原速播放耗时与浏览器计数'
        yield md_table(['节目','浏览器','位置','轮次','首末 PTS 差 s','实耗 s','首遍帧','补查','错配',
                        '最大差 µs','丢帧计数','总帧计数'],rows)
        yield ('从首帧就绪开始计时，播放中逐次核对速率为 1。若同一目录与浏览器有多轮，按顺序列出，'
               '其余表取末轮。实耗包括首尾调度，不含定位补查。补查前读取浏览器的 '
               '`getVideoPlaybackQuality`，末两列为从开始到停止的计数增量。'
               '首帧已定位，预缓冲也会影响计数。以原片帧号和 PTS 判断画面与模型是否一致。'
               '回调合并和浏览器内部的丢帧计数分别记录，不能彼此换算。')


def copy_tests(base,group):
    """Optional all-frame reruns in a work-free copy, separate from navigation."""
    import numpy as np
    from .illustration import assets
    from .present import proof as playback_proof
    from .projection import proof as overlay_proof
    steps,plays,intervals=[],[],[]
    projection_rows=[]
    for row in group['programs']:
        s,key=row['slug'],row['clip_sha256']
        p=base/s
        outputs=assets(p)
        count=row['metrics_summary']['source_frames']
        for channel,title in [('chrome','Chrome'),('msedge','Edge')]:
            path=f'logs/intervals_{channel}.json'
            if (p/path).is_file():
                r=load(p/path)
                if (r['source']!=key or r['viewer_files']!=outputs or not r['loop']
                    or r['channel']!=channel or r['pose_sha256']!=sha(p/'results/pose.npz')
                    or r['max_distance_difference_m']>=.0035 or r['max_turn_difference']>=.0001):
                    raise ValueError('Outdated interval results in '+s)
                intervals.append((link(s,row['skater_name'],path),title,r['tests'],r['transitions'],
                                  num(r['max_distance_difference_m'],6),num(r['max_turn_difference'],8),
                                  r['download_rows'],r['download_gaps']))
            for mode in ('fusion','parallel'):
                path=f'logs/{mode}_copy_{channel}.json'
                if not (p/path).is_file():
                    continue
                r=local(p/path,key)
                if (r['transport']!='file' or not r['relocated_without_work']
                    or r['pose_sha256']!=sha(p/'results/pose.npz')):
                    raise ValueError('Incorrect copy binding in '+s)
                label=link(s,row['skater_name'],path)
                if mode=='fusion':
                    with np.load(p/'results/pose.npz',allow_pickle=False) as z:
                        valid=int(z['camera_ok'][z['source_to_view']].sum())
                    overlay_proof(r,key,outputs,count,channel,valid)
                    camera=r['projected_vs_pose_px']
                    projection_rows.append((label,title,sum(v['count'] for v in camera.values()),
                                            *[f"{camera[k]['rms']:.3f} / {camera[k]['max']:.3f}"
                                              for k in ('body','hand','blade')]))
                    steps.append((label,title,count,r['calibrated'],r['projected_joints'],
                                  r['joints_near_mesh'],len(r['missed_frame_joints']),r['mismatches'],
                                  num(r['max_pts_error_s']*1.e6,2)))
                else:
                    playback_proof(r,key,outputs,count,channel)
                    plays.append((label,title,r['first_pass'],len(r['seek_rechecks']),
                                  r['checked'],r['mismatches'],num(r['max_pts_error_s']*1.e6,2)))
    if intervals:
        yield '### 自选区间、循环与下载'
        yield md_table(['区间记录','浏览器','用例','时钟变化处','路程最大差 m','转数最大差','下载行','其中补间'],intervals)
        yield ('在原目录中对全片、单帧、随机区间及切口重叠或跨步处，分别勾选和取消计入补间，'
               '按原片到采集时刻的映射从数组重算。比较时长、水平路程和躯干净转动，并在回放中实测循环与区间 CSV 下载。'
               '补间行保留连续轨迹，缺少画面时的接冰、用刃和用刃置信字段留空。')
    if steps or plays:
        yield '### 去缓存副本的全片复测'
        yield ('将库复制到含中文、空格和井号的临时目录，省去全部节目工作缓存。先核对副本相对路径，'
               '再经本地文件协议测试。比对视频、姿态数据与播放器文件摘要，记录与原目录分开保存。')
    if steps:
        yield md_table(['逐帧叠加','浏览器','定位帧','读回帧','可见关节','命中','有未命中的帧','同步错配','最大差 µs'],steps)
        yield ('每次定位待视频回调确认画面后，比较 PTS、原帧、视图、采集时刻和模型索引。'
               '逐个有场地标定的显示帧读取 WebGL 透明层，按上文同一 5 × 5 像素范围统计关节命中，'
               '未命中按原帧和关节点编号写入逐帧叠加记录。特写没有场地投影，只核对时钟和索引。')
        yield md_table(['回放相机重投影','浏览器','点数','身体 px','手部 px','刀端 px'],projection_rows)
        yield ('每一已标定帧使用当前 Three.js 相机矩阵与着色器的畸变参数，重新投影身体 25 点、双手 42 点和双刀 4 端点。'
               '对照姿态文件中对应的未压缩投影，给出原分辨率下的均方根差与最大差。'
               '该比较检验回放几何与导出数据的一致性，不能检验单目重建的绝对精度。')
    if plays:
        yield md_table(['副本原速并排','浏览器','首遍帧','补查帧','合计','错配','最大差 µs'],plays)


def verification(base,group,notes):
    yield from repeat_playback(base,group)
    yield from copy_tests(base,group)
    yield '## 兼容性与复核入口'
    first = group['programs'][0]['slug']
    logs = base/first/'logs'
    checks = ['run.py check']
    if (logs/'engine_checks.json').is_file():
        engine = load(logs/'engine_checks.json')
        checks = engine['commands']
        if (not engine['passed'] or engine['failures'] or engine['skipped']
                or min(engine['checksums'],engine['unittests'])<=0):
            raise ValueError('Check the pinned models and engine tests')
        yield (link(first,'本地引擎检查','logs/engine_checks.json')+
               f"　模型清单中 {engine['checksums']} 项文件摘要全部相符。"
               f"在 Python {engine['python']} 下运行 {engine['unittests']} 项自动化测试，全部通过，无跳过。")
    if (logs/'links.json').is_file():
        links = load(logs/'links.json')
        library = load(base.parents[2]/'catalog.json')
        if not links['passed'] or links['errors'] or not links['counts']['targets']:
            raise ValueError('Check the published links')
        yield (link(first,'全库链接检查','logs/links.json')+
               f"　统一入口包含 {library['event_count']} 站、{library['program_count']} 套节目。"
               "检查相对路径、锚点与回放帧号范围，未发现坏链或本地盘符泄漏。")
    if (logs/'compatibility.json').is_file():
        check = load(logs/'compatibility.json')
        prior = check['programs']
        if not check['results_copy_only'] or not all(m['passed'] for m in prior):
            raise ValueError('Read-only compatibility check did not pass')
        yield (link(first,'既有项目回归记录','logs/compatibility.json')+
               f"　使用 {len(prior)} 套旧节目的独立结果副本复测数据、C3D 和 GLB，"
               f"共复算 {sum(m['checked_turn_intervals'] for m in prior)} 段跳跃和旋转，"
               f"最大转数差 {num(max(m['max_turn_difference'] for m in prior),8)} 圈。原发布目录不接收新验证输出。")
    if (logs/'cadence_compatibility.json').is_file():
        audit = load(logs/'cadence_compatibility.json')
        old = audit['programs']
        if not audit['passed'] or not old or any(r['mismatches'] for r in old):
            raise ValueError('Cadence regression on existing programs')
        yield (link(first,'既有节目时钟检查','logs/cadence_compatibility.json')+
               f"　逐帧重查 {len(old)} 套既有节目的 {sum(r['frames'] for r in old):,} 个显示帧，"
               f"其中 {sum(r['repeats'] for r in old):,} 帧标为重复。重复标记和原片至视图的映射与归档结果逐项相同。")
    for channel,title in [('chrome','Chrome'),('msedge','Edge')]:
        path=logs/f'compatibility_{channel}.json'
        if path.is_file():
            result=load(path)
            prior=result['programs']
            if (result['channel']!=channel or not result['work_free_copy'] or not prior
                    or any(not item['passed'] or item['playback']['mismatches'] or item['remote_requests']
                           or item['js_errors'] or item['failed_resources'] for item in prior)):
                raise ValueError('Earlier event playback failed in '+title)
            yield (link(first,title+' 旧节目搬迁复测','logs/'+path.name)+
                   f"　从双赛事入口进入旧小项，复查 {len(prior)} 套的 "
                   f"{sum(r['checked_index_count'] for r in prior):,} 个时间与姿态索引，"
                   f"在动作与镜头边界抽查 {sum(r['presented'] for r in prior)} 帧。"
                   '实时播放片段无错配，未发现脚本报错、资源失败或外网请求。')
    if (logs/'protection.json').is_file():
        audit = load(logs/'protection.json')
        if not audit['passed']:
            raise ValueError('Original files changed')
        yield ('按文件集、字节数、修改时间及 SHA-256 与开工前清单逐项核对。'
               +link(first,'清单摘要与验收记录','logs/protection.json'))
        yield md_table(['保护范围','文件','字节','新增','缺失','变化'],[
            (r['name'],r['files'],r['bytes'],r['added'],r['missing'],r['changed']) for r in audit['trees']])
    yield from notes['scope']
    args = f" --event {group['event_id']} --segment {group['segment_id']}"
    if 'atlas_check' in load(venue_dir(group['venue_id'])/'venue.json'):
        checks = [*checks, f"-m ice.batch.atlas {group['event_id']} {group['segment_id']}"]
    if notes.get('report_scope')=='data':
        yield '下列命令复核数据与场馆资产，不启动浏览器。'
        yield '```text\n'+'\n'.join(['python '+s for s in checks]+['python run.py batch verify'+args,'python run.py batch links'])+'\n```'
        return
    browsers = ('chrome','msedge')
    journeys = ['journey --channel '+name+opt for opt in ('',' --relocated') for name in browsers]
    copies=[what+' --channel '+name+' --relocated' for what,tag in [('browser','fusion'),('present','parallel')]
            for name in browsers if any((base/p['slug']/f'logs/{tag}_copy_{name}.json').is_file() for p in group['programs'])]
    actions = ['verify',*['browser --channel '+name for name in browsers],'index',
               *['present --channel '+name for name in browsers],*copies,*journeys,'report','index',*journeys,'links','accept']
    yield ('从仓库根目录复查。显式指定赛事，索引只读取其他已发布小项。'
           '原生浏览器测试需要本机 Chrome 和 Edge。仅离线阅读时保留相对目录，即可省去各节目的工作缓存。')
    yield '```text\n'+'\n'.join(['python '+s for s in checks]+['python run.py batch '+a+args for a in actions])+'\n```'
