"""Generate the batch audit in Chinese from the delivered data and test logs."""
import re
from statistics import median
from . import load, sha, venue_dir
from .sections import extra_points


def num(x,places=2):
    return '—' if x is None else f'{x:.{places}f}'


def pair(s):
    return num(s['median'])+' / '+num(s['p90']) if s and s.get('n') else '—'


def md_table(header,rows):
    def line(values):
        return '| '+' | '.join(str(x).replace('|','&#124;').replace('\n',' ') for x in values)+' |'
    result = [line(header),line(['---']*len(header))]
    for row in rows:
        if len(row)!=len(header):
            raise ValueError('Incorrect number of columns')
        result.append(line(row))
    return '\n'.join(result)


def link(slug,title,dest):
    return f'[{title}]({slug}/{dest})'


def frame(slug,n):
    return link(slug,str(n),f'replay/index.html?f={n}')


def local(path,digest):
    d = load(path)
    if d['sha256']!=digest:
        raise ValueError('Evidence/source mismatch in '+path.name)
    return d


def boundaries(base,programs):
    """Reviewed editorial landmarks are separate from the motion fit."""
    import numpy as np
    rows = []
    at_last_frame = []
    following = set()
    decisions = []
    for m in programs:
        s = m['slug']
        meta = load(base/s/'meta.json')
        note = meta.get('cut_review')
        if not note or 'first_motion_source_s' in note:
            continue
        timing = load(base/s/'results/validation/cadence.json')
        info = timing['audit']
        n = timing['source_frames']
        marks = [note[k+'_frame'] for k in ('opening','motion','finish')]
        if (note['clip_sha256']!=m['clip_sha256'] or n!=m['metrics_summary']['source_frames']
            or not 0 <= marks[0] < marks[1] < marks[2] < n):
            raise ValueError('Opening and finish review mismatch in '+s)
        advance = note['reference_s'][0] - m['source_slice_s'][0]
        with np.load(base/s/'results/pose.npz') as pose:
            last_pts = m['source_slice_s'][0]+float(pose['pts'][-1])
        at_last_frame.append(abs(last_pts-note['reference_s'][1])<.0001)
        following.add(note.get('next_shot'))
        rows.append((m['skater_name'],num(advance,3),
                     ' / '.join(frame(s,i) for i in [0,*marks,n-1]),
                     link(s,f"{info['period']} / {info['repeat_phase']}",'results/validation/cadence.json'),
                     num(100*info['consistency'],2)))
        decisions.append(f"- **{m['skater_name']}**　{note['notes']}")
    if rows:
        yield '### 切点的画面依据'
        yield ('起点提前量相对于建议时刻。动作列取代表帧，便于回看起姿如何转入表演，'
               '不用于推断音乐起点。' + ('下表各片均保留建议结束时刻对应的最后一帧，'
               '下一帧的 PTS 记作区间右端。' if all(at_last_frame) else '')+
               ('下一镜均为赛后特写，未纳入切片。' if following=={'赛后特写'} else ''))
        yield md_table(['选手','提前 s','首帧 / 起姿 / 动作 / 收势 / 末帧','重复周期 / 首次重复帧',
                        '相符 %'],rows)
        yield '\n'.join(decisions)
        yield ('重复相符率按全片统计，指周期指定的帧间图像差异小于邻近变化量两成的比例。'
               '该项用来复核采样节奏。正速与否还需要结合转播画面、动作连续性和计时栏判断。')


def intro(base,group):
    programs = group['programs']
    new = [m for m in programs if not m['mirror']]
    v = load(venue_dir(group['venue_id'])/'venue.json')
    vid,aud = group['source_broadcast'],group['source_audio']
    frames = sum(m['metrics_summary']['source_frames'] for m in new)
    positions = sum(m['review_summary']['positions'] for m in new)
    checked = sum(m['review_summary']['distinct_frames'] for m in new)
    jumps = sum(m['metrics_summary']['rotational_jumps'] for m in new)
    boards = sum(m['metrics_summary']['board_px']['n'] for m in new)
    floor = sum((m['metrics_summary']['floor_px'] or {}).get('n',0) for m in new)
    yield f"# {group['event_name']} · {group['name']}批量重建报告"
    yield '[全库入口](../../../index.html)　·　[同场对照](index.html)　·　[机器可读汇总](segment.json)　·　[场馆参数]('+group['venue']+')'
    mirrors = len(programs)-len(new)
    yield (f"本次重建 **{len(new)} 套**，计 **{frames:,} 帧**。" +
           (f"另收录 {mirrors} 套轻量镜像。" if mirrors else '') +
           f"逐套完成了 {jumps} 次计周跳跃的起落复核，共查看 {positions:,} 个对照位置，"
           f"按节目内解码帧去重为 {checked:,} 帧。点击表中的选手、起落帧或峰值帧可直接复查。")
    rows = []
    for m in programs:
        s = m['slug']
        d = m['metrics_summary']
        n = d['peak_frame']
        rows.append((link(s,m['skater_name'],'results/analysis.html'),'镜像' if m['mirror'] else '场馆',
                     d['source_frames'],d['effective_samples'],d['metric_observed'],num(d['horizontal_path_m']),
                     num(d['speed_mean_mps']),num(d['peak_speed_mps'])+' @ '+frame(s,n),
                     pair(d['source_view_errors_px']),d['screened']['velocity'],d['screened']['edge_screen']))
    yield md_table(['节目','类型','原帧','去重视图','实测时刻','路程 m','均速 m/s','峰值 m/s @ f',
                    '图像残差 px','速度通过','用刃通过'],rows)
    yield ('路程与速度取平滑后的加权身体中心在冰面的投影，包含旋转和腾空。实测时刻指有标定画面支持的采集时刻。'
           '误差双数均按中位数 / 90 分位列出。图像残差统计高权重观测与模型投影的距离。'
           '速度筛选按时刻计，用刃筛选按单脚时刻计。'
           '这些数量不能代表正确率。多机位共享同一尺寸假设，单目成像没有独立的三维真值。')
    yield '## 片源和切片'
    yield (f"视频轨 `{vid['name']}` 的 SHA-256 为 `{vid['sha256']}`。"
           f"该文件只有视频。音轨取自相同转播编号的 `{aud['name']}`，SHA-256 为 `{aud['sha256']}`。")
    yield ('在每条建议边界前后各展开约 6 秒，核对出场、起姿、收势和下一个镜头。选用能直接解码的比赛画面关键帧起切，'
           '保留开场特写和结束定格，排除多人热身、回放及等分。起止采用原转播 PTS，左闭右开，帧号从 0 起。'
           '逐包比对 VP9 和 AAC 压缩载荷及减去起点后的显示时间，音频可能含首包预卷，尾包最多多出一个 AAC 包。'
           '表中时间差为逐包最大绝对误差，单位为微秒。')
    cuts,hashes = [],[]
    for m in programs:
        s = m['slug']
        log = local(base/s/'logs/media.json',m['clip_sha256'])
        a,b = m['source_slice_s']
        i,j = m['source_frame_interval']
        video,audio = log['video'],log['audio']
        if (not video['identical_payload'] or not audio['identical_payload'] or
            [a,b]!=log['source_slice_s'] or video['packets']!=j-i or video['packets']!=m['metrics_summary']['source_frames']):
            raise ValueError('Track audit mismatch in '+s)
        cuts.append((link(s,m['skater_name'],'logs/media.json'),num(a,3),num(b,3),f'[{i}, {j})',
                     video['packets'],audio['packets'],num(1e6*video['max_abs_pts_error_s'],3),
                     num(1e6*audio['max_abs_pts_error_s'],3)))
        hashes.append((link(s,s,'meta.json'),'`'+m['clip_sha256']+'`'))
    yield md_table(['逐包记录','源起点 s','源终点 s','原转播 f','视频包','音频包','视频差 µs','音频差 µs'],cuts)
    yield md_table(['节目元数据','切片 SHA-256'],hashes)
    yield from boundaries(base,new)
    yield '## 同场标定和时间对齐'
    a,b,rad = v['dimensions_m']
    yield (f"以冰面中心为原点，主画面向右为 +X，远离主机位为 +Y，向上为 +Z。全场共用 {a:g} × {b:g} 米尺度，"
           f"圆角半径 {rad:.4f} 米，围板高 {v['wall_top_m']:.4f} 米。基线提供固定机位、畸变随焦距的先验、围板地标、"
           "冰面正射图和静态景物的参考射线。右端低机位由本场多镜头联合估计。各镜头单独估计姿态、焦距和畸变。")
    if v.get('static_adjustment'):
        yield ('用多机位围板边沿、冰面图案和静态特征联合调整长宽比、围板高度及镜头参数。'
               '绝对尺度以名义冰面面积 1800 平方米为基准。没有独立实地测量，仍存在整体尺度不确定性。'
               '选手的身体尺寸和身高档案均未用于相机标定。')
        survey = v['static_adjustment']
        yield md_table(['静态同名点','拟合点对','留出点对','原高度差 mm','调整后高度差 mm'],
                       [('main / '+key,row['train'],row['n'],num(row['median_before_m']*1000),
                         num(row['median_after_m']*1000))
                        for key,row in survey['heldout_static_pairs'].items()])
        yield ('两条视线在冰面投影上的交点给出相同的平面坐标，分别代入仰角求高。'
               '表中列出两路高度差绝对值的中位数。该检查使用同一静止物体，'
               '不同动作的耳高还会随屈膝、倾身和低头改变。')
        if survey.get('heldout_panels'):
            yield ('另将围板的整米区间和参考曝光分别五等分。取同时留出的区间和曝光，'
                   '按半米与高度层汇总纹理对应。每格至少有两个独立参考曝光。'
                   '以下为各格横向和竖直偏差的绝对值，单位为毫米。')
            yield md_table(['机位','拟合格','留出格','横向中位','竖直中位','横向 P90','竖直 P90'],
                           [(key,row['train'],row['test'],
                             *(num(1000*x) for field in ('median_m','p90_m') for x in row[field]))
                            for key,row in survey['heldout_panels'].items()])
    yield md_table(['固定机位','中心 X m','中心 Y m','中心 Z m'],
                   [(k,*[num(x,4) for x in cam['center_m']]) for k,cam in v['cameras'].items() if cam['type']=='ptz'])
    yield (f"固定机位用背景特征、光流和围板边缘联合配准，拒绝重复发光广告造成的错误匹配。"
           f"移动机位用冰面图案和控制点约束镜头路径。共检验 {boards:,} 个围板留出观测和 {floor:,} 个冰面留出观测。"
           "围板每七列、冰面每四个特征编号留出一组。图谱检验保留几何一致的匹配，右端控制点参与调整。"
           "误差均为 1920 × 1080 画面上的条件残差，不能换算为实测定位精度。")
    yield (f"原转播约 {v['broadcast_fps']} 帧/秒，每 {v['repeat_period']} 帧有一次周期性重复。"
           f"按源 PTS 回放，运动分析按 {v['sample_hz']} Hz 的推定采集时钟。采集偏移单位为一次有效采样。"
           "用切镜两侧的局部外推、关节射线间距和原片动作次序检查偏移。负的跨镜头间隔表示后一个机位回到了更早的拍摄时刻。"
           "同一时刻可有两个视图。缺失的采集时刻仅作动画插值，特写和叠化不计入场地测量。")


def cameras(p,profile,d,visual):
    name = p.name
    test = local(p/'results/validation/camera_test.json',d['clip_sha256'])
    sync = load(p/'results/validation/sync_audit.json')
    views = {q['shot']:q for q in test['views']}
    bycut = {row['cut'][1]:row for row in sync['cuts']}
    shifts = {row['cut']:row for row in visual['diagnostics']['cuts']}
    lines = []
    for i,shot in enumerate(profile['views']):
        a,b = shot['range']
        v = views.get(i,{})
        label,extra = extra_points(v)
        lag = shot.get('acquisition_offset',0)
        if lag != sync['configured_offsets'][i]:
            raise ValueError('Timing check does not match final program')
        cut = bycut.get(a)
        gap = (str(cut['configured_gap_samples'])+' / '+num(cut['best_local_gap_samples']) if cut else '—')
        residual = num(1000*cut['corrected_residual_m'],1) if cut else '—'
        delta = num(shifts[a]['largest_adjacent_m'],3) if a in shifts else '—'
        lines.append((frame(name,a)+'–'+str(b-1),shot['id']+' / '+shot['type'],lag,
                      pair(v.get('board_px')),label,pair(extra),gap,residual,delta))
    yield '#### 切镜与配准'
    yield md_table(['本片首末帧','机位 / 类型','首帧偏移','围板 px','辅助项','辅助 px','间隔 设定 / 局部','外推 mm','最大单步 m'],lines)
    yield ('间隔按切入前后两个有效视图的采集时刻计算。局部列为短时搜索结果，外推列为按设定间隔比较的残差。'
           '最大单步取该切口覆盖的相邻采样中心位移，含选手本身的运动。')
    dissolve = profile.get('opening_dissolve')
    opening = '开场为直接切镜。'
    if profile['views'][0]['type']=='closeup' and profile.get('local_projection'):
        opening = '开场特写单列，拉远至具备配准条件后才计入场地轨迹。'
    yield (('开场叠化范围为 '+str(dissolve)+'。' if dissolve else opening)+profile['clock_review'])
    if profile.get('clock_evidence'):
        yield md_table(['切入帧','采集间隔','复核依据'],[
            (frame(name,e['frame']),e['reviewed_gap'],e['note']) for e in profile['clock_evidence']])
    trials = []
    for cut in bycut.values():
        sil = cut.get('silhouette') or {}
        shape = sil.get('shape')
        if not shape:
            continue
        gaps = shape['trial_gap_samples']
        chosen = cut['configured_gap_samples']
        if chosen not in gaps:
            continue
        j = gaps.index(chosen)
        trials.append((frame(name,cut['cut'][1]),chosen,sil['best_gap_samples'],shape['best_gap_samples'],
                       num(1000*shape['common_bias_m'][j],1),num(1000*shape['residual_m'][j],1)))
    if trials:
        yield md_table(['切入帧','设定','轮廓候选','相对位置候选','共同偏移 mm','去偏差后 mm'],trials)
        yield ('轮廓候选取两条极平面边界的外推误差之和最小处。相对位置候选再纳入关节，'
               '按各点差值中位数扣除画面共同偏移，各点绝对残差截在 50 毫米，'
               '最后加回共同偏移绝对值的 13%。末两列按设定间隔计算。'
               '整体平移和慢动作幅度下时间差难辨，边缘遮挡也会影响候选，未据单个极小值改时钟。')
    for v in views.values():
        if v.get('max_floor_gap_frames',0)>6:
            yield (f"**移动镜头局部空缺**　从第 {v['first']} 帧开始的 {v['id']} 镜头中，"
                   f"相邻冰面观测最长间隔为 {v['max_floor_gap_frames']} 个原片帧。"
                   "反光区域缺少稳定冰面纹理，主要靠背景光流和前后控制约束延续。留出点残差不能代表该空缺内的精度。")
    yield '　·　'.join([link(name,'机位与外观','program.json'),
        link(name,'标定残差','results/validation/camera_test.json'),link(name,'切口时序','results/validation/sync_audit.json'),
        link(name,'偏移敏感性','results/validation/timing_sensitivity.json')])


def footwear(p,d):
    s = p.name
    blade = local(p/'results/validation/blade_transfer.json',d['clip_sha256'])
    item = local(p/'results/validation/program_review.json',d['clip_sha256'])
    a = item['appearance']
    chosen = blade['selected']
    m = blade['models'][chosen][-1]
    yield '#### 外观与鞋刀观测'
    yield (f"白鞋检测{'开启' if a['white_boots'] else '关闭'}，深色头发检测{'开启' if a['dark_hair'] else '关闭'}。"
           f"使用 `{chosen}` 集成。按时间留出的 {blade['test_crops']} 个裁片中有 {m['test_usable']} 个能辨认刀尾和刀齿。"
           f"在这些可辨裁片上，最终三维解与人工标注的有序端点投影差为 {pair(blade['test_projection']['endpoint_px'])} px。")
    records = []
    for group in sorted(blade['models'],key=lambda k:k!='frozen'):
        for head in blade['models'][group]:
            label = '集成' if head['model']=='ensemble' else head['model']
            records.append((group+' · '+label,num(head['confidence']['median'],3),num(100*head['one_confident'],1),
                            f"{head['test_confident']}/{head['test_usable']}",pair(head['test']['endpoint_px']),
                            pair(head['reprojection']['endpoint_px']),
                            f"{head['unresolved_high']}/{head['test_unresolved']}"))
    yield md_table(['模型','置信中位数','覆盖 %','可辨中高置信','留出端点 px','与解的投影差 px','不可辨中高置信'],records)
    if chosen!='frozen' and d.get('source_broadcast') is None:
        meta = load(venue_dir(load(p/'meta.json')['venue_id'])/'weights'/(chosen+'.json'))
        yield (f"包鞋袜遮住鞋帮。冻结模型覆盖偏低，使用基线 {meta['baseline_training']} 个训练裁片和本片 "
               f"{meta['reviewed_training']} 个训练裁片等量分批，微调三个刀端模型各 {meta['epochs']} 轮。"
               "测试窗不参与梯度更新和轮次选择。高置信度出现在不可辨样本时仍有误检风险。")
    if t:=item.get('instep'):
        spec = load(venue_dir(load(p/'meta.json')['venue_id'])/'weights'/(t['profile']+'.json'))
        yield (f"禁用白鞋分割后，最初依赖鞋身和踝两份观测的用刃筛选为零。补标鞋身中心，使用 {spec['training_records']} 个训练裁片和"
               f" {t['test_count']} 个留出裁片。可辨 {t['test_usable']} 个，直接标注与鞋身预测的偏差为 {pair(t['error_px'])} px。"
               f"仅取原检测框中心时为 {pair(t['raw_crop_centre_error_px'])} px。"
               f"保留原筛选门槛后得到 {d['metrics_summary']['screened']['edge_screen']} 个单脚样本。"
               "鞋身热图不补写任何刀端坐标。它与踝、刀端仍共享原片和候选框。")
    yield link(s,'完整检测与分机位数据','results/validation/blade_transfer.json')+'　·　'+link(s,'标注协议','annotations/blade_protocol.json')


def movements(p,review,visual):
    s = p.name
    results = p/'results'
    events = load(results/'events.json')
    yield '#### 动作与运动学'
    captions = [link(s,v['tag'],f"replay/index.html?f={v['frame']}") for v in events['source_graphics']]
    yield '转播技术栏按出现次序记录为 '+' → '.join(captions)+'。'
    flights = {(item['code'],item['off']):item for item in review['flights']}
    rows = []
    for item in events['flights']:
        a,b = item['start_frame'],item['end_frame']
        ann = flights[item['code'],a]
        if b!=ann['on'] or not item['timing_reviewed']:
            raise ValueError('Flight timing differs from review')
        feet = ann['off_side']+' → '+ann['on_side']
        marks = ' / '.join(frame(s,n) for n in [a,item['focus_frame'],b])
        rows.append((item['code']+' '+item['label'],marks,feet,num(item['duration_s']),
                     '–'.join(num(v) for v in item['elapsed_bracket_s']),
                     num(item['rise_above_chord_m']*100,1),num(item['air_horizontal_m']),
                     num(item['rotation_turns']),num(item['entry_speed_mps'])+' / '+num(item['exit_speed_mps'])))
    yield md_table(['动作','起 / 高 / 落 f','脚','时长 s','边界范围 s','升高 cm','水平 m','空中转数','进 / 出 m/s'],rows)
    support = {v['code']:' → '.join(k[2] for k in v['support']) for v in review['spins']}
    checks = {v['code']:v for v in visual['diagnostics']['spin_projection']['spins']}
    rows = []
    for item in events['spins']:
        code = item['code']
        ref = checks[code]
        raw = ref['windows']
        sensitivity = sorted(v['height_sensitivity_m'] for v in raw)
        middle = len(raw)//2
        sens = .5*(sensitivity[middle]+sensitivity[~middle]) if raw else None
        rows.append((code,frame(s,item['start_frame'])+'–'+frame(s,item['end_frame']),support[code],
                     '逆时针' if item['direction']=='CCW' else '顺时针',num(item['duration_s']),
                     num(item['turns']),num(item['peak_rpm'],1),num(item['axis_end_to_end_m']),
                     len(raw),pair(ref.get('gap_m')),num(sens)))
    yield md_table(['旋转','首末 f','脚','方向','时长 s','转数','峰值 rpm','首尾位移 m',
                    '对照窗','刀位差 m','高度敏感度 m'],rows)
    for key,caption in [('jump_direction','腾空方向复算'),('spin_direction','旋转方向复算')]:
        if not (direction:=visual['diagnostics'].get(key)):continue
        yield md_table([caption,'平面拟合转数','按旋转方向的最低转速 周/秒','对应采集时刻','反转提示'],[
            (r['code'],num(r['turns']),num(r['minimum_directed_rps']),r['start_capture'],
             '复核' if r['reverse'] else '无') for r in direction])
    if visual['diagnostics'].get('spin_direction'):
        yield ('将头和肩髋五点投到冰面，去平移后逐帧拟合平面转角，另查约 160 毫秒内的最低转速。短于该时长的跳跃取整个腾空段。'
               '低于 −0.2 周/秒提示回看。变姿会使这个估计与躯干朝向累计转数不同。')
    for flight in events['flights']:
        if block:=flight.get('aerial_cycle'):
            yield (f"{flight['code']} 的第 {'、'.join(map(str,block['frames']))} 帧，肩髋横向投影同向翻转再复原。"
                   f"这段三维初始估计短暂反向，累计 {num(block['raw_turns'])} 圈，"
                   f"按连续图像解缠后给求解器的转动参考为 {num(block['unwrapped_turns'])} 圈。")
    for spin in events['spins']:
        for trace in spin.get('head_passes',[]):
            ids=trace['frames']
            yield (f"{spin['code']} 第 {ids[0]}–{ids[-1]} 帧对照头部相对髋部的 {len(ids)-1} 次绕转。"
                   f"自动相位 {num(trace['automatic_turns'])} 圈，结合摇摄修正的参考相位 {num(trace['observed_turns'])} 圈。")
        for block in spin.get('yaw_bridges',[]):
            a,b = block['anchors']
            yield (f"{spin['code']} 在第 {frame(s,block['start_frame'])}–{frame(s,block['end_frame'])} 帧"
                   f"肩髋横轴趋近竖直，归一化水平投影最短仅 {num(block['min_horizontal_axis'],3)}。"
                   f"比较两侧可靠的第 {a} 和 {b} 帧，横轴原始解缠为 {num(block['raw_turns'])} 圈，"
                   f"复核转动时钟为 {num(block['clock_turns'])} 圈。保留两个端点的方位，"
                   f"在随时钟旋转的坐标系内插值后为 {num(block['reported_turns'])} 圈。"
                   "该段用标志位 32768 标出，避免将瞬时朝向和转速当作直接观测。三维点不随此处理改变。")
    st = events['steps']['sequence']
    yield (f"{st['code']} 分析窗口从 {frame(s,st['start_frame'])} 至 {frame(s,st['end_frame'])} 帧，"
           f"历时 {num(st['duration_s'])} 秒，水平路径 {num(st['horizontal_path_m'])} 米，"
           f"峰值 {num(st['peak_speed_mps'])} 米/秒。检测到 {st['candidates']} 个足下动作候选。"
           f"全片筛出 {len(events['glides'])} 段滑行。")
    yield '　·　'.join([link(s,'跳跃数据','results/jumps.csv'),link(s,'旋转分相','results/spin_phases.csv'),
                           link(s,'步法','results/steps.csv'),link(s,'弧线','results/arcs.html'),
                           link(s,'可用性筛选','results/research_selection.csv')])


def inspection(p,d,review,visual,notes):
    s = p.name
    diag = visual['diagnostics']
    views = diag['views']
    yield '#### 视觉复核、修正与局限'
    yield (f"逐张检查了 {link(s,str(notes['sheets'])+' 张对照图','results/validation/visual/index.html')}，"
           f"共 {notes['checked']} 个位置，去重 {visual['distinct_frames']} 帧。"
           f"明确复核支撑中，刀底离冰高于 14 毫米的有 {views['reviewed_support_over_14mm']} 个采样。"
           f"原始记录见{link(s,'片级标注','annotations/review.json')}及{link(s,'末轮复核','logs/visual_review.json')}。")
    yield '\n'.join('- '+t for t in dict.fromkeys(review['review_notes']+notes['notes']))
    if (p/'logs/revisions.json').is_file():
        from .independent import revisions
        yield from revisions(p,visual)
    if (floor:=views.get('floor')):
        labels = dict(hand='手部关节',boot='鞋面截面',toe_heel='鞋头与后跟标记',steel='刀底')
        yield md_table(['冰面检查','最低点 mm','原片帧','低于 −5 mm','低于 −10 mm'],[
            (labels[key],num(z['minimum_mm'],2),frame(s,z['frame']),z['below_5mm'],z['below_10mm'])
            for key,z in floor.items()])
        yield ('按有场地标定的实拍时刻计，两侧中取低值。鞋面按鞋底上方六个椭圆截面估算，'
               '未含柔性鞋筒。负值提示局部穿透，单帧不足以推断受力。')
    if (probes:=views.get('separation')):
        labels = dict(shin='双小腿',thigh='双大腿',forearm='双前臂',rail='双刀')
        yield md_table(['最小间距','中心线 mm','原片帧','回看阈值 mm','低于阈值'],[
            (labels[key],num(z['minimum_mm'],2),frame(s,z['frame']),num(z['threshold_mm'],0),z['below'])
            for key,z in probes.items()])
        yield ('表中用关节间连线和刀尾至刀齿连线计算三维最短距离，包含端点和两线段内部。'
               '阈值只供排查交叉遮挡。未实测肢体厚度、衣料和刀刃宽度，不能由此保证网格处处无相交。')
    grips = diag['grips']
    if grips and diag.get('lifts') is not None:
        yield md_table(['抓刀时段 f','手腕 → 目标','掌心至刀轨 m','手腕至刀轨 m','掌心最远帧','采样数'],
              [(frame(s,g['range'][0])+'–'+str(g['range'][1]),g['hand']+' → '+g['boot'],
                pair(g['palm_to_rail_m']),pair(g['wrist_to_rail_m']),
                frame(s,g['peak_gap_frame']) if g['peak_gap_frame'] is not None else '—',
                g['palm_to_rail_m']['n']) for g in grips])
    elif grips:
        yield md_table(['抓刀时段 f','手腕 → 目标','掌心至刀轨 m','采样数'],
              [(frame(s,g['range'][0])+'–'+str(g['range'][1]),g['hand']+' → '+g['boot'],
                pair(g['palm_to_rail_m']),g['palm_to_rail_m']['n']) for g in grips])
    if grips and all(g.get('finger_to_rail_m',{}).get('n') for g in grips):
        yield md_table(['起帧','手 → 刀','最近指骨至刀轨 mm','超过 25 mm 帧数','最大 mm','对应帧'],[
            (frame(s,g['range'][0]),g['hand'][0]+' → '+g['boot'][0],
             ' / '.join(num(1000*g['finger_to_rail_m'][field],1) for field in ['median','p90']),
             g['above_25mm'],num(g.get('maximum_finger_gap_mm'),1),frame(s,g['peak_finger_gap_frame'])) for g in grips])
        yield ('掌部取中指掌指关节，指骨取五指各节中心线，刀轨取刀尾到刀齿的有限线段。'
               '逐帧计算最近线段间距，25 毫米仅作回看提示，未扣除手套和刀身厚度。')
    if diag.get('lifts'):
        yield md_table(['提刀时段 f','侧别','刀身高于双耳 m','高于双耳 %','踝高于同侧髋 m'],[
            (frame(s,g['range'][0])+'–'+str(g['range'][1]),g['leg'],pair(g['rail_minus_ears_m']),
             num(g['fraction_above']*100,1),pair(g['ankle_minus_hip_m'])) for g in diag['lifts']])
        yield ('高度差按刀身中点减双耳中点计算。后仰、俯身和头部转动会影响这个参照，'
               '不能据此判断是否达到动作定级标准。')
    yield ('支撑和抓刀参与了拟合。上表描述几何关系，手指是否抓紧和实际承重均无力学测量。'
           '图集中的关节配色与右侧视图用于查看交叉遮挡。侧视图由同一份解计算。')


def program_section(p,d):
    s = p.name
    digest = d['clip_sha256']
    profile = local(p/'program.json',digest)
    review = local(p/'annotations/review.json',digest)
    manifest = p/'results/validation/visual/manifest.json'
    visual = local(manifest,digest)
    notes = local(p/'logs/visual_review.json',digest)
    if (notes['manifest_sha256']!=sha(manifest) or notes['checked']!=visual['positions']
            or visual['pose_sha256']!=sha(p/'results/pose.npz')
            or visual['review_sha256']!=sha(p/'annotations/review.json')):
        raise ValueError('Outdated visual review in '+s)
    yield f"### {d['skater_name']}"
    yield '　·　'.join([link(s,'交互回放','replay/index.html'),link(s,'图文分析','results/analysis.html'),
        link(s,'动作清单','results/events.json'),link(s,'姿态数组','results/pose.npz'),link(s,'字段说明','results/schema.json'),
        link(s,'GLB','results/motion.glb'),link(s,'TRC','results/motion.trc'),link(s,'C3D','results/motion.c3d')])
    yield from cameras(p,profile,d,visual)
    yield from footwear(p,d)
    yield from movements(p,review,visual)
    yield from inspection(p,d,review,visual,notes)


def motion_windows(base,group):
    """Report the actual exchanged poses, independently of the browser checks."""
    rows, shape, notes, views, pairs, adjacent, motion = [], [], [], [], [], [], []
    bridges, handovers, limits = [], [], []
    for item in group['programs']:
        s, name = item['slug'], item['skater_name']
        p = base/s
        window = load(p/'results/summary.json').get('display_window')
        if not window:
            continue
        check = local(p/'logs/verification.json', item['clip_sha256'])
        if not all(check[k]['passed'] for k in ('display','axial','proportions','geometry')):
            raise ValueError('Incomplete motion review for '+s)
        cut = load(p/'meta.json')['cut_review']
        if not window['clip_sha256']==cut['sha256']==item['clip_sha256']:
            raise ValueError('Stale edit marks for '+s)
        a,b = window['clip_frames']
        seconds = [sum(r['display_s'] for r in window['continuations'] if r['kind']==kind)
                   for kind in ('opening','interior','ending')]
        rows.append((link(s,name,'results/summary.json'),num(cut['first_motion_source_s'],3),
                     num(cut['finish_source_s'],3),frame(s,a)+' – '+frame(s,b),
                     ' – '.join(map(str,window['source_frames'])),
                     ' – '.join(map(str,window['u'])),*map(num,seconds)))
        if cut.get('note'):
            notes.append(f"- **{name}**　{cut['note']}")
        for span in check['display']['regions']:
            pose = span['playback']
            kind = dict(opening='开场',interior='镜间',ending='收尾')[span['kind']]
            bridges.append((link(s,name,'logs/verification.json'), kind, ' – '.join(map(str,span['u'])),
                            ' / '.join(num(v,3) for v in span['boundary_velocity_error_mps']),
                            ' / '.join(num(v*1000,1) for v in pose['boundary_max_marker_step_m']),
                            ' – '.join(num(v*100,1) for v in pose['hip_range_m']),
                            num(pose['maximum_turn_deg'],1), num(pose['link_range_excess_m']*1000,3)))
        record = p/'logs/grip_review.json'
        if record.is_file():
            review = load(record)
            if (review['clip_sha256'] != item['clip_sha256']
                    or review['review_sha256'] != sha(p/'annotations/review.json')):
                raise ValueError('Stale handover review in '+s)
            handovers.append('- '+link(s,name,'logs/grip_review.json')+'　'+' '.join(review['observations']))
        q, t, g = (check[k] for k in ('proportions','axial','geometry'))
        win = t.get('limiting_window')
        if win:
            a, b = win['source_frames']
            steep = t['projected_only']
            limits.append((name, '左' if win['side']=='L' else '右', frame(s,a)+' – '+frame(s,b),
                           num(100*win['ankle_m']), num(win['spatial_deg'],1), num(win['horizontal_deg'],1),
                           ' / '.join(num(v,1) for v in win['pitch_deg']),
                           ' / '.join('是' if v else '否' for v in win['loaded']),
                           steep['windows'], num(steep['maximum_spatial_deg'],1)))
        if 'motion' in t:
            m = t['motion']
            regions = check['display']['regions']
            peak = max((z['maximum_acceleration_mps2'] for z in regions), default=None)
            motion.append((name,num(m['neck_lateral_p98_mm']),num(m['axial_rate_p98_dps'],1),
                           m['glide_samples'],num(m['glide_median_deg']),num(m['glide_p90_deg']),num(peak)))
        for cam,stats in q.get('views',{}).items():
            views.append((name,cam,stats['n'],num(100*stats['ray_ear_p90_m']),num(100*stats['fit_ear_p90_m'])))
        for record in q.get('simultaneous',[]):
            err = [100*abs(e) for e in record['height_delta_m']]
            pairs.append((name,record['u'],' / '.join(record['cameras']),len(err),num(median(err)),num(max(err))))
        for record in q.get('adjacent', []):
            err = [100*abs(e) for e in record['height_delta_m']]
            adjacent.append((name,' – '.join(map(str,record['u'])),' / '.join(record['cameras']),
                             len(err),num(median(err)),num(max(err))))
        shape.append((link(s,name,'logs/verification.json'),q['upright_frames'],
                      num(q['upright_barefoot_proxy_cm']),num(q['trunk_stretch_p90_cm']),
                      num(q['trunk_stretch_max_cm']),num(q['neck_p98_p2_cm']),
                      t['tested_windows'],num(t['maximum_turn_deg'],1),
                      t['back_samples'],t['anomalous_turns'],len(t['spread_breaks']),g['below'],g['unresolved']))
    if not rows:
        return
    yield '## 展示区间与特写续接'
    yield ('展示起点取首动前一秒，终点取收势后一秒，按已有切片截断。时间取原转播时钟。'
           '下表帧号和采集序号均从零开始，含首尾。续接时长只数展示区间内的采样。')
    yield md_table(['节目','首动 s','收势 s','片内帧','源帧','采集 u','开场 s','镜间 s','收尾 s'],rows)
    if notes:
        yield '\n'.join(notes)
    yield ('特写保留局部姿态，以相邻已标定时刻的位置和速度为边界。开场从静止起步，'
           '收尾按惯性滑停，镜间使用三次 Hermite 插值。无标定时刻的世界位置和被裁切肢体均为演示估计。')
    if bridges:
        yield '### 特写边界检查'
        yield ('逐段检查完整特写和紧邻实测锚点。切口两列按时间顺序列出水平速度差及身体、手、刀弧标记的最大单步位移。'
               '后者包含滑行平移。骨长越界指各段超出锚点长度范围的最大值。下表独立于实测统计。')
        yield md_table(['节目','位置','完整采集段 u','切口速度差 m/s','切口位移 mm','髋高 cm',
                        '短窗峰值 °','骨长越界 mm'],bridges)
    if handovers:
        yield '### 抓刀换手复核'
        yield '\n'.join(handovers)
    yield '### 比例、刀向与间距复核'
    yield md_table(['节目','直立样本','身高估计 cm','躯干拉伸 P90 cm','最大拉伸 cm','颈长跨度 cm','短窗数','短窗峰值 °',
                    '背向样本','异常急转','外展往返反向','间距违规','未决区间'],shape)
    yield ('平刀直立样本按躯干倾角小于 12°、至少一脚间隙小于 5 毫米、俯仰角小于 10°、'
           '侧倾角小于 18°、屈膝小于 18°筛选。身高取耳中点加颅顶偏移 0.120s、扣除鞋刀增高 0.065s 后的第 90 百分位，'
           '其中 s 表示体型比例，距离单位为米。躯干拉伸为肩髋中点距离减去模板长度 0.419s。'
           '颈长跨度取第 98 与第 2 百分位之差。两项分别按直立最大拉伸和实测颈长跨度不超过 1.5 厘米验收。'
           '外展往返反向单列检查双脚分开持续滑行、两刀前后方向相反时，单脚中途反向又转回的情况。'
           '逐脚检验不超过 0.28 秒的连续实测窗口，'
           '踝相对骨盆移动不足 0.38 米时，刀向相对骨盆变化达到 110° 即计为异常。'
           '全程复核空间夹角。两端俯仰绝对值均不超过 36.87° 或两端都接冰时还复核水平夹角。'
           '背向指小腿轴向扭转绝对值大于 125°。间距检查覆盖动画续接和相邻时刻之间的线段。')
    if limits:
        yield '### 逐套最大转角所在窗口'
        yield ('打开片内帧链接可定位短窗两端。俯仰和接冰状态按先后顺序列出。'
               '最后两列统计整套中仅水平投影达到门槛、至少一端陡倾且并非两端均接冰的窗口，'
               '这些窗口仍接受三维转角与踝扭转检查。')
        yield md_table(['节目','脚别','片内帧','踝位移 cm','空间角 °','水平角 °','俯仰 °','接冰',
                        '仅投影越限窗口数','对应最大空间角 °'],limits)
    if motion:
        yield '### 实测动作与续接平滑度'
        yield ('颈部侧偏取肩部坐标中耳中点相对双肩中点的横向位移，计算它与前后各 40 毫秒两值平均数的差。'
               '扭转速率沿小腿轴计算。滑行样本要求前后各 40 毫秒都有实测接冰，滑速大于 1.2 米/秒，'
               '避开旋转、跳跃、点冰和急刹。刀线偏角取钢刃与水平速度之间的锐角，前滑与倒滑同等计算。'
               '末列单列非实测续接的质心水平加速度峰值，供回放检查。')
        yield md_table(['节目','侧偏绝对值 P98 mm','扭转速率 P98 °/s','滑行脚次','刀线偏角中位 °',
                        '刀线偏角 P90 °','续接峰值 m/s²'],motion)
    if views:
        yield '### 分机位射线复核'
        yield ('直立时按拟合的耳中点平面位置取深度，用两耳的二维观测重算高度。'
               '各机位的动作和采样数不同。耳高不包含颅顶或鞋刀修正。')
        yield md_table(['节目','机位','样本','射线耳高 P90 cm','拟合耳高 P90 cm'],views)
    if pairs:
        yield ('双机位在相同采集时刻的射线交会不使用拟合深度。前 17 个标记中，'
               '两侧权重均大于 0.64、单位视线叉积的竖直分量绝对值大于 0.4 且平面交点在两台相机前方时才统计。'
               '下表为两路在该点的高度差绝对值。')
        yield md_table(['节目','采集 u','机位对','点对','中位 cm','最大 cm'],pairs)
    if adjacent:
        yield '### 相邻曝光的固定机位切镜'
        yield ('切镜两侧各取三次连续实测，将各自的单位视线线性外推半帧到切口，再在水平面交会。'
               '同一标记在六次曝光中均须权重大于 0.64，两条单位视线叉积竖直分量绝对值须大于 0.4，'
               '交点须在两个镜头前。下表统计高度差的绝对值。此项独立于人体深度，仍受快速动作和切镜时序影响。')
        yield md_table(['节目','相邻 u','机位对','点对','中位 cm','最大 cm'],adjacent)


def validation(base,group):
    yield from motion_windows(base,group)
    yield '## 数据与画面自检'
    yield ('数据集按原项目的 `tests.dataset --require-c3d` 和 `tests.scene` 双重检查，'
           '另逐个核对浮点字段、CSV 列数和非有限值。有效区的所有运动量均须有限。'
           '用 `camera_ok` 选实测视图，`capture_ok` 与 `camera_count > 0` 均表示有标定观测的时刻。'
           '运动统计按连续实测段计算。动画和 TRC、C3D、GLB 保留特写姿态，'
           '`capture_flags` 按位与 65536 标出特写续接，与 8192 标出无图时刻。')
    rows,spot,retested,exchange,footwear = [],[],[],[],[]
    replay_errors = {'m':[],'px':[]}
    pts = []
    for d in group['programs']:
        s = d['slug']
        p = base/s
        v = local(p/'logs/verification.json',d['clip_sha256'])
        g = local(p/'results/validation/invariants.json',d['clip_sha256'])
        f = v['finite']
        decode = v['replay']
        if 'display_window' in d['metrics_summary']:
            lo,hi = d['metrics_summary']['display_window']['u']
            glb = g['glb']
            from .integrity import check_footwear
            check_footwear(v,glb)
            boots = glb['footwear']
            replay = decode['footwear']
            footwear.append((link(s,d['skater_name'],'logs/verification.json'),
                sum(r['vertices'] for r in boots.values()),g['trc_samples'],
                num(1.e3*min(r['minimum_m'] for r in boots.values()),6),
                sum(r['sweep']['additional_probes'] for r in boots.values()),
                num(1.e3*min(r['sweep']['minimum_probe_m'] for r in boots.values()),6),
                replay['views'],num(1.e3*replay['minimum_m'],6)))
            if (hi-lo+1!=g['trc_samples'] or glb['visible']!=g['trc_samples']
                    or glb['hidden'] or glb['markers']!=g['marker_count']):
                raise ValueError('Incomplete exchange window for '+s)
            exchange.append((link(s,d['skater_name'],'results/validation/invariants.json'),
                g['trc_samples'],glb['hidden'],g['marker_count'],num(1.e6*glb['max_marker_component_m'],3),
                num(1.e6*g['trc_npz_max_difference_m'],3),num(1.e6*g['trc_c3d_max_difference_m'],3),
                g['timing']['checked_turn_intervals'],num(1.e6*g['timing']['max_turn_difference'],3)))
        if not decode['passed'] or decode['replay_sha256']!=sha(p/'replay/data.js'):
            raise ValueError('Outdated viewer export in '+s)
        for block in decode['fields'].values():
            replay_errors[block['unit']].append(block['max_component_difference'])
        pts.append(decode['max_pts_difference_s'])
        if (not d['checks']['dataset_c3d_and_scene'] or not g['ok'] or not f['passed']
                or f['invalid_in_valid'] or f['infinite']):
            raise ValueError('Data audit failed '+s)
        rows.append((link(s,d['skater_name'],'logs/verification.json'),'通过','通过',
                f"{f['checked_scalars']:,}",len(f['table_rows']),g['invalid_metric_instants'],len(g['missing_instants']),
                num(-f['rink_boundary_m']['centre_signed_max'],3),num(-f['rink_boundary_m']['rail_signed_max'],3),
                num(1e6*g['trc_c3d_max_difference_m'],3)))
        test = load(p/'results/validation/spot_report.json')
        a = test['all']
        c = load(p/'results/validation/contact_checks.json')
        if (subset:=c.get('without_later_cues')):
            retested.append((link(s,d['skater_name'],'results/validation/contact_checks.json'),
                             len(c['later_review']),subset['inspected'],subset['distinct_foot'],
                             f"{subset['unique_support']}/{subset['associated']}",
                             f"{subset['anatomical_agreement']}/{subset['anatomical_checks']}"))
        spot.append((link(s,d['skater_name'],'results/validation/spot_report.json'),a['frames'],test['visible_marks'],
                     pair(a['error_px']),num(a['pck_05']*100,1),num(a['pck_10']*100,1),c['inspected'],
                     c['distinct_foot'],link(s,f"{c['unique_support']}/{c['associated']}",'results/validation/contact_checks.json'),
                     f"{c['anatomical_agreement']}/{c['anatomical_checks']}"))
    yield md_table(['验证记录','数据集','场景','有效浮点值','CSV','无标定时刻','无图时刻',
                    '中心离界最小 m','刀端离界最小 m','TRC / C3D 最大差 µm'],rows)
    yield ('特写段没有场地测量。无图时刻可能出现在切镜或镜内长间隔，'
           '运动模型在此延续，观测量仍缺失。距界按包含圆角的冰场边缘计算，正数为场内。')
    if exchange:
        yield md_table(['回读记录','展示采样','GLB 隐藏','标记数','GLB / TRC µm','TRC / NPZ µm',
                        'TRC / C3D µm','转动区间','转数差 × 10⁶'],exchange)
        yield ('按标记名称核对展示窗的每一行，表中列出坐标分量最大差与角度积分的最大周数差。'
               '这些差值反映文件精度。特写和缺失曝光均保留姿态，实测掩码另见 `markers.json`。')
        yield md_table(['鞋靴复核','双靴网格顶点','GLB 时刻','顶点最低 mm','帧间追加采样','含帧间最低 mm','回放视图','支撑下界 mm'],footwear)
        yield ('GLB 逐时刻检查鞋壳、钢刃和靴筒的实际顶点，以及双刀各五个接触点。'
               '另按文件中的旋转、位移与切线，在每个采样间隔用曲率上界和二分法复核所有顶点。'
               '按回放数组另行核对刚性鞋壳的支撑凸包和靴筒的高度下界。允许 0.01 毫米的浮点误差。')
    yield ('解码各套回放的 `data.js` 后，逐项比对 `pose.npz` 中的时间、索引、有效标记和质量标志。'
           f"时间差最大 {num(max(pts)*1e6,3)} 微秒。对有标定画面的身体、手部和冰刀点，"
           f"三维坐标分量差最大 {num(max(replay_errors['m'])*1e3,3)} 毫米，"
           f"投影分量差最大 {num(max(replay_errors['px']),4)} 像素。"
           "身体与双手按 1 毫米取整，投影按 1/8 像素取整，刀弧和鞋靴方向保留 32 位浮点数。"
           "这些差值衡量导出量化的影响，与测量误差分开。")
    yield md_table(['抽检记录','姿态帧','可见点','点误差 px','PCK 5%','PCK 10%','支撑帧','可分高低',
                    '唯一支撑 / 已匹配','左右相符 / 已标'],spot)
    yield ('原图分层抽取跳跃、旋转和不同机位，人工标记头部中心及可见的双肩、肘、腕、膝、踝。'
           '成对关节按投影最近匹配，PCK 指误差不超过检测框长边相应比例的点数百分比。'
           '另取滑行帧，记录鞋高低和可辨时的左右。较低鞋横坐标在裁片宽 8% 内且比另一鞋至少近 4 个百分点才匹配。'
           '仅比较其中是否判为唯一支撑。侧别是主观读图，低机位透视下双脚同在冰面也可能有高低差。'
           '这些检查坐标未传给优化器。抽检也用于发现问题，回看后作过局部修订，故列出的是最终复测值。')
    if retested:
        yield ('上表保留抽样原集，包括误判和分歧。下表另把后来加入的姿态或支撑约束直接覆盖的帧扣除重算。'
               '邻近帧仍可能受平滑影响。未列出的节目没有直接重合。')
        yield md_table(['固定抽查子集','后续覆盖','余下帧','可分高低','唯一支撑 / 已匹配','左右相符 / 已标'],retested)
    yield ('视觉图集以原片、画面投影、侧面骨架为一组，覆盖跳跃起落和最高点、旋转分相、手脚关系、'
           '切镜、低姿、双脚滑行、单脚滑行及异常候选。每页有对应原帧和文件摘要。'
           '额外比较去除躯干朝向后的关节位移和图像左右顺序，快速转体时的真实交叉也可能触发提示。')


def browser_tests(base,group):
    from .illustration import assets
    from .present import proof
    yield '## 双浏览器离线验收'
    rows = []
    relocated = []
    renders = []
    n = 0
    audio_checks = 0
    for d in group['programs']:
        s = d['slug']
        p = base/s
        count = d['metrics_summary']['source_frames']
        n += count
        files = assets(p)
        rt = local(p/'logs/view_sync.json',d['clip_sha256'])
        if rt['mismatches']:
            raise ValueError('Live callback mismatch '+s)
        for browser in ('chrome','msedge'):
            seek = load(p/f'logs/browser_{browser}.json')
            path = f'logs/journey_{browser}.json'
            check = local(p/path,d['clip_sha256'])
            live = check.get('playback',{})
            if live.get('mismatches')!=0:
                raise ValueError('Missing or inconsistent playback callback at '+s)
            audio_checks += int((live.get('audio_decoded_bytes') or 0)>0)
            if (not check['passed'] or check['remote_requests'] or check['failed_resources'] or check['js_errors']
                or check['replay_sha256']!=sha(p/'replay/data.js') or check['analysis_sha256']!=sha(p/'results/analysis.html')
                or check['checked_index_count']!=count or d['checks']['exact_seek_frames'].get(browser)!=count):
                raise ValueError('Offline test missing or stale in '+s)
            title = 'Chrome' if browser=='chrome' else 'Edge'
            showing = f'logs/present_{browser}.json'
            run = local(p/showing,d['clip_sha256'])
            proof(run,d['clip_sha256'],files,count,browser)
            mesh = check['mesh_projections']
            if (check.get('viewer_files')!=files or not mesh or
                    any(t['webgl_error'] or not t['joints_near_mesh'] for t in mesh)):
                raise ValueError('Recheck the WebGL overlay for '+s)
            hit = sum(t['joints_near_mesh'] for t in mesh)
            marked = sum(t['projected_joints'] for t in mesh)
            renders.append((link(s,d['skater_name'],showing),title,run['first_pass'],
                            len(run['seek_rechecks']),run['checked'],run['mismatches'],
                            num(1e6*run['max_pts_error_s'],2),len(mesh),f'{hit}/{marked}'))
            extra = f'logs/relocated_{browser}.json'
            if (p/extra).is_file():
                other = local(p/extra,d['clip_sha256'])
                if (not other.get('relocated_without_work') or not other['passed']
                    or other['remote_requests'] or other['failed_resources'] or other['js_errors']
                    or other['replay_sha256']!=check['replay_sha256'] or other['analysis_sha256']!=check['analysis_sha256']
                    or other['checked_index_count']!=count or other['playback']['mismatches']):
                    raise ValueError('Invalid relocation evidence in '+s)
                relocated.append(link(s,d['skater_name']+' '+title,extra))
            rows.append((link(s,d['skater_name'],path),title,
                    link(s,f"{seek['exact_pts']}/{count}",f'logs/browser_{browser}.json'),
                    check['presented'],num(1e6*check['max_pts_error_s'],2),check['report_sections'],
                    f"{check['failed_resources']} / {check['js_errors']} / {check['remote_requests']}",
                    link(s,f"{rt['callback_count']} / {rt['skips']} / {rt['mismatches']}",'logs/view_sync.json')
                    if browser=='chrome' else '—'))
    yield (f"逐帧定位覆盖 **{n:,}** 个原片帧，每个浏览器各一遍。核对请求帧、解码 PTS、已呈现帧和叠加索引，"
           "PTS 容差为 110 微秒。另从全库进入小项总览，逐个打开回放和图文分析，检查切镜及动作边界、"
           "深链、弧线、图集、排序、搜索和跳跃对照，阻止远程请求。展开播放器的分析数据菜单，检验运行时生成的文件链接。"
           "目录宽度测试为 360、390、768、1024 和 1440 像素。")
    yield md_table(['导航记录','浏览器','逐帧定位','导航抽帧','导航 PTS 最大差 µs','分析节数',
                    '失败 / JS / 外网','实时回调 / 跳帧 / 错配'],rows)
    yield ('Chrome 另以多种视角及速度实时播放片段。跳帧指相邻视频回调之间未呈现的帧，受机器负载影响。'
           '错配比较实际呈现的画面和 3D 运动时刻。离线定位测试不保证任意设备的实时渲染速率。')
    yield (f"两种浏览器各在每套最长腾空跳跃的起落前后连续播放一段，"
           f"共 {len(rows)} 次，实际呈现帧与对应采集时刻错配 0 次。"
           f"其中 {audio_checks} 次读到原生音轨解码字节计数。"
           "音画时间关系以原转播及切片的逐包 PTS 对照为准，未测量实体设备的扬声器延迟。")
    yield '### 原片与三维模型并排播放'
    yield ('另以 1440 × 900 像素窗口从首帧按原速连续播放完整切片，保留跟随视角和三维人物。'
           '首遍包含定位到第 0 帧及其后的原生视频回调。浏览器未回调的帧按各自 PTS 单独定位补查。'
           '逐帧比较已显示原片、采集索引、模型当前姿态，以及 25 个身体点、42 个手部点和 10 个冰刀点。'
           '特写续接段检查三维人物和双腿是否继续显示。')
    yield md_table(['并排记录','浏览器','首遍帧','补查帧','合计','错配','最大差 µs','叠加抽帧','关节命中 / 可见'],
                   renders)
    yield ('叠加抽帧取计周跳的最高点、旋转代表帧和方位衔接段的中点。'
           '读取 WebGL 透明层的实际像素，按原画幅和视口换算双肩、肘、腕、髋、膝、踝的投影，'
           '检查投影附近 5 × 5 像素是否包含模型。该项检验显示位置与已导出投影的一致性，'
           '两者共享同一套三维解。人物的服装、鞋帮和发色为辨识节目所作的示意，未参与轨迹计算。')
    if relocated:
        yield ('**搬迁复测**　将库复制至含中文、空格与井号的临时路径，不带任何节目的工作缓存。'
               '在副本中重新检查相对路径、总览导航、原片解码、姿态映射和各页交互。'
               '浏览记录按节目和浏览器保存。')
        yield '　·　'.join(relocated)


def baseline(base,group):
    yield '## 基线保护和复算' if any(m['mirror'] for m in group['programs']) else '## 复算与交付'
    for m in group['programs']:
        if not m['mirror']:
            continue
        s = m['slug']
        a = load(base/s/'logs/baseline_check.json')
        b = local(base/s/'logs/mirror_check.json',m['clip_sha256'])
        if (not a['ok'] or a['input_sha256']!=m['clip_sha256'] or b['work_copied']
                or a['inventory_sha256']!=sha(base/s/'logs/baseline_files.json')):
            raise ValueError('Baseline evidence changed')
        yield (f"以开工清单为准，核对 {m['skater_name']} 根目录受保护的 **{a['files']:,}** 个文件"
               f"（{a['bytes']:,} 字节）的文件集、长度、修改时间及 SHA-256，"
               f"新增 {len(a['added'])}，缺失 {len(a['missing'])}，变化 {len(a['changed'])}。"
               f"镜像中有 {b['identical']} 个文件逐字节一致，另有 "
               + '、'.join('`'+k+'`' for k in b['link_changes_only'])+
               " 仅修复指向项目外部的链接。镜像未复制基线工作缓存，已有附属页随镜像保留。")
        yield '　·　'.join([link(s,'基线复核','logs/baseline_check.json'),link(s,'镜像核对','logs/mirror_check.json'),
                              link(s,'全库相对路径检查','logs/links.json')])
    yield ('本次未生成先验扰动组、跨镜头重训、低分辨率对照、打印 PDF、离线视频或发布压缩包。'
           '原有核心流程中的局部刀端约束敏感度检查保留。模型、软件环境及静态回放模板在仓库根目录共享，'
           '仅适配后的权重由场馆统一持有。离线查阅只需保留入口、索引、场馆资产及节目成品相对关系。')
    args = f" --event {group['event_id']} --segment {group['segment_id']}"
    yield '从仓库根目录选用同一 Python 环境，可运行以下复核命令。'
    journeys = ['journey --channel '+channel+opt for opt in ('',' --relocated') for channel in ('chrome','msedge')]
    actions = ['verify','browser --channel chrome','browser --channel msedge','index',
               'present --channel chrome','present --channel msedge',
               *journeys,'report','index',*journeys,'links','accept']
    if group.get('validation_scope')=='data':
        actions = ['verify','index','report','index','links','accept']
    scope = {'index':' --event '+group['event_id'], 'links':''}
    yield '```text\n'+'\n'.join('python run.py batch '+a+scope.get(a,args) for a in actions)+'\n```'
    yield ('增加新赛事时，建立独立场馆及赛事标识，在 `event.json` 登记小项。每套节目用 `meta.json`、'
           '`ice-project.json`、已复核的 `program.json` 和按切片摘要绑定的标注加入。'
           '先使用 `media` 和 `prepare` 准备切片及检测框，按机位复核 `register`，'
           '再通过 `stage` 分阶段复核或 `solve` 接续完整计算。用 `--program` 限定单套节目。'
           '改动会影响姿态的标注后，重新生成结果、图集和验收记录，最后运行 `index` 重建全库。'
           '静态索引按赛事、小项和节目元数据发现项目，不依赖节目文件夹的字母顺序。')


def production(base,group):
    """Audit newly processed and previously locked data in one segment."""
    from .catalog import is_verified
    from .integrity import geometry_data, replay_data
    from .media import evidence
    rows,media,timing,geometry,checks = [],[],[],[],[]
    locked = group['locked_metadata']
    yield f"# {group['event_name']} · {group['name']}三维重建报告"
    yield ('[全库入口](../../../index.html)　·　[小项索引](index.html)　·　[机器可读汇总](segment.json)　·　'
           '[场馆参数]('+group['venue']+')')
    yield (f"共 {len(group['programs'])} 套，全部按 v2 重建。"
           "按运动员自身区分左右。原片与切片均按零基帧号，切片区间含首不含尾。"
           "并列误差为中位数和第 90 百分位。技术栏是转播当时的读数，跳跃转数不用于定级或判罚。")
    for d in group['programs']:
        s,h = d['slug'],d['clip_sha256']
        p = base/s
        m = load(p/'meta.json')
        if (not is_verified(p,m) or m['clip_sha256']!=h or
                (s in locked and sha(p/'meta.json')!=locked[s])):
            raise ValueError('Unverified data or changed metadata for '+s)
        v = local(p/'logs/verification.json',h)
        mux = local(p/'logs/media.json',h)
        decoded = local(p/'logs/decoded.json',h)
        video = decoded['video']
        sound = local(p/'logs/audio_comparison.json',h)
        stat = d['metrics_summary']
        n = stat['source_frames']
        inv = local(p/'results/validation/invariants.json',h)
        cadence = load(p/'results/validation/cadence.json')
        lag = evidence(m,mux,decoded,sound,n)
        if n!=cadence['source_frames'] or cadence['sample_rate']!=stat['rate_hz'] or not inv['ok']:
            raise ValueError('Video, timing or invariant check failed for '+s)
        track = m['source_audio']
        if track is None:
            audio = '无音轨，跳过音频比对'
        else:
            origin = '合轨' if track==m['source_broadcast'] else track['name']
            delay = f"最大时延 {lag} 采样" if lag is not None else '无可测时延的窗口'
            audio = f"{origin}，{mux['audio']['packets']} 包，{delay}"
        name = ' · '.join([d['skater_name'],*d.get('aliases',[])])
        rows.append((link(s,name,'results/analysis.html'),'数据复测',n,
                     num(stat['rate_hz'],0),num(stat['horizontal_path_m']),num(stat['peak_speed_mps']),
                     pair(stat['source_view_errors_px']),stat['rotational_jumps'],stat['spin_elements']))
        a,b = m['source_frame_interval']
        media.append((link(s,name,'meta.json'),m['source_broadcast']['name'],f'[{a}, {b})',
                      link(s,str(video['identical']),'logs/decoded.json'),link(s,audio,'logs/audio_comparison.json')))
        profile = local(p/'program.json',h)
        steps = sum(n>1 for q in profile['views'] for _,n in q.get('acquisition_steps',[]))
        timing.append((link(s,name,'results/validation/cadence.json'),stat['shot_count'],stat['effective_samples'],
                       stat['capture_instants'],stat['metric_observed'],steps,len(inv['missing_instants']),
                       inv['overlap_instants'],pair(stat.get('heldout_rays_px'))))
        g = geometry_data(p)
        if not g['passed'] or v.get('geometry')!=g:
            raise ValueError('Geometry check failed for '+s)
        geometry.append((link(s,name,'logs/verification.json'),g['metric_instants'],g['interpolated'],
                        g['below'],sum(r['additional_probes'] for r in g['interframe'].values()),
                        g['unresolved'],sum(q['n'] for q in g['grips']),g['above_25mm'],
                        num(max((q['maximum_mm'] for q in g['grips']),default=None),1)))
        replay = replay_data(p) if s in locked else v['replay']
        checks.append((link(s,name,'results/validation/invariants.json'),v['finite']['invalid_in_valid'],
                       num(inv['reintegrated_path_m'],3),replay['source_frames'],replay['captures'],
                       replay['finite_blocks'],len(replay['motion']),num(1.e6*replay['max_pts_difference_s'],3)))
    yield md_table(['节目','状态','帧数','Hz','路程 m','峰速 m/s','图像残差 px','技术跳','旋转'],rows)
    yield ('技术跳按单个起落区间计，连跳和连续跳拆开，包含欧拉跳。跳接、劈叉跳和衔接小跳另列。'
           '峰速为可定位区间内平滑身体中心在冰面上的速度。图像残差为高权重观测点与模型投影的距离，'
           '按原片 1920 × 1080 像素坐标统计。各套的回放、数组、交换格式和原片对照见文末。')
    yield '## 媒体与采集时钟'
    yield md_table(['来源记录','视频','源帧区间','解码一致帧','音频核对'],media)
    yield md_table(['节目','镜头','有效视图','采集时刻','实测时刻','镜内长间隔','补间','重叠','留出射线 px'],timing)
    yield ('每个原片 PTS 都有索引。镜内长间隔与跨镜头的重复观测共同决定采集时钟。'
           '只有标定有效的区间才累计路程。特写使用演示坐标续接，保留无标定标志。'
           '留出射线衡量相机对场馆图谱的配准，人体投影残差另计。冰雾、运动模糊和低视角可能放大深度误差。')
    yield from validation(base,group)
    yield '## 运动数据复算与间距检查'
    yield md_table(['独立核验','有效区异常','路程 m','回放帧数','回放采集时刻','有限数组块','逐值比对的运动块','回放 PTS 最大差 μs'],checks)
    yield md_table(['节目','实测时刻','无标定补全','间距违规','追加采样','未决区间','抓刀手次采样','超 25 mm','最大指刀距离 mm'],geometry)
    yield ('回放核验包括帧到时刻的映射、姿态与运动学数据、切镜、有效掩码和时间戳。新解的鞋面、手部和人体标记最低点按导出参数独立复算。'
           '逐时刻检查双刀、双小腿、双大腿、双前臂，阈值依次为 5、45、55、34 毫米。'
           '相邻有效时刻之间按八等分复查双小腿、双大腿和双前臂，同时检查对侧大腿与小腿、小腿与冰刀、双靴和双刀，后四项阈值为 52、35、49、4 毫米。'
           '本批新增 15 类，覆盖双上臂、对侧上臂与前臂、前臂与掌、腿与鞋靴、股与刀、靴与刀，以及手掌、前臂、刀、靴各自与头部和躯干。'
           '新增各项按体型缩放后取近似外半径之和的 65% 作为下限。共 22 类，左右展开为 38 对。'
           '线段端点按时间线性插值，利用相对速度上界计算每段的间距下界。如果下界不能排除相交，再对半细分。'
           '间距违规与未决区间均为零才通过。检查含缺帧补间，限于上述线段和鞋靴近似，不推断衣物网格。'
           '每次抓握按单手与一把刀配对。本版按数据验收，核对回放数组和交换格式，不包含浏览器播放测试。')
    manifest = base.parent/'motion_bundle.json'
    archive = manifest.with_suffix('.zip')
    if manifest.exists() and archive.exists():
        release = load(manifest)
        if release.get('version')==2:
            for record in release['programs']:
                key = record['segment_id'],record['slug']
                pose = base.parent/key[0]/key[1]/'results/pose.npz'
                if record['files']['results/pose.npz']['sha256']!=sha(pose):
                    raise ValueError('Rebuild the motion archive for '+record['slug'])
            yield '## 增量运动数值文件'
            yield (f"[运动数据包](../motion_bundle.zip)与[逐项清单](../motion_bundle.json)覆盖两个小项的 "
                   f"{release['program_count']} 套节目，含 {release['data_files']} 份数据文件，另附清单和说明。"
                   f"压缩包共 {archive.stat().st_size:,} 字节，SHA-256 为 `{sha(archive)}`。")
    notes = base/'production_notes.json'
    if notes.exists():
        yield from load(notes)['paragraphs']
    yield '## 逐套对照'
    for d in group['programs']:
        yield from program_section(base/d['slug'],d)


def report(base,group):
    data_only = group.get('validation_scope')=='data'
    if data_only and group.get('source_scope')=='program':
        yield from production(base,group)
        return
    separate = group.get('source_scope')=='program'
    if separate:
        from . import independent
        notes = load(base/'batch_notes.json')
        yield from independent.intro(base,group,notes)
    else:
        yield from intro(base,group)
    yield '## 动作与误差的读法'
    yield ('每个转播动作按技术栏的可读画面记录。跳跃行取离冰前最后接触、模型加权身体中心最高和落冰首接触的原帧。'
           'L、R 为选手左脚和右脚，点冰跳从最后离冰的点冰足算。'
           '边界范围来自将两端分别提前或延后一次或两次有效采样，不是统计置信区间。'
           '升高相对起落中心连线计算，水平距离为起落点平面距离。'
           '空中转数按躯干朝向积分，含起落边界效应，不能据此判定是否足周或作出判罚。')
    window = ('以约 0.84 秒分窗，保留至少约 0.20 秒的候选量。' if separate
              else '每 21 个视图分窗，保留至少 5 个候选的窗口。')
    yield ('每段旋转的首尾位移取轴线估计。用观测高度 15 毫米的平面与原始刀身候选中点射线求交，'
           +window+'刀位差比较窗口内直接投影和拟合后支撑刀平面位置的中位点。'
           '高度敏感度取假设高度从 0 改到 30 毫米引起的中位点位移的一半，再取窗口中位数。'
           '低机位很容易放大高度误差。上述候选也参与拟合，只能检查轴线位移是否有图像依据。')
    if not separate:
        yield ('三套原权重逐头检验，同时检验集成。覆盖率指已标定且未叠化的视图中至少一个候选置信度大于 0.45 的比例。'
               '各片按原标注协议保留测试裁片，按刀尾、刀齿顺序标注。仅统计已标定且未叠化、清晰度权重至少 0.5 的端点误差。'
               '不可辨中高置信只报告风险，不能据此断定误检。与解的投影差按最近中点关联高置信候选，保留刀端方向。'
               '冻结权重、适配后权重的该列均与同一最终解比较。')
    yield '## 逐套结果'
    for d in group['programs']:
        if not d['mirror']:
            yield from program_section(base/d['slug'],d)
    yield from validation(base,group)
    if data_only:
        yield ('本版按数据验收。逐项比对回放数组、GLB 动画和标记文件，'
               '并对原片逐包核验记录、复核图板与导出摘要进行交叉检查。未进行本版浏览器播放测试。')
    elif separate and notes.get('report_scope')=='data':
        yield '## 已有回放记录'
        yield from notes['playback_scope']
    else:
        yield from browser_tests(base,group)
    if separate:
        yield from independent.verification(base,group,notes)
    else:
        yield from baseline(base,group)


def write_report(base):
    group = load(base/'segment.json')
    if any(m['status'] not in ('complete','mirror') for m in group['programs']):
        raise ValueError('Complete the program audits and rebuild the segment first')
    content = '\n\n'.join(report(base,group))+'\n'
    if re.search(r'[a-zA-Z]:[\\/]|file://',content):
        raise ValueError('Report contains absolute links')
    path = base/'BATCH_REPORT.md'
    path.write_text(content,encoding='utf-8',newline='\n')
    print(path.name,len(content),'characters')
    return path
