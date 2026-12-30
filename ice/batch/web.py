"""Static, local HTML for the two catalog levels. No runtime fetch or Web fonts."""
from html import escape as esc
from pathlib import Path
import cv2
import numpy as np
from . import read, load

HERE = Path(__file__).parent
STATUS = dict(complete='已复核',mirror='基线镜像',reviewing='复核中',processing='重建中')
MARK = """<svg width="35" height="35" viewBox="0 0 40 40" aria-hidden="true"><rect width="40" height="40" rx="10" fill="#122f45"/>
<g fill="none" stroke-linecap="round"><path d="M8 25C32 21 36 12 27 10C16 8 4 20 11 26S26 29 32 25" stroke="#6ee5cf" stroke-width="2.3"/>
<path d="M10 31L30 9" stroke="white" stroke-width="2.3"/></g></svg>"""
PLAY = '<svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M3 2a1 1 0 0 1 1.5-.85l9.5 6a1 1 0 0 1 0 1.7l-9.5 6A1 1 0 0 1 3 14z"/></svg>'
ARROW = '<svg width="17" height="17" viewBox="0 0 20 20" aria-hidden="true"><path d="M3 10h13m-6-6 6 6-6 6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>'
SEARCH = '<svg width="20" height="20" viewBox="0 0 24 24" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="10" cy="10" r="6.5"/><path d="M15 15l5.5 5.5"/></g></svg>'


def timecode(t):
    ms = round(t*1000)
    return f'{ms//60000:02}:{ms//1000%60:02}.{ms%1000:03}'


def link(url,label,cls='',attr=''):
    return f'<a class="{cls}" href="{esc(url)}" {attr}>{label}</a>'


def layout(base,title,inner,section=False,actions=''):
    home = '../../../index.html' if section else 'index.html'
    brand = link(home,MARK+'<strong>冰上轨迹</strong><span>花样滑冰三维数据库</span>','brand')
    crumb = link(home,'全部赛事','back') if section else ''
    css,js = (read(HERE/name) for name in ['catalog.css','catalog.js'])
    page = f"""<!doctype html>
<html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><title>{esc(title)} · 冰上轨迹</title><style>{css}</style></head>
<body><a class="skip" href="#main">跳至内容</a><header><div class="wrap">{brand}<nav>{crumb}{actions}</nav></div></header>
<main class="wrap" id="main">{inner}</main>
<footer class="wrap"><span>据赛事转播单目重建 · 读数为模型估计，不用于裁判判定</span>
<a href="#main">返回顶部 ↑</a></footer>
<script>{js}</script></body></html>"""
    (base/'index.html').write_text(page,encoding='utf8')


def event_filter(events):
    """Show both venues and their rates before the first program card."""
    names = [e['name'].partition(' ')[0] for e in events]
    if len(events)==2 and len(set(names))==2 and all(0<len(n)<=6 for n in names):
        parts = ['<div id="event-choices" role="radiogroup" aria-label="选择赛事">',
                 '<label><input type="radio" name="event" value="" checked><span>全部</span></label>']
        for e,name in zip(events,names):
            rates = {r for s in e['segments'] for r in s.get('rates_hz',[])}
            hz = f' <small>{next(iter(rates)):g} Hz</small>' if len(rates)==1 else ''
            parts.append(f'<label title="{esc(e["name"])}"><input type="radio" name="event" '
                         f'value="{esc(e["event_id"])}"><span>{esc(name)}{hz}</span></label>')
        return ''.join(parts)+'</div>'
    choices = ''.join(f'<option value="{esc(e["event_id"])}">{esc(e["name"])}</option>' for e in events)
    return ('<select id="event-pick" aria-label="选择赛事">'
            '<option value="">全部赛事</option>'+choices+'</select>')


def search(label,sort=False,events=()):
    options = """<label class="sort">排列<select id="sort" aria-label="排序方式">
<option value="order">节目顺序</option><option value="path">轨迹长度 ↓</option>
<option value="speed">峰值速度 ↓</option><option value="duration">最长腾空 ↓</option>
<option value="name">姓名</option></select></label>""" if sort else ''
    if len(events)>1:
        options += event_filter(events)
    return f"""<div class="toolbar"><div class="input">{SEARCH}<input type="search" id="query"
aria-label="{esc(label)}" placeholder="{esc(label)}"></div>{options}
<span id="counter" role="status" aria-live="polite"></span></div>"""


def photo(row,loading='lazy'):
    item = row['links'].get('poster')
    return (f'<img width="768" height="480" loading="{loading}" src="{esc(item)}" alt="{esc(row["skater_name"])}比赛原片">'
            if item else MARK)


def actions(row):
    links = row['links']
    if 'replay' not in links:
        return link(links['meta'],'节目资料','light')
    return (link(links['replay'],PLAY+'三维回放','primary','data-to="replay"')+
            link(links['analysis'],'图文分析','light','data-to="analysis"'))


def badge(row):
    return f'<span class="status {row["status"]}">{STATUS[row["status"]]}</span>'


def athlete(row):
    """Optional display names are searchable without changing a published entry."""
    name = esc(row['skater_name'])
    aliases = ' · '.join(map(esc,row.get('aliases',[])))
    return name+(f' <small>{aliases}</small>' if aliases else '')


def rate_key(row):
    hz = row.get('rate_hz') or row.get('metrics_summary',{}).get('rate_hz')
    return f'{hz:g}Hz' if hz else ''


def review_clips(pose, replay, item, selected):
    """Build local AB loops in source frames using the actual presentation clock."""
    with np.load(pose, allow_pickle=False) as data:
        take = data['view_to_capture'][data['source_to_view']]
        pts = data['pts']
    start, end = item['window']['clip_frames']
    def clip(label, first, last, camera, title, style=''):
        if not 0 <= first <= last < len(pts):
            raise ValueError('Comparison frame outside the clip')
        a = max(0, int(pts.searchsorted(pts[first]-.6, side='right'))-1)
        b = min(len(pts)-1, int(pts.searchsorted(pts[last]+.6)))
        if start <= first <= last <= end:
            a, b = max(start, a), min(end, b)
        url = f'{replay}?f={first}&a={a}&b={b}&mode=split&cam={camera}'
        attr = f'title="{esc(title)}" aria-label="{esc(title)}"'
        return link(url, esc(label), style, attr)
    def blade(record, focus):
        side = {'L':'左', 'R':'右'}[record['side']]
        i, j = record['source_frames']
        title = ('重点复核' if focus else '原版异常')+f' · {side}刀 · 第 {i}–{j} 帧'
        return clip(f'{side} {i}', i, j, 'feet', title, 'review-focus' if focus else '')
    def group(links):
        return '<div class="review-clips">'+''.join(links)+'</div>' if links else '—'
    def peak(record, name):
        if not record:
            return '—'
        i, j = record['source_frames']
        side = {'L':'左', 'R':'右'}[record['side']]
        angle = max(map(abs, record['pitch_deg']))
        target = clip(f'{side} {i}–{j}', i, j, 'feet', f'{name} · {side}刀 · 第 {i}–{j} 帧', 'review-peak')
        return (group([target])
                + f'<small>空间 {record["spatial_deg"]:.1f}° · 水平 {record["horizontal_deg"]:.1f}°</small>'
                + f'<small>踝移 {100*record["ankle_m"]:.1f} cm · 俯仰 {angle:.1f}°</small>')
    targets = {(t['leg'], t['first']): [t['last'], True] for t in selected}
    episodes = sorted(item['before']['axial']['episodes'], key=lambda r: r['source_frames'])
    for t in episodes:
        first, last = t['source_frames']
        target = targets.setdefault((t['side'], first), [last, False])
        target[0] = max(last, target[0])
    turns = [blade(dict(side=side, source_frames=[first, last]), focus)
             for (side, first), (last, focus) in targets.items()]
    joins = []
    for r in item['window']['continuations']:
        ix = np.flatnonzero((take >= r['u'][0]) & (take <= r['u'][1]))
        if not ix.size or ix[-1] < start or ix[0] > end:
            continue
        kind = {'opening':'开场', 'interior':'镜间', 'ending':'收尾'}[r['kind']]
        first, last = max(start, ix[0]), min(end, ix[-1])
        joins.append(clip(f'{kind} {first}', first, last, 'follow',
                          f'{kind}特写 · 第 {first}–{last} 帧'))
    endpoints = []
    if 'blade_test' in item:
        for i in sorted(set(item['blade_test']['after']['frames'])):
            endpoints.append(clip(str(i), i, i, 'feet', f'刀端投影顺序分歧 · 第 {i} 帧', 'review-label'))
    peaks = []
    axial = item['after']['axial']
    if 'projected_only' in axial:
        steep = axial['projected_only']
        peaks = [peak(axial['limiting_window'], '计入验收的最大转角'), f"{steep['windows']:,}",
                 peak(steep['least_steep'], '水平越限时的最小俯仰'),
                 peak(steep['largest_spatial'], '水平越限时的最大空间转角')]
    return group(turns), group(joins), group(endpoints), peaks


def refit_table(base, catalog):
    """Optional post-fit comparison. Never display a previous export's measurements."""
    from . import sha
    path = base/'V2_COMPARISON.json'
    if not path.is_file():
        return ''
    data = load(path)
    programs = {(e['event_id'], s['segment_id'], p['slug']): (e, s, p)
                for e in catalog['events'] for s in e['segments'] for p in s['programs']}
    rows = data['programs']
    keys = [(r['event'], r['segment'], r['code']) for r in rows]
    if data['version'] != 2 or len(keys) != len(programs) or set(keys) != programs.keys():
        return ''

    groups = [
        ('身体比例', ['ISU', '直立身高', '腿长', '直立躯干最大拉伸', '颈长跨度'],
         '单位为厘米。直立身高取平刀直立估计值的 P90，颈长跨度取 P98 减 P2。'
         'ISU 身高仅作对照，空缺表示档案未列出。'),
        ('刀向与投影', ['背向刀样本', '异常急转', '最大转角 °', '投影中位 px', '投影 P90 px'],
         '按脚计数。踝相对骨盆位移小于 38 厘米时检查最长 0.28 秒的转角。'
         '急转门槛为 110°，按脚合并重叠的峰值窗口。投影前后使用同一组实测像素。'),
        ('展示与特写', ['源时刻 s', '源帧', '片内帧', '采集序号 u', '开场 s', '镜间 s', '收尾 s'],
         '帧号和采集序号从零计数，含首尾。末三列为展示窗内特写续接时长。'
         '续接期间没有标定相机，位置和动作仅供回放。')]
    review = all('episodes' in r['before']['axial'] for r in rows)
    if review:
        groups.append(('逐段回看', ['刀向复核', '特写续接'],
                       '点击片内帧号，在新版中并排回看原片与三维动作。播放时自动循环，视片段余量前后各留约 0.6 秒。'
                       '深色为指定片段，浅色刀向链接为原版检出的急转。左右按运动员自身方向。'))
    endpoints = review and all('blade_test' in r for r in rows)
    if endpoints:
        groups.append(('冰刀端点', ['测试裁片', '中位 px', 'P90 px', '次序分歧', '新版分歧帧号'],
                       '人工标注的可辨裁片按中点匹配。对调刀跟和刀尖能使平均端点误差减少超过裁片宽度的 4% 时，'
                       '记一次次序分歧。端视、遮挡和标注误差也可能造成分歧。点击帧号查看前后动作。'))
    extrema = review and all('projected_only' in r['after']['axial'] for r in rows)
    if extrema:
        groups.append(('刀向极值', ['计入验收的最大转角', '仅水平投影超限的短窗', '其中俯仰最小', '其中空间转角最大'],
                       '点击片内帧号查看新版。转角和踝移相对骨盆计算，俯仰取两端绝对值较大者。'
                       '所有短窗均检查空间转角。两端都接冰或俯仰不超过 36.87° 时加查水平转角。'
                       '刀尖陡倾且至少一端未接冰时，水平投影可能单独转过 110°。末三列列出这类短窗的数量和样例，重叠窗口分别计数。'))
    tables = [[] for _ in groups]
    for key, r in zip(keys, rows):
        e, s, row = programs[key]
        links = row['links']
        if (row['clip_sha256'] != r['clip_sha256'] or row.get('display_window') != r['window']
                or not all(k in links for k in ('pose', 'replay', 'meta'))):
            return ''
        receipt = Path(links['meta']).parent/'logs/verification.json'
        if (not (base/receipt).is_file() or not (base/links['pose']).is_file()
                or not load(base/receipt)['outputs']['pose.npz'] == r['after']['pose_sha256']
                == sha(base/links['pose'])):
            return ''
        program = link(links['replay'], esc(row['skater_name']))
        audit = link(receipt.as_posix(), '验收记录')
        event = esc(e['name'].split()[0])
        segment = esc(s['segment_id'].rsplit('_', 1)[-1].upper())
        label = f'<th scope="row">{program}<small>{event} · {segment}　{audit}</small></th>'
        old, new = r['before'], r['after']
        def change(a, b, digits=2):
            return f'<span>{a:.{digits}f} → </span><b>{b:.{digits}f}</b>'
        def pair(group, metric, digits=2):
            return change(old[group][metric], new[group][metric], digits)
        def interval(field, digits=0):
            return '–'.join(f'{x:.{digits}f}' for x in r['window'][field])
        pixels = r['pixels']
        sets = [
            [esc(str(r['isu_height_cm'] or '空缺')),
             *[pair('proportions', k) for k in ('upright_barefoot_proxy_cm', 'leg_cm',
                                                'trunk_stretch_max_cm', 'neck_p98_p2_cm')]],
            [pair('axial', 'back_samples', 0), pair('axial', 'anomalous_turns', 0),
             pair('axial', 'maximum_turn_deg', 1),
             *[change(pixels['original'][j], pixels['current'][j]) for j in (0, 1)]],
            [interval('source_s', 3), interval('source_frames'), interval('clip_frames'), interval('u'),
             *[f'{t:.2f}' for t in r['continuations_s']]]]
        if review:
            chosen = [t['after'] for t in data.get('selected_turns', [])
                      if (t['event'], t['segment'], t['code']) == key]
            turns, joins, frames, peaks = review_clips(base/links['pose'], links['replay'], r, chosen)
            sets.append([turns, joins])
            if endpoints:
                x, y = r['blade_test']['before'], r['blade_test']['after']
                sets.append([change(x[k], y[k], n) for k, n in
                             [('crops', 0), ('median', 2), ('p90', 2), ('order_disagreements', 0)]] + [frames])
            if extrema:
                sets.append(peaks)
        for (title, heads, _), body, cells in zip(groups, tables, sets, strict=True):
            values = ''.join(f'<td data-label="{h}">{v}</td>' for h, v in zip(heads, cells, strict=True))
            body.append(f'<tr data-refit="{esc(links["replay"])}">{label}{values}</tr>')

    options, sections = '', ''
    for i, ((title, heads, note), body) in enumerate(zip(groups, tables)):
        options += f'<option value="{i}">{title}</option>'
        headings = ''.join(f'<th scope="col">{h}</th>' for h in ['节目与回放', *heads])
        identifier = {'逐段回看':' id="refit-replay"', '冰刀端点':' id="refit-endpoints"',
                      '刀向极值':' id="refit-peaks"'}.get(title, '')
        sections += (f'<div{identifier} data-topic="{i}"{"" if i == 0 else " hidden"}>'
                     f'<p>{note}</p><table aria-label="{title}"><thead><tr>{headings}</tr></thead>'
                     f'<tbody>{"".join(body)}</tbody></table></div>')
    files = link(path.name, 'JSON')
    if path.with_suffix('.csv').is_file():
        files = link(path.with_suffix('.csv').name, 'CSV')+files
    return f"""<details id="refit">
<summary>v2 重拟合对比</summary>
<div class="refit-bar"><label>对比项目 <select id="topic">{options}</select></label>
<span>原版 {esc(data['baseline'])} → <b>新版</b></span>{files}</div>
{sections}</details>"""


def library_page(base,catalog):
    text = f"""<div class="intro"><div><div class="eyebrow">赛事档案</div><h1>花样滑冰节目库</h1></div>
<div class="stats"><span><b>{catalog['event_count']}</b>赛事</span><span><b>{catalog['segment_count']}</b>小项</span>
<span><b>{catalog['program_count']}</b>节目</span></div></div>{search('搜索赛事、选手、小项或采样率',events=catalog['events'])}"""
    text += refit_table(base, catalog)
    for event in catalog['events']:
        title = esc(event['name'])
        for s in event['segments']:
            rows = s['programs']
            main = link(s['index'],'进入小项总览 '+ARROW,'go','data-to="segment"')
            rates = ' / '.join(f'{r:g}' for r in s.get('rates_hz',[]))
            timing = ('　·　'+rates+' Hz 采样') if rates else ''
            source = '独立片源' if s.get('source_scope')=='program' else '按转播顺序排列'
            items = ''
            for ix,row in enumerate(rows,1):
                links = row['links']
                poster = link(links.get('replay',links['meta']),photo(row,'eager' if ix<=6 else 'lazy'),'photo')
                items+=f"""<article data-item data-slug="{row['slug']}" data-search="{title} {esc(s['name'])} {event['event_id']} {row['slug']} {rate_key(row)}">
{poster}<div class="info"><div class="serial">{ix:02}　{badge(row)}</div>
<h3>{athlete(row)}</h3><div class="links">{actions(row)}</div></div></article>"""
            text+=f"""<section class="event" data-group data-event="{event['event_id']}"><div class="mast">
<div class="title"><span>{title}</span><h2>{link(s['index'],esc(s['name']))}</h2>
<p>{len(rows)} 套节目　·　{source}{timing}</p></div>{main}</div><div class="cards">{items}</div>
<div class="footlinks">{link(s['data'],'小项数据')}{link(event['event'],'赛事信息')}{link(event['venue'],'共享场馆参数')}</div></section>"""
    text += '<p hidden id="empty">没有找到相符的节目。</p>'
    layout(base,'全库总览',text,actions=link('catalog.json','全库索引 JSON'))


def track(p,row,dimensions):
    """Compressed path of observed samples only. Never draw across camera gaps."""
    with np.load(p/'results/pose.npz') as d:
        good = d['capture_ok']&(d['camera_count']>0)
        traj = d['trajectory'][:,:2]
        cuts = np.flatnonzero(np.diff(np.r_[False,good,False])).reshape(-1,2)
    width,height,radius = [float(v)*10 for v in dimensions]
    hw,hh = width/2,height/2
    def xy(pt):
        return f'{pt[0]*10+hw:.1f},{hh-pt[1]*10:.1f}'
    paths = []
    for a,b in cuts:
        if b-a<2:
            continue
        pts = cv2.approxPolyDP(np.ascontiguousarray(traj[a:b],dtype='f'),.095,False).reshape(-1,2)
        paths.append('M'+' '.join(map(xy,pts)))
    start = traj[np.flatnonzero(good)[0]]
    end = traj[np.flatnonzero(good)[-1]]
    a,b = xy(start).split(',')
    x,y = xy(end).split(',')
    return f"""<svg role="img" aria-label="{esc(row['skater_name'])}在冰场上的身体中心轨迹" viewBox="-10 -10 {width+20:g} {height+20:g}">
<rect x="0" y="0" width="{width:g}" height="{height:g}" rx="{radius:.2f}" fill="#fbfdfd" stroke="#92b7c2" stroke-width="4"/>
<path d="M{hw:g} 0v{height:g} M{width*.24:g} 0v{height:g} M{width*.76:g} 0v{height:g}" stroke="#d8e4e9" stroke-width="2"/>
<circle cx="{hw:g}" cy="{hh:g}" r="46" fill="none" stroke="#d8e4e9" stroke-width="2"/>
<path d="{''.join(paths)}" stroke="#147782" stroke-opacity=".83" stroke-linejoin="round" stroke-linecap="round" stroke-width="3.3" fill="none"/>
<circle cx="{a}" cy="{b}" r="9" fill="#0f405a" stroke="#fff" stroke-width="3"/>
<circle cx="{x}" cy="{y}" r="9" fill="#ed6e3a" stroke="#fff" stroke-width="3"/></svg>"""


def details(row):
    links = row['links']
    m = row['metrics_summary']
    jumps,spins = '',''
    for j in m['jumps']:
        url = links['replay']+f'?f={j["focus_frame"]}&mode=split'
        jumps += ('<tr><th>'+link(url,esc(j['code'])+' ↗')+'</th>'+
                  f'<td>{j["start_frame"]}–{j["end_frame"]}</td><td>{j["duration_s"]:.2f} s</td>'
                  f'<td>{j["air_horizontal_m"]:.2f} m</td><td>{j["rise_above_chord_m"]*100:.1f} cm</td>'
                  f'<td>{j["rotation_turns"]:.2f}</td></tr>')
    for s in m['spins']:
        url = links['replay']+f'?f={s["start_frame"]}&mode=split'
        spins += ('<tr><th>'+link(url,esc(s['code'])+' ↗')+'</th>'+
                  f'<td>{s["start_frame"]}–{s["end_frame"]}</td><td>{"逆时针" if s["direction"]=="CCW" else "顺时针"}</td>'
                  f'<td>{abs(s["turns"]):.2f}</td><td>{s["peak_rpm"]:.0f} rpm</td></tr>')
    files = ''.join(link(links[key],label) for key,label in [
        ('visual','投影对照'),('arcs','冰刀弧线'),('events','动作清单'),('review','动作复核'),('validation','数据校验'),
        ('camera_audit','机位校验'),('blade_audit','冰刀评估'),('meta','元数据'),('schema','字段字典'),
        ('media_audit','切片校验'),('verification','导出校验'),('visual_review','复核笔记'),
        ('pose','姿态 NPZ'),('scene','三维 GLB'),('c3d','标记点 C3D'),('trc','标记点 TRC'),
        ('jumps_csv','跳跃 CSV'),('spins_csv','旋转 CSV')] if key in links)
    t = ' – '.join(map(timecode,row['source_slice_s']))
    return f"""<details><summary>动作读数与数据文件</summary><div class="details">
<p>片源区间 <b>{t}</b>　·　{m['source_frames']:,} 帧　·　{m['metric_observed']:,} 个有画面观测的有效时刻　·　
{m['shot_count']} 个镜头　·　手动复核 {row['review_summary']['pose_relations']} 段手部关系</p>
<div class="tables"><div><h4>转体跳跃</h4><table><thead><tr><th>动作</th><th>原片帧</th>
<th>腾空</th><th>水平距离</th><th>弦上升高</th><th>空中圈数</th></tr></thead><tbody>{jumps}</tbody></table></div>
<div><h4>持续旋转</h4><table><thead><tr><th>动作</th><th>原片帧</th><th>方向</th>
<th>圈数</th><th>峰值转速</th></tr></thead><tbody>{spins}</tbody></table></div></div>
<p>点击动作进入回放。高度相对起落时刻的身体中心连线，转体按躯干方位估算。</p>
<div class="footlinks">{files}</div></div></details>"""


def program_row(base,row,index,dimensions):
    name = esc(row['skater_name'])
    m = row['metrics_summary']
    graphic = ' · '.join(map(esc,row['review_summary']['score_graphics']))
    links = row['links']
    picture = link(links.get('replay',links['meta']),photo(row,'eager' if index<=6 else 'lazy'),'photo')
    path = m.get('horizontal_path_m',0)
    speed = m.get('peak_speed_mps',0)
    duration = max((j['duration_s'] for j in m.get('jumps',[])),default=0.)
    more,fields = '',''
    if m:
        fields = f"""<div class="rink">{track(base/row['slug'],row,dimensions)}</div>
<div class="measure"><span>水平轨迹</span><b>{path:.1f}</b> m</div>
<div class="measure"><span>峰值速度</span><b>{speed:.2f}</b> m/s</div>
<div class="measure"><span>最长腾空</span><b>{duration:.2f}</b> s</div>"""
        more = details(row)
    else:
        fields = '<div class="pending">待完成三维拟合与校验</div>'
    return f"""<article data-item data-order="{index}" data-name="{name}" data-path="{path}" data-speed="{speed}"
 data-duration="{duration}" data-slug="{row['slug']}" data-search="{name} {row['slug']} {graphic} {rate_key(row)}">
<div class="program"><div class="portrait">{picture}</div>
<div class="athlete"><div class="serial">{index:02}　{badge(row)}</div><h3>{athlete(row)}</h3>
<p title="片内技术字幕">{graphic}</p></div>{fields}<div class="links">{actions(row)}</div></div>{more}</article>"""


def comparison(rows):
    """One row per reviewed jump. Never conflate an absent element with zero."""
    elements = {}
    for row in rows:
        for jump in row['metrics_summary'].get('jumps',[]):
            elements.setdefault(jump['code'],[]).append((row,jump))
    if not elements:
        return ''
    choices = tables = ''
    order = sorted(elements,key=lambda c:(-len(elements[c]),c))
    for i,code in enumerate(order):
        group = elements[code]
        top = max(j['duration_s'] for _,j in group)
        choices += f'<option value="{i}">{esc(code)}　({len(group)})</option>'
        items = ''
        for row,j in group:
            same = [x for x in row['metrics_summary']['jumps'] if x['code']==code]
            title = esc(row['skater_name'])
            if len(same)>1:
                title += f' · 第 {same.index(j)+1} 跳'
            def at(field,label):
                url = row['links']['replay']+f'?f={j[field]}&mode=split'
                return link(url,label)
            ratio = j['duration_s']/max(top,1.e-6)*100
            items += f"""<tr data-for="{row['slug']}"><th scope="row">{at('focus_frame',title+' ↗')}</th>
<td class="bar" style="--ratio:{ratio:.1f}%">{j['duration_s']:.2f} s</td><td>{j['air_horizontal_m']:.2f} m</td>
<td>{j['rise_above_chord_m']*100:.1f} cm</td><td>{j['rotation_turns']:.2f}</td>
<td>{at('start_frame',str(j['start_frame']))} – {at('end_frame',str(j['end_frame']))}</td></tr>"""
        tables += f"""<div data-element="{i}"><table aria-label="{esc(code)} 跳跃读数">
<thead><tr><th>选手</th><th>腾空时间</th><th>水平距离</th><th>弦上升高</th><th>空中圈数</th>
<th>起跳与落冰帧</th></tr></thead><tbody>{items}</tbody></table></div>"""
    return f"""<details class="compare" id="compare"><summary>同一跳跃横向对照</summary>
<div class="details"><label class="sort">转体跳跃 <select id="jump-pick">{choices}</select>
<span>点姓名查看最高点，点帧号查看起跳或落冰</span></label>
{tables}<p id="no-jump" hidden>筛选结果中没有这个动作。</p>
<p>横条按该动作最长腾空时间缩放。弦上升高为身体中心相对起落连线的最大高度。
空中圈数按复核边界间的躯干方位变化估计。单目估计与起落帧选择均有误差。</p></div></details>"""


def report_reader(base,filename):
    """Embed a readable version of the audit without a browser file fetch."""
    try:
        from markdown_it import MarkdownIt
    except ImportError:
        # The source and the rest of the catalog work with just the engine.
        return link(filename,'工程报告 MD'),''
    md = MarkdownIt('commonmark',{'html':False}).enable('table')
    tokens = md.parse(read(base/filename))
    choices = []
    for i,token in enumerate(tokens):
        if token.type=='heading_open':
            key = 'audit-'+str(i)
            token.attrSet('id',key)
            if token.tag in ('h1','h2','h3'):
                name = '报告概览' if token.tag=='h1' else tokens[i+1].content
                choices.append(f'<option value="{key}">{esc(name)}</option>')
        if token.type in ('heading_open','heading_close'):
            token.tag = 'h'+str(min(6,int(token.tag[1])+1))
    # Only generated markup is processed. Source HTML is always escaped.
    body = md.renderer.render(tokens,md.options,{})
    body = body.replace('<table>','<div class="audit-table" tabindex="0"><table>')
    body = body.replace('</table>','</table></div>')
    reader = f"""<details class="audit" id="batch-report"><summary>工程报告与自检记录</summary>
<div class="audit-bar"><label>章节 <select id="chapter">{''.join(choices)}</select></label>
{link(filename,'下载 Markdown','','download')}<a href="#main">回到节目</a></div>
<div class="audit-body">{body}</div></details>"""
    return link('#batch-report','工程报告'),reader


def segment_page(base,segment):
    rows = segment['programs']
    actions = link('segment.json','小项数据 JSON')
    reader = ''
    if 'report' in segment:
        entry,reader = report_reader(base,segment['report'])
        actions += entry
    dimensions = load(base/segment['venue'])['dimensions_m']
    body = ''.join(program_row(base,row,i+1,dimensions) for i,row in enumerate(rows))
    title = esc(segment['name'])
    count = len(rows)
    frames = sum(row['source_frame_interval'][1]-row['source_frame_interval'][0] for row in rows)
    keys = {row['metrics_summary'].get('rate_hz') for row in rows if row['metrics_summary']}
    rate = (f'<span><b>{next(iter(keys)):g}</b>Hz 采样</span>' if len(keys)==1 else '')
    content = f"""<div class="intro"><div><div class="eyebrow">{esc(segment['event_name'])}</div>
<h1>{title}</h1></div><div class="stats"><span><b>{count}</b>节目</span><span><b>{frames:,}</b>帧</span>{rate}</div></div>
{search('搜索选手或字幕动作，例如 3Lz',True)}
{comparison(rows)}
<div class="legend"><span>姓名下列出片内可见的技术字幕。末段未显示级别的旋转只记动作类型。</span>
<span><i></i>首个有效观测　<i></i>末个有效观测</span></div>
<div class="rows" data-group id="list">{body}</div><p id="empty" hidden>没有找到相符的节目。</p>
<p class="caveat">各节目使用相同冰场坐标。小图仅连结有观测的轨迹，机位时延引起的缺口不跨越绘制。
水平轨迹为估计身体中心的冰面投影长度。起落边界按有效帧复核，最长腾空以各套转体跳跃的最大起落时间差计算。</p>"""
    layout(base,segment['name'],content+reader,True,actions)
