"""Per-program camera, label and visual checks embedded in the offline report."""
from html import escape


def extra_points(view):
    return next(((label,view[k]) for k,label in [
        ('heldout_ice_normal_px','冰线法向'),('heldout_rays_px','静态射线'),
        ('heldout_floor_px','冰面留出点'),('control_px','右端控制点'),
        ('heldout_consistent_atlas_px','图谱匹配')] if view.get(k)), ('—',{}))


def review_html(report):
    from ice.report import val, pct, files, jump, table, note
    def pair(q):
        return val(q['median'])+' / '+val(q['p90']) if q and q.get('n') else '—'
    item = report.local
    camera = report.check('camera_test')
    blade = report.check('blade_transfer')
    audit = report.check('visual/manifest')
    h = ''
    if camera:
        h += '<h3>逐镜头场地配准</h3>'
        rows = []
        measured = 'heldout_rays_px' in camera
        for view in camera['views']:
            label,test = extra_points(view)
            a,b = view['range']
            lag = item['shots'][view['shot']]['acquisition_offset']
            rows.append((escape(view['id']),jump(a)+' – '+jump(b-1),lag,pair(view.get('board_px')),
                         label,pair(test),pair(view.get('heldout_rays_px')) if measured else view.get('max_floor_gap_frames','—')))
        h += table(['机位','首末帧','首帧偏移','围板 px','辅助检查','误差 px','静态射线 px' if measured else '冰面最长间隔 / 帧'],rows)
        details = ('围板按列留出，冰线按时段留出，计算冰面标线沿法向的投影误差。静态射线来自同机位跨镜头的留出匹配。'
                   if measured else '围板列和冰面标记按位置留出。图谱列只统计几何相符的留出匹配，右端控制点参与了配准。')
        h += ('<p class="fine">误差列为中位数 / 90 分位，按 1920 × 1080 画幅计算。'+details+
              '采集偏移按有效采样计。误差描述图像对齐程度，尺度来自冰场尺寸先验。</p>')
        if item['clock']:
            h += '<p>'+escape(item['clock'])+'</p>'
        steps=[(escape(v['id']),jump(v['range'][0]),
                '　'.join(jump(f)+' × '+str(n) for f,n in v['acquisition_steps']))
               for v in item['shots'] if v.get('acquisition_steps')]
        if steps:
            h+=table(['机位','镜头首帧','镜内长间隔 · 结束帧 × 采集步数'],steps)
            h+=note('表中步数由背景和人物相对运动估计。原片播放仍按显示时间戳。'
                    '若没有另一机位补足，空出的采集时刻仅用相邻状态插值，不计为观测。')
            h+=files('validation/sync_audit.json')
        h+=files('validation/camera_test.json')
    if blade:
        h += '<h3>刀尾和刀齿的图像核查</h3>'
        seen = blade['models'][blade['selected']][-1]
        choice = '场馆微调' if blade['selected']!='frozen' else '原始'
        h += (f'<p>按时间窗留出 {blade["test_crops"]} 个局部，其中 {seen["test_usable"]} 个能辨认两个端点。'
              f'本次采用{choice}权重集成。可用局部中有 {seen["test_confident"]} 个的置信值超过 0.45。'
              f'最终三维解投影到这些可辨局部的端点误差为 {pair(blade["test_projection"]["endpoint_px"])} 像素。</p>')
        rows = []
        for group in sorted(blade['models'],key=lambda k:k!='frozen'):
            for model in blade['models'][group]:
                name = '集成' if model['model']=='ensemble' else escape(model['model'].split('_')[-1].split('.')[0])
                rows.append((('原始 ' if group=='frozen' else '微调 ')+name,val(model['confidence']['median']),
                             pct(model['one_confident'],1),pair(model['test']['endpoint_px']),
                             pair(model['reprojection']['endpoint_px'])))
        h += table(['检测器','置信中位数','至少一侧可用','留出端点 px','与拟合投影之差 px'],rows)
        h += '<p class="fine">覆盖率取已标定且无叠化的视图。端点误差为中位数 / 90 分位，保留尾、齿顺序。留出标注按原片人工辨认，和训练窗之间有缓冲。投影列按高置信候选的中点匹配最近冰刀，部分检测参与了拟合，仅作一致性检查。</p>'
        if item.get('instep'):
            t = item['instep']
            h += (f'<p>包鞋袜遮住后跟与鞋帮。关闭白鞋分割，另外学习可见的鞋身中心。'
                  f'置信值达到 0.5 的单侧及双侧覆盖率合计 {pct(t["one_confident"],1)}。')
            if t.get('test_usable'):
                h += f'在 {t["test_usable"]} 个可辨留出局部上的中心误差为 {pair(t["error_px"])} 像素。'
            h += '鞋身和刀端会共享图像信息，中心与踝标记也有形态差异。</p>'
        h += files('validation/blade_transfer.json')
    if audit:
        metrics = audit['diagnostics']
        if metrics.get('grips'):
            h+='<h3>手掌与刀身</h3>'
            rows=[]
            for row in metrics['grips']:
                a,b=row['range']
                rows.append((jump(a)+' – '+jump(b),row['hand'][0]+' → '+row['boot'][0],
                             pair(row['palm_to_rail_m']),pair(row['wrist_to_rail_m'])))
            h+=table(['抓握帧段','手 → 刀','掌心距离 m','腕部距离 m'],rows)
            h+='<p class="fine">到刀尾与刀齿连线段的距离，列出中位数与 90 分位。抓握关系参与拟合，间距用于排查分离，不表示实测接触或受力。</p>'
        if (grips:=metrics.get('grips')) and all(x.get('finger_to_rail_m',{}).get('n') for x in grips):
            rows=[]
            for row in grips:
                gap=row['finger_to_rail_m']
                values=' / '.join(val(1000*gap[k],1) for k in ('median','p90'))
                rows.append((jump(row['range'][0]),row['hand'][0]+' → '+row['boot'][0],
                             values,row['above_25mm'],jump(row['peak_finger_gap_frame'])))
            h+=table(['起帧','手 → 刀','最近指骨 mm','超 25 mm 帧数','间隙最大帧'],rows)
            h+='<p class="fine">逐帧取五指各节中心线到刀轨的最近距离。25 毫米为回看提示，未扣除手套和刀身厚度。手指为参数化估计。</p>'
        if (floor:=metrics.get('views',{}).get('floor')):
            labels=dict(hand='手部关节',boot='鞋面截面',toe_heel='鞋头与后跟标记',steel='刀底')
            rows=[(labels[k],val(z['minimum_mm'],1),jump(z['frame']),z['below_5mm'],z['below_10mm'])
                  for k,z in floor.items()]
            h+='<h3>冰面间隙</h3>'+table(['部位','最低 mm','原片帧','低于 −5 mm','低于 −10 mm'],rows)
            h+='<p class="fine">取有场地标定的实拍时刻，两侧中取低值。鞋面按鞋底上方六个椭圆截面估算。负数提示可能的局部穿透。</p>'
        if metrics.get('lifts'):
            rows=[]
            for row in metrics['lifts']:
                a,b=row['range']
                rows.append((jump(a)+' – '+jump(b),row['leg'],pair(row['rail_minus_ears_m']),
                             pct(row['fraction_above'],1)))
            h+='<h3>提刀高度</h3>'+table(['原片帧','提刀侧','刀身与双耳高度差 m','刀在双耳以上'],rows)
            h+='<p class="fine">高度差按刀身中点减双耳中点计算。正值表示高于双耳。后仰、俯身和头部转动会改变这个参考高度。</p>'
        h += '<h3>原片、投影和侧视图</h3>'
        h += (f'<p>对照页包含 {audit["positions"]} 个位置，去重后为 {audit["distinct_frames"]} 帧。'
              '按起跳、最高点、落冰、旋转姿态、手部接触、切镜和滑行分组。侧向观察图使用同一套三维解。</p>')
        h += '<div class="files"><a href="validation/visual/index.html">查看投影对照图 ↗</a><a href="validation/visual/manifest.json">取样与逐项诊断</a></div>'
    for spin in report.events['spins']:
        for bridge in spin.get('yaw_bridges',[]):
            a,b = bridge['anchors']
            h += ('<h3>抓刀时的躯干方位</h3><p>第 '+jump(bridge['start_frame'])+' 至 '
                  +jump(bridge['end_frame'])+' 帧之间肩髋横轴接近竖直，水平投影的方向不稳定。'
                  +f'从第 {a} 到 {b} 帧直接计算为 {val(bridge["raw_turns"])} 圈，'
                  +f'根据头部相对髋部的周期摆动估计为 {val(bridge["clock_turns"])} 圈。'
                  +f'用两端的躯干方位衔接后为 {val(bridge["reported_turns"])} 圈。'
                  +'这段以标志位 32768 标出，瞬时朝向和转速的可信度较低。</p>')
    return h or note('没有另行记录的场地与图像核查。')
