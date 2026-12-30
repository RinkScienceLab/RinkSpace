"""Generate a self-contained Chinese measurement report using exported records only.
SVGs, links and summaries work without a Python server or an Internet connection.
"""
import argparse,json
from pathlib import Path
from html import escape
import numpy as np
from . import charts as ch
from .charts import STEP,PALETTE,link
from .kinematics import EDGE,EDGE_ZH
from .steps import STEP_NAMES

def read(file):
    return json.loads(file.read_text('utf8')) if file.is_file() else {}
def val(x,n=2):
    if x is None or not np.isfinite(x):return '—'
    return f'{float(x):.{n}f}'
def pct(x,places=0):return val(100*x,places)+'%' if x is not None else '—'
def fmtsec(s):
    ticks=round(s*1000)
    return f'{ticks//60000:02d}:{ticks//1000%60:02d}.{ticks%1000:03d}'
def jump(f,title=None,mode='split',cam=None):
    if f is None or f<0:return '—'
    return f'<a href="{link(f,mode,cam)}">{escape(str(title) if title is not None else "#"+str(f))}</a>'
def files(*names):
    return '<div class="files">'+''.join(f'<a href="{s}">{s}</a>'for s in names)+'</div>'
def note(s,important=False):
    return '<div class="'+('warning'if important else 'note')+'">'+s+'</div>'
def key(n,unit,desc,frame=None):
    k=escape(str(n))
    if frame is not None:k=jump(frame,n)
    return f'<div class="fact"><span>{escape(desc)}</span><em>{k}</em><small>{unit}</small></div>'
def table(head,rows):
    def row(r,tag='td'):return '<tr>'+''.join(f'<{tag}>{v}</{tag}>'for v in r)+'</tr>'
    return '<div class="scroll"><table><thead>'+row(head,'th')+'</thead><tbody>'+''.join(row(r) for r in rows)+'</tbody></table></div>'
def heading(idx,name,body):
    return f'<section id="sec{idx}"><h2><span>{idx:02d}</span>{escape(name)}</h2>{body}</section>'
def legend(labels):
    return '<div class="legend">'+''.join(f'<span><i style="background:{c}"></i>{escape(t)}</span>'for t,c in labels)+'</div>'
def title(e):
    return jump(e['focus_frame'],e['code'])+'<small>'+escape(e['label'])+'</small>'
def foot(k):
    return {'L':'左','R':'右','both':'双刀'}.get(k,'—')
def edge(e):
    return (foot(e['foot'])+' · '+EDGE_ZH[EDGE.index(e['edge'])] if e.get('foot') else '难判')
def span(e):
    return jump(e['start_frame'])+' – '+jump(e['end_frame'])
def rang(q,k=2):
    return ' – '.join(val(v,k) for v in q)

class Report:
    def __init__(self,path):
        self.path=path
        self.summary=q=read(path/'summary.json')
        self.meta,self.dim=q['source'],q['rink_length_width_radius_m']
        self.m=q['metrics']
        self.events=ev=read(path/'events.json')
        self.A=dict(np.load(path/'pose.npz',allow_pickle=False))
        self.flights=ev['flights']
        self.jumps=[r for r in self.flights if r['category']=='jump']
        self.spins=ev['spins']
        self.seq=ev['steps']['sequence']
        self.index=sorted(self.flights+self.spins+([self.seq] if self.seq else []),key=lambda r:r['u'])
        self.source=ev['source_graphics']
        self.check=lambda name:read(path/('validation/'+name+'.json'))
        self.stress=self.check('stress')
        self.local=self.check('program_review')
        if self.local and self.local['sha256']!=self.meta['sha256']:
            raise ValueError('Stale program review')
        self.window=q.get('display_window')
        if self.window and self.local:
            # Export runs before the visual audit. A prior review of the
            # same film must not be attributed to the newly fitted pose.
            from .batch import sha
            if self.check('visual/manifest').get('pose_sha256') != sha(path/'pose.npz'):
                self.local={}
        self.film=not self.window and self.meta['sha256']=='252f213a0aa3189f5b6df93698f63194588c4b641b41fd4d7e7d1dfc1dd199a4'
    def main(self):
        m=self.m
        peak=m['peak_frame']
        f=m['first_metric_frame']
        info='<div class="facts">'+key(val(m['horizontal_path_m'],1),'m','身体中心水平路程')+key(val(m['speed_mean_mps']),'m/s','平均水平速度')+key(val(m['peak_speed_mps']),'m/s','峰值水平速度',peak)+key(val(m['duration_metric_s'],2),'s','可计算时长')+'</div>'
        length,width,r=self.dim
        info+=f'<p>按 <strong>{length:g} × {width:g} 米</strong>冰场建模，圆角半径 {r:.2f} 米。估计速度最高的画面是 {jump(peak)}（原片 {fmtsec(self.A["pts"][peak])}）。路程取身体加权中心在冰面投影上的累积长度，包含腾空与旋转时的水平移动。</p>'
        if self.window:
            w=self.window
            a,b=w['clip_frames']
            i,j=w['u']
            shown=sum(r['display_s'] for r in w['continuations'])
            info+=(f'<p>回放从 {jump(a)} 到 {jump(b)}，对应采集序号 {i} 至 {j}，含两端。'
                   f'展示区间内的特写续接共 {shown:.2f} 秒。特写使用局部姿态和相邻标定画面估算位置与朝向。'
                   '路程、速度和误差只统计有标定相机观测的时刻，跨缺口不累计位移。</p>')
        elif self.local and f:
            a,b=self.local['source_slice_s']
            info+=f'<p>片源区间 {a:.3f} 至 {b:.3f} 秒，右端不含。可标定画面从 {jump(f)} 到 {jump(m["last_metric_frame"])}。特写可逐帧查看，仅显示局部姿态，不计入场地测量。</p>'
        if self.film:
            info+=f'<p>节目开头的特写与叠化缺少可靠的场地参照。{jump(0,"片头","source")} 至 #{f-1} 仅参与影像回放与局部姿态显示，从 {jump(f)} 起计入场地测量，片尾至 {jump(m["last_metric_frame"])}。</p>'
        info+=note('<strong>使用范围</strong>　实际场地和身体尺寸没有独立测量。单路转播无法唯一恢复纵深、被遮挡关节或刀刃与冰面的接触。适合逐帧复核、运动描述和方法研究。现有证据不足以确认实验室级三维精度，也无法据此判断受力、伤病或裁判结论。',True)
        return info
    def path_panel(self):
        m=self.m;A=self.A
        h='<div class="mapgrid"><div>'+ch.rink(A,self.dim,self.index)
        h+='<div class="scale"><span>0</span><i></i><span>'+val(m['peak_speed_mps'])+' m/s</span></div></div><div class="eventlist">'
        for i,e in enumerate(self.index):
            color=PALETTE[e['category']]
            h+=f'<a href="{link(e["focus_frame"])}"><i style="background:{color}">{i+1}</i><span>{escape(e["code"])} · {escape(e["label"])}</span><time>{e["start_pts_s"]:.1f} s</time></a>'
        h+='</div></div><p class="fine">地图圆点对应动作内的代表帧，列表时间取原片中的动作起点。点击编号或名称可切换至并排回放。网格间距 5 米。</p>'
        h+='<h3>水平速度随时间的变化</h3><div class="scroll">'+ch.timing(A,self.index)+'</div>'
        h+='<p class="fine">横轴使用估计拍摄时间，单位为分和秒。上方彩条标记动作区间。未标定、缺少图像的区间断开显示。</p>'
        win=m['smoothing_sensitivity']
        h+=f'<p>水平位置经标准差 96 毫秒的高斯平滑后求差。平滑宽度从 {win[0]["sigma_s"]*1000:.0f} 改至 {win[-1]["sigma_s"]*1000:.0f} 毫秒，路程从 {win[0]["meters"]:.1f} 变为 {win[-1]["meters"]:.1f} 米。平滑会压低短时峰值，也会减少定位噪声导致的虚增路程。</p>'
        h+=files('capture.csv','source_frames.csv','body.csv','hands.csv')
        return h
    def flight_panel(self):
        if not self.flights:return '<p>本段没有通过检测条件的腾空事件。短暂离冰、切镜和遮挡仍可能导致漏检。</p>'
        h=f'<p>共有 {len(self.jumps)} 次转体跳跃候选和 {len(self.flights)-len(self.jumps)} 次其他腾空。选择动作代码定位中心最高帧，选择帧号核查边界。表内时长按有效采样计算。</p>'
        h+=table(['动作','离冰至落冰','时长 s','水平位移 m','中心升高 m','低刀最高净空 m','空中转体 / 圈','入跳用刃'],[
            (title(x),span(x),val(x['duration_s']),val(x['air_horizontal_m']),val(x['center_rise_from_launch_m']),val(x['max_lower_blade_clearance_m']),val(x['rotation_turns']),edge(x['approach']))for x in self.flights])
        if self.jumps:
            h+=ch.flight_graph(self.A,self.jumps)
            h+='<p class="fine">各小图纵轴同尺度，展示身体中心相对离冰时刻的高度。灰线连接离冰与落冰高度，曲线横轴分别归一至各自的腾空时长。低刀净空取每一时刻较低冰刀离冰量的最大值。</p>'
            h+='<h3>起跳衔接与落冰</h3>'
            h+=table(['动作','进入速度 m/s','滑出速度 m/s','入跳侧倾','末触冰刀','落冰支撑','落冰屈膝','随后屈膝峰值'],[
              (escape(x['code']),val(x['entry_speed_mps']),val(x['exit_speed_mps']),val(x['approach']['angle_deg'],1)+'°',foot(x['launch']['dominant']),foot(x['landing']['dominant']),
               val(x['landing']['knee_deg'],1)+'°',jump(x['max_flexion_frame'],val(x['max_landing_flexion_deg'],1)+'°','split','side')) for x in self.jumps])
            h+='<p class="fine">入跳刃由离冰前约 0.43 至 0.09 秒的主要滑行脚估计。点冰跳中，最后接触冰面的脚可与入跳滑行脚不同。屈膝在伸直时记为 0°，峰值取落冰后约 0.40 秒内的最大角度。</p>'
            h+='<h3>离冰与落冰边界的影响</h3>'
            h+=table(['动作','自动候选边界','原片复核','单端扰动','时长变化范围 s','转体变化范围 / 圈','肩轴 / 髋轴转数'],[
              (escape(x['code']),jump(x['auto_takeoff'])+' – '+jump(x['auto_landing']) if x['auto_takeoff'] is not None else '复核补录','已复核' if x['timing_reviewed'] else '自动','±'+val(x['boundary_resolution_s']*1000,0)+' ms',
               rang(x['elapsed_bracket_s']),rang(x['rotation_bracket_turns']),val(x['shoulder_turns'])+' / '+val(x['pelvis_turns'])) for x in self.jumps])
            h+=note('转体取肩、髋横轴的融合方位角并沿时间展开。范围由起止边界分别前后移动计算，反映读数对选帧的敏感性。起跳前和落冰后的转向不计入空中转数，不能直接与动作名称的标称周数相减来判定欠周。')
        h+='<p class="fine">腾空检测使用脚部高度信号、局部透视和转速。中心高度还受到骨段和近似抛体先验约束，不能把与重力公式的一致性视为独立验证。</p>'
        return h+files('jumps.csv','events.json')
    def spin_panel(self):
        if not self.spins:return '<p>本段没有检出满足连续转速、时长及方向条件的持续旋转。</p>'
        h='<p>旋转圈数来自躯干方位角的连续变化。峰值按平滑角速度提取。支撑刀中心首尾偏移用于观察转轴附近的移动，受换脚和接冰判别影响。</p>'
        h+=table(['旋转','原片范围','时长 s','方向','圈数','平均 rpm','峰值 rpm','首尾偏移 m','换脚迹象'],[
            (title(x),span(x),val(x['duration_s']),'逆时针' if x['direction']=='CCW' else '顺时针',val(abs(x['turns'])),val(x['avg_rpm'],0),val(x['peak_rpm'],0),val(x['axis_end_to_end_m']),'有' if x['change_foot'] else '未检出')for x in self.spins])
        h+='<p class="fine">分段图左侧为平滑转速（rpm），横轴从进入该段旋转起计。下方橙条表示左刀、蓝条表示右刀。右侧为选定支撑刀中点的平滑平面轨迹，绿色为起点，橙色为终点，比例尺见图。</p>'
        for event in self.spins:
            h+='<h3><span class="badge">'+escape(event['code'])+'</span>'+escape(event['label'])+'</h3>'
            h+=ch.spin_plot(self.A,event)
            seg=event['feet']
            if seg:h+='<p>主要支撑区间　'+'　·　'.join(jump(k['focus_frame'],foot(k['side'])+'刀 '+val(k['duration_s'])+' 秒','split','feet')for k in seg)+'</p>'
            biggest=sorted(sorted(event['phases'],key=lambda x:-x['duration_s'])[:4],key=lambda x:x['u'])
            if biggest:h+='<p>较长姿态区间　'+'　·　'.join(jump(k['focus_frame'],k['name']+' '+val(k['duration_s'])+' 秒')for k in biggest)+'</p>'
            rec=event.get('recurrence',{})
            if rec.get('matches'):
                h+=f'<p class="fine">本段有 {rec["matches"]} 对高相似轮廓回归。对应的躯干转数中位数为 {val(rec["rotation_at_return"]["median"])} 圈，{pct(rec["share_within_015"],1)} 落在 0.85 至 1.15 圈之间。</p>'
        h+=note('轮廓回归从同一镜头的剪影相似度提取，作为周期交叉检查。相邻配对可能重叠，对称姿态和快速换姿会产生半圈或多圈匹配。姿态类别是几何描述，旋转定级只记录画面中实际出现的字幕。')
        return h+files('spins.csv','spin_feet.csv','spin_phases.csv')
    def step_panel(self):
        E=self.events['steps']
        q=self.seq
        rows=E['candidates']
        if q:
            h=f'<p>{span(q)} 的步法分析窗口内共检出 <strong>{q["candidates"]} 个候选</strong>，身体中心水平移动约 {q["horizontal_path_m"]:.1f} 米。候选可以重叠，转向中单足支撑较明显的有 {q["single_turns"]} 个。</p>'
            if E['auto_density'] and q.get('boundary_review'):
                h+='<p>自动搜索的步法密集段为 '+span(E['auto_density'])+'。下图与分项计数采用原片复核窗口，技术组的逐步边界未知。</p>'
        else:h=f'<p>全片有 {len(rows)} 个步法候选，未确定独立接续步区间。</p>'
        h+='<div class="scroll">'+ch.footwork(self.A,rows,q)+'</div>'
        h+=legend([('外刃倾向','#2e82b1'),('内刃倾向','#ce653c'),('近平刃','#abc7cc'),('刀齿','#d9a42c'),('刀尾','#885c9d'),('难判','#6c7a84'),('离冰或缺测','#ebedef')])
        h+='<p class="fine">横轴为估计拍摄秒数。上方圆点是候选动作，下面两条色带是左、右脚接冰用刃估计。点选可在双刀视角复核。</p>'
        body=[]
        for i,k in enumerate(STEP):
            select=[r for r in rows if r['type']==k and (not q or r['in_review_window'])]
            examples=sorted(sorted(select,key=lambda z:-z['quality_index'])[:4],key=lambda r:r['u'])
            body.append((legend([(STEP_NAMES[k],ch.STEP_COLORS[i])]),len(select),E['counts_all'][k],'　'.join(jump(z['focus_frame'],None,'split','feet') for z in examples) or '—'))
        h+=table(['候选类别','窗口内' if q else '本段','全片','图像支持较强的示例'],body)
        if (study:=self.check('support_sensitivity')):
            z=study['window' if q else 'all_events']
            h+=f'<p class="fine">改变触冰打分、左右偏好与换脚代价，固定姿态和腾空时序。在 {study["count"]} 组试验中，{z["all_matched"]} / {z["candidates"]} 个候选每次均能匹配。要求同脚同类，焦点相差不超过 {study["threshold_s"]:.2f} 秒。稳定性不等于正确率。</p>'
            h+=files('step_sensitivity.csv','support_sensitivity.csv')
        L,R=self.m['ice_path_m']
        h+=f'<h3>双刀接冰路程</h3><p>沿刀身中点的水平轨迹，在连续接冰时段内分别累计。左刀 {L:.1f} 米，右刀 {R:.1f} 米。双足同时触冰时两条轨迹均累计，两数相加不代表身体移动距离。</p>'
        counts=self.m['edge_moving_contact_samples']
        h+=table(['滑行接冰样本','外刃倾向','内刃倾向','近平刃','刀齿','刀尾','难判'],[[sum(counts.values())]+[counts[k] for k in ('outside','inside','near_flat','toe','heel','unclear')]])
        h+='<p class="fine">按单脚和单时刻计数，排除跳跃和持续旋转，要求身体水平速度超过 0.75 m/s。侧倾向外为正，向内为负。以 4° 和 7° 为参考阈值，结合刀身俯仰、接冰、沿刀速度、横向滑移及图像支持度过滤。</p>'
        h+=note('侧倾反映鞋刀姿态，原片通常看不清冰刀底部两条刃口，更无法测得哪一侧承受了多少载荷。换脚、换刃和转向仅用于定位候选。',True)
        return h+files('skates.csv','steps.csv','glides.csv')

    def precision(self):
        check=self.check;spot=check('spot_report')
        h='<p>以下检查分别针对画面定位、不同机位的一致性及计算流程的稳定性。整场没有高精度的实测三维参考轨迹。任何一项二维结果都不能直接换算成三维精度。</p>'
        if spot:
            b=spot['blade']
            data=[('可辨身体标记',spot['all']),('可辨刀端',b['readable']),('其中清晰刀端',b['clear'])]
            h+='<h3>原始画面中的手工标记</h3>'+table(['核查对象','画面或局部数','点数','误差中位数 px','90 分位 px','95 分位 px'],[
               (name,q['frames'],q['error_px']['n'],val(q['error_px']['median']),val(q['error_px']['p90']),val(q['error_px']['p95'])) for name,q in data])
            h+=f'<p class="fine">身体复核在拟合之外标记 {spot["all"]["frames"]} 帧，可辨 {spot["visible_marks"]} / {spot["possible_marks"]} 点。成对关节无左右标签，按最近匹配，不能检出所有左右互换。{pct(spot["all"]["pck_05"],1)} 的误差在人物框长边的 5% 内。刀端复核来自按时段留出的局部，按最接近提议位置的鞋比较刀尾和刀齿，另有 {b["unreadable"]} 个局部不可辨，未计入误差。标注和拟合来自同一片源。</p>'
            h+=files('validation/spot_report.json','validation/spot_errors.json')
            if check('blade_test_report'):h+=files('validation/blade_test_report.json')
        if self.local:
            from .batch.sections import review_html
            h+=review_html(self)
        elif not spot:
            h+=note('本段没有额外标记的可见关节点或刀端测试集。下表的拟合残差来自模型已经使用的图像观测。')
        if (audit:=check('contact_checks')):
            cases=[r for r in audit['records'] if r['associated']]
            flagged=lambda group:'、'.join(jump(r['frame'],None,'split','feet') for r in sorted(group,key=lambda r:r['frame'])) or '无'
            side=flagged(r for r in cases if r['same_side'] is False)
            contact=flagged(r for r in cases if not r['only_visible_lower'])
            h+='<h3>接冰与左右脚的单帧抽查</h3>'
            h+=f'<p>按机位和时段抽取 {audit["inspected"]} 帧，抽取时避开已有支撑标注和姿态抽查帧。仅看原片，{audit["unreadable"]} 帧难辨，{audit["close_or_level"]} 帧双脚接近或近乎齐平，{audit["distinct_foot"]} 帧能看出一脚较低。按画面横坐标可明确匹配的 {audit["associated"]} 帧中，模型把较低的一脚判为唯一接冰脚的有 {audit["unique_support"]} 帧。分歧见 {contact}。</p>'
            h+=f'<p class="fine">另有 {audit["anatomical_checks"]} 帧尝试辨认左右，其中 {audit["anatomical_agreement"]} 帧一致。分歧见 {side}。孤立画面本身可能误判，清晰子集也不能代表全片。脚的位置高低无法验证载荷或刃口接触。</p>'
            if (subset:=audit.get('without_later_cues')):
                h+=f'<p>原始抽样全数保留。扣除后续姿态复核覆盖的 {len(audit["later_review"])} 帧后，余下 {subset["inspected"]} 帧。其中匹配 {subset["associated"]} 帧，{subset["unique_support"]} 帧判为唯一接冰，左右脚判断 {subset["anatomical_agreement"]}/{subset["anatomical_checks"]} 一致。</p>'
            h+=files('validation/contact_checks.json')
        h+='<h3>各机位的纵深敏感性</h3>'
        labels={'main':'主机位','low':'低机位','right':'右端低机位','wide':'高位全景','overhead':'俯拍'}
        h+=table(['机位','主要采样数','每像素行位移中位数 cm','90 分位 cm','拟合残差中位数 px'],[
          (escape(labels.get(view,view)),q['samples'],val(100*q['ray_m_for_one_image_row']['median']),val(100*q['ray_m_for_one_image_row']['p90']),
           val(q['image_fit_residual_px'].get('median')))for view,q in self.m['view_diagnostics'].items()])
        h+='<p class="fine">把身体中心落到冰面后，取投影纵坐标上下各移动一像素的两条视线，与冰面相交后量取水平距离的一半。单位针对 1920 × 1080 分析画幅。它衡量透视条件，不能当作人物位置误差。拟合残差取高权重图像观测与模型投影之差。</p>'
        cross=check('overlap_check')
        if cross:
            x=cross['all']['distance_m']
            h+=f'<h3>短暂的机位重合</h3><p>利用推定重合的切镜画面，从另外标记的 {x["n"]} 对可见点三角化，与重建关节点的位置差中位数为 <strong>{100*x["median"]:.1f} 厘米</strong>，90 分位为 {100*x["p90"]:.1f} 厘米。两种结果共享镜头标定与时序假设，且只覆盖切镜附近少量样本。</p>'
            h+=files('validation/overlap_check.json','validation/clock_report.json')
            independent=check('crossview')
            if independent:
                err=independent['all']['held_error_px']
                bad=independent['all']['swapped_error_px']
                h+=f'<p class="fine">将切镜两侧分开估计，再投向另一机位。{err["n"]} 次预测相对图像标记的差异中位数为 {err["median"]:.2f} px，错开 40 ms 时为 {bad["median"]:.2f} px。共享标定，检验点集中且相关。</p>'
                h+='<div class="files"><a href="crossview.html">打开双视角检验与三维视线 ↗</a><a href="crossview.csv">逐点预测差值 CSV</a></div>'
        return h+self.gravity()
    def gravity(self):
        test=self.check('curvature')
        if not test or not test.get('flights'):return ''
        tables=test['flights']
        h='<h3>用未拟合的二维观测核对尺度</h3>'
        h+='<p>取二维关节加权中心，按离冰和落冰时最低刀端反投影的位置，线性估计途中纵深。拟合高度随时间的二次曲线，放开重力约束。若深度与身体中心近似合理，竖直加速度的向下分量应接近 9.81 米/秒²。</p>'
        def col(label,valfn):return [label]+[valfn(v)for v in tables]
        h+=table(col('腾空段',lambda q:jump(q['base']['start_frame'],q['base']['code'])),[
            col('向下加速度 m/s²',lambda q:val(q['base']['curvature_mps2'])),
            col('改变假设 m/s²',lambda q:rang([q['low'],q['high']],1).replace(' – ','–')),
            col('高度残差 RMS cm',lambda q:val(q['base']['rms_m']*100,1))])
        h+='<p class="fine">分别改变端点取法、纵深、腿部权重和检测器。表中残差反映二次曲线与代理点的贴合。'+('四次主要跳跃的量级与采用的尺度相容，飞入旋转的短腾空偏差较大。'if self.film else '')+'此项检查与三维解共用相机标定和动作边界，不能确定真实场地尺寸。</p>'
        return h+files('flight_curvature.csv','validation/curvature.json')
    def uncertainty(self):
        check=self.check
        h=''
        stress=self.stress
        if stress:
            h+='<h3>参数与观测改变后，读数会变化多少</h3>'
            count=stress['classified_inside_outside'];mix=stress['consistently_beyond_threshold_samples']
            h+=f'<p>从同一个解出发，固定时序和支撑假设，等次数继续优化。{len(stress["cases"])-1} 组扰动涵盖镜头俯角、焦距、骨长、冰鞋与刀身尺寸、踝关节条件、腾空重力、抓握、轮廓和刀端观测。对每个时刻先取相对对照组的最大绝对变化，再统计下表。</p>'
            defs=[('centre_m','中心位置','cm',100),('root_relative_m','相对中心的关节位置均值','cm',100),('speed_mps','水平速度','m/s',1),('rpm','躯干转速','rpm',1),('knee_deg','膝屈曲角','°',1),('forward_deg','刀向','°',1),('roll_deg','刀身侧倾','°',1),('rail_m','两刀端位置均值','cm',100)]
            rows=[]
            for field,name,unit,scale in defs:
                z=stress['variability'][field]
                if z['n']:rows.append((name,unit,z['n'],val(scale*z['median'],3 if field=='speed_mps' else 2),val(scale*z['p90'],3 if field=='speed_mps' else 2)))
            h+=table(['指标','单位','样本数','中位变化','90 分位变化'],rows)
            h+=f'<p>各方案水平路程为 {rang(stress["path_scenario_range_m"],1)} 米。原解中判为内刃或外刃的 {count:,} 个单脚采样里，{stress["same_sign_samples"]:,} 个侧倾符号在各方案中一致，{mix:,} 个始终达到 7° 的侧倾阈值且俯仰小于 11°。回放用星号标出其余 {count-mix:,} 个角度判定敏感的采样。</p>'
            h+=note('这些变化只描述指定扰动带来的差异，不能用作置信区间。各方案共享同一画面、标定框架、接冰先验和初始值。接冰状态错误、尺度偏差和身份对调可能在所有方案中同时存在。',True)
            h+=files('sensitivity.csv','event_sensitivity.csv','validation/stress.json')
            if self.check('landmarks'):
                h+='<div class="files"><a href="stability.html">按部位与时间查看敏感性 ↗</a><a href="landmarks.csv">逐点位移 CSV</a><a href="refits.npz">全部扰动姿态 NPZ</a></div>'
            if self.jumps:
                h+='<h3>在同一腾空窗口内比较不同方案</h3>'
                rows=[]
                for ev in self.jumps:
                    sub=stress['event_range'].get(ev['code'],{})
                    if not sub.get('rise_m'):continue
                    low,high=sub['rise_m']
                    rows.append([escape(ev['code']),rang([low*100,high*100],1),rang(sub['turns']),rang(sub['displacement_m']),
                                 rang(sub['approach_roll_deg'],1) if 'approach_roll_deg'in sub else '—'])
                h+=table(['动作','中心升高 cm','转体 / 圈','水平位移 m','入跳侧倾角 °'],rows)
            p=stress['proxy_definitions']
            h+='<h3>身体中心定义的影响</h3>'
            h+=f'<p>同样采用 96 毫秒平滑，取骨盆中点的路程为 {p[1]["path_m"]:.1f} 米，取肩髋中心连线中点为 {p[2]["path_m"]:.1f} 米，固定权重身体中心为 {p[0]["path_m"]:.1f} 米。追踪点改变后，摆臂、躯干倾斜、交叉滑行与旋转对轨迹的贡献会不同。</p>'
        clip=check('reusable')
        if clip:
            h+=f'<h3>缩小画幅，重新计算</h3><p>从原片第 36 秒截取 10 秒，重编码为 1280 × 720，使用通用项目流程，不输入动作和支撑标签。用全片相机模拟 {clip["controls"]} 帧控制点，保留机位中心和控制帧畸变。余下 {clip["withheld"]} 个画面投影同一组三维点，差异中位数 {val(clip["projected_same_points_px"]["median"])} 像素。重建中心位置差中位数 {val(100*clip["centre_disagreement_m"]["median"])} 厘米，速度差 {val(clip["speed_disagreement_mps"]["median"],3)} 米/秒。</p>'
            h+='<p class="fine">片段和全片来自同一视频，冰刀检测器也在本片训练。这项检查只说明缩放、重新编码和通用流程对该片段的影响。</p>'+files('validation/reusable.json')
        if not h:
            q=self.m.get('sensitivity_no_steel')
            if q:
                h+='<p>从同一个解移除刀端重投影项，再次优化。身体中心位置差中位数为 '+val(q['root_shift_m']['median']*100)+' 厘米，水平速度差中位数为 '+val(q['speed_shift_mps']['median'],3)+' 米/秒。</p>'
            h+=note('本任务未运行完整的多方案敏感性分析。尺度、时序和运动先验都可能导致系统偏差。')
        return h
    def screening(self):
        t=self.check('edge_observability')
        sel=self.check('selection')
        h=''
        if t and t['primary_foot_samples']:
            b=t['landmarks']['boot'];a=t['landmarks']['ankle'];s=t['max_endpoint_shift_px']
            h+='<h3>单看刀端，能识别向哪一边倾斜吗？</h3>'
            h+=f'<p>取 {t["primary_foot_samples"]:,} 个已有内外刃判断的单脚采样，固定刀弧中点、刀向和俯仰，只反转侧倾角。刀弧各点离冰高度保持不变。取每只刀上移动较远的一端，重投影位移中位数为 <strong>{val(s["median"])} 像素</strong>。其中 {t["below_one_pixel"]:,} 个采样的位移不足一像素。鞋身和脚踝的投影位移中位数分别为 {val(b["shift_px"]["median"],1)} 和 {val(a["shift_px"]["median"],1)} 像素。</p>'
            if (self.path.parent/'input.mp4').is_file():
                from .edgeplot import examples
                gallery=examples(self.path,self.A)
                if gallery:
                    h+=gallery
                    h+='<p class="fine">按鞋身与踝点观测指数均达到 0.50 的样本中刀端位移的 10%、50%、90% 分位选图。实线为原解，黄虚线为反向侧倾。圆点表示鞋身与踝点。各图放大倍率不同，数值按原分析画幅计算。点图可打开对应假设图层。</p>'
            h+=f'<p>在鞋身观测指数达到 0.50 的 {b["with_index_ge_05"]:,} 个采样里，{b["reverse_fits_closer"]} 个采样反向后的鞋身投影更接近检测点。检测点参与了拟合，这个局部试验也没有重新求解其他关节。它只衡量投影的辨识条件，无法验证实际接触哪条刃口。</p>'
            h+=files('edge_observability.csv','validation/edge_observability.json')
        arcs=self.check('arcs')
        if arcs and (self.path/'arcs.html').is_file():
            co=arcs['counts']
            h+='<h3>滑行弧线与鞋刀侧倾是否一致</h3>'
            h+=f'<p>用刀端图像中点和相机重算短段弧线。已有内外刃倾向的 {arcs["classified"]:,} 个接冰样本中，{arcs["compared"]:,} 个通过筛选。{co["agree"]:,} 个方向相符，{co["disagree"]:,} 个有分歧。时间窗重叠，沿用原标定、脚侧和接冰判断。方向是否相符无法验证刃口载荷。</p>'
            h+='<div class="files"><a href="arcs.html">逐帧查看弧线与分歧 ↗</a><a href="blade_arcs.csv">逐刀对照 CSV</a><a href="validation/arcs.json">弧线检验 JSON</a></div>'
        timing=self.check('timing_sensitivity')
        if timing.get('rows'):
            rows=timing['rows'];cuts=sorted(set(tuple(x['cut_frames'])for x in rows))
            h+='<h3>速度对采集时钟的敏感度</h3>'
            if timing.get('per_interval'):
                rule='将每处切镜或镜内长间隔之后的画面整体提前或推迟'
                labels={tuple(r['cut_frames']):'镜内' if r['kind']=='spacing' else '切镜' for r in rows}
            else:
                rule='把有时间修正的机位分别提前或推迟'
                labels={c:'切镜' for c in cuts}
            h+=f'<p>固定重建位置，{rule}一个采样（{1000/self.m["rate_hz"]:.0f} 毫秒），重新合并、插值、平滑和求导。只比较两侧都有场地标定的位置。下表按前后各约 0.4 秒内对应画面的最大速度差绝对值列出。未包括重新拟合可能引起的位置变化。</p>'
            def worst(c,delta):
                q=[r for r in rows if tuple(r['cut_frames'])==c and r['change_samples']==delta]
                return max(q,key=lambda r:r['max_speed_change_mps'])
            h+=table(['间隔','相邻有效画面','提前一采样 m/s','推迟一采样 m/s','差异最大的画面'],[
              (labels[c],' – '.join(jump(f)for f in c),val(worst(c,-1)['max_speed_change_mps'],3),
               val(worst(c,1)['max_speed_change_mps'],3),jump(max([worst(c,-1),worst(c,1)],key=lambda r:r['max_speed_change_mps'])['frame_at_max'])) for c in cuts])
            h+=files('validation/timing_sensitivity.json')
        if sel:
            q=sel['summary']
            h+='<h3>用于复算的保守选样示例</h3>'
            h+=f'<p>排除插值、重叠和切镜附近样本，再要求身体图像指数达到 0.53，剩余 {q["pose"]:,} 个时刻。要求速度计算窗口内画面完整且属于同一镜头后，保留 {q["velocity"]:,} 个时刻。速度按连续的实测区间分别计算，之后按表选样。</p>'
            fit='，并通过所有参数扰动的用刃角度检查' if sel['stress_available'] else ''
            h+=f'<p>用刃还要求接冰连续三次、刀向稳定，鞋与踝的观测都更支持原解且反向位移超过拟合残差{fit}。共保留 {q["edge_screen"]:,} 个单脚采样。排除腾空、旋转和低速后剩余 {q["glide_screen"]:,} 个，其中 {q["glide_outside"]:,} 个偏外刃、{q["glide_inside"]:,} 个偏内刃。</p>'
            h+=note('选样规则会偏向轮廓清晰、动作平稳、足部可见的区间。保留比例不能代表识别准确率。完整表保留筛选条件，方便按研究问题重算。')
            h+=files('research_selection.csv','validation/selection.json')
        return h or note('该项目尚未生成筛选表。请运行刷新命令补充投影与时序诊断。')
    def comparisons(self):
        a=self.check('review_effect')
        b=self.check('replication')['cases']
        r=self.check('repeatability')
        def see(f,key):
            href=link(f,'split','side')+f'&amp;panel=quality&amp;audit={key}&amp;a={max(0,f-20)}&amp;b={min(f+20,self.meta["frames"]-1)}'
            return f'<a href="{href}">#{f}</a>'
        def row(name,x,group='clip'):
            auto=group=='automatic'
            stats=x['centre_m'];sp=x['speed_mps']
            worst=x['examples'if auto else 'peaks']['centre_m']
            return (name,f'{stats["n"]:,}',val(stats['median']*100,2),val(stats['p99']*100,2),val(sp['p99'],3),
                str(x['support_mismatch'if auto else 'support_changed']),val(worst['value']*100,1)+' · '+see(worst['f'],group))
        h='<h3>更换求解条件，哪些结果仍能重现</h3>'
        h+='<p>将对照组对齐到本次求解的拍摄时刻，剔除插值。表中位置差取身体中心的三维距离，速度差取水平速率之差的绝对值，支撑变化按时刻计数。点击帧号可在同一机位叠加两套骨架。</p>'
        h+=table(['对照条件','时刻数','位置中位 cm','位置 P99 cm','速度 P99 m/s','支撑变化','最大位置差 cm · 帧'],
                 [row('原设置从头复算',b['rerun'],'rerun'),row('移除动作复核',a,'automatic'),
                  row('720p · 跳跃片段',b['jump720']),row('720p · 结尾片段',b['spin720'])])
        if r:
            same=sum(t['first']==t['repeat']for t in r['events'])
            step=r['step_comparison']
            h+=f'<p>从头复算的水平路程为 {val(r["path_repeat_m"],3)} 米，原结果为 {val(r["path_first_m"],3)} 米。{same} / {len(r["events"])} 个腾空与旋转区间的首尾帧相同。两次分别有 {step["first"]} 与 {step["repeat"]} 个步法候选，其中 {step["same_type_side_frame"]} 个类型、侧别和焦点帧完全一致。</p>'
        h+='<p class="fine">移除复核组沿用相机和刀端检测器，去除动作、接冰和抓握等提示。两个片段另行转码，减少标定帧，重新检测且未加载动作复核。多项输入同时变化，不能从中单独估计分辨率的影响。</p>'
        pairs=a['event_comparison']['flights']['pairs']
        x=max(pairs,key=lambda q:abs(q['base_duration_s']-q['auto_duration_s']))
        moment=b['spin720']['peaks']['centre_m']['f']
        q=b['spin720']['peak_centre_knee_deg']
        with np.load(self.path/'variants.npz',allow_pickle=False) as V,np.load(self.path/'automatic/pose.npz',allow_pickle=False) as B:
            graph,pix,met=ch.audit_graph(self.A,B,V,moment,x)
        h+='<h3>投影相似时，深度与起跳判断仍可能不同</h3>'
        h+=legend([('实线 · 本次解','#087e76'),('虚线 · 前两图为 720p 片段，右图为移除复核组','#a13b83')])
        h+=f'<div class="scroll auditfig">{graph}</div>'
        h+=f'<p><strong>俯拍深度。</strong>在 {see(moment,"clip")}，把两套姿态投回同一相机，25 个对应点相距中位数为 {val(pix)} 像素，三维距离中位数却达 {val(met*100,1)} 厘米。右膝屈曲角分别为 {val(q["base"][1],1)}° 与 {val(q["other"][1],1)}°。这两个角度不能仅靠此机位判定真伪。</p>'
        h+=f'<p><strong>{escape(x["code"])} 起跳。</strong>右图圆点标记两次选定的起跳时刻。复核后的起点为 {see(x["base_frames"][0],"automatic")}，移除复核后为 {see(x["auto_frames"][0],"automatic")}。对应腾空时间为 {val(x["base_duration_s"])} 与 {val(x["auto_duration_s"])} 秒，从起点算起的中心上升量为 {val(x["base_center_rise_from_launch_m"]*100,1)} 与 {val(x["auto_center_rise_from_launch_m"]*100,1)} 厘米。两条高度曲线接近，差异主要来自起算时刻。</p>'
        if trial:=self.check('boundary'):
            cells=[]
            for row in trial['events']:
                if row['code'] not in [j['code']for j in self.jumps]:continue
                bound=row['bounds']
                href=link(row['start_f'],'split','side')+f'&amp;event={escape(row["code"])}&amp;trial=0'
                cells.append((f'<a href="{href}">{escape(row["code"])}</a>',rang(bound['duration_s']),
                    rang(np.array(bound['center_rise_m'])*100,1),rang(np.array(bound['apex_height_m'])*100,1),rang(bound['rotation_turns'])))
            h+='<h3>起跳与落冰各前后移动一个采样，重新拟合</h3>'
            h+=table(['跳跃','时长 s','上升量 cm','中心最高点离冰面 cm','转角 圈'],cells)
            h+='<p class="fine">每行取 3 × 3 种条件的最小值与最大值，保留相同观测、初始化和优化预算。部分条件与画面符合程度较差。该范围不代表置信区间。点击跳跃名称可逐格比较。</p>'
            h+=files('boundary_refits.csv','validation/boundary.json')
        h+=note('以上比较衡量同一原片对处理条件的敏感性。各组共享单目成像、身体比例和鞋刀先验，可能有相同的系统偏差。研究中应保留竞争解释，另用同步多视角或独立计时测量核实。',True)
        return h+files('review_effect.csv','replication.csv','variants.npz','automatic/pose.npz','validation/replication.json')
    def methods(self):
        m=self.m;A=self.A
        n=m['source_frames'];k=m['effective_samples'];q=m['capture_instants']
        h=f'<h3>同一画面的三种编号</h3><p>原片长 {self.meta["duration"]:.3f} 秒，解码 {n:,} 帧。帧号 <code>f</code> 从 0 开始，按原始显示时间戳（PTS）同步。合并周期重复的 {n-k:,} 帧后，得到 {k:,} 个影像观测 <code>j</code>。推定采样时间轴 <code>u</code> 覆盖 {q:,} 个时刻，以 {m["rate_hz"]:g} Hz 排列。所有速度与计时以这条时间轴计算。</p>'
        if n==k:
            h=h.replace('合并周期重复的 0 帧后，得到',f'保留全部 {self.meta["fps"]:g} fps 画面，对应')
        if self.film:
            h+='<p>转播约 30 帧/秒，每 6 帧有一帧重复。根据切镜处的视线和运动连续性，两个高机位采用相对主机位 −2 个采样的时间修正（80 毫秒）。这项推断约有一个采样的不确定性，实际摄像机同步信号不可得。</p>'
        lag=self.check('clock_report')
        if lag.get('multiview_pairs'):
            pairs='　'.join(' / '.join(jump(k) for k in pair)for pair in lag['multiview_pairs'])
            h+='<p>推定为相同时刻的不同画面　'+pairs+'。两次观测共享三维状态，测距时只计一次。</p>'
        if m['missing_capture_instants']:
            ids=', '.join(map(str,m['missing_capture_instants']))
            h+=f'<p>采样序号 <code>u = {ids}</code> 缺少原始画面。这些时刻用插值保持动画和标记轨迹连续，<code>capture_flags</code> 的 8192 位记录缺帧，场地测量排除这些时刻。逐帧回放只展示原片中的画面，按显示时间戳匹配到对应姿态。</p>'
        h+='<h3>空间、骨架与刀身</h3>'
        h+='<p>采用右手坐标系。原点在冰面中心，X 沿长边向主视图右侧，Y 从主机位朝远端，Z 竖直向上。相机以透视投影和径向畸变描述，主点取分析画面中心。'
        if self.film:h+='利用围板底缘、冰面印记、静态场景特征和切镜控制点联合校准。60 × 30 米是尺度先验，圆角由画面拟合。若真实场地偏离先验，长度、速度和空间位置会发生系统偏差。'
        else:h+='场地尺寸和镜头控制点来自本项目的标定文件。先核查标定点与地面投影，再解释世界坐标。'
        h+='</p>'
        h+='<p>检测和跟踪主体后，融合 RTMW3D、ViTPose++、Multi-HMR 2 与 SAM 2.1 的多次观测。全序列优化同时考虑图像关键点、轮廓、肢段长度、关节运动、刀身方向、接冰和腾空。姿态包括 25 个身体标记、每手 21 个点、每脚刀尾到刀齿间 5 个刀弧采样。手指多数依赖几何补全。三维外观仅供识别方向和姿态。</p>'
        if self.film:
            h+='<p>本片另外标记了冰刀局部、部分支撑与遮挡关系，用于训练三个刀端检测器和局部复核。动作时刻由信号自动检测，再按原片复核部分边界和支撑。不能把含有这些标注的结果当作完全无人工先验的识别率。</p>'
        if self.local:
            h+='<h3>本片复核记录</h3>'
            h+=''.join('<p>'+escape(s)+'</p>' for s in self.local['notes'])
            h+=files('validation/program_review.json','validation/visual/index.html')
        h+='<p>身体中心取两耳及左右六对关节点的固定加权均值，权重和鞋刀几何见 <a href="schema.json">数组字典</a>。速度使用平滑后的中心差分。躯干转速对肩、髋方位的融合角进行 73 毫秒平滑并求导。刀速取刀尾与刀齿中点的运动，位置平滑标准差 31 毫秒。角度、位置和指数的导出小数位仅为复算保留。</p>'
        if self.source:
            h+='<h3>原片技术字幕索引</h3>'
            h+=table(['画面','原片文字','释义'],[(jump(x['frame'],None,'source'),escape(x['text']),escape(x.get('label') or x.get('tag',''))) for x in self.source])
            h+='<p class="fine">动作名称和等级取自转播技术字幕，显示帧通常晚于对应动作。未见字幕的动作按画面描述，不推定等级。</p>'
        h+='<h3>研究数据与核查</h3><p>需要逐帧复核时使用原片帧表。做数值研究时按采样序号排序，先过滤不可标定与插值时刻，保留切镜、遮挡、支撑难判和刀向敏感标记。图像支持指数未经概率校准。</p>'
        h+=files('pose.npz','schema.json','cameras.csv','motion.trc','markers.json','summary.json')
        if (self.path/'motion.c3d').exists():h+=files('motion.c3d')
        if (self.path/'motion.glb').exists():h+=files('motion.glb','scene.json')
        if self.check('invariants'):h+=files('validation/invariants.json')
        return h
    def build(self):
        css=Path(__file__).with_name('report.css').read_text('utf8')
        sections=[('概览','测量概览',self.main),('轨迹','滑行路线与速度',self.path_panel),
                  ('跳跃','跳跃与其他腾空',self.flight_panel),('旋转','旋转与支撑变化',self.spin_panel),
                  ('用刃与步法','双刀、用刃与步法',self.step_panel),('误差核查','影像与机位一致性',self.precision),
                  ('敏感性','结果受哪些假设影响',self.uncertainty),
                  ('研究选样','用刃辨识、切镜与研究选样',self.screening),
                  ('方法','方法与数据说明',self.methods)]
        if self.film and self.check('review_effect') and self.check('replication'):
            sections.insert(-1,('复算对照','复算、复核与局部歧义',self.comparisons))
        nav=''.join(f'<a href="#sec{i}">{t}</a>'for i,(t,_,_) in enumerate(sections,1))
        body=''.join(heading(i,name,fn())for i,(_,name,fn) in enumerate(sections,1))
        S=self.meta
        subject=escape(self.local['name']) if self.local else '花样滑冰'
        if self.local:
            nav='<a href="../../index.html">← 小项总览</a>'+nav+'<a href="validation/visual/index.html">投影复核</a>'
        html=f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'">
<title>{subject} · 运动分析报告</title><style>{css}</style></head>
<body><header><div><div><small>{subject}　/　单路转播三维重建</small><h1>冰场上的运动轨迹</h1>
<p>{fmtsec(S['duration'])}　·　{S.get('source_width',S['width'])} × {S.get('source_height',S['height'])}　·　{self.m['effective_samples']:,} 个去重画面　·　{self.m['rate_hz']:g} Hz 有效采样</p></div>
<a class="open" href="../replay/index.html">打开三维回放　↗</a></div></header>
<nav><div>{nav}<a href="../replay/index.html">回放 ↗</a></div></nav><main>{body}</main>
<footer>视频 SHA-256　{escape(S["sha256"])}<br>场地与姿态均为估计。原片显示帧号从 0 开始。点击图表与帧号可打开相应位置。</footer></body></html>'''
        path=self.path/'analysis.html'
        path.write_text(html,encoding='utf8')
        print('Report',path.name,len(html),'chars')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=Path('results'))
    Report(ap.parse_args().out).build()
