/* Live values, inspectable events and observation quality. All temporal links
 * use decoded source-frame numbers. User-provided labels are escaped. */
(() => {
  'use strict';
  const {s,d,a,$,on,emit,esc,escapeHTML:e,fixed,clock,clamp,steps,events,current,edgeName,viewNames,colors}=Ice;
  const icon=k=>Ice.icon(k);
  const sideName=v=>v==='L'?'左':v==='R'?'右':'';
  const labelSide=v=>v==='L'?'左刀':v==='R'?'右刀':v==='both'?'双刀':'不明';
  const direction=v=>v===1?'向前':v===-1?'向后':'难判';
  const sense=v=>v==='CW'?'顺时针':'逆时针';
  const z='<span class="muted">—</span>';
  const nr=(x,k=1)=>fixed(x,k);
  const detailRow=(name,v,unit='',color='')=>'<div class="detailRow"><span>'+name+'</span><strong class="'+color+'">'+v+(unit?'<small> '+unit+'</small>':'')+'</strong></div>';
  const aside=t=>'<p class="aside">'+t+'</p>';
  const title=t=>'<h4 class="sectionTitle">'+t+'</h4>';
  const landmarks=['鼻尖','左眼','右眼','左耳','右耳','左肩','右肩','左肘','右肘','左腕','右腕','左髋','右髋','左膝','右膝','左踝','右踝',
      '左鞋尖内侧','左鞋尖外侧','左鞋跟','右鞋尖内侧','右鞋尖外侧','右鞋跟','左掌','右掌','左刀尾','左刀齿','右刀尾','右刀齿'];
  const range=(p,q,k=2)=>nr(p,k)+' – '+nr(q,k);
  const stepText={transfer:'换脚',cross:'交叉换脚',turn:'前后转向',pivot:'轴转',series:'连续转体',change:'换刃',toe:'刀齿步',kneel:'跪滑'};
  const kinds={jump:'转体跳跃',spin:'旋转',hop:'短腾空',sequence:'接续步'};
  const code=x=>x.code||x.id;
  const color=x=>x.category||'sequence';
  const shortName=x=>x.type==='turn'?(x.support_detail==='single_likely'?'单足前后转向':'前后转向 · 支撑不明'):e(x.label);
  const link=(frame,label)=>'<button class="linkBtn" data-frame="'+frame+'">'+label+'<span>#'+frame+'</span></button>';
  const mainName=x=>x.category?e(x.label):sideName(x.side)+shortName(x);
  const find=c=>events.find(x=>x.code===c)||steps.find(x=>x.id===c);
  const eventChip=x=>'<span class="badge '+color(x)+'">'+e(code(x))+'</span>';
  function stepLabel(item){
    const head=mainName(item);
    return item.category?head:(item.previous_side?sideName(item.previous_side)+' → '+head:head);
  }
  function entry(x){
    let detail='';
    if(x.category==='jump'||x.category==='hop')detail=nr(x.duration_s,2)+' s · '+nr(x.air_horizontal_m,2)+' m';
    else if(x.category==='spin')detail=nr(Math.abs(x.turns),1)+' 圈 · '+nr(x.avg_rpm,0)+' rpm';
    else if(x.category==='sequence')detail=x.candidates+' 个候选 · '+nr(x.horizontal_path_m,1)+' m';
    else detail='#'+x.focus_frame+' · '+nr(x.focus_speed_mps,1)+' m/s';
    return '<button class="item" data-entry="'+e(code(x))+'"><span class="itemMain">'+eventChip(x)+'<span><b>'+stepLabel(x)+'</b><small>'+detail+'</small></span></span><time>'+clock(x.start_pts_s,1)+'</time>'+icon('arrow')+'</button>';
  }
  function footTile(n){
    const tag=n?'right':'left';
    const name=n?'右':'左';
    return '<div class="skate '+tag+'"><button data-foot="'+n+'" title="查看'+name+'刀特写"><span class="footHead"><b>'+name+'刀</b><small id="edge'+n+'"></small></span><svg viewBox="0 0 134 48" class="inclination" aria-hidden="true">'+
    '<path d="M9 40H125M67 9V40" stroke="#5b6d7d" stroke-width="1" stroke-dasharray="2 3" fill="none"/>'+
    '<path d="M38 40A29 29 0 0 1 96 40" stroke="#526677" opacity=".6" stroke-width="1" fill="none"/>'+
    '<path d="M13 40H121" stroke="#64798a" stroke-width="1"/>'+
    '<g id="razor'+n+'" transform="rotate(0 67 39)"><path d="M67 38V13 M56 13H78" stroke="currentColor" stroke-linecap="round" stroke-width="3.3"/><circle cx="67" cy="39" r="3.1" fill="currentColor" /></g>'+
    '<text id="tilt'+n+'" y="29" x="8" text-anchor="start" fill="currentColor" stroke="none" font-size="11" font-weight="600"></text></svg>'+
    '<div id="motion'+n+'" class="footDirection"></div></button>'+
    '<button class="footVal" data-metric="blade"><span>刀速</span><b id="blade'+n+'"></b></button>'+
    '<button class="footVal" data-metric="knee"><span>屈膝</span><b id="knee'+n+'"></b></button>'+
    '<button class="footVal" data-metric="air"><span>离冰</span><b id="air'+n+'"></b></button></div>';
  }
  function metric(key,label,id){
    return '<button class="metric" data-metric="'+key+'"><small>'+label+'</small><span id="'+id+'"></span></button>';
  }
  function liveMarkup(){
    return '<div class="liveHead"><div><i class="statusPoint"></i><b id="currentPhase"></b></div><div id="support" class="support"></div></div>'+
      '<div class="metrics">'+metric('speed','水平速度','speedN')+metric('speed','累计距离','distN')+
      metric('height','中心高度','heightN')+metric('spin','躯干转速','rpmN')+'</div>'+
      '<div class="kinLine"><span>躯干倾角 <b id="incline"></b></span><span>垂直速度 <b id="dz"></b></span></div>'+
      '<div class="subheading"><b>双刀状态</b><button data-metric="edge" title="显示用刃时间轴">用刃曲线 '+icon('chart')+'</button></div>'+
      '<div class="skates">'+footTile(0)+footTile(1)+'</div>'+
      '<button id="liveEvent" class="jumpTo"></button>'+
      '<button class="qualityLink" id="qualityLink">'+icon('info')+'<span id="liveWarning"></span>'+icon('arrow')+'</button>';
  }
  function eventDetails(x){
    const row=detailRow,kind=color(x),step=!!x.type;
    const list=step?steps:events;
    const i=list.indexOf(x);
    let html='<div class="eventNav"><button data-list="true">'+icon('back')+(step?'步法候选':'动作目录')+'</button><div><button data-action="prev" '+(!i?'disabled':'')+'>'+icon('prev')+'</button><span>'+(i+1)+' / '+list.length+'</span><button data-action="next" '+(i===list.length-1?'disabled':'')+'>'+icon('next')+'</button></div></div>'+
       '<div class="selectedEvent"><div>'+eventChip(x)+'<span>'+e(kinds[kind]||'步法')+(step?'候选':'')+'</span></div><h3>'+stepLabel(x)+'</h3>'+
       '<div class="timing">'+clock(x.start_pts_s,3)+' → '+clock(x.end_pts_s,3)+'<span>'+nr(x.duration_s,2)+' s</span></div>'+
       '<div class="buttons"><button class="replayOne" data-action="play">'+icon('loop')+'循环此段</button><button data-action="focus">'+icon('expand')+'放大时间轴</button></div></div>';
    const isAir=kind==='jump'||kind==='hop';
    html+='<div class="trilinks">'+link(x.start_frame,isAir?'离冰':'开始')+link(x.focus_frame,isAir?'最高点':kind==='spin'?'最快':'焦点')+link(x.end_frame,isAir?'落冰':'结束')+'</div>';
    if(isAir){
      const entry=x.approach,after=x.exit;
      html+=title('空中运动估计')+
        row('腾空时长',nr(x.duration_s,2),'s','mint')+row('边界扰动范围',range(...x.elapsed_bracket_s),'s')+
        row('水平位移',nr(x.air_horizontal_m,2),'m')+row('相对起跳上升',nr(x.center_rise_from_launch_m*100),'cm')+
        row('高于起落点连线',nr(x.rise_above_chord_m*100),'cm')+
        row('躯干空中转角',nr(x.rotation_turns,2),'圈')+row('边界扰动范围',range(...x.rotation_bracket_turns),'圈')+
        row('起跳前 / 落冰后',nr(x.entry_speed_mps,2)+' / '+nr(x.exit_speed_mps,2),'m/s')+
        title('起落冰附近')+row('起跳前滑行',sideName(entry.foot)+' · '+direction(entry.direction))+
        row('起跳前用刃',edgeName(entry.edge)+' '+nr(entry.angle_deg)+'°')+
        row('离冰前最后接触',labelSide(x.launch.dominant))+
        row('落冰支撑',labelSide(x.landing.dominant))+
        row('滑出用刃',edgeName(after.edge)+' '+nr(after.angle_deg)+'°')+
        row('落冰屈膝',nr(x.landing.knee_deg),'°')+
        row('落冰后最大屈膝',nr(x.max_landing_flexion_deg),'°')+
        link(x.max_flexion_frame,'查看屈膝峰值')+
        aside('腾空边界各扰动 ±'+nr(x.boundary_resolution_s*1000,0)+' 毫秒。高度受重力约束。躯干转角只计算起落冰之间的部分，不能用于周数或存周判定。');
      if(x.timing_reviewed)html+=aside('原片复核过起落点。自动定位为 #'+x.auto_takeoff+' → #'+x.auto_landing+'。');
      html+=Ice.timing.print(x);
    }else if(kind==='spin'){
      html+=title('绕竖轴的转体')+row('估计圈数',nr(Math.abs(x.turns),2),'圈','mint')+
        row('方向',sense(x.direction))+row('平均转速',nr(x.avg_rpm,0),'rpm')+row('峰值转速',nr(x.peak_rpm,0),'rpm')+
        row('支撑刀中心首尾偏移',nr(x.axis_end_to_end_m*100),'cm')+row('支撑刀中心 90% 半径',nr(x.axis_radius_p90_m*100),'cm')+
        row('最低骨盆高度',nr(x.lowest_pelvis_m*100),'cm')+title('支撑区间');
      for(const r of x.feet)html+=link(r.start_frame,labelSide(r.side)+'　'+nr(r.duration_s,2)+' s · '+nr(Math.abs(r.turns),2)+' 圈');
      html+=title('姿态区间');
      for(const r of x.phases)html+=link(r.start_frame,e(r.name)+'　'+nr(r.duration_s,2)+' s');
      if(x.recurrence.matches)html+=aside('从轮廓找到 '+x.recurrence.matches+' 对重复姿态，间隔内躯干转角中位数为 '+nr(x.recurrence.rotation_at_return.median,3)+' 圈。轮廓和模型来自同一画面。');
      html+=aside('圈数来自肩与髋横轴的合成角度。支撑刀中心经平滑，姿态区间按几何阈值划分。');
    }else if(!step){
      html+=title('步法候选')+row('估计水平距离',nr(x.horizontal_path_m),'m')+row('峰值速度',nr(x.peak_speed_mps,2),'m/s');
      for(const [key,val] of Object.entries(x.counts))html+=row(stepText[key],val,key==='series'?'段':'次');
      html+=aside('前后转向中约 '+x.single_turns+' 次符合单足条件。换脚与交叉换脚分开计数。不同类型可以同时发生。');
      const sens=d.checks.supportStudy;
      if(sens)html+=row('各组均检出的候选',sens.window.all_matched,'/ '+sens.window.candidates);
      const auto=d.events.steps.auto_density;
      if(auto)html+=aside('自动检测密集段 #'+auto.start_frame+' – #'+auto.end_frame+'。'+(x.boundary_review?'分析窗口按原片复核，裁判逐步边界未知。':''));
      html+='<button class="more" data-steps="window">查看 '+x.candidates+' 个候选 '+icon('arrow')+'</button>';
    }else{
      html+=title('动作特征')+row('候选质量指数',nr(x.quality_index,2))+
        row('焦点时速度',nr(x.focus_speed_mps,2),'m/s')+row('窗口内水平距离',nr(x.horizontal_path_m,2),'m');
      if('single_contact_share' in x)html+=row('转向',sense(x.direction))+
        row('单足接冰占比',nr(x.single_contact_share*100,0),'%')+row('刀头朝向变化',nr(x.heading_change_deg),'°')+
        row('前 / 后沿刀速度',nr(x.speed_before_mps,2)+' / '+nr(x.speed_after_mps,2),'m/s');
      if(x.before)html+=row('进入',labelSide(x.before.foot)+' · '+edgeName(x.before.edge))+row('滑出',labelSide(x.after.foot)+' · '+edgeName(x.after.edge));
      if('crossing_span_m' in x)html+=row('双刀同时接冰',x.double_support?'有':'未见')+row('横向交叠',nr(100*x.crossing_span_m),'cm');
      if(x.type==='series')html+=row('方向',sense(x.direction))+row('移动转体',nr(Math.abs(x.turns),2),'圈')+row('峰值转速',nr(x.peak_rpm,0),'rpm');
      if(x.type==='change')html+=row('用刃变化',edgeName(x.entry_edge)+' → '+edgeName(x.exit_edge))+row('侧倾中位数',nr(x.roll_before_deg)+'° → '+nr(x.roll_after_deg)+'°');
      if(x.type==='toe')html+=row('俯仰角',nr(x.pitch_deg),'°');
      if(x.type==='kneel')html+=row('双膝接冰',nr(x.both_s,2),'s')+row('最低骨盆高度',nr(x.lowest_hip_m*100),'cm');
      const study=d.checks.supportStudy;
      if(study){
        html+=title('接冰假设的影响')+row('再次检出',study.matched[x.id],' / '+study.count+' 组');
        html+=aside('固定姿态与腾空时序，改变触冰分数、左右偏好及换脚代价。同脚同类且焦点相差不超过 '+nr(study.threshold_s,2)+' 秒才记为匹配。');
      }
      html+=aside('自动候选依据接冰状态、刀向、速度和姿态变化。指数表示图像与模型的一致程度，不能解读为识别正确率。');
    }
    const score=d.events.source_graphics.find(r=>r.frame===x.score_frame);
    if(score)html+=title('原片字幕')+link(score.frame,e(score.text))+aside('动作名称和等级采用画面文字。起止时间来自运动检测和原片复核。');
    else if(!step)html+=aside('本段未见对应的技术字幕，标题为描述性标签。');
    return html;
  }
  const flags={
    65536:'特写段由相邻实测镜头续接，不计入统计',131072:'下肢被裁切，位置由骨长和支撑姿态推断',
    1:'特写镜头无场馆标定',2:'叠化过渡，无场地测量',4:'切镜附近，速度可能受影响',
    8:'低机位，纵深敏感',16:'高位画面，人物像素较少',32:'俯拍，垂直方向较弱',
    64:'身体影像支持较弱',128:'至少一只冰刀难以辨认',256:'接冰状态不明',512:'跪滑，膝部可能接冰',
    1024:'两个机位推断为同一时刻',2048:'推定缺帧附近，轨迹有插值',4096:'转播重复画面',16384:'刀向对观测选择敏感'
  };
  function poseFlags(){
    const mask=a.flags[s.j]|(s.f!==a.ids[s.j]?4096:0);
    const items=Object.keys(flags).filter(key=>mask&+key).map(key=>flags[key]);
    if(Ice.variants.active('clip')?.attention)items.unshift('720p 片段与全片拟合分歧较大');
    if(Ice.variants.active('automatic')?.attention)items.unshift('受动作复核影响较大');
    if(Ice.variants.active('rerun')?.attention)items.unshift('复算与本次结果分歧较大');
    if(a.edgeState&&a.valid[s.j])for(const i of [0,1]){
      const val=a.edgeState[2*s.u+i];
      if(val>0&&val<3)items.unshift((i?'右':'左')+'刀用刃对参数敏感');
    }
    const audit=d.checks.disputes?.[a.ids[s.j]];
    if(audit)items.unshift(audit==='side'?'左右脚与单帧抽查有分歧':'接冰脚数与单帧抽查有分歧');
    return items;
  }
  function issues(){
    const row=detailRow,t=title;
    const info=d.report.metrics,spot=d.checks.spot_report;
    let text='<div id="frameCheck"></div>'+t('本片测量范围')+
      row('有效采样率',nr(d.fps,2),'Hz')+
      row('原片帧数',s.n)+row('去重画面',a.ids.length)+row('有影像的场地采样',info.metric_observed)+
      row('插值采样',info.missing_capture_instants.length)+row('跨机位重合',info.overlap_pairs,'对')+
      row('有尺度分析时长',nr(info.duration_metric_s,2),'s')+
      row('累计水平距离',nr(info.horizontal_path_m),'m')+row('平均水平速度',nr(info.speed_mean_mps,2),'m/s')+
      link(info.peak_frame,'峰值 '+nr(info.peak_speed_mps,2)+' m/s')+
      aside('冰场按 '+nr(d.dim[0],1)+' × '+nr(d.dim[1],1)+' 米设定，圆角半径 '+nr(d.dim[2],2)+' 米。累计距离按身体加权中心的水平投影计算。');
    if(spot){
      text+=t('可见点复核 · 1920 × 1080')+
        row('可读身体点',spot.all.error_px.n+' / '+spot.possible_marks)+
        row('身体点误差中位数',nr(spot.all.error_px.median,2),'px')+
        row('身体点误差 90 分位',nr(spot.all.error_px.p90,2),'px')+
        row('在框长边 5% 以内',nr(100*spot.all.pck_05),'%')+
        row('刀端误差中位数',nr(spot.blade.readable.error_px.median,2),'px')+
        row('刀端误差 90 分位',nr(spot.blade.readable.error_px.p90,2),'px')+
        aside('同一原片上复核 '+spot.all.frames+' 帧，左右关节按最近匹配。刀端复核含 '+spot.blade.readable.frames+' 个留出可读局部，另有 '+spot.blade.unreadable+' 个难辨。二维投影误差无法说明纵深精度。');
    }
    const cross=d.checks.overlap_check;
    if(d.checks.stress){
      const h=d.checks.stress,[lo,hi]=h.path_scenario_range_m;
      text+=t('参数与观测敏感性')+
        row('全片路程范围',nr(lo)+' – '+nr(hi),'m')+
        row('内外刃采样',h.classified_inside_outside)+
        row('倾角同号',h.same_sign_samples)+
        row('各方案均达到角度阈值',h.consistently_beyond_threshold_samples)+
        aside('固定动作边界和支撑假设，改变相机、骨长、冰鞋和观测约束。阈值要求侧倾绝对值至少 7°、俯仰绝对值小于 11°。同号也可能受共同假设影响。');
    }
    if(cross){
      text+=t('切镜重合一致性')+
        row('位置差中位数',nr(100*cross.all.distance_m.median),'cm')+
        row('位置差 90 分位',nr(100*cross.all.distance_m.p90),'cm')+
        aside('假定相邻机位存在短时重合，用另标的 '+cross.all.distance_m.n+' 对可见点三角测量。共用相机标定，结果仅供局部比较。');
    }
    return text+t('适用边界')+
      aside('单视角的深度、手指、冰刀接触和刃角存在多解。接冰与用刃为模型假设。不得据此认定精确载荷、伤病风险、比赛等级或实验室动捕精度。');
  }
  function qualityNow(){
    const row=detailRow,ok=a.valid[s.j],q=5*s.j,f=poseFlags();
    const {j,u}=s;
    const cam=e(viewNames[d.labels[a.shot[j]]]||d.labels[a.shot[j]]);
    let body=title('当前画面 · '+cam)+
      '<div class="flags">'+(f.length?f.map(x=>'<span>'+x+'</span>').join(''):'<span class="normal">未触发额外提示</span>')+'</div>'+
      row('原片帧 / 时间',s.f+' · '+clock(a.ts[s.f],3))+
      row('去重画面 / 采样序号',j+' / '+u)+row('推测采样时刻',nr(u/d.fps,3),'s');
    if(ok){
      let evidence='';
      evidence+=row('坐标 X / Y',nr(a.root[u*3],2)+' / '+nr(a.root[u*3+1],2),'m')+
        row('一像素行的位置变化',nr(a.range[j]*100,2),'cm')+
        aside('把身体中心的冰面投影上下移动一像素，比较逆投影位置。此项描述相机几何敏感性。')+
        title('影像支持指数');
      const labels=['身体','左刀','右刀','左手','右手'];
      for(let i=0;i<labels.length;i++){
        const v=clamp(a.quality[q+i],0,1);
        evidence+='<div class="barRow"><span>'+labels[i]+'</span><span><i style="width:'+100*v+'%;background:'+(v<.42?'#eabf71':'#73cfbb')+'"></i></span><b>'+nr(v,2)+'</b></div>';
      }
      evidence+=aside('0 至 1 的启发式指数，只反映影像支持程度。高值也可能有深度或左右误判。');
      if(s.variant==='off')body+=evidence;
      const v=Ice.variants.active(s.variant==='off'?'automatic':s.variant);
      if(v){
        body+=title('对照 · '+e(v.label))+
          (v.refit?row('支撑假设固定',d.supportNames[a.contact[u]]):row('支撑 · 当前 / 对照',d.supportNames[a.contact[u]]+' / '+d.supportNames[v.support]))+
          row('中心位置差',nr(v.shift,2),'cm')+
          row('相对中心的关节平均差',nr(v.relative,2),'cm')+
          (v.speed==null?'':row('水平速度差',nr(Math.abs(v.speed),3),'m/s'))+
          row('左 / 右膝角度差',nr(Math.abs(v.kneeL))+'° / '+nr(Math.abs(v.kneeR))+'°')+
          aside('同一拍摄时刻的两次估计，差值取绝对值。'+
            (v.refit?e(v.description)+'以上相对主结果，投影使用原相机。':s.variant==='trial'?'在所选起落时刻重新拟合。对照仅覆盖腾空附近。':s.variant==='clip'?'片段缩到 720p，减少标定画面，去除动作复核。':s.variant==='rerun'?
            '同一原片与设置，从头复算。':'保留相机标定和刀端模型，去除动作复核。')+
            (s.variant==='off'?'在图层中开启对照骨架。':'粉紫色虚线表示对照骨架。'));
        if(v.refit&&v.refit!=='control'){
          const m=v.paired;
          body+=title('相对等预算续算')+
            row('中心位置差',nr(m[0],2),'cm')+
            row('局部最大差 · '+landmarks[m[1]],nr(m[2],2),'cm')+
            row('左 / 右刀侧倾差',nr(m[3])+'° / '+nr(m[4])+'°')+
            aside('两组均从相同姿态继续优化。局部差先扣除各自的身体中心，再比较 25 个身体点和 4 个刀端。离冰脚的侧倾差仅表示朝向差。刀身陡立时这项读数不稳定。');
        }
      }else if(s.variant!=='off'){
        body+=title('对照骨架')+aside(Ice.variants.status()||'此拍摄时刻无对照。点击「跳到示例」查看差异较大的时刻。');
      }
      if(s.variant!=='off')body+=evidence;
      if(a.leverage){
        let detail='';
        for(let i=0;i<2;i++){
          if(![1,2].includes(a.edge[2*u+i]))continue;
          const k=6*j+3*i;
          detail+=row((i?'右':'左')+'刀端 / 鞋 / 踝',[0,1,2].map(v=>nr(a.leverage[k+v],1)).join(' / '),'px');
        }
        if(detail)body+=title('侧倾反向时的投影位移')+detail+
          aside('固定刀弧中点和刀向，仅把侧倾反向。刀端取位移较大的一端。可在图层中开启反向侧倾假设，黄虚线表示假想投影。');
      }
      if(a.edgeState&&d.checks.stress){
        const pair=x=>nr(x[2*u])+'° / '+nr(x[2*u+1])+'°';
        const states=['未判内外刃','倾角异号','阈值敏感','角度稳定'];
        body+=title((Object.keys(d.checks.stress.cases).length-1)+' 组扰动 · 最大变化')+
          row('中心位移',nr(a.stressCentre[u]*100,2),'cm')+
          row('水平速度',nr(a.stressSpeed[u],3),'m/s')+
          row('左 / 右膝屈曲',pair(a.stressKnee))+
          row('左 / 右刀方向',pair(a.stressForward))+
          row('左 / 右刀侧倾',pair(a.stressRoll))+
          row('左 / 右刀用刃',states[a.edgeState[2*u]]+' / '+states[a.edgeState[2*u+1]])+
          aside('与等次数优化的对照组逐项比较。最大变化来自不同试验，不能解读为误差上限。');
      }
      if(d.report.blade_penalty_sensitivity_run)body+=title('去除刀端约束后')+
        row('身体中心位置差',nr(a.shift[u]*100,2),'cm')+
        row('左右刀轴夹角差',nr(a.delta[2*u])+'° / '+nr(a.delta[2*u+1])+'°')+
        row('左右侧倾差',nr(a.rollDelta[2*u])+'° / '+nr(a.rollDelta[2*u+1])+'°')+
        aside('从同一解移除刀端重投影项后再次优化，其余约束保留。差值描述模型敏感性。');
    }else body+=aside('镜头不足以确定冰面与选手相对位置。仅提供上半身近似和原片投影。');
    return body;
  }
  function fill(id,html){
    const el=$(id);if(el._html!==html){el.innerHTML=html;el._html=html;}
  }
  function cue(v,unit,k=1){
    return Number.isFinite(v)?'<b>'+nr(v,k)+'</b><small>'+unit+'</small>':'<b>—</b>';
  }
  function live(){
    const {j,u}=s,valid=!!a.valid[j];
    const phase=d.phaseNames[a.phase[u]];
    const item=current();
    fill('currentPhase',item&&item.category!=='sequence'?e(item.label):phase);
    fill('support',valid?e(d.supportNames[a.contact[u]]):'无测量');
    for(const [k,v,unit,digits] of [
      ['speedN',a.speed[u],'m/s',2],['distN',a.dist[u],'m',1],
      ['heightN',a.root[3*u+2],'m',2],['rpmN',a.spin[u],'rpm',0]
    ])fill(k,cue(valid?v:null,unit,digits));
    fill('incline',valid?nr(a.trunk[u])+'°':'—');
    fill('dz',valid?nr(a.vz[u],2)+' m/s':'—');
    for(let i=0;i<2;i++){
      const f=u*2+i,roll=a.roll[f],side=i===0?'left':'right';
      const fragile=a.edgeState&&a.edgeState[f]>0&&a.edgeState[f]<3;
      fill('edge'+i,e(d.edgeNames[a.edge[f]])+(fragile?'<span class="fragile" title="部分参数设置下未达到角度阈值"> *</span>':''));
      const show=valid&&a.touch[f];
      const theta=show?clamp(roll*(i===0?-1:1),-80,80):0;
      const tilt=$('tilt'+i),razor=$('razor'+i);
      tilt.textContent=show?nr(roll)+'°':'—';
      tilt.setAttribute('x',theta>0?6:128);tilt.setAttribute('text-anchor',theta>0?'start':'end');
      razor.setAttribute('transform','rotate('+theta+' 67 39)');razor.style.opacity=show?'1':'.24';
      fill('motion'+i,!valid?'无测量':show?(a.travel[f]?direction(a.travel[f])+'滑行':'方向难判'):a.edge[f]===6?'离冰中':'接冰难判');
      fill('blade'+i,valid?nr(a.bspd[f],2)+' <small>m/s</small>':'—');
      fill('knee'+i,valid?nr(a.knee[f])+'°':'—');
      fill('air'+i,valid?nr(100*a.height[f],1)+' <small>cm</small>':'—');
    }
    const next=events.find(e=>e.u0>u);
    const ev=item||next||events[events.length-1];
    if(ev){
      $('liveEvent').dataset.entry=code(ev);
      fill('liveEvent','<span class="muted">'+(item?'当前动作':next?'下一动作':'上一动作')+'</span>'+
        '<b>'+eventChip(ev)+' '+e(ev.label)+'</b>'+icon('arrow'));
    }else $('liveEvent').hidden=true;
    const warnings=poseFlags();
    fill('liveWarning',warnings.length?warnings[0]+(warnings.length>1?' · 另有 '+(warnings.length-1)+' 项':''):'单目估计 · 查看精度与限制');
    $('qualityLink').classList.toggle('warn',!!warnings.length);
  }
  class Panel {
    constructor(){
      $('dataPanel').innerHTML=liveMarkup();
      $('qualityPanel').innerHTML=issues();
      this.list();this.controls();
      on('frame',()=>this.refresh());
      on('event',x=>this.select(x));
      on('panel',()=>this.refresh());
      this.refresh();
    }
    refresh(){
      if(s.fullScreen)return;
      if(s.panel==='data')live();
      else if(s.panel==='quality')fill('frameCheck',qualityNow());
      else if(!s.selected){
        document.querySelectorAll('#eventPanel [data-entry]').forEach(row=>{
          const x=find(row.dataset.entry);
          if(x)row.classList.toggle('now',x.u0<=s.u&&s.u<=x.u1);
        });
      }
    }
    select(x,keepPosition=false){
      if(!x)return;
      s.selected=x;
      s.eventFilter=x.type?'steps':'main';
      const p=$('eventPanel');
      p.innerHTML=eventDetails(x);
      Ice.timing.mark();
      p.scrollTop=0;
      Ice.media.pause(false);
      if(s.loop)Ice.setLoop(0,s.latest,false);
      if(!keepPosition)Ice.media.seek(x.focus_frame);
      Ice.selectPanel('events');
    }
    list(){
      const prev=s.selected;
      s.selected=null;
      const p=$('eventPanel'),isSteps=s.eventFilter==='steps';
      const list=!isSteps?events:steps.filter(x=>s.stepFilter==='all'||(s.stepFilter==='window'?x.in_review_window:s.stepFilter===x.type));
      p.innerHTML='<div class="filterRow"><div class="tabstrip small"><button data-group="main" class="'+(!isSteps?'active':'')+'">主要动作</button><button data-group="steps" class="'+(isSteps?'active':'')+'">步法候选</button></div>'+
        (isSteps?'<div class="stepChooser"><select id="stepFilter" aria-label="步法筛选"><option value="window">接续步分析区间</option><option value="all">整段节目</option>'+
        Object.entries(stepText).map(([k,name])=>'<option value="'+k+'">全片 · '+name+'</option>').join('')+'</select><span>'+list.length+' 项</span></div>':'')+'</div>'+
        list.map(entry).join('')+aside(isSteps?'单击查看判据与原片。候选可能重叠，不宜作为裁判认定步数。':'点击动作可定位原片、循环区间或查看估计指标。字幕标签和自动检测结果分别标注。');
      p.scrollTop=0;
      if(isSteps)$('stepFilter').value=s.stepFilter;
      if(prev&&list.includes(prev)){
        const el=Array.from(p.querySelectorAll('[data-entry]')).find(el=>el.dataset.entry===code(prev));
        if(el)p.scrollTop=Math.max(0,el.offsetTop-134);
      }
      this.refresh();
    }
    controls(){
      $('qualityLink').onclick=()=>Ice.selectPanel('quality');
      $('inspector').addEventListener('change',ev=>{
        if(ev.target.id==='stepFilter'){s.stepFilter=ev.target.value;this.list();}
        if(ev.target.id==='timingMetric')Ice.timing.metric(ev.target.value);
      });
      $('inspector').addEventListener('click',ev=>{
        const target=ev.target.closest('button');
        if(!target)return;
        const k=target.dataset,x=s.selected;
        if(k.trial!=null){Ice.timing.open(x,k.trial,true);return;}
        if(k.entry){this.select(find(k.entry));return;}
        if(k.group){s.eventFilter=k.group;this.list();return;}
        if(k.steps){s.eventFilter='steps';s.stepFilter=k.steps;this.list();return;}
        if(k.list){this.list();return;}
        if(k.metric){emit('metric',k.metric);return;}
        if(k.foot!=null){Ice.camera(+k.foot?'right':'left');return;}
        const media=Ice.media;
        if(k.frame!=null){
          media.pause(false);if(s.loop)Ice.setLoop(s.begin,s.end,false);
          media.seek(+k.frame);return;
        }
        if(k.action&&x){
          if(k.action==='focus'){emit('focusRange',x.start_frame,x.end_frame);return;}
          if(k.action==='play'){
            const pad=(x.category==='spin'||x.category==='sequence')?.22:.52;
            const lo=nearestTime(x.start_pts_s-pad),hi=nearestTime(x.end_pts_s+pad);
            media.pause(false);Ice.setLoop(lo,hi);media.seek(lo);media.play();return;
          }
          const group=x.type?steps:events;
          this.select(group[group.indexOf(x)+(k.action==='next'?1:-1)]);
        }
      });
    }
  }
  const nearestTime=value=>Ice.nearest(value);
  Ice.Panel=Panel;
})();
