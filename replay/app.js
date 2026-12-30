/* Page wiring, keyboard access and offline use. */
(() => {
  'use strict';
  if(!window.Ice)return;
  const {a,d,s,$,emit,on,events,steps,fixed,clock,clamp,original,nearest,escapeHTML:esc,viewNames,canvas2d}=Ice;
  const glyphs={
    play:'M6 4L20 12 6 20Z',pause:'M6 4H10V20H6ZM14 4H18V20H14Z',
    stepNext:'M5 5L15 12 5 19ZM18 5V19',stepBack:'M19 5L9 12 19 19ZM6 5V19',
    prev:'M19 6L12 12 19 18M12 6L5 12 12 18',next:'M5 6L12 12 5 18M12 6L19 12 12 18',
    loop:'M19 9V7A2 2 0 0 0 17 5H5L8 2M5 5L8 8M5 15V17A2 2 0 0 0 7 19H19L16 22M19 19L16 16',
    mute:'M3 9H7L12 5V19L7 15H3ZM16 9L22 15M16 15L22 9',
    volume:'M3 9H7L12 5V19L7 15H3ZM16 8Q20 12 16 16M19 5Q26 12 19 19',
    pulse:'M2 12H7L10 4 14 20 17 12H22',list:'M7 6H21M7 12H21M7 18H21M3 6H3.5M3 12H3.5M3 18H3.5',
    check:'M12 2L20 5V11C20 16 17 19 12 22 7 19 4 16 4 11V5ZM8.6 12L11 14.5 16 9',
    chart:'M3 4V20H21M6 15L11 10 14 13 21 5',
    layers:'M12 3L22 8 12 13 2 8ZM2 12L12 17 22 12M2 16L12 21 22 16',
    focus:'M3 9V4H8M16 4H21V9M21 15V20H16M8 20H3V15M16 12A4 4 0 1 1 8 12 4 4 0 1 1 16 12Z',
    down:'M6 9L12 15 18 9',up:'M6 15L12 9 18 15',plus:'M5 12H19M12 5V19',minus:'M5 12H19',
    rink:'M9 5H15A7 7 0 0 1 15 19H9A7 7 0 0 1 9 5ZM12 5V19M15 12A3 3 0 1 1 9 12 3 3 0 1 1 15 12Z',
    cube:'M3 7L12 2 21 7V17L12 22 3 17ZM3 7L12 12 21 7M12 12V22',
    top:'M3 10L12 5 21 10 12 15ZM3 14L12 19 21 14M12 2V10M9 7L12 10 15 7',
    side:'M5 3V21M3 21H21M9 12H21M17 8L21 12 17 16',
    skate:'M4 4H11V9L14 12 20 14V16H4ZM8 16V20M16 16V20M2 20H19Q22 20 22 17M8 9H11M9 12H13',
    video:'M3 6H16V18H3ZM16 10L22 7V17L16 14Z',
    pip:'M3 4H21V20H3ZM11 11H19V17H11Z',split:'M3 4H21V20H3ZM12 4V20',
    overlay:'M3 3H16V16H3ZM8 8H21V21H8Z',
    x:'M6 6L18 18M6 18L18 6',reset:'M4 10A8 8 0 1 1 5 17M4 4V10H10',
    help:'M22 12A10 10 0 1 1 2 12 10 10 0 1 1 22 12ZM9 9A3 3 0 1 1 13 12Q12 12.5 12 14M12 17H12.1',
    download:'M12 3V15M7 10L12 15 17 10M4 15V20H20V15',
    pose:'M14 4A2 2 0 1 1 10 4 2 2 0 1 1 14 4ZM12 7L11 14M3 6L11 9 20 6M6 21L11 14 17 21',
    crop:'M5 3V17Q5 19 7 19H21M3 5H17Q19 5 19 7V21',
    expand:'M14 3H21V10M21 3L14 10M3 14V21H10M3 21L10 14',
    maximize:'M4 9V4H9M15 4H20V9M20 15V20H15M9 20H4V15',
    time:'M21 12A9 9 0 1 1 3 12 9 9 0 1 1 21 12ZM12 7V12L16 14',
    arrow:'M8 5L15 12 8 19',back:'M16 5L9 12 16 19',link:'M6 18L18 6M7 6H18V17',
    info:'M22 12A10 10 0 1 1 2 12 10 10 0 1 1 22 12ZM12 11V17M12 7V7.2'
  };
  function icon(name){
    return '<svg viewBox="0 0 24 24" fill="'+(['play','pause'].includes(name)?'currentColor':'none')+'" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+glyphs[name]+'"/></svg>';
  }
  Ice.icon=icon;
  document.querySelectorAll('i[data-icon]').forEach(el=>{el.outerHTML=icon(el.dataset.icon);});
  const all=(query,fn)=>document.querySelectorAll(query).forEach(fn);
  let note;
  on('notice',text=>{
    clearTimeout(note);$('notice').textContent=text;$('notice').hidden=false;
    note=setTimeout(()=>$('notice').hidden=true,3000);
  });
  const views={follow:'跟随',top:'俯视',rink:'全场',feet:'双刀',left:'左刀',right:'右刀',broadcast:'转播机位',side:'侧视'};
  const options=['mode','camera','model','panel'];
  const active=(el,v)=>{el.classList.toggle('active',v);el.setAttribute('aria-pressed',String(v));};
  function toggleMenu(id,open){
    const el=$(id),btn=id==='layerMenu'?$('layers'):$('chooseView');
    if(open===undefined)open=el.hidden;
    if(open)toggleMenu(id==='layerMenu'?'viewMenu':'layerMenu',false);
    el.hidden=!open;btn.setAttribute('aria-expanded',String(open));active(btn,open);
  }
  const hideMenus=()=>{toggleMenu('layerMenu',false);toggleMenu('viewMenu',false);};
  function ui(){
    for(const key of options)all('[data-'+key+']',el=>{
      if(el.tagName==='BUTTON')active(el,el.dataset[key]===s[key==='camera'?'cam':key]);
    });
    all('[data-option]',el=>el.checked=!!s[el.dataset.option]);
    $('viewName').textContent=views[s.cam];
    $('viewer').dataset.mode=s.mode;
    $('viewer').dataset.camera=s.cam;
    $('keyPeak').textContent=fixed(d.report.metrics.peak_speed_mps,2);
    $('speedKey').hidden=s.fallback||s.cam!=='rink'||s.path==='off'||!a.valid[s.j];
    $('mapWrap').hidden=!s.map||s.cam==='rink'||!a.valid[s.j];
    $('navPad').hidden=s.cam==='broadcast';
    $('mapUnits').textContent=+fixed(d.dim[0],2)+' × '+(+fixed(d.dim[1],2))+' m';
    $('rate').value=s.rate<1?String(s.rate).slice(1):String(s.rate);
    $('play').innerHTML=icon(s.playing?'pause':'play');
    $('mute').innerHTML=icon($('video').muted?'mute':'volume');
    $('opacity').value=$('blend').value=Math.round(s.opacity*100);
    $('shade').value=Math.round(s.sourceShade*100);$('trail').value=s.path;
    $('previous').title=($('stepping').value==='source'?'上一原片帧':'上一采样时刻')+'　←';
    $('next').title=($('stepping').value==='source'?'下一原片帧':'下一采样时刻')+'　→';
    for(const el of [$('quickBones'),$('filmBones')])active(el,s.sourceBones);
    for(const el of [$('crop'),$('zoomFilm')])active(el,s.crop!=='fit');
    $('clearLoop').hidden=s.begin===0&&s.end===s.latest;
    $('markIn').title='设为循环起点　I　'+clock(a.ts[s.begin]);
    $('markOut').title='设为循环终点　O　'+clock(a.ts[s.end]);
    active($('markIn'),s.begin!==0);active($('markOut'),s.end!==s.latest);
    active($('loop'),s.loop);
    $('loop').title=(s.loop?'关闭':'开启')+'循环　L　'+clock(a.ts[s.begin])+' → '+clock(a.ts[s.end]);
    $('app').classList.toggle('wide',s.fullScreen);
    active($('fitScreen'),s.fullScreen);
    for(const v of ['data','events','quality'])$(v.replace('events','event')+'Panel').hidden=s.panel!==v;
    refresh();
  }
  function refresh(){
    $('clock').textContent=clock(a.ts[s.f],3);
    $('frame').textContent='#'+s.f;
    $('repeat').hidden=s.f===a.ids[s.j];
    $('mapWrap').hidden=!s.map||s.cam==='rink'||!a.valid[s.j];
    const film=viewNames[d.labels[a.shot[s.j]]]||d.labels[a.shot[s.j]];
    $('overlayTitle').textContent=(a.valid[s.j]?film:'近景 / 过渡')+' · #'+s.f;
    $('worldNote').hidden=!!a.valid[s.j]&&!s.fallback;
    $('worldNote').textContent=!a.valid[s.j]?(a.visible?.[s.u]?'特写续接 · 不计入测量':a.localBody?.[s.j]?'局部全身示意 · 无冰场测量':'仅保留上半身示意 · 无冰场测量'):'当前使用兼容骨架视图';
  }
  on('ui',ui);on('frame',refresh);
  function updateView(){ui();emit('resize');emit('panel');}
  function mode(v){
    if(v===s.mode)return;
    if(v==='fusion'){
      s.prevOpacity=s.opacity;s.prevBones=s.sourceBones;
      s.sourceBones=false;s.opacity=s.fusionOpacity??.58;
    }else if(s.mode==='fusion'){
      s.fusionOpacity=s.opacity;s.opacity=s.prevOpacity??.94;s.sourceBones=s.prevBones??true;
    }
    hideMenus();s.mode=v;updateView();
  }
  function camera(v){
    if(s.mode==='fusion'||s.mode==='source')mode('inset');
    s.cam=v;hideMenus();emit('camera',v);updateView();
  }
  function selectPanel(v){
    s.panel=v;if(s.fullScreen)s.fullScreen=false;
    updateView();
  }
  function setLoop(x,y,loop=true){
    s.begin=clamp(Math.min(x,y),0,s.latest);s.end=clamp(Math.max(x,y),0,s.latest);
    s.loop=loop&&s.end>s.begin;
    if(s.loop&&s.playing&&(s.f<s.begin||s.f>s.end))Ice.media.seek(s.begin);
    emit('ui');emit('chart');
  }
  Object.assign(Ice,{setLoop,camera,mode,selectPanel});
  function insetControls(){
    const header=$('movieHeader'),box=$('movie'),screen=$('viewer');
    let gesture=null,place=null;
    const draw=()=>{
      if(s.mode!=='inset'||!place){
        box.style.removeProperty('right');box.style.removeProperty('bottom');return;
      }
      const w=screen.clientWidth-box.offsetWidth,h=screen.clientHeight-box.offsetHeight;
      box.style.right=Math.round(clamp(w*place[0],5,w-5))+'px';
      box.style.bottom=Math.round(clamp(h*place[1],5,h-49))+'px';
    };
    header.addEventListener('pointerdown',ev=>{
      if(s.mode!=='inset'||ev.target.closest('button')||ev.button!==0)return;
      const rect=box.getBoundingClientRect();
      gesture={id:ev.pointerId,x:rect.right-ev.clientX,y:rect.bottom-ev.clientY};
      header.setPointerCapture(ev.pointerId);
    });
    header.addEventListener('pointermove',ev=>{
      if(!gesture||gesture.id!==ev.pointerId)return;
      const wrap=screen.getBoundingClientRect();
      place=[(wrap.right-ev.clientX-gesture.x)/Math.max(1,wrap.width-box.offsetWidth),
             (wrap.bottom-ev.clientY-gesture.y)/Math.max(1,wrap.height-box.offsetHeight)];
      draw();
    });
    header.addEventListener('lostpointercapture',()=>gesture=null);
    header.addEventListener('dblclick',ev=>{
      if(ev.target.closest('button'))return;
      place=gesture=null;draw();
    });
    on('resize',draw);
    on('frame',()=>{if(s.cam==='rink')$('speedKey').hidden=s.fallback||s.path==='off'||!a.valid[s.j];});
  }
  function connect(){
    insetControls();
    const m=Ice.media;
    const hook=(id,action)=>$(id).addEventListener('click',action);
    const toggleFull=()=>{s.fullScreen=!s.fullScreen;hideMenus();updateView();};
    const bones=()=>{s.sourceBones=!s.sourceBones;ui();emit('image');};
    const crop=()=>{
      s.crop=s.crop==='fit'?'body':s.crop==='body'?'feet':'fit';ui();emit('image');
      emit('notice',({body:'跟随人物',feet:'跟随双刀',fit:'原始画幅'})[s.crop]);
    };
    function nextEvent(sign){
      const list=sign<0?[...events].reverse():events;
      const e=list.find(e=>(e.focus_frame-s.f)*sign>1);
      if(e)emit('event',e);
      else{m.pause(false);m.seek(sign>0?s.latest:0);}
    }
    for(const [id,fn] of Object.entries({
      chooseView:()=>toggleMenu('viewMenu'),layers:()=>toggleMenu('layerMenu'),closeLayers:hideMenus,
      play:()=>m.toggle(),jumpBack:()=>nextEvent(-1),jumpNext:()=>nextEvent(1),
      previous:ev=>m.step(-1,ev.altKey),next:ev=>m.step(1,ev.altKey),
      mute:()=>m.v.muted=!m.v.muted,
      quickBones:bones,filmBones:bones,crop,zoomFilm:crop,fitScreen:toggleFull,
      expandSource:()=>mode(s.mode==='inset'?'split':'source'),
      zoomIn:()=>emit('zoom',.825),zoomOut:()=>emit('zoom',1.22),reset:()=>emit('reset'),
      markIn:()=>setLoop(s.f,s.end>s.f?s.end:s.latest,s.loop),
      markOut:()=>setLoop(s.begin<s.f?s.begin:0,s.f,true),
      loop:()=>setLoop(s.begin,s.end,!s.loop),clearLoop:()=>setLoop(0,s.latest,false),
      frame:()=>dialog('position'),editTime:()=>dialog('position'),help:()=>dialog('help'),files:()=>dialog('files'),interval:()=>dialog('interval'),
      closeModal:()=>$('modal').close()
    }))hook(id,fn);
    const compare=$('hold');
    const peek=x=>{s.peek=x;$('viewer').classList.toggle('peeking',x);emit('image');};
    compare.onpointerdown=ev=>{compare.setPointerCapture(ev.pointerId);peek(true);};
    for(const e of ['pointerup','lostpointercapture','pointercancel'])compare.addEventListener(e,()=>peek(false));
    all('button[data-mode]',el=>el.onclick=()=>mode(el.dataset.mode));
    all('button[data-camera]',el=>el.onclick=()=>camera(el.dataset.camera));
    all('button[data-panel]',el=>el.onclick=()=>selectPanel(el.dataset.panel));
    all('button[data-model]',el=>el.onclick=()=>{s.model=el.dataset.model;ui();emit('render');});
    all('input[data-option]',el=>el.onchange=()=>{s[el.dataset.option]=el.checked;updateView();});
    $('trail').onchange=ev=>{s.path=ev.target.value;emit('render');};
    $('stepping').onchange=ui;
    $('rate').onchange=ev=>m.rate(+ev.target.value);
    for(const id of ['blend','opacity','shade'])$(id).oninput=ev=>{
      s[id==='shade'?'sourceShade':'opacity']=ev.target.value/100;ui();emit('image');emit('render');
    };
    $('compare').ondblclick=()=>mode(s.mode==='source'?'inset':'source');
    document.addEventListener('pointerdown',ev=>{
      if(!ev.target.closest('.popover,#layers,#chooseView'))hideMenus();
    });
    $('modal').addEventListener('pointerdown',ev=>{if(ev.target===$('modal')){
      const b=$('modal').getBoundingClientRect();
      if(ev.clientX<b.left||ev.clientX>b.right||ev.clientY<b.top||ev.clientY>b.bottom)$('modal').close();
    }});
    document.addEventListener('keydown',ev=>{
      if($('modal').open||ev.metaKey||ev.ctrlKey)return;
      const k=ev.key.toLowerCase();
      if(['INPUT','TEXTAREA','SELECT'].includes(ev.target.tagName)&&k!=='escape'&&k!==' ')return;
      if(k===' ')m.toggle();
      else if(k==='arrowright'||k==='arrowleft'||k===','||k==='.'){
        const sign=k==='arrowright'||k==='.'?1:-1;
        ev.shiftKey?nextEvent(sign):m.step(sign,ev.altKey);
      }else if(k==='home'||k==='end'){m.pause(false);m.seek(k==='home'?0:s.latest);}
      else if(k==='escape'){hideMenus();if(s.fullScreen)toggleFull();}
      else if(/^[1-8]$/.test(k))camera(['','follow','rink','top','feet','left','right','broadcast','side'][+k]);
      else if(k==='?')dialog('help');
      else if(k==='g')dialog('position');
      else if(k==='d')dialog('interval');
      else if(k==='r')emit('reset');
      else if(k==='b')bones();
      else if(k==='f')toggleFull();
      else if(k==='m')$('mute').click();
      else if(k==='i')$('markIn').click();
      else if(k==='o')$('markOut').click();
      else if(k==='l')$('loop').click();
      else if(k==='['||k===']'){
        const r=$('rate');r.selectedIndex=clamp(r.selectedIndex+(k===']'?1:-1),0,r.options.length-1);m.rate(+r.value);
      }else return;
      ev.preventDefault();
    });
  }

  function dialog(kind){
    const root=$('modal'),body=$('modalBody');
    Ice.media.pause();hideMenus();
    $('modalTitle').textContent=({help:'操作与读数说明',files:'分析数据',position:'定位原片',interval:'区间统计 · 原片帧号'})[kind];
    if(kind==='interval')Ice.intervals.render(body,root);
    else if(kind==='help'){
      const keys=[
        ['空格','播放或暂停'],['←  →','按所选单位逐帧移动'],['Alt + ←  →','临时切换逐帧单位'],['Shift + ←  →','上一或下一主要动作'],
        ['Home / End','片头或片尾'],['G','输入原片时间或帧号'],['1 – 8','切换相机与单刀特写'],['R','重置当前视角'],
        ['I / O','设置 A、B 循环点'],['D','区间统计和 CSV 导出'],['L','开关循环'],['[   ]','减速或加速'],['M','静音开关'],
        ['B','切换原片上的骨架'],['F','展开或收起回放区域']
      ];
      body.innerHTML='<p class="callout">这是单路转播的运动估计。场地按 '+(+fixed(d.dim[0],2))+' × '+(+fixed(d.dim[1],2))+' 米建模。没有实测尺寸、同步多机位或测力数据，无法保证实验室精度。</p>'+
        '<h3>控制画面</h3><p>拖动人物所在画面改变视角，右键或按住 Shift 拖动可平移，滚轮或双指缩放。双击可重置。全场小图支持点选轨迹。点原片的取景图标，可在原始构图、人物和双刀间切换。按住“按住看原片”可暂时隐藏叠加。</p>'+
        '<p>默认定位到 #'+d.start+(d.display_window?'，播放至 #'+d.display_window.clip_frames[1]+'。特写续接不计入实测指标。':'。')+'按 Home 可查看原片开头。#'+s.first+' 是第一个具有场地坐标的原片帧。可拖动画中画标题栏，双击标题栏还原。人物、面部、服饰和冰鞋造型均为示意。'+(d.charts.length?'冰面图案由原片拼接。':'')+'围板和背景用于辨认方向。</p>'+
        '<h3>找到动作</h3><p>点动作标记可查看详情和循环动作，自动在前后保留一小段。滚轮缩放时间轴，按住 Shift 拖动设置区间。按 D 可统计区间、查看局部轨迹和导出 CSV。点时间读数可直接输入帧号。所有原片帧号从 0 开始，包含转播重复画面。采样帧模式按推定拍摄顺序步进，跨切镜可能跳过重复画面或切回较早的帧号。</p>'+
        '<h3>解释数据</h3><p>身体中心是关节加权代理点，累计距离是平滑后中心在水平面内的路程。正转速表示从上方看逆时针。刀速取刀尾和刀齿中点的水平速度。左刀为橙色，右刀为蓝色，黄色小点表示估计的接冰位置。</p>'+
        '<p>接冰刀侧倾角向外为正。用刃时间轴中，蓝色为外刃倾向，橙色为内刃倾向，灰白为近平刃，金色为刀齿，紫色为刀尾，深灰为难判，暗底为离冰或缺测。图层中的检测点与轮廓来自同一原片，均可能误检。</p>'+
        (d.checks.stress?'<p>用刃旁的星号和用刃图底部的金色短线，表示部分敏感性试验下未能保持原有角度阈值。请在核查面板查看差值。</p>':'')+
        (a.mirrored?'<p>图层中的“反向侧倾假设”仅在判为内刃或外刃时显示。橙色或蓝色实线为原解，黄虚线把侧倾反向，其余刀向不变。两个圆点是冰鞋中心与踝点。这个局部试验没有重新求解关节运动。</p>':'')+
        (d.checks.boundary?'<p>在腾空动作详情底部的「起落点试验」里选择指标。行是起跳，列是落冰。点选任意单元格，查看该组重算的粉紫色骨架。原片帧号和主结果始终保留。</p>':'')+
        (a.automaticIdx?'<p>在图层里选取对照骨架，粉紫色虚线同时投到原片和三维画面。未复核版本移除了动作、支撑和抓握复核。全片复算沿用复核信息。720p 片段使用较少的标定帧，未加载动作复核。核查面板显示差值。</p>':'')+
        (d.checks.variants?.refit_control?'<p>对照骨架的「参数扰动」分组保留相同动作时序和接冰假设。核查面板分开列出与主结果、等预算续算的差异，便于比较不同条件的影响。</p>':'')+
        '<h3>快捷键</h3><div class="shortcuts">'+keys.map(([k,v])=>'<div><kbd>'+esc(k)+'</kbd><span>'+v+'</span></div>').join('')+'</div>';
    }else if(kind==='files'){
      const list=[
        ['analysis.html','图文报告','可打印的分析结果与测量边界'],
        ['source_frames.csv','逐帧数据','原始 PTS、重复帧和动作指标'],
        ['capture.csv','拍摄时间序列','按估计采样时刻排列'],
        ['skates.csv','双刀运动','刀端、刀轴、速度、用刃与接冰'],
        ['body.csv','全身坐标','25 个关节和身体标记点'],
        ['hands.csv','双手与手指','每侧 21 点与图像支持指数'],
        ['jumps.csv','跳跃与短腾空','自动边界、空中运动、落冰屈膝'],
        ['spins.csv','旋转','圈数、转速与支撑刀中心变化'],
        ['steps.csv','步法候选','时间窗、动作特征和图像支持'],
        ['glides.csv','接冰区间','接冰路程、转向和用刃比例'],
        ['cameras.csv','转播相机','逐观测帧的内外参数'],
        ['pose.npz','完整数组','全身、手指、冰刀和二维证据'],
        ['schema.json','数组字典','编码、单位与形状'],
        ['motion.trc','TRC 点轨迹','以米为单位，Z 轴向上'],
        ['events.json','全部动作','含子阶段、来源与检测细节']
      ];
      if(d.hasScene)list.splice(1,0,['motion.glb','可导入的三维动画','米制标记、骨架与冰场，含两台相机']);
      if(d.hasC3D)list.splice(-1,0,['motion.c3d','C3D 点轨迹','以毫米为单位，Z 轴向上']);
      if(d.checks.supportStudy)list.push(['support_sensitivity.csv','接冰判定敏感性','逐时刻对比八组接冰假设'],
        ['step_sensitivity.csv','步法稳定性','各候选的匹配次数与焦点变化']);
      if(d.checks.auto)list.push(['review_effect.csv','复核影响','保留相机标定，移除动作复核后的逐时刻差异'],
        ['automatic/pose.npz','未复核对照','移除动作复核后重新求解的全套数组'],
        ['automatic/events.json','未复核动作','自动检测和估计的动作与区间']);
      if(a.rerunIdx)list.push(['variants.npz','对照骨架','从头复算和两个 720p 片段的三维坐标与运动数据'],
        ['replication.csv','复算差异','位置、支撑、速度与膝角的逐时刻对照']);
      if(d.checks.boundary)list.push(['boundary_refits.csv','起落点试验','改变起跳和落冰边界后的重算结果']);
      if(d.checks.variants?.refit_control)list.push(['refits.npz','参数扰动 · 各组姿态','逐关节、刀端、中心和朝向，按方案和拍摄时刻存储'],
        ['landmarks.csv','逐点敏感性','各点世界位置和相对身体中心的最大差值，包含沿视线的分量']);
      if(d.checks.curvature)list.push(['flight_curvature.csv','腾空曲线核查','放开重力约束的二维检测点拟合']);
      if(d.checks.screen)list.splice(4,0,['research_selection.csv','研究筛选表','速度、接冰和用刃的选样示例'],
        ['edge_observability.csv','用刃辨识条件','侧倾反向时各点的投影及残差']);
      if(d.checks.stress)list.splice(5,0,['sensitivity.csv','逐时刻敏感性','改变先验后的位置、角度与用刃变化'],
        ['event_sensitivity.csv','动作敏感性','跳跃与旋转在不同方案下的读数']);
      list.splice(8,0,['spin_phases.csv','旋转姿态','分段时长、姿态和角速度'],['spin_feet.csv','旋转支撑','换脚和支撑区间']);
      body.innerHTML='<p class="callout">'+esc(d.profile.source)+'　·　'+d.report.metrics.effective_samples+' 个去重画面　·　'+nrHz(d.fps)+' Hz<br>已保存在回放同级的 results 目录。数据受冰场尺度、单视角深度和时序假设限制。</p>'+
        '<div class="downloads">'+list.map(([file,title,desc])=>'<a href="'+esc(d.output+'/'+file)+'" '+(file.endsWith('.html')?'target="_blank" rel="noopener"':'download')+'><b>'+title+'</b><small>'+desc+'</small><span>'+file+icon('link')+'</span></a>').join('')+'</div>';
    }else{
      body.innerHTML='<form id="positionForm"><label for="location">原片帧号 0 – '+s.latest+'，或输入 分:秒.毫秒</label>'+
        '<div class="jumpField"><input type="text" id="location" autocomplete="off" value="'+s.f+'"><button type="submit" class="primary">定位</button></div>'+
        '<p id="locResult">当前 '+clock(a.ts[s.f],3)+' · #'+s.f+'</p><div class="shortcuts">'+
        '<button type="button" data-dst="0">从片头开始</button><button type="button" data-dst="'+s.first+'">首个场地帧</button></div></form>';
      const go=f=>{root.close();Ice.media.seek(f);};
      all('[data-dst]',b=>b.onclick=()=>go(+b.dataset.dst));
      $('positionForm').onsubmit=ev=>{
        ev.preventDefault();
        const value=$('location').value.trim().replace('：',':').replace(/^#/,'');
        let f=NaN;
        if(/^\d+$/.test(value))f=+value;
        else if(/^\d+:\d{1,2}(\.\d+)?$/.test(value)){
          const [m,sec]=value.split(':').map(Number),t=m*60+sec;
          if(sec<60&&t<=d.profile.duration)f=nearest(t);
        }
        if(Number.isInteger(f)&&f>=0&&f<s.n)go(f);
        else $('locResult').textContent='请输入范围内的帧号或时间，例如 00:28.867。';
      };
    }
    root.className=kind;root.showModal();body.scrollTop=0;
    if(kind==='position'){$('location').focus();$('location').select();}
  }
  const nrHz=x=>+fixed(x,3);
  function start(){
    const query=new URLSearchParams(location.search);
    if(!a.mirrored)document.querySelector('[data-option="sourceRoll"]').parentNode.hidden=true;
    if(query.get('audit')==='roll'&&a.mirrored){
      s.sourceRoll=true;s.sourceBones=false;s.crop='feet';
    }
    const target=query.has('event')?[...events,...steps].find(r=>(r.code||r.id)===query.get('event')):null;
    const frameParam=k=>query.has(k)&&/^\d+$/.test(query.get(k))&&+query.get(k)<=s.latest;
    if(frameParam('f'))activeFromUrl(+query.get('f'));
    else if(target)activeFromUrl(target.focus_frame);
    Ice.variants.setup(query);
    $('duration').textContent=' / '+clock(d.profile.duration,3);
    try{Ice.stage=new Ice.Stage();}
    catch(e){
      console.warn(String(e));
      s.fallback=true;
      $('stage').hidden=true;$('backup').hidden=false;
      if(Ice.Fallback)Ice.stage=new Ice.Fallback();
      else mode('source');
      emit('notice','未能启用 WebGL，已切至兼容视图');
    }
    Ice.media=new Ice.Media();
    if(Ice.Panel)Ice.panel=new Ice.Panel();
    if(Ice.Strip)Ice.strip=new Ice.Strip();
    connect();updateView();
    const ro=new ResizeObserver(()=>emit('resize'));
    for(const id of ['world','film','chartParent','map'])ro.observe($(id));
    if(Object.hasOwn(views,query.get('cam')))camera(query.get('cam'));
    if(query.has('mode')&&['inset','split','source','fusion','model'].includes(query.get('mode')))mode(query.get('mode'));
    if(target)Ice.panel.select(target,true);
    if(target&&query.has('trial'))Ice.timing.open(target,query.get('trial'));
    if(query.get('panel')==='quality')selectPanel('quality');
    if(frameParam('a')&&frameParam('b'))setLoop(+query.get('a'),+query.get('b'),true);
    $('startup').hidden=true;
    document.documentElement.dataset.ready='true';
  }
  function activeFromUrl(f){s.f=clamp(Math.round(f),0,s.latest);s.j=a.idx[s.f];s.u=a.take[s.j];}
  start();
})();
