/* Event-local boundary perturbations. Always leave the underlying main fit intact. */
(()=>{
  'use strict';
  const {s,d,$,fixed}=Ice;
  const config={
    center_rise_m:['上升量 · cm',100,1],
    chord_rise_m:['相对连线 · cm',100,1],
    rotation_turns:['躯干转角 · 圈',1,2],
    duration_s:['腾空时间 · s',1,2],
    air_horizontal_m:['水平跨度 · m',1,2],
    boundary_body_wrms_px:['身体残差 · px',1,1],
    boundary_blade_wrms_px:['刀端残差 · px',1,1]
  };
  let kind='center_rise_m';
  const lookup=x=>x&&d.checks.boundary?.events.find(t=>t.start_f===x.start_frame&&t.code===x.code);
  const active=t=>s.variant==='trial'&&Ice.variants.sets.trial?.event===t;
  const choice=t=>active(t)?Ice.variants.sets.trial.row:t.control;
  const number=x=>x>0?'+'+x:x<0?'−'+(-x):'0';
  const desc=r=>'起跳 '+number(r.launch_shift)+'，落冰 '+number(r.landing_shift);
  const render=r=>{
    const v=r[kind],[,scale,nd]=config[kind];
    return Number.isFinite(v)?fixed(v*scale,nd):'—';
  };
  function buttons(t){
    let body='<small>起＼落</small>';
    for(const i of [-1,0,1])body+='<small>'+number(i)+'</small>';
    for(const i of [-1,0,1]){
      body+='<small>'+number(i)+'</small>';
      for(const j of [-1,0,1]){
        const r=t.trials.find(x=>x.launch_shift===i&&x.landing_shift===j);
        const name=desc(r)+'，'+config[kind][0]+'　'+render(r);
        body+='<button data-trial="'+r.case+'" title="'+name+'" aria-label="'+name+'">'+render(r)+'</button>';
      }
    }
    return body;
  }
  function extra(t){
    return t.trials.length>9?'<button class="extraTrial" data-trial="9">单独测试自动定位　#'+t.trials[9].takeoff_f+' → #'+t.trials[9].landing_f+'</button>':'';
  }
  function summary(t){
    const r=choice(t);
    const link=(f,tag)=>'<button data-frame="'+f+'">'+tag+' #'+f+'</button>';
    return '<div class="trialFocus">'+(active(t)?'对照 · '+desc(r):'原边界复算')+'</div>'+
      '<div class="trialLinks">'+link(r.takeoff_f,'起跳')+link(r.landing_f,'落冰')+'</div>'+
      '<div class="trialNums">'+fixed(100*r.center_rise_m,1)+' cm　'+fixed(r.rotation_turns,2)+' 圈　'+fixed(r.duration_s,2)+' s</div>';
  }
  function print(x){
    const t=lookup(x);if(!t)return '';
    const options=Object.entries(config).map(([key,[label]])=>'<option value="'+key+'"'+(kind===key?' selected':'')+'>'+label+'</option>').join('');
    return '<div id="timingTest"><h4 class="sectionTitle">起落点试验<select id="timingMetric" aria-label="复算对照指标">'+options+'</select></h4>'+
     '<p class="aside">每行调整起跳，每列调整落冰。±1 表示前后 '+fixed(1000/d.fps,0)+' 毫秒。点一个数，查看该组重算骨架。</p>'+
     '<div id="timingCells">'+buttons(t)+'</div>'+extra(t)+'<div id="timingSummary">'+summary(t)+'</div>'+
     '<p class="aside">中间格在原边界继续优化，和主结果可能略有不同。粉紫虚线仅覆盖动作附近。残差相对参与拟合的图像点计算，不能单独用于选择正确时刻。</p></div>';
  }
  function mark(){
    const t=lookup(s.selected);
    const box=$('timingTest');if(!t||!box)return;
    const k=active(t)?choice(t).case:-1;
    for(const el of box.querySelectorAll('[data-trial]'))el.setAttribute('aria-pressed',String(+el.dataset.trial===k));
    $('timingSummary').innerHTML=summary(t);
  }
  function metric(key){
    const t=lookup(s.selected);if(!t||!Object.hasOwn(config,key))return;
    kind=key;$('timingCells').innerHTML=buttons(t);mark();
  }
  function open(x,id,manual=false){
    const t=lookup(x);if(!t||!/^[0-9]+$/.test(id))return;
    const row=t.trials.find(r=>r.case===+id);
    if(!row)return;
    Ice.media.pause(false);
    if(manual&&s.loop&&(row.takeoff_f<s.begin||row.landing_f>s.end))Ice.setLoop(0,s.latest,false);
    if(!manual){s.crop='body';s.sourceBones=true;}
    Ice.variants.trial(t,row);
    if(s.u<t.first_u||s.u>t.last_u)Ice.media.seek(row.takeoff_f);
    if(!manual&&$('timingTest'))$('timingTest').scrollIntoView({block:'nearest'});
  }
  Ice.timing={print,metric,mark,open};
})();
