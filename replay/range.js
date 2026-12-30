/* User-selected intervals. One row per acquisition instant, including an
   explicit gap indicator. A camera-cut overlap counts once. */
(()=>{
  'use strict';
  const {a,d,s,$,clock,fixed,colors}=Ice;
  const feet=['L','R'];
  const number=(x,k=3)=>Number.isFinite(x)?+x.toFixed(k):'';
  function analyze(first,last,bridge=true){
    const src=new Map();
    let lo=Infinity,hi=-1,dup=0;
    const views=new Set();
    for(let f=first;f<=last;f++){
      const j=a.idx[f],u=a.take[j];views.add(j);
      if(!src.has(u))src.set(u,[]);
      src.get(u).push(f);
      lo=Math.min(lo,u);hi=Math.max(hi,u);
      if(f!==a.ids[j])dup++;
    }
    const list=[],counts=a.viewCount||a.approx;
    let gaps=0,continued=0;
    for(let u=lo;u<=hi;u++){
      if(!src.has(u)&&counts[u]!==0)continue;
      const frames=src.get(u)||[],missing=counts[u]===0;
      const closeup=!!(a.captureFlags?.[u]&65536);
      gaps+=+missing;continued+=+closeup;
      const ok=!!a.good[u]&&a.approx[u]>0;
      if(ok||bridge)list.push({u,frames,missing,closeup,ok});
    }
    const data=list.filter(t=>t.ok),anchors=data.filter(t=>!t.missing);
    const edge=feet.map(()=>Array(8).fill(0)),footpath=[0,0],touch=[0,0],time=[0,0];
    let ds=0,turn=0,pairs=0,runs=0,peak=null,spins=null,maxH=null;
    for(let n=0;n<list.length;n++){
      const rec=list[n],u=rec.u,v=u-1,prev=list[n-1];
      rec.joint=!!(rec.ok&&prev?.ok&&prev.u===v);
      if(!rec.ok)continue;
      if(rec.joint){
        pairs++;
        ds+=a.dist[u]-a.dist[v];
        turn+=a.yaw[u]-a.yaw[v];
      }else runs++;
      if(!rec.missing){
        if(peak===null||a.speed[u]>a.speed[peak.u])peak=rec;
        if(spins===null||Math.abs(a.spin[u])>Math.abs(a.spin[spins.u]))spins=rec;
        if(maxH===null||a.root[3*u+2]>a.root[3*maxH.u+2])maxH=rec;
      }
      for(let k=0;k<2;k++){
        const i=2*u+k;
        if(!a.touch[i])continue;
        if(!rec.missing){
          edge[k][a.edge[i]]++;touch[k]++;
        }
        if(rec.joint&&a.touch[i-2]){
          footpath[k]+=a.footPath[i]-a.footPath[i-2];
          time[k]++;
        }
      }
    }
    return {first,last,lo,hi,list,anchors,data,ds,turn:turn/(2*Math.PI),span:pairs/d.fps,runs,peak,spins,maxH,
      touch,edge,footpath,time,bridge,dup,overlap:views.size-src.size,missing:gaps,continued};
  }
  function csv(data){
    const names=['u','motion_s','source_frames_in_range','first_selected_pts_s','view_count_total','camera_count','interpolated','closeup','calibrated','included','connected_to_prev','centre_x_m','centre_y_m','centre_z_m','speed_mps','path_from_program_start_m','torso_rpm','support'];
    for(const k of feet)for(const key of ['contact','speed_mps','clearance_m','roll_out_deg','pitch_deg','knee_deg','edge','edge_index'])
      names.push(k+'_'+key);
    const matrix=[names.join(',')];
    for(const {u,frames,missing,closeup,ok,joint} of data.list){
      const row=[u,number(u/d.fps,6),frames.join('|'),frames.length?number(a.ts[frames[0]],6):'',
        (a.viewCount||a.approx)[u],a.approx[u],+missing,+closeup,+ok,+ok,+joint];
      if(ok){
        for(let k=0;k<3;k++)row.push(number(a.root[3*u+k]));
        row.push(number(a.speed[u]),number(a.dist[u]),number(a.spin[u],1),d.supportNames[a.contact[u]]);
        for(let k=0;k<2;k++){
          const i=2*u+k;
          row.push(missing?'':a.touch[i],number(a.bspd[i]),number(a.height[i]),number(a.roll[i],2),
            number(a.pitch[i],2),number(a.knee[i],2),missing?'':d.edgeCodes[a.edge[i]],missing?'':number(a.conf[i]));
        }
      }
      row.length=names.length;matrix.push(row.join(','));
    }
    return '\ufeff'+matrix.join('\r\n')+'\r\n';
  }
  function download(data){
    const url=URL.createObjectURL(new Blob([csv(data)],{type:'text/csv;charset=utf-8'}));
    const link=document.createElement('a');link.href=url;
    link.download='skating_'+data.first+'-'+data.last+(data.bridge?'':'_observed')+'.csv';
    link.click();setTimeout(()=>URL.revokeObjectURL(url),20000);
  }
  function draw(data){
    const [W,H]=[650,214],pad=20,canvas=$('rangeChart'),g=canvas.getContext('2d');
    canvas.width=W*2;canvas.height=H*2;g.scale(2,2);g.lineJoin='round';g.lineCap='round';
    const bbox=[Infinity,Infinity,-Infinity,-Infinity];
    function point(u,k){
      const i=6*u+3*k;
      return k<0?[a.center[2*u],a.center[2*u+1]]:[a.tip[i],a.tip[i+1]];
    }
    const use=(u,k)=>k<0||a.touch[u*2+k];
    for(const row of data.data)for(let k=-1;k<2;k++){
      if(!use(row.u,k))continue;
      const p=point(row.u,k);
      for(let i=0;i<2;i++){bbox[i]=Math.min(bbox[i],p[i]);bbox[i+2]=Math.max(bbox[i+2],p[i]);}
    }
    const scale=Math.min((W-2*pad)/Math.max(1.6,bbox[2]-bbox[0]),(H-2*pad)/Math.max(.7,bbox[3]-bbox[1]));
    const dx=(bbox[0]+bbox[2])/2,dy=(bbox[1]+bbox[3])/2;
    const coord=([x,y])=>[W/2+(x-dx)*scale,H/2-(y-dy)*scale];
    const grid=[.1,.2,.5,1,2,5,10,20,50,100].find(x=>x*scale>=35)||100;
    g.lineWidth=.85;
    for(let axis=0;axis<2;axis++){
      const mid=axis?dy:dx,span=(axis?H:W)*.5/scale;
      for(let i=Math.ceil((mid-span)/grid);i<=(mid+span)/grid;i++){
        g.strokeStyle=i===0?'#375066':'#213444';
        g.beginPath();
        const [x,y]=coord([i*grid,i*grid]);
        g.moveTo(axis?0:x,axis?y:0);g.lineTo(axis?W:x,axis?y:H);g.stroke();
      }
    }
    for(const k of [0,1,-1]){
      g.strokeStyle=k<0?'#72e0c3':colors[k];g.lineWidth=k<0?2.35:1.55;
      g.globalAlpha=k<0?.96:.83;
      g.beginPath();
      for(const r of data.data){
        const u=r.u;
        if(!use(u,k)||r.missing)continue;
        const link=r.joint&&a.approx[u-1]&&use(u-1,k);
        const xy=coord(point(u,k));
        if(link)g.lineTo(...xy);else g.moveTo(...xy);
      }
      g.stroke();
    }
    g.globalAlpha=1;g.font='bold 13px system-ui';g.textAlign='center';
    const first=data.anchors[0],last=data.anchors.at(-1);
    for(const [r,letter,color] of [[first,'A','#6fdac4'],[last,'B','#f6cc75']]){
      if(!r)continue;
      const p=coord(point(r.u,-1));
      g.fillStyle=color;g.beginPath();g.arc(...p,9.5,0,Math.PI*2);g.fill();
      g.fillStyle='#10202b';g.fillText(letter,p[0],p[1]+4);
    }
    $('rangeRuler').textContent='每格 '+(+grid.toFixed(2))+' m · 上方为 +Y';
  }
  function render(container,root){
    container.innerHTML='<form id="rangeEdit"><label>A <input id="rangeIn" type="number" min="0" max="'+s.latest+'" value="'+s.begin+'" required></label>'+
      '<label>B <input id="rangeOut" type="number" min="0" max="'+s.latest+'" value="'+s.end+'" required></label>'+
      '<button type="submit">更新区间</button><button type="button" id="rangeReset">全片</button>'+
      '<label><input id="rangeBridge" type="checkbox" checked>保留未测行</label><button type="button" id="rangeWatch">循环此段</button><button type="button" class="primary" id="rangeSave">导出 CSV</button></form>'+
      '<div id="rangeSummary"></div>'+
      '<p id="rangeNote">区间含首尾帧，重复帧和重叠机位只计一次。只统计连续标定时刻。保留未测行时，CSV 会标注特写续接和缺帧，测量字段留空。速度按连续实测段平滑。</p>';
    function show(){
      const z=analyze(s.begin,s.end,$('rangeBridge').checked);
      const {span,peak,spins,maxH}=z;
      $('rangeIn').value=z.first;$('rangeOut').value=z.last;
      const summary=$('rangeSummary');
      const head='<p>'+clock(a.ts[z.first],3)+' → '+clock(a.ts[z.last],3)+'　·　实测 '+z.anchors.length+' 个时刻　·　重复 '+z.dup+' 帧　·　重叠 '+z.overlap+'　·　缺帧 '+z.missing+'　·　特写续接 '+z.continued+'</p>';
      $('rangeSave').onclick=()=>download(z);
      $('rangeWatch').disabled=z.first===z.last;
      if(!peak){
        summary.innerHTML=head+'<p class="callout">该区间没有标定观测。可回放三维姿态，测量统计留空。</p>';
        return;
      }
      const fact=(k,x,u)=>'<div><span>'+k+'</span><b>'+fixed(x,2)+'</b> '+u+'</div>';
      const stat=(k,x,r)=>'<button data-sample="'+r.frames[0]+'">'+k+' <b>'+x+'</b><span>#'+r.frames[0]+'</span></button>';
      const foot=(text,get)=>'<tr><td>'+text+'</td>'+[0,1].map(k=>'<td>'+get(k)+'</td>').join('')+'</tr>';
      summary.innerHTML=head+'<div class="rangeFacts">'+fact('累计有效时长',span,'s')+fact('中心路程',z.ds,'m')+
        fact('平均水平速度',span?z.ds/span:NaN,'m/s')+fact('躯干净转动',z.turn,'圈')+'</div>'+
        '<canvas id="rangeChart" aria-label="区间局部俯视图"></canvas><div class="rangeLegend"><b>中心</b><span class="left">左刀接冰</span><span class="right">右刀接冰</span><span id="rangeRuler"></span></div>'+
        '<div class="rangePeaks">'+stat('最高水平速度',fixed(a.speed[peak.u],2)+' m/s',peak)+
        stat('最快转动',fixed(Math.abs(a.spin[spins.u]),1)+' rpm',spins)+stat('最高中心位置',fixed(a.root[3*maxH.u+2],2)+' m',maxH)+'</div>'+
        '<table class="rangeTable"><thead><tr><th>双刀估计</th><th class="left">左刀</th><th class="right">右刀</th></tr></thead><tbody>'+
        foot('连续接冰时长',k=>fixed(z.time[k]/d.fps,2)+' s')+foot('接冰路程',k=>fixed(z.footpath[k],2)+' m')+
        foot('有观测的接冰采样',k=>z.touch[k])+foot('外刃 / 内刃倾向',k=>z.edge[k][1]+' / '+z.edge[k][2])+
        foot('近平刃 / 刀齿 / 刀尾',k=>[3,4,7].map(i=>z.edge[k][i]).join(' / '))+foot('难判',k=>z.edge[k][5])+
        '</tbody></table><p>峰值和接冰采样计数仅采用有画面的时刻。接冰时长与路程只累计连续接冰的区间。侧倾取决于几何模型，无法从视频测量刃口载荷。CSV 采用回放精度，完整数组见 pose.npz。</p>';
      draw(z);
      summary.querySelectorAll('[data-sample]').forEach(el=>el.onclick=()=>{root.close();Ice.media.seek(+el.dataset.sample);});
    }
    $('rangeEdit').onsubmit=ev=>{ev.preventDefault();Ice.setLoop(+$('rangeIn').value,+$('rangeOut').value,s.loop);show();};
    $('rangeReset').onclick=()=>{Ice.setLoop(0,s.latest,false);show();};
    $('rangeWatch').onclick=()=>{root.close();Ice.setLoop(s.begin,s.end,true);Ice.media.seek(s.begin);Ice.media.play();};
    $('rangeBridge').onchange=show;
    show();
  }
  Ice.intervals={render,analyze,csv};
})();
