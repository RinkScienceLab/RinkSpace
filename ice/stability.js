const $=id=>document.getElementById(id);
const {cases,titles,names,u,frames,rate,cameras}=data;
const a={},len=u.length,rows=names.length;
for(const [name,text] of Object.entries(data.blocks)){
 const x=atob(text),v=new Uint8Array(x.length);
 for(let i=0;i<x.length;i++)v[i]=x.charCodeAt(i);
 a[name]=name.endsWith('case')?v:new Float32Array(v.buffer);
}
delete data.blocks;
const labels=['鼻尖','左眼','右眼','左耳','右耳','左肩','右肩','左肘','右肘','左腕','右腕','左髋','右髋','左膝','右膝','左踝','右踝','左鞋尖内侧','左鞋尖外侧','左鞋跟','右鞋尖内侧','右鞋尖外侧','右鞋跟','左掌','右掌','左刀尾','左刀齿','右刀尾','右刀齿'];
const views={main:'主机位',low:'低机位',wide:'高位全景',overhead:'俯拍机位'};
const keys=['max_relative_m','max_m','depth_component_m','transverse_component_m'];
const defs=['各自扣除身体中心，再取同一点在不同条件下的最大位置差。','在统一冰场坐标中，取各项变化相对等预算对照的最大位移。','将场地最大位移投到原相机视线，按投影长度着色。读数保留朝向。','取场地最大位移中垂直于原相机视线的分量长度。'];
const levels=[0,.5,1,2,4,8,16],palette=['#18364c','#225775','#218590','#3db2a9','#e6ca73','#f68c58','#db4864'];
const clamp=(x,l,h)=>Math.min(h,Math.max(x,l));
const cm=x=>(100*x).toFixed(2)+' cm';
const clock=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+(t%60).toFixed(2).padStart(5,'0');
const canvas=$('heat'),g=canvas.getContext('2d');
let at=0,node=0,mode=0,w,h,lo=0,hi=len-1,L=0,T=0,dx=0,dy=0,scale=1,unit=1,total=0,offset=0,hitmap=[];
const region=()=>Number($('window').value);
function bounds(force=false){
 const span=region();
 if(!span){lo=0;hi=len-1;return}
 if(!force&&lo<=at&&at<=hi)return;
 const n=Math.max(2,Math.round(span*rate));
 const start=clamp(u[at]-Math.floor(n/2),u[0],Math.max(u[0],u[len-1]-n+1));
 lo=Math.max(0,u.findIndex(i=>i>=start));
 hi=lo;
 while(hi+1<len&&u[hi+1]<start+n)hi++;
}
const rowAt=(i,k)=>i*rows+k;
function peak(kind){
 let best=-1,nt=at,np=node,series=a[keys[mode]];
 const f=kind==='columnPeak'?at:lo,t=kind==='columnPeak'?at:hi;
 const p=kind==='rowPeak'?node:0,q=kind==='rowPeak'?node:rows-1;
 for(let j=f;j<=t;j++)for(let k=p;k<=q;k++){
   const value=Math.abs(series[rowAt(j,k)]);
   if(value>best){best=value;nt=j;np=k}
 }
 at=nt;node=np;redraw();
}
function fill(el,v){$(el).textContent=v}
function anchor(i,c){
 const seek=frames[i];
 return '../replay/index.html?f='+seek+'&mode=split&cam=side&panel=quality'+(c?'&audit=refit_'+c:'');
}
function info(){
 const j=rowAt(at,node),k=mode===0?a.max_relative_case[j]:a.max_case[j];
 const aim=c=>titles[c][0];
 fill('who',labels[node]+' · '+(views[cameras[at]]||cameras[at]));
 fill('source','#'+frames[at]+' ↗');
 fill('case',aim(k)+'　'+titles[k][1]);
 fill('worldCase',aim(a.max_case[j])+' · 相对对照');
 fill('localCase',aim(a.max_relative_case[j])+' · 相对对照');
 fill('peakVal',cm(a[keys[mode]][j]));
 fill('world',cm(a.max_m[j]));fill('along',cm(a.depth_component_m[j]));fill('across',cm(a.transverse_component_m[j]));
 fill('relative',cm(a.max_relative_m[j]));
 $('times').innerHTML='<span>采样 '+u[at]+'</span><span>'+clock(u[at]/rate)+'</span>';
 $('source').href=anchor(at,null);
 $('jump').href=anchor(at,cases[k]);
 $('jumpSecondary').href=anchor(at,'control');
 $('pos').value=at;
 $('point').value=node;
 $('what').innerText=defs[mode];
 [...$('mode').children].forEach((x,i)=>x.setAttribute('aria-pressed',i===mode?'true':'false'));
 document.body.dataset.u=u[at];
 document.body.dataset.node=names[node];
 document.body.dataset.case=cases[k];
}
function draw(){
 w=Math.floor(canvas.clientWidth);
 if(!w)return;
 const compact=w<670;
 T=35;L=compact?70:85;
 const right=13;
 dy=compact?16:clamp(Math.floor((innerHeight-265)/rows),16,24);
 h=T+dy*rows+31;
 const pw=w-L-right;
 canvas.style.height=h+'px';
 const dpr=Math.min(2,devicePixelRatio||1);
 canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
 g.setTransform(dpr,0,0,dpr,0,0);
 g.fillStyle='#0d1c27';g.fillRect(0,0,w,h);
 scale=u[hi]-u[lo]+1;unit=Math.min(scale,pw);dx=pw/unit;total=unit*rows;
 const value=a[keys[mode]];
 hitmap=new Int32Array(total).fill(-1);
 const bin=i=>Math.min(unit-1,Math.floor((u[i]-u[lo])*unit/scale));
 for(let i=lo;i<=hi;i++){
   const x=bin(i)*rows;
   for(let k=0;k<rows;k++){
     const old=hitmap[x+k];
     if(old===-1||Math.abs(value[rowAt(old,k)])<Math.abs(value[rowAt(i,k)]))hitmap[x+k]=i;
   }
 }
 g.fillStyle='#030b11';g.fillRect(L,T,pw,rows*dy);
 for(let col=0;col<unit;col++){
   const x=L+col*dx;
   for(let k=0;k<rows;k++){
     const i=hitmap[col*rows+k];if(i===-1)continue;
     let limit=0,b=Math.abs(value[rowAt(i,k)])*100;
     while(limit+1<levels.length&&b>=levels[limit+1])limit++;
     g.fillStyle=palette[limit];g.fillRect(x,T+k*dy,dx+.45,dy-.7);
   }
 }
 const font=(compact?'11':'12')+'px "Segoe UI","Microsoft YaHei",sans-serif';
 g.font=font;g.textBaseline='middle';
 g.textAlign='right';
 for(let k=0;k<rows;k++){
   if([5,11,17,23,25].includes(k)){g.fillStyle='#081826';g.fillRect(L,T+k*dy-1,pw,1.7)}
   g.fillStyle=k===node?'#fff9ad':names[k][0]==='L'?'#ffb28b':names[k][0]==='R'?'#86d9ff':'#ecf9ff';
   g.fillText(labels[k],L-9,T+k*dy+dy*.5);
 }
 let first=lo,alt=false;
 for(let j=lo+1;j<=hi+1;j++){
   if(j<=hi&&cameras[j]===cameras[first])continue;
   const x=L+(u[first]-u[lo])*pw/scale,X=L+((j>hi?u[hi]+1:u[j])-u[lo])*pw/scale;
   g.fillStyle=alt?'#22465b':'#153547';
   g.fillRect(x,7,X-x-1,21);
   const title=views[cameras[first]]||cameras[first];
   g.textAlign='center';g.fillStyle='#cee4f1';
   if(X-x>g.measureText(title).width+9)g.fillText(title,(x+X)/2,17);
   if(j<=hi){g.fillStyle='#ecfbff66';g.fillRect(X-1,T,1,dy*rows)}
   first=j;alt=!alt;
 }
 let n=Math.max(1,Math.floor(pw/90));
 for(let i=0;i<=n;i++){
   const x=L+pw*i/n,ts=(u[lo]+(scale-1)*i/n)/rate;
   g.fillStyle='#a0bacb';g.textAlign=i===0?'left':i===n?'right':'center';g.fillText(clock(ts),x,h-14);
 }
 const x=L+bin(at)*dx,y=T+node*dy;
 g.fillStyle='#ffffff34';g.fillRect(x,T,Math.max(dx,1),rows*dy);
 g.fillStyle='#ffffff30';g.fillRect(L,y,pw,dy);
 const ww=Math.max(dx,7),xx=clamp(x+dx/2-ww/2,L,L+pw-ww);
 g.strokeStyle='#061724';g.lineWidth=4;g.strokeRect(xx,y+1,ww,dy-2);
 g.strokeStyle='#ffffff';g.lineWidth=1.8;g.strokeRect(xx,y+1,ww,dy-2);
}
function redraw(){bounds();info();draw()}
function select(ev){
 const r=canvas.getBoundingClientRect(),k=Math.floor((ev.clientY-r.top-T)/dy);
 if(k<0||k>=rows)return;
 const x=ev.clientX-r.left;
 if(x<L){node=k;redraw();return}
 const bin=Math.floor((x-L)/dx);
 if(bin<0||bin>=unit)return;
 const pick=hitmap[bin*rows+k];
 if(pick>=0){node=k;at=pick;redraw()}
}
canvas.onclick=select;
canvas.onkeydown=ev=>{
 if(!['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Home','End'].includes(ev.key))return;
 ev.preventDefault();
 if(ev.key==='Home')at=0;
 if(ev.key==='End')at=len-1;
 at=clamp(at+(ev.key==='ArrowRight')-(ev.key==='ArrowLeft'),0,len-1);
 node=clamp(node+(ev.key==='ArrowDown')-(ev.key==='ArrowUp'),0,rows-1);
 redraw();
};
$('point').innerHTML=labels.map((name,k)=>'<option value="'+k+'">'+name+'</option>').join('');
$('point').onchange=e=>{node=+e.target.value;redraw()};
$('legend').innerHTML=levels.map((v,k)=>'<span><i style="background:'+palette[k]+'"></i>'+v+(k===levels.length-1?' + cm':' – '+levels[k+1])+'</span>').join('');
$('pos').max=len-1;
$('pos').oninput=e=>{at=+e.target.value;redraw()};
$('prev').onclick=()=>{at=Math.max(0,at-1);redraw()};
$('next').onclick=()=>{at=Math.min(len-1,at+1);redraw()};
$('window').onchange=()=>{bounds(true);redraw()};
[...$('mode').children].forEach((el,i)=>el.onclick=()=>{mode=i;redraw()});
for(const k of ['peak','rowPeak','columnPeak'])$(k).onclick=()=>peak(k);
fill('count',(cases.length-1)+' 组扰动　·　'+rows+' 个标记　·　'+len.toLocaleString('zh-CN')+' 个拍摄时刻');
window.addEventListener('resize',draw);
const param=new URL(location.href).searchParams,index=frames.indexOf(Number(param.get('f')));
if(index>=0&&param.has('f')){at=index;node=Math.max(0,names.indexOf(param.get('point')));redraw()}
else peak('peak');
document.documentElement.dataset.ready='true';
