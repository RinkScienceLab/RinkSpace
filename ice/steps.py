"""Operational step and glide definitions, independent of broadcast labels.

These candidates describe observable changes of support, travel or blade heading.
A particular federation's turn type or level cannot be inferred from them.
"""
import numpy as np
from scipy.ndimage import binary_closing,binary_dilation,gaussian_filter1d
from scipy.signal import find_peaks
from .technique import *
from .contact import decode
STEP_NAMES={'transfer':'换脚','cross':'交叉换脚','turn':'前后转向','pivot':'轴转候选',
            'series':'连续移动转体','change':'同足换刃','toe':'刀齿步候选','kneel':'跪滑'}
def close(mask,n):
    if n<2:return mask
    return binary_closing(mask,structure=np.ones(n,bool))
def side_info(p,i,leg,first,last):
    a=i+round(p.hz*first)
    b=i+round(p.hz*last)
    return approach(p,a,b,leg)
def candidate(p,typ,a,b,i,side,weight,**details):
    return dict(**span(p,a,b,i),type=typ,label=STEP_NAMES[typ],side='LR'[side] if side in (0,1) else '',
                in_review_window=bool(p.step[i]),quality_index=float(np.clip(weight,.0,1.)),
                horizontal_path_m=float(p.distance[b]-p.distance[a]),focus_speed_mps=float(p.speed[i]),
                center_xy=p.root[i,:2],**details)

def usable(p):
    # Exclude the approach/exit of the known aerial elements and sustained spins.
    high=(p.spin>0)|(p.flight>0)
    ban=maximum_filter1d(high.astype('u1'),filtered_n(p,.49))>0
    knee=maximum_filter1d(p.near.any(1).astype('u1'),filtered_n(p,.21))>0
    return p.good&(p.K.count>0)&~ban&~knee&(p.speed>.30)

def load_path(p):
    # Dominance used to locate a possible weight transfer. Keep the two-blade
    # configuration whenever the dynamic heuristic cannot order it.
    cost=np.zeros((len(p.time),3))
    prob=smooth(p.preference,.046*p.hz).clip(0,1)
    cost[:,0]=2.6*clipped(.80-prob)
    cost[:,1]=2.6*clipped(prob-.20)
    cost[:,2]=np.maximum(0.,(abs(prob-.5)-.19)*4.1)
    cost[:,0]+=~p.touch[:,0]*8.
    cost[:,1]+=~p.touch[:,1]*8.
    cost[:,2]+=(~p.touch.all(1))*3.
    cost[~p.touch.any(1)]=[40.,40.,0.]
    cost[p.K.count==0]=0.
    base=np.array([[0.,2.45,1.56],[2.45,0.,1.56],[1.56,1.56,0.]])
    # The evidence accumulates once per sample. A switch must therefore
    # cost the same amount of evidence *in seconds* at every rate.
    penalty=np.broadcast_to(base*(p.hz/25.),(len(cost)-1,3,3))
    state,_=decode(cost,penalty)
    return state

def glides(p):
    rows=[]
    for foot in [0,1]:
        for a,r in ranges(p.touch[:,foot]):
            if r-a<2:continue
            b=r-1
            j=np.arange(a,r)
            arc=p.ice_length[b,foot]-p.ice_length[a,foot]
            edges=p.edge[j,foot]
            row=dict(**span(p,a,b),side='LR'[foot],contact_path_m=arc,including_spin=bool((p.spin[j]>0).any()),
                     speed_mean_mps=float(np.mean(p.blade_speed[j,foot])),speed_max_mps=float(np.max(p.blade_speed[j,foot])),
                     direction_change_deg=float(p.heading[b,foot]-p.heading[a,foot]),inside_fraction=np.mean(edges==2),
                     outside_fraction=np.mean(edges==1),near_flat_fraction=np.mean(edges==3),toe_fraction=np.mean(edges==4),
                     unclear_fraction=np.mean(edges==5),pitch_median_deg=np.median(p.pitch[j,foot]),roll_median_deg=np.median(p.roll[j,foot]),
                     agreement_index=np.mean(p.edge_q[j,foot]))
            rows.append(row)
    return sorted(rows,key=lambda x:x['u0'])

def changes(p,valid,dominant):
    # Stable single/dominant phases. A double support can connect two phases.
    sep=dot(p.xyz[:,15]-p.xyz[:,16],p.pelvis)
    out=[]
    for e,f in ranges(valid):
        cand=[]
        for v,w,side in by_category(dominant[e:f]):
            if side==2 or w-v<samples(p,.12):continue
            a,b=e+v,e+w-1
            if cand and cand[-1][2]==side:
                cand[-1][1]=b
            else:cand.append([a,b,int(side)])
        for (a,b,old),(c,d,new) in zip(cand,cand[1:]):
            if c-b>samples(p,1.07):continue
            j=np.arange(max(a,b-samples(p,.15)),min(d,c+samples(p,.15))+1)
            if len(j)<2:continue
            i=int(j[np.argmin(abs(p.preference[j]-.5)+.1*abs(j-(b+c)*.5)/len(j))])
            x=j[sep[j]<-.027*p.s]
            crossing=len(x)>=samples(p,.068)
            # Crossing flags are descriptive; an acrobatic leg swing is not
            # sufficient without an inferred change of contact as well.
            overlap=bool(np.any(p.touch[j].all(1)))
            clarity=.43*(p.conf[b,old]+p.conf[c,new])+.14*float(overlap)
            if not (p.support[a:b+1]==old+1).any():clarity*=.76
            if not (p.support[c:d+1]==new+1).any():clarity*=.76
            out.append(candidate(p,'cross' if crossing else 'transfer',int(j[0]),int(j[-1]),i,new,clarity,
                  previous_side='LR'[old],crossing_span_m=float(max(0.,-sep[j].min())),double_support=overlap,
                  before=approach(p,max(a,b-samples(p,.24)),b+1,old),
                  after=approach(p,c,min(d+1,c+samples(p,.24)+1),new)))
    return out

def series(p,valid):
    intervals=[]
    for sign in (1,-1):
        on=(p.rps*sign>.98)&valid
        for a,b in ranges(close(on,samples(p,.14))&valid):
            if b-a<samples(p,.33):continue
            while a>0 and valid[a-1] and p.rps[a-1]*sign>.66:a-=1
            while b<len(on) and valid[b] and p.rps[b]*sign>.66:b+=1
            b-=1
            turns=(p.yaw_s[b]-p.yaw_s[a])/TAU
            if turns*sign<1.12 or p.distance[b]-p.distance[a]<.45:continue
            i=a+int(np.argmax(abs(p.rps[a:b+1])))
            seconds=p.touch[a:b+1].mean(0)
            foot=int(seconds.argmax())
            if np.min(seconds)>.77:foot=None
            weight=p.yaw_q[a:b+1].mean()*(.74+.26*seconds.max())
            row=candidate(p,'series',a,b,i,foot,weight,turns=turns,peak_rpm=abs(p.rps[i])*60.,
                          direction='CCW' if turns>0 else 'CW')
            intervals.append(row)
    return intervals

def turn_steps(p,valid,bursts):
    items=[]
    exclude=np.zeros(len(valid),bool)
    for d in bursts:exclude[d['u0']:d['u1']+1]=True
    for foot in [0,1]:
        v=smooth(p.along[:,foot],p.hz*.052)
        y=smooth(p.heading[:,foot].astype(float),p.hz*.032)
        spin=derivative(y,p.hz)
        for start,stop in ranges(p.touch[:,foot]&valid):
            if stop-start<samples(p,.23):continue
            # Local reversal of forward/backward travel with a large yaw excursion.
            peaks=find_peaks(abs(spin[start:stop]),distance=samples(p,.21),height=222.,prominence=66.)[0]+start
            for i in peaks:
                if exclude[i]:continue
                l=max(start,i-samples(p,.27));r=min(stop-1,i+samples(p,.27))
                gap=samples(p,.08)
                if i-l<gap or r-i<gap:continue
                before=np.median(v[l:i-gap+1])
                after=np.median(v[i+gap:r+1])
                diff=y[r]-y[l]
                if abs(diff)<103. or abs(diff)>277.:continue
                if diff*spin[i]<0:continue
                reversal=(before*after<0 and min(abs(before),abs(after))>.47)
                active=(p.support[l:r+1]==foot+1).mean()
                if active<.18 and not reversal:continue
                single=(p.support[l:r+1]==foot+1)
                if (not reversal) and (abs(diff)<149. or np.max(abs(spin[l:r+1]))<379.):continue
                conf=p.edge_q[l:r+1,foot].mean()*(.57+.43*active)
                left=approach(p,l,i-gap+1,foot)
                right=approach(p,i+gap,r+1,foot)
                if not reversal:conf*=.70
                support_known=bool(active>=.70 and (p.support[i]==foot+1))
                consistent=left['edge'] in ('inside','outside') and right['edge'] in ('inside','outside')
                items.append(candidate(p,'turn' if reversal else 'pivot',l,r,i,foot,conf,
                    heading_change_deg=float(diff),peak_rate_dps=float(spin[i]),direction='CCW' if diff>0 else 'CW',
                    before=left,after=right,travel_reversal=bool(reversal),
                    support_detail='single_likely' if support_known else 'shared_or_unclear',
                    edge_detail=('same' if left['edge']==right['edge'] else 'changed') if consistent else 'unclear',
                    single_contact_share=float(single.mean()),speed_before_mps=before,speed_after_mps=after))
    # Two simultaneously touching feet can describe a single turning action.
    out=[]
    for e in sorted(items,key=lambda x:-x['quality_index']):
        if any(abs(f['u']-e['u'])<samples(p,.20) for f in out):continue
        out.append(e)
    return out
def other_steps(p,valid,turns):
    items=[]
    omit=np.zeros(len(p.time),bool)
    for e in turns:omit[e['u0']:e['u1']+1]=True
    for foot in [0,1]:
        active=p.touch[:,foot]&valid
        x=smooth(p.roll[:,foot],p.hz*.039)
        for a,b in ranges(active):
            k=np.arange(a,b)
            runs=[]
            for start,end,typ in by_category(p.edge[k,foot]):
                if typ not in (1,2) or end-start<samples(p,.13):continue
                begin,last=a+start,a+end-1
                if runs and runs[-1][2]==typ:runs[-1][1]=last
                else:runs.append([begin,last,typ])
            for (l,m,s),(n,r,t) in zip(runs,runs[1:]):
                if n-m>samples(p,.41):continue
                j=np.arange(m,n+1)
                i=j[np.argmin(abs(x[j]))]
                if omit[i]:continue
                aa=max(l,m-samples(p,.16));bb=min(r,n+samples(p,.16))
                if abs(p.heading[aa,foot]-p.heading[bb,foot])>95.:continue
                if abs(np.mean(x[aa:m+1])-np.mean(x[n:bb+1]))<18.:continue
                weight=p.edge_q[aa:bb+1,foot].mean()
                items.append(candidate(p,'change',aa,bb,i,foot,weight,entry_edge=EDGE[s],exit_edge=EDGE[t],
                                      roll_before_deg=np.median(x[aa:m+1]),roll_after_deg=np.median(x[n:bb+1])))
        for a,b in ranges(active&(p.edge[:,foot]==4)):
            if b-a<samples(p,.074):continue
            i=int(a+np.argmin(p.pitch[a:b,foot]))
            if omit[i]:continue
            items.append(candidate(p,'toe',a,b-1,i,foot,p.edge_q[a:b,foot].mean(),pitch_deg=p.pitch[i,foot]))
    for a,b in ranges(p.good & p.near.any(1)):
        i=int(a+np.argmin(p.hip[a:b,2]))
        items.append(candidate(p,'kneel',a,b-1,i,None,float(np.mean(p.K.pack(p.body_q)[a:b])),
               single_left_s=np.sum(p.support[a:b]==5)/p.hz,single_right_s=np.sum(p.support[a:b]==6)/p.hz,
               both_s=np.sum(p.support[a:b]==7)/p.hz,lowest_hip_m=float(p.hip[i,2])))
    return items

def densest(p,items):
    if len(items)<3:return None
    y=np.zeros(len(p.k))
    for s in items:
        y[s['u']]+=dict(transfer=.75,cross=.91,turn=1.52,series=1.97,change=1.26,pivot=.94,toe=.84,kneel=1.28)[s['type']]
    y=gaussian_filter1d(y,p.hz*3)*p.hz
    allowed=p.good&(p.spin==0)&(p.flight==0)
    rank=y*allowed
    best=None
    for a,b in ranges(allowed):
        if b-a<6*p.hz:continue
        peak=int(a+np.argmax(rank[a:b]))
        mask=rank[a:b]>.53
        for u,v in ranges(close(mask,samples(p,2.5))|mask):
            if v-u<p.hz*5:continue
            score=(rank[a+u:a+v]-.30).sum()
            if best is None or score>best[0]:best=(score,a+u,a+v-1)
    if best is None:return None
    _,a,b=best
    focus=int(a+np.argmax(y[a:b+1]))
    return dict(**span(p,a,b,focus),detector='local density of operational footwork events')
def sequence_title(reviewed,graphics):
    """The on-screen code can identify a choreographic sequence in a free skate."""
    frame=reviewed.get('score_frame')
    code=next((v['tag'] for v in graphics if frame is not None and v['frame']==frame),
              reviewed.get('code','ST'))
    return code,'编排步法分析区间' if code.startswith('ChSq') else '接续步分析区间'

def analyze(p):
    valid=usable(p)
    state=load_path(p)
    sh=changes(p,valid,state)
    bursts=series(p,valid)
    turns=turn_steps(p,valid,bursts)
    remaining=other_steps(p,valid,bursts+turns)
    items=sorted(sh+bursts+turns+remaining,key=lambda r:r['u'])
    for n,r in enumerate(items):r['id']='S%03d'%(n+1)
    focus=densest(p,items)
    reviewed=p.M.info.get('step_review')
    if reviewed:
        x,y=reviewed['search']
        a,b=p.um(x),p.um(y)
        focus_frame=int(np.clip(focus['u'] if focus else (a+b)//2,a,b))
        code,label=sequence_title(reviewed,p.M.info['score_graphics'])
        zone=dict(**span(p,a,b,focus_frame),category='sequence',code=code,
                  label=label,score_frame=reviewed.get('score_frame'),boundary_review=True)
    elif focus:
        zone=dict(**focus,category='sequence',code='ST',label='步法密集区',score_frame=None,boundary_review=False)
        a,b=zone['u0'],zone['u1']
        p.step[a:b+1]=True
        p.phase[p.step&(p.phase==1)]=5
    else:zone=None
    def count(rows):return {k:sum(t['type']==k for t in rows) for k in STEP_NAMES}
    for item in items:item['in_review_window']=False
    if zone:
        a,b=zone['u0'],zone['u1']
        for x in items:x['in_review_window']=bool(a<=x['u']<=b)
        here=[x for x in items if x['in_review_window']]
        solo=sum(x['type']=='turn' and x.get('support_detail')=='single_likely' for x in here)
        zone.update(candidates=len(here),counts=count(here),single_turns=solo,
                    horizontal_path_m=p.distance[b]-p.distance[a],peak_speed_mps=p.speed[a:b+1].max())
    return dict(sequence=zone,auto_density=focus,counts_all=count(items),candidates=items)
if __name__=='__main__':
    p=Program();out=analyze(p)
    write_json('work/steps.json',out)
    print(out['counts_all'],out['sequence']['counts'] if out['sequence'] else None,out['auto_density'])
    for k in STEP_NAMES:
        print(k,[(r['focus_frame'],r['side'],round(r['quality_index'],2)) for r in out['candidates'] if r['type']==k and r['in_review_window']])
