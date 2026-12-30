"""Frame sampling and projection-only checks. Never imported by the pose solver.
Hand annotations are unordered within each pair; ignored locations are genuinely unlabelled.
"""
import numpy as np, cv2, sys, json
from pathlib import Path
from .util import get,write_json,jpg,label,probe
from .rtm import crop
from .timeline import load
from .cameras import read,summarize

GROUPS=dict(head=[3,4],shoulder=[5,6],elbow=[7,8],wrist=[9,10],knee=[13,14],ankle=[15,16])
def design():
    T=load()
    C=read()
    events=json.loads(Path('work/events.json').read_text(encoding='utf8'))
    if Path('ice-project.json').is_file() and json.loads(Path('ice-project.json').read_text('utf8'))['recipe']=='venue':
        from .batch.sampling import body_sample
        return body_sample(C,events)
    rng=np.random.default_rng(31415)
    usable=C.valid&~C.dissolve
    rows=[]
    def sample(group,ok,n):
        idx=np.where(ok)[0]
        for zone in np.array_split(idx,n):
            k=int(rng.choice(zone))
            rows.append([int(C.ids[k]),group])
    for j in events['flights']:
        at=(C.ids>=j['start'])&(C.ids<=j['end'])
        sample('air',at,3 if j['type']=='rotational' else 2)
        usable&=~at
    for j in events['spins']:
        at=(C.ids>=j['start'])&(C.ids<=j['end'])
        sample('spin',at,5)
        usable&=~at
    for view,n in [('main',22),('low',6),('wide',4),('overhead',1)]:
        sample(view,usable&(C.label==view),n)
    return rows
def grid(out=0):
    b=np.load('work/boxes.npy')
    sel=design()
    ims=[]
    for i,g in sel[out:out+8]:
        c,_=crop(get(i),b[i],(300,300),pad=1.13)
        d=c.copy()
        for pos in range(25,300,25):
            color=(235,151,76) if pos%50 else (210,112,8)
            cv2.line(d,(pos,0),(pos,299),color,1)
            cv2.line(d,(0,pos),(299,pos),color,1)
        c=cv2.addWeighted(c,.61,d,.39,0)
        for pos in range(50,300,50):
            for x,y in ((pos-9,296),(2,pos+4)):
                cv2.putText(c,str(pos),(x,y),0,.33,(40,40,40),2,cv2.LINE_AA)
                cv2.putText(c,str(pos),(x,y),0,.33,(240,240,240),1,cv2.LINE_AA)
        label(c,i)
        c[0]=c[-1]=c[:,0]=c[:,-1]=[60,39,5]
        ims.append(c)
    jpg('mark',np.vstack([np.hstack(ims[:4]),np.hstack(ims[4:])]),100)
def encode(path='work/marks.txt'):
    b=np.load('work/boxes.npy')
    sel=dict(design())
    records=[]
    seen=set()
    for line in Path(path).read_text().strip().splitlines():
        if not line.strip():continue
        f,*data=line.split()
        i=int(f)
        if len(data)!=11 or i in seen or i not in sel:raise ValueError(line)
        seen.add(i)
        _,m=crop(get(i),b[i],(300,300),pad=1.13)
        def pt(s):
            if s=='-':return None
            x,y=map(int,s.split(','))
            assert 0<=x<=300 and 0<=y<=300
            return (m@np.array([x,y,1])).round(2)
        values=[pt(s) for s in data]
        row=dict(frame=i,group=sel[i],bounding_span=float(max(b[i,2:4])),uv=values)
        records.append(row)
    assert set(sel)==seen
    write_json('annotations/checks.json',dict(sha256=json.loads(Path('program.json').read_text(encoding='utf8'))['sha256'],
        method='Source-view inspection on gridded 300-pixel single-person crops. Head centre excluding bun, visible joint pairs unordered. Null when occluded or ambiguous. Source pixels, x right, y down.',
        keys=['head']+[k for k in list(GROUPS)[1:] for _ in range(2)],records=records))

def evaluate(tag):
    from scipy.optimize import linear_sum_assignment
    from .refine import fitting
    V=fitting(tag)
    T=load()
    C=read()
    rec=json.loads(Path('annotations/checks.json').read_text(encoding='utf8'))
    if rec['sha256']!=json.loads(Path('program.json').read_text(encoding='utf8'))['sha256']:
        raise ValueError('Reference belongs to another video')
    err=[]
    for r in rec['records']:
        i=T.idx[r['frame']]
        assert C.ids[i]==r['frame']
        for name,idx in GROUPS.items():
            a=np.array([p for k,p in zip(rec['keys'],r['uv']) if k==name and p is not None])
            if not len(a):continue
            p=V.points[i,idx]
            if name=='head':p=p.mean(0,keepdims=True)
            D=np.linalg.norm(a[:,None]-p[None],axis=-1)
            for ia,ib in zip(*linear_sum_assignment(D)):
                d=D[ia,ib]
                err.append(dict(frame=r['frame'],view=str(C.label[i]),group=r['group'],joint=name,
                                pixel=d,relative=d/r['bounding_span'],observed=a[ia],model=p[ib]))
    def stats(rows):
        x=np.array([r['relative'] for r in rows])
        return dict(frames=len(set(r['frame'] for r in rows)),error_px=summarize([r['pixel'] for r in rows]),
                    relative=summarize(x),pck_05=np.mean(x<=.05),pck_10=np.mean(x<=.10))
    out=dict(check='Single-view source inspection. Left/right unordered. Normalized by longer side of the detection box.',
             all=stats(err),visible_marks=len(err),possible_marks=11*len(rec['records']))
    for category in ['view','group','joint']:
        out[category]={g:stats([e for e in err if e[category]==g]) for g in sorted(set(e[category] for e in err))}
    labels=json.loads(Path('annotations/blades.json').read_text(encoding='utf8'))
    steel=[]
    for r in labels.values():
        if r['subset']!='test' or r['weight']<=0:continue
        i=T.idx[r['frame']]
        assert C.ids[i]==r['frame']
        x,y,w=r['roi']
        # Choose a boot from the centre of the pre-existing crop, independent of the reference endpoints.
        guess=V.points[i,17:23].reshape(2,3,2).mean(1)+np.array([0.,.017*w/.47])
        foot=int(np.argmin(np.linalg.norm(guess-np.array([x,y]),axis=-1)))
        for idx,point in enumerate(['heel','pick']):
            p=V.blade_uv[i,foot,idx]
            d=np.linalg.norm(p-r[point])
            steel.append(dict(frame=r['frame'],foot=foot,point=point,clear=r['weight']==1.,pixel=d,
                              relative=d/w,observed=r[point],model=p))
    out['blade']=dict(check='Ordered heel and pick on the fitted rocker of the boot nearest the proposal, normalized by crop side.',
                      readable=stats(steel),clear=stats([e for e in steel if e['clear']]),unreadable=sum(r['subset']=='test' and r['weight']<=0 for r in labels.values()))
    write_json('work/spot_report.json',out)
    write_json('work/spot_errors.json',dict(body=err,blades=steel))
    print(out['all'],out['blade'])
    return out

if __name__=='__main__':
    if sys.argv[1]=='select':print(design())
    if sys.argv[1]=='grid':grid(int(sys.argv[2]))
    if sys.argv[1]=='encode':encode()
    if sys.argv[1]=='eval':evaluate(sys.argv[2])
