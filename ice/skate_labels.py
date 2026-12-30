"""Manual blade-endpoint protocol. All labels refer to original source pixels.
The test windows are frozen before fitting and include gaps to adjacent training examples.
"""
from pathlib import Path
import numpy as np,cv2,sys,json
from .timeline import load
from .cameras import read
from .util import get,write_json,jpg,read_many
from .measure import combine,rough_feet

def windows(T):
    t=T.t
    d=np.abs((t-5.1+3.65)%7.3-3.65)
    return np.where(d<.59,2,np.where(d<.92,1,0))

def plan(n=528,nt=120):
    rng=np.random.default_rng(543101)
    T=load()
    C=read()
    p,s,spread,b=combine(False)
    pix,xyz,scale=rough_feet(p,b,C)
    center=p[:,[17,18,19,20,21,22]].reshape(-1,2,3,2).mean(2)
    center[:,:,1]+=.017*scale[:,None]
    dist=np.linalg.norm(center[:,0]-center[:,1],axis=1)/scale
    quality=s[:,[17,18,19,20,21,22]].reshape(-1,2,3).mean(2)
    quality+=(center[:,:,1]==center[:,:,1].max(1,keepdims=True))*.073
    quality+=rng.normal(size=quality.shape)*.23*(dist>.18)[:,None]
    side=quality.argmax(1)
    ix=np.arange(len(p))
    pts=center[ix,side]
    candidate=C.valid&~C.dissolve&(pts[:,1]<1070)&(pts[:,1]>15)&(pts[:,0]>40)&(pts[:,0]<1880)
    split=windows(T)
    rec=[]
    for name,limit,code in [('train',n,0),('test',nt,2)]:
        active=np.where(candidate&(split==code))[0]
        v=active[(np.arange(limit)*len(active)/limit+rng.uniform(.06,.96,limit)*len(active)/limit).astype(int)]
        for i in v:
            u,w=pts[i]
            sc=scale[i]*.47
            rec.append([int(T.frames[i]),int(side[i]),round(float(u),3),round(float(w),3),round(float(sc),3),name])
    write_json('work/skate_plan.json',rec)
    return rec
def imtile(row):
    frame,side,x,y,sc,subset=row
    im=get(frame)
    M=np.array([[200/sc,0,100-200*x/sc],[0,200/sc,100-200*y/sc]])
    tile=cv2.warpAffine(im,M,(200,200),flags=cv2.INTER_CUBIC)
    lab=cv2.cvtColor(tile,cv2.COLOR_BGR2LAB)
    enhanced=cv2.createCLAHE(clipLimit=2.1,tileGridSize=(5,5)).apply(lab[:,:,0])
    lab[:,:,0]=cv2.addWeighted(lab[:,:,0],.28,enhanced,.72,0)
    tile=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
    return tile
def supplement(n=240):
    """Additional training examples target the raised skate and partially foreshortened views."""
    rec=json.loads(Path('work/skate_plan.json').read_text())[:648]
    rng=np.random.default_rng(995193)
    T=load()
    C=read()
    p,s,_,b=combine(False)
    _,_,scale=rough_feet(p,b,C)
    center=p[:,[17,18,19,20,21,22]].reshape(-1,2,3,2).mean(2)
    center[:,:,1]+=.017*scale[:,None]
    dist=np.linalg.norm(center[:,0]-center[:,1],axis=1)/scale
    side=center[:,:,1].argmin(1)
    ar=np.arange(len(T.t))
    pts=center[ar,side]
    score=s[:,17:23].reshape(-1,2,3).mean(-1)[ar,side]
    use=(windows(T)==0)&C.valid&(~C.dissolve)&(dist>.18)&(score>.39)&(pts[:,1]>15)&(pts[:,1]<1060)
    use[T.idx[np.array([r[0] for r in rec])]]=False
    ids=ar[use]
    weight=.5+np.minimum(1,abs(np.diff(center[:,:,1],axis=1)[:,0])/scale/.3)
    v=sorted(rng.choice(ids,n,replace=False,p=weight[ids]/weight[ids].sum()))
    for i in v:
        u,w=pts[i]
        rec.append([int(T.frames[i]),int(side[i]),round(float(u),3),round(float(w),3),round(float(scale[i]*.47),3),'train'])
    write_json('work/skate_plan.json',rec)
def display(start=0,cols=6,rows=4,plan_path='work/skate_plan.json'):
    rec=json.loads(Path(plan_path).read_text())[start:start+cols*rows]
    tiles=[]
    for q,img in enumerate(read_many(rec,imtile,4)):
        f=rec[q][0]
        overlay=img.copy()
        color=(4,104,182)
        for h in range(20,200,20):
            col=(154,74,12) if h==100 else color
            cv2.line(overlay,(h,0),(h,199),col,1)
            cv2.line(overlay,(0,h),(199,h),col,1)
        img=cv2.addWeighted(img,.78,overlay,.22,0)
        cv2.rectangle(img,(0,0),(199,199),(10,10,10),2)
        for h in range(20,200,20):
            col=(180,73,50) if h==100 else (0,90,190)
            cv2.putText(img,str(h//2),(h-6,195),0,.31,col,1,cv2.LINE_AA)
            cv2.putText(img,str(h//2),(1,h+3),0,.31,col,1,cv2.LINE_AA)
            for j in range(20,200,20):cv2.circle(img,(h,j),1,col,-1)
        cv2.rectangle(img,(0,0),(74,13),(27,26,22),-1)
        cv2.putText(img,f'{q+start}  {f}',(3,10),0,.32,(80,230,255),1,cv2.LINE_AA)
        tiles.append(img)
    while len(tiles)<cols*rows:tiles.append(np.zeros_like(tiles[0]))
    jpg('skate_grid',np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)]),98)

def annotate(start,vals):
    source=json.loads(Path('work/skate_plan.json').read_text())
    filename=Path('annotations/blades.json')
    filename.parent.mkdir(exist_ok=True)
    data=json.loads(filename.read_text()) if filename.is_file() else {}
    for i,s in enumerate(vals.strip().split()):
        f,side,x,y,sc,sub=source[start+i]
        row=dict(frame=f,proposal=side,subset=sub,roi=[x,y,sc])
        if s=='-':
            row['weight']=0
        else:
            weight={4:1.,5:.58,6:.30}[len(s.split(','))]
            a=np.array(list(map(float,s.split(',')[:4]))).reshape(2,2)
            assert np.min(a)>=0 and np.max(a)<=100 and np.linalg.norm(a[1]-a[0])<84,(start+i,s)
            p=np.round((a-50)*(sc/100)+[x,y],2)
            row.update(weight=weight,heel=p[0],pick=p[1])
        data[str(start+i)]=row
    write_json(filename,data)
    print('labeled',start,start+i,'total',len(data))
if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    elif sys.argv[1]=='extra':supplement()
    elif sys.argv[1]=='show':display(*map(int,sys.argv[2:]))
    else:annotate(int(sys.argv[1]),sys.argv[2])
