"""Multi-pass PTZ solver with short and long baselines."""
from .loops import *
from .board import *
from pathlib import Path
def observations(key,sub=1,tags=('lk','multi','near','long'),sample=None):
    rows=[]
    w=[]
    for name,weight in zip(['lk','multi','near','long'],[1.1,.85,.62,.72]):
        if name not in tags:continue
        if name=='lk':
            ob=np.load(f'work/lk_{key}.npz')['ob']
        else:
            f=Path(f'work/{name}_{key}.npy')
            if not f.is_file():continue
            ob=np.load(f)
        if sample is not None:ob=ob[np.isin(ob[:,0],sample)&np.isin(ob[:,1],sample)]
        rows.append(ob[::sub])
        w.extend([weight]*len(ob[::sub]))
    return np.concatenate(rows).astype(float),np.array(w)
def initial(key):
    par=config()['ptz'][key]
    init={int(k):v for k,v in par['init'].items()}
    ids,cam=integrate(key,init)
    r=par.get('k',0.)
    a=np.c_[cam,np.full(len(cam),r)]
    anchors={int(i):([np.deg2rad(v[0]),np.deg2rad(v[1]),0,np.log(v[3])],[.0001,.05,.009,.23]) for i,v in init.items()}
    ob,w=observations(key,2,('lk','multi','near'))
    a=adjust(ids,a,ob,w,anchors=anchors,rate=load().rate,sigmas=[10,8,6,4,3,2,1.8,1.5,1.2,1,1,.9,.9])
    describe(ids,a,120 if key=='main' else 36)
    np.savez(f'work/init_{key}.npz',cam=a,ids=ids)
def unpack(key,tag='init'):
    d=np.load(f'work/{tag}_{key}.npz')
    return d['ids'],d['cam']
if __name__=='__main__':
    for key in sys.argv[1:]:initial(key)
