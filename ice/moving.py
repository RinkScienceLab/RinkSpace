"""Plane- and contour-constrained calibration of moving high-angle shots."""
from .calibrate import *
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
def load_points(key,ref='cal'):
    cfg=json.loads(Path('control.json').read_text(encoding='utf-8'))
    world={}
    for n,(chart,x,y) in cfg['marks'].items():
        x0,y1,r=cfg['charts'][chart]
        world[n]=np.array([x0+x/r,y1-y/r,0])
    if ref!='cal':
        from .survey import transfer_marks
        changed=transfer_marks(np.stack(list(world.values()))[:,:2],'cal',ref)
        for j,n in enumerate(world):world[n][:2]=changed[j]
    p=config()['panel_points']
    ids,cam=unpack('main',ref)
    src=np.load(f'work/{ref}_main.npz')
    wp=wall_xy(panel_angles('main',ids,cam)[:,0],src['center'],src['dim'])[0]
    tracks=[]
    for i,pts in cfg[key].items():
        for n,xy in pts.items():tracks.append([int(i),*world[n],*xy])
    if key=='wide':
        for j,v in enumerate(p):
            for i,x,y in v.get('wide',[]):tracks.append([i,*wp[j],src['kickplate'],x,y])
            for i,pts in cfg['more_panels'].items():
                if v['id'] in pts:tracks.append([int(i),*wp[j],src['kickplate'],*pts[v['id']]])
    return np.array(tracks)
def cam(x):
    return x[...,:5]
def ctr(x):
    return x[...,5:8]
def proj(pts,x):return project(pts,cam(x),ctr(x))
def world(uv,x):return plane(uv,cam(x),ctr(x))
def display(x):
    return np.column_stack((np.rad2deg(x[...,:3]),np.exp(x[...,3]),x[...,4:]))
def solve_keyframes(key,tag='cal'):
    ids,_=unpack(key)
    spec=load_points(key,tag)
    ref=np.load(f'work/{tag}_main.npz')
    dim=ref['dim']
    ip,d=edge_input(key,ids)
    estim=[]
    frames=np.unique(spec[:,0]).astype(int)
    for idx,i in enumerate(frames):
        pts=spec[spec[:,0]==i]
        if key=='wide':
            dt=(i-frames[0])/(frames[-1]-frames[0])
            x0=np.r_[np.deg2rad([-9-dt*45,22-dt*9,0]),np.log(1900),0.,2.6,-16,6.7]
            s=np.r_[.7,.25,.025,.23,.025,9,6,3.]
        else:
            x0=np.r_[np.deg2rad([6,34,0]),np.log(1850),.007,5.2,-9.6,4.4]
            s=np.r_[.14,.12,.023,.13,.015,1.5,1.5,1.]
        edge=d[(d[:,0]==i)&(d[:,1]%140!=16),1:3][::3]
        def fun(x):
            c=ctr(x)
            xy=proj(pts[:,1:4],x)
            et=np.zeros(0)
            if key=='wide' and len(edge):
                uv=angles(edge,np.tile(cam(x),(len(edge),1)))
                et=uv[:,1]-edge_tilt(uv[:,0],c,dim)
            return np.r_[(xy-pts[:,4:]).ravel(),et*np.exp(x[3])*.85,(x-x0)/s*9]
        r=least_squares(fun,x0,x_scale='jac',loss='soft_l1',f_scale=14)
        err=np.linalg.norm(proj(pts[:,1:4],r.x)-pts[:,4:],axis=1)
        print(i,display(r.x[None]).round(3)[0],'err',err.round(1))
        estim.append(r.x)
    init=PchipInterpolator(frames,np.array(estim))(ids)
    np.savez('work/keys_'+key+'.npz',ids=ids,x=init)
    return ids,init
def sparse_term(fun,indices,base,weight,scale,cols):
    """Vectorised numerical Jacobian of a sum of local factors."""
    batch=[base[i] for i in indices]
    value=fun(*batch).reshape(len(batch[0]),-1)
    k=value.shape[1]
    norm=np.linalg.norm(value,axis=1)
    irls=np.broadcast_to(weight,(len(norm),))/np.sqrt(1+(norm/scale)**2)
    data,idx=[],[]
    for block,I in enumerate(indices):
        idx.append(I[:,None]*cols+np.arange(cols))
        for j in range(cols):
            step=1.e-6 if j<5 else 1.e-5
            batch[block][:,j]+=step
            grad=(fun(*batch).reshape(value.shape)-value)/step
            data.append(grad)
            batch[block][:,j]-=step
    jac=np.stack(data,-1)*irls[:,None,None]
    ind=np.repeat(np.concatenate(idx,axis=1),k,axis=0)
    J=sp.csr_matrix((jac.ravel(),ind.ravel(),np.arange(ind.shape[0]+1)*ind.shape[1]),shape=(ind.shape[0],base.size))
    return J,(value*irls[:,None]).ravel(),np.percentile(norm,[50,90]).round(2)
def moving_solve(key,tag='cal',floor=False):
    if floor:
        old=np.load(f'work/{tag}_{key}.npz')
        ids=old['ids']
        initial=np.c_[old['cam'],old['center']]
    else:
        ids,initial=solve_keyframes(key,tag)
    ref=np.load(f'work/{tag}_main.npz')
    dim=ref['dim']
    spec=load_points(key,tag)
    pix=spec[:,4:]
    idx=np.searchsorted(ids,spec[:,0])
    def landmarks(q):return proj(spec[:,1:4],q)-pix
    wide=key=='wide'
    # Baseline and focal length can change slowly. No fixed-centre assumption.
    x=initial.copy()
    n,cols=x.shape
    if not wide and not floor:
        # The small floor patch constrains framing much better than dolly vs zoom.
        x[:,3]=np.median(x[:,3])
        x[:,4]=np.median(x[:,4])
        x[:,5:]=np.median(x[:,5:],axis=0)
    mask=np.ones(len(idx),bool)
    diff1=[.10,.1,.0007,.00065,.00013,.45,.014,.012] if wide else [.1,.1,.0008,.0008,.00020,.025,.025,.017]
    diff2=[.002,.0018,.00035,.00045,.0001,.018,.010,.009] if wide else [.002,.002,.0004,.00045,.0001,.008,.008,.008]
    prior=[.14,.08,.012,.09,.015,1.2,1.1,.6] if wide else [.10,.061,.020,.08,.012,.52,.65,.75]
    rate=load().rate
    P1=sp.kron(make_diff(ids,1,rate),sp.diags(1/np.array(diff1)))
    P2=sp.kron(make_diff(ids,2,rate),sp.diags(1/np.array(diff2)))
    P0=sp.diags(np.tile(1/np.array(prior),n))
    P=(P1.T@P1+P2.T@P2+P0.T@P0).tocsc()
    bias=P0.T@(P0@initial.ravel())
    if floor:
        # Hold out fixed feature identities across *all* their views. Reject low
        # texture and weak normalized cross-correlation in both partitions.
        matches=np.load('work/floor_'+key+'.npy')
        matches=matches[matches[:,6]>.80]
        check=matches[:,9].astype(int)%4==1
        fit=matches[~check]
        ifloor=np.searchsorted(ids,fit[:,0])
        qq=np.clip((fit[:,6]-.75)/.24,.1,1)
        wfloor=qq**1.3*(.46 if wide else .34)
        def chart(q):return proj(fit[:,1:4],q)-fit[:,4:6]
    if wide:
        ip,d=edge_input(key,ids,2)
        m=((d[:,1]%140)!=16)&((d[:,1]>540)|(d[:,2]>275))&(d[:,2]>30)
        ip,d=ip[m],d[m]
        def contour(q):
            az=angles(d[:,1:3],cam(q))
            # Vectorised variable camera centres.
            return (az[:,1]-edge_tilt(az[:,0],ctr(q).T,dim))*np.exp(q[:,3])
        ok=abs(contour(initial[ip]))<100
        ip,d=ip[ok],d[ok]
    obs,wt=observations(key,1,('lk','multi','near'))
    i,j=np.searchsorted(ids,obs[:,:2]).T
    if wide:
        # discard specular reflections and audience. Follow ice texture or the LED surface.
        az=angles(obs[:,2:4],cam(initial[i]))
        t=edge_tilt(az[:,0],ctr(initial[i]).T,dim)
        z=initial[i,7]-wall_xy(az[:,0],ctr(initial[i]).T,dim)[1]*np.tan(az[:,1])
        onwall=(z>0)&(z<1.25)
        use=(z<-.42)|onwall
        onwall=onwall[use]
        i,j,obs,wt=i[use],j[use],obs[use],wt[use]
    u,v=obs[:,2:4],obs[:,4:6]
    def transfer(a,b):
        w=world(u,a)
        if wide:
            rayang=angles(u[onwall],cam(a[onwall]))
            xy,dist=wall_xy(rayang[:,0],ctr(a[onwall]).T,dim)
            w[onwall,:2]=xy
            w[onwall,2]=a[onwall,7]-dist*np.tan(rayang[:,1])
        return proj(w,b)-v
    for it,h in enumerate(([4,3,2.1,1.65,1.4,1.25,1.2,1.2] if floor else [40,26,15,9,6,4,3,2.2,1.8,1.45,1.35,1.25,1.2,1.2])):
        lw=(.38 if wide else .26) if floor else (.55 if wide else .42)
        terms=[sparse_term(landmarks,[idx],x,lw,max(10,h),cols)]
        if floor:terms.append(sparse_term(chart,[ifloor],x,wfloor,max(2.6,h*1.5),cols))
        if wide:terms.append(sparse_term(contour,[ip],x,.65,max(h*.55,2),cols))
        terms.append(sparse_term(transfer,[i,j],x,wt,max(h,1.3),cols))
        G=P.copy()
        f=P@x.ravel()-bias
        for J,r,err in terms:
            G=G+J.T@J
            f+=J.T@r
        step=spsolve(G.tocsc(),f).reshape(x.shape)
        x-=step/max(1,abs(step[:,5:]).max()/2.)
        if it in [0,2,6,10,13]: print(key,it,[list(map(float,t[-1])) for t in terms],round(abs(step).max(),6),flush=True)
    print(display(x[::18]).round(3))
    dst=tag
    if floor:
        from .cameras import summarize
        dst='registered'
        report={}
        for name,use in [('used',~check),('diagnostic',check)]:
            m=matches[use]
            si=np.searchsorted(ids,m[:,0])
            report[name]=dict(distinct_features=len(np.unique(m[:,9])))
            for stage,z in [('before',initial),('after',x)]:
                err=proj(m[:,1:4],z[si])-m[:,4:6]
                report[name][stage]=summarize(np.linalg.norm(err,axis=1))
        write_json(f'work/registration_{key}.json',report)
        print(key,report)
    np.savez(f'work/{dst}_{key}.npz',ids=ids,cam=x[:,:5],center=x[:,5:],dim=dim,kickplate=ref['kickplate'],marks=spec,mark_errors=landmarks(x[idx]))
    return ids,x
if __name__=='__main__':
    np.set_printoptions(suppress=True,linewidth=150)
    tag='survey' if '--survey' in sys.argv else 'cal'
    if '--floor' in sys.argv:
        import shutil
        for fixed in ['main','low']:shutil.copyfile(f'work/{tag}_{fixed}.npz',f'work/registered_{fixed}.npz')
    for key in ([k for k in sys.argv[1:] if not k.startswith('--')] or ['wide','overhead']):moving_solve(key,tag,'--floor' in sys.argv)
