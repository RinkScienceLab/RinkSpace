"""Secondary field registration for the supplied two-PTZ program.
Use the rink wall height, common LED seams, equal-scale printed marks on both
halves of the ice, and the observed near-side lip. Only static surfaces enter.
The starting scale and weak symmetry priors are explicit in the run report.
"""
from .calibrate import *
from scipy.ndimage import gaussian_filter1d
from .util import *
def edges(key,step):
    ids,cam=unpack(key,'cal')
    c=np.load('work/cal_'+key+'.npz')['center']
    dim=np.load('work/cal_'+key+'.npz')['dim']
    ix,d=edge_input(key,ids)
    x=d[:,1].astype(int)
    rayaz=angles(d[:,1:3],cam[ix])
    az=rayaz[:,0]
    F=np.exp(cam[ix,3])
    border=wall_xy(az,c,dim)[1]
    db=(rayaz[:,1]-edge_tilt(az,c,dim))*F
    good=(x%140!=16)&(abs(db)<5)&((x>544)|(d[:,2]>320))&(d[:,2]>F/border*.9)&((ix%step)==0)
    ix,d,az,border,F=ix[good],d[good],az[good],border[good],F[good]
    X,Y=np.rint(d[:,1:3]).astype('i').T
    z=np.linspace(.82,1.54,145)
    rz=d[:,2,None]-z[None]*(F/border)[:,None]*(1.+((d[:,2:3]-540)/F[:,None])**2)
    starts=np.r_[0,np.flatnonzero(np.diff(ix))+1,len(ix)]
    def process(ij):
        a,b=ij
        im=get(ids[ix[a]])
        im=cv2.GaussianBlur(im,(5,3),.8)
        x=X[a:b]
        y0=rz[a:b]
        col=im[:,x].transpose(1,0,2).astype('f')
        dy=np.sqrt(np.mean((col[:,3:]-col[:,:-3])**2,2))
        yy=(y0-1.5).clip(.0,1075.)
        y=yy.astype(int);t=yy-y
        sh=np.arange(len(x))[:,None]
        val=dy[sh,y]*(1-t)+dy[sh,y+1]*t
        val[(y0<5)|((x[:,None]<526)&(y0<258))]=0
        # Find the near-side black rail in the same frame if it is in view
        light=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        edge=(light[6:,::30]<52)&(light[:-6,::30]>145)
        gy,gx=np.nonzero(edge)
        sel=(gy>396)&(gx<48)
        near=np.stack([np.full(sel.sum(),ids[ix[a]]),gx[sel]*30,gy[sel]+3],1)
        return val,near
    ret=list(read_many(zip(starts,starts[1:]),process,6))
    val=np.vstack([r[0]for r in ret]);near=np.vstack([r[1] for r in ret])
    np.savez('work/plate_'+key+'.npz',ids=ids,ix=ix,cam=cam,d=d,F=F,border=border,az=az,kick=(d[:,2]-d[:,3])*border/F,z=z,grad=val,near=near)
def collect(key):
    dim=np.load("work/cal_"+key+".npz")["dim"]
    q=dict(np.load('work/plate_'+key+'.npz'))
    ids=q['ids'];ix=q['ix']
    cam=q['cam'];a=cam[ix]
    c=np.load('work/cal_'+key+'.npz')['center']
    d=q['d']
    z=q['z']
    grad=q['grad']
    y=d[:,2,None]-z[None]*(q['F']/q['border'])[:,None]*(1.+((d[:,2:3]-540)/q['F'][:,None])**2)
    f=q['F']/q['border']
    az=q['az']
    by=np.stack([d[:,1],d[:,2]],1)
    rayangles=angles(by,a)
    def dep(y):
        sight=angles(np.c_[d[:,1],y],a)
        return c[2]-wall_xy(sight[:,0],c,dim)[1]*np.tan(sight[:,1])
    h=dep(y[:,0])
    m=(dep(y[:,-1])-h)/(z[-1]-z[0])
    levels=np.arange(.9,1.411,.002)
    pos=((levels[None]-h[:,None])/m[:,None]+z[0]-z[0])/(z[1]-z[0])
    use=(pos>0)&(pos<len(z)-1)
    pos=np.clip(pos,.01,len(z)-1.01)
    base=pos.astype('i')
    alpha=pos-base
    idx=np.arange(len(ix))[:,None]
    g=(grad[idx,base]*(1-alpha)+grad[idx,base+1]*alpha)*use
    yaw=np.round(np.rad2deg(az))
    samples=[]
    for t in np.unique(yaw):
        at=abs(yaw-t)<=1.1
        if at.sum()<25:continue
        u=levels
        prior=1.19-.0006*t if key=='main' else 1.24-.0016*t
        # select a coherent border peak. Capped for glare.
        w=gaussian_filter1d(g[at].clip(0,110).mean(0),2.3)
        region=np.exp(-(u-prior)**2/(2*.062**2))
        j=(w*region).argmax()
        H=u[j]
        at2=np.flatnonzero(yaw==t)
        gg=g[at2]
        ids0=np.argmax(gg*np.exp(-(u-H)**2/(2*.016**2)),1)
        strength=gg[np.arange(len(ids0)),ids0]
        ok=(strength>27)&(d[at2,2]-H*f[at2]>4)
        adj=(H-h[at2])/m[at2]
        prof=y[at2,0]-(u[ids0]-h[at2])/m[at2]*f[at2]*(1.+((d[at2,2]-540)/q['F'][at2])**2)
        samples.append(np.c_[ids[ix[at2]],d[at2,1:3],prof,u[ids0],strength,yaw[at2]][ok])

    np.save('work/rim_'+key+'.npy',np.vstack(samples))
def points():
    a=np.array([[207,159],[332,166],[213,478],[335,481],[761,156],[877,155],[1019,153],[1141,149],[885,481],[750,382]])
    b=np.array([[266,143],[365,144],[270,407],[370,409],[701,140],[801,138],[912,138],[1005,135],[806,408],[708,332]])
    l=a*np.array([1,-1])/100+[-23,3]
    r=b*np.array([1,-1])/85+[10,3.5]
    m=np.array([[-4.18,-2.57],[6.04,-2.38],[-4.11,-3.82],[6.08,-3.63]])
    return np.r_[l,r,m]
def source(key):
    camera=np.load(f'work/cal_{key}.npz')
    c=camera['center']
    ids,cam=camera['ids'],camera['cam']
    az0=0. if key=='main' else .68
    marks=panel_angles(key,ids,cam)
    h=np.load('work/rim_'+key+'.npy')
    i=np.searchsorted(ids,h[:,0])
    a=cam[i]
    ref=angles(h[:,1:3],a)
    top=angles(h[:,[1,3]],a)
    yaw=np.unique(h[:,6])
    # bin on the azimuth
    vals=[]
    for q in yaw:
        m=h[:,6]==q
        if m.sum()<8:continue
        b0=ref[m].mean(0);t0=top[m].mean(0)
        vals.append(np.r_[b0,t0,np.median(h[m,4]),float(m.sum())])
    vals=np.stack(vals)
    zref=np.array([0.,0.,0.,0.,0.,0.,0.])
    def pack(y,x):
        az,t=y.T
        delta,g1,g2,p,q,r,k=x[3:]
        A=az-az0
        g=1+g1+g2*2*A+k*3*A**2
        B=az+delta+g1*A+g2*A**2+k*A**3
        changed=t*g+p*np.cos(az)+q*np.sin(az)+r
        return np.stack([B,changed],1)
    def stats(x,d):
        v=pack(vals[:,:2],x)
        t=pack(vals[:,2:4],x)
        ctr=x[:3]
        te=v[:,1]-edge_tilt(v[:,0],ctr,d)
        he=wall_xy(t[:,0],ctr,d)[1]*(np.tan(edge_tilt(t[:,0],ctr,d))-np.tan(t[:,1]))
        z=pack(marks,x)
        loc=wall_xy(z[:,0],ctr,d)[0]
        return te,he,loc,z,vals[:,0]
    return c,az0,pack,stats,vals
def solve(near=True,flex=True,fit_width=False,marks=True):
    main=source('main')
    low=source('low')
    c=main[0]
    dxy=points()-c[:2]
    reference=np.stack([np.arctan2(*dxy.T),np.arctan2(c[2],np.linalg.norm(dxy,axis=-1))],1)
    nearpix=np.load('work/plate_main.npz')['near']
    base=np.load("work/cal_main.npz")
    idx=np.searchsorted(base['ids'],nearpix[:,0])
    r=angles(nearpix[:,1:],base['cam'][idx])
    dim0=base['dim']
    h0=c[2]-(c[1]+15)*np.tan(r[:,1])/(-np.cos(r[:,0]))
    use=(h0>1.4)&(h0<1.76)&(nearpix[:,0]>1050)
    npts=r[use][::12]
    def floor(x):
        ang=main[2](reference,x)
        rho=x[2]/np.tan(ang[:,1])
        return x[None,:2]+rho[:,None]*np.stack([np.sin(ang[:,0]),np.cos(ang[:,0])],1)
    def init():return np.r_[c,np.zeros(7),low[0],np.zeros(7),dim0[1],dim0[2],1.183,4.97,.05]
    x0=init()
    sr=np.array([1.3,1.4,.32,.046,.04,.006,.0035,.0035,.006,.004,
                  1.45,1.4,.14,.042,.052,.008,.0035,.0035,.006,.008,
                  1.5 if fit_width else 1e-7,1.1,.09,.19,.35])
    if not flex:sr[[5,9,15,19]]=1e-7
    def error(x,verbose=False):
        dim=np.array([60.,x[20],x[21]])
        a=x[:10];b=x[10:20]
        da,ha,pla,ma,az=main[3](a,dim)
        db,hb,plb,mb,bz=low[3](b,dim)
        arcl=coordinates(*pla.T,dim)
        arcr=coordinates(*plb.T,dim)
        pitch=arcl[2:11]-np.array([-4,-3,-2,-1,0,1,3,4,5])*x[23]-x[24]
        ds=(pla-b[None,:2])
        gap=np.arctan2(ds[:,0],ds[:,1])-mb[:,0]
        p=floor(a)
        l,r,m=np.split(p,[10,20])
        lr=r-l
        ref=np.r_[lr[:,0]-np.mean(lr[:,0]),lr[:,1]-np.mean(lr[:,1])]
        flat=np.r_[l[0,1]-l[7,1],r[0,1]-r[7,1],m[0,1]-m[1,1],m[2,1]-m[3,1]]
        symm=np.array([lr[:,1].mean(), (r[:2,0].mean()+r[6:8,0].mean()+l[:2,0].mean()+l[6:8,0].mean())*.25,m[:,0].mean(),l[[0,1,2,3],1].mean()+r[[0,1,2,3],1].mean()])
        angle=main[2](npts,a)
        nh=a[2]-(-a[1]-.5*dim[1])*np.tan(angle[:,1])/np.cos(angle[:,0])
        if verbose:
            print('centres delta',x.round(5))
            print('edge mrad',np.percentile(da*1000,[5,50,95]).round(3),np.percentile(db*1000,[5,50,95]).round(3))
            print('wall height',np.percentile(ha,[5,50,95]).round(3),np.percentile(hb,[5,50,95]).round(3),'near',np.percentile(nh,[5,50,95]).round(3))
            print('gap mrad',(gap*1000).round(2),'pitch cm',(pitch*100).round(1))
            print('lr',np.std(lr,axis=0).round(3),'flat',flat.round(3),'sym',symm.round(2))
        res=np.r_[(x-x0)/sr,da/.00028,db/.00038,(ha-x[22])/.014,(hb-x[22])/.022,gap/.00120,pitch/.085]
        if near:res=np.r_[res,(nh-x[22]-.083)/.114]
        if marks:res=np.r_[res,ref/.073,flat/.098,symm/[.135,.32,.32,.30]]
        return res
    error(x0,True)
    r=least_squares(error,x0,x_scale='jac',bounds=(x0-4*sr,x0+4*sr),loss='soft_l1',f_scale=2,max_nfev=100)
    print('loss',r.cost,r.nfev)
    error(r.x,True)
    return r.x
def convert(c,cam,s):
    offset=s[1]
    x=cam[:,0]-offset
    gp=1+c[4]+2*c[5]*x+3*c[9]*x*x
    a=cam.copy()
    a[:,:2]=s[2](a[:,:2],c)
    a[:,3]-=np.log(gp)
    # rotation in the tangent plane corresponding to pan/tilt correction.
    tilt=s[2](cam[:,:2]+[1.e-6,0.],c)[:,1]
    a[:,2]+=(tilt-a[:,1])/1.e-6/gp
    return a

def transfer_marks(xy,source='cal',dest='survey'):
    """Reproject the source orthomosaic annotations into the refined coordinate system."""
    x=np.asarray(xy,dtype='d')
    old=np.load('work/'+source+'_main.npz')
    updated=np.load('work/'+dest+'_main.npz')
    assert np.array_equal(old['ids'],updated['ids'])
    pts=np.c_[x,np.zeros(len(x))]
    pix=project(pts[None],old['cam'][:,None],old['center'])
    seen=(abs(pix[...,0]-960)<955)&(abs(pix[...,1]-540)<535)
    changed=plane(pix,updated['cam'][:,None],updated['center'])
    seen&=(np.linalg.norm(changed[...,:2]-x[None],axis=2)<3.0)
    result=[]
    for j in range(len(x)):
        at=seen[:,j]
        if not at.any():
            cost=np.sum(((pix[:,j]-[960,540])/[960,540])**2,axis=1)
            at=np.argsort(cost)[:12]
        result.append(np.median(changed[at,j,:2],0))
    return np.asarray(result)
def run(refresh=True):
    if refresh:
        for k in ['main','low']:
            edges(k,4 if k=='main' else 1)
            collect(k)
    fit=solve()
    np.save('work/gauge_refined.npy',fit)
    for k,i in [('main',0),('low',10)]:
        a=fit[i:i+10]
        ids,cam=unpack(k,'cal')
        new=convert(a,cam,source(k))
        np.savez('work/proposed_'+k+'.npz',ids=ids,cam=new,center=a[:3],dim=[60.,fit[20],fit[21]],kickplate=.188)
        refine(k,'proposed','survey')
    coords=points()
    changed=transfer_marks(coords)
    out={}
    for name,xy in [('initial',coords),('adjusted',changed)]:
        l,r,m=np.split(xy,[10,20])
        out[name]=dict(std_of_same_graphic_offset_m=np.std(r-l,0),mean_separation_m=np.mean(r-l,0),band_heights_m=m[[1,3],1]-m[[0,2],1])
    write_json('work/registration.json',dict(scale_prior=[60.,30.],corner_radius_m=fit[21],wall_top_m=fit[22],weak_panel_spacing_m=fit[23],charts=out))
    return fit
if __name__=='__main__':run('--reuse' not in sys.argv)
