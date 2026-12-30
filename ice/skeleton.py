"""Right-handed rink axes. Indices 0..22 follow COCO WholeBody in detector order.
All distances are metres under the specified calibration. These are model parameters,
not an anthropometric examination of the person.
"""
import numpy as np
from .util import unit
UP=np.array([0.,0.,1.])
TAU=np.pi*2
NAMES=['nose','L_eye','R_eye','L_ear','R_ear','L_shoulder','R_shoulder','L_elbow','R_elbow','L_wrist','R_wrist','L_hip','R_hip','L_knee','R_knee','L_ankle','R_ankle',
       'L_toe_in','L_toe_out','L_heel','R_toe_in','R_toe_out','R_heel','L_palm','R_palm']
# Initial size estimates, later scaled and adjusted using repeated observations.
LENGTHS=dict(upper=.241,fore=.214,femur=.36,tibia=.344,shoulder=.266,hip=.171,
             trunk=.419,neck=.166,ears=.135,nose=.105,palm=.087)
GEAR=dict(rail=.237,ankle_up=.126,ankle_back=.036,tip_lift=.006,tail_lift=.005)
# Upright boot envelope in the rail frame (height, half-width, half-depth,
# fore-aft offset). The compliant shaft above these sections follows the
# shin. The exact steel rocker is treated separately.
BOOT_SECTIONS=((.042,.031,.053,.060),(.048,.038,.067,.052),
               (.057,.040,.078,.043),(.074,.041,.100,.014),
               (.092,.042,.085,-.004),(.115,.040,.050,-.031))


def gear_kwargs(source=None):
    """Extract independent metric skate-gear arguments from a Body, Fit, or ResolvedBinding."""
    if source is None:
        return {}
    gear = getattr(source, 'gear', None)
    if gear is None and hasattr(source, 'gear_m'):
        gm = getattr(source, 'gear_m')
        if isinstance(gm, dict):
            gear = gm
    if gear is None:
        return {}
    kw = {'gear': dict(gear)}
    rk = getattr(source, 'rocker_5pt', None)
    if rk is None and hasattr(source, 'rocker_5pt_array'):
        rk = source.rocker_5pt_array()
    elif rk is None and hasattr(source, 'rocker_5pt_m'):
        rk = getattr(source, 'rocker_5pt_m')
    if rk is not None:
        kw['rocker_5pt'] = rk
    gs = getattr(source, 'gear_scale', None)
    if gs is not None:
        kw['gear_scale'] = float(gs)
    return kw


def boot_sections_arg(source=None):
    """Extract independent metric boot cross-sections `(N, 4)` in metres if bound."""
    if source is None:
        return None
    bs = getattr(source, 'boot_sections', None)
    if bs is None and hasattr(source, 'boot_sections_array'):
        bs = source.boot_sections_array()
    elif bs is None and hasattr(source, 'boot_sections_m'):
        bs = getattr(source, 'boot_sections_m')
    return None if bs is None else np.asarray(bs, dtype=float)


def boot_clearance(origin,forward,up,scale=1.0,*,boot_sections=None):
    """Minimum height of the oriented elliptical sections above the ice."""
    f=forward[...,2]
    u=up[...,2]
    l=np.cross(up,forward)[...,2]
    if boot_sections is not None:
        return origin[...,2]+np.minimum.reduce([
            z*u+y*f-np.hypot(w*l,b*f) for z,w,b,y in np.asarray(boot_sections,dtype=float)])
    return origin[...,2]+scale*np.minimum.reduce([
        z*u+y*f-np.hypot(w*l,b*f) for z,w,b,y in BOOT_SECTIONS])


def norm(x):return np.linalg.norm(x,axis=-1)
def length(x):return norm(x)[...,None]
def dot(x,y):return np.sum(x*y,axis=-1)
def split(x):
    return (x[...,0],x[...,1],x[...,2])
def rotz(ang):
    c,s=np.cos(ang),np.sin(ang)
    x=np.zeros_like(c)
    return np.stack((c,s,x,-s,c,x,x,x,np.ones_like(c)),-1).reshape((*x.shape,3,3))
def turn(points,ang):
    """Active rotation about +Z, row vectors, angle broadcast over batch dimensions."""
    if points.ndim==np.ndim(ang)+1:return np.einsum('...i,...ij->...j',points,rotz(ang))
    return points@rotz(ang)
def uvpack(x):
    return x[...,17:23,:].reshape(*x.shape[:-2],2,3,x.shape[-1])
def axis(x,a,b):return unit(x[...,a,:]-x[...,b,:])
def center(x,i):return .5*(x[...,i,:]+x[...,i+1,:])
def relative(x):return x-center(x,11)[...,None,:]
def normals(u,n):return unit(u-dot(u,n)[...,None]*n)
def boot_axes(x):
    f=uvpack(x)
    p=f[...,:2,:].mean(-2)-f[...,2,:]
    lateral=unit(f[...,1,:]-f[...,0,:])*np.array([[1],[-1]])
    up=unit(np.cross(p,lateral))
    upper=unit(x[...,13:15,:]-x[...,15:17,:])
    up=unit(.34*up+.66*upper)
    # A small natural plantar-flexion bias of the generic barefoot body.
    front=unit(unit(p)+.10*up)
    up=normals(up,front)
    return front,up
def _coerce_rocker_5pt(rocker_5pt):
    if isinstance(rocker_5pt, dict):
        return np.array([rocker_5pt[k] for k in ('tail', 'rear', 'mid', 'fore', 'pick')], dtype=float)
    arr = np.asarray(rocker_5pt, dtype=float)
    if arr.shape != (5, 2):
        raise ValueError(f'Expected rocker_5pt shape (5, 2), got {arr.shape}')
    return arr


def foot_shape(ankle,f,u,scale=1.0,*,gear=None,rocker_5pt=None,gear_scale=None):
    """Nominal profile points. The rocker samples are the contact candidates.
    f points towards the pick, u runs from the footplate to the ankle."""
    l=np.cross(u,f)
    if gear is None:
        L=l*scale
        F=f*scale
        U=u*scale
        mid=ankle+GEAR['ankle_back']*F-GEAR['ankle_up']*U
        end=np.stack([mid-.5*GEAR['rail']*F+GEAR['tail_lift']*U,
                      mid+.5*GEAR['rail']*F+GEAR['tip_lift']*U],-2)
        side=np.array([[1],[-1]])*L
        dots=np.stack([mid+.094*F+.044*U-.028*side,mid+.074*F+.040*U+.030*side,
                       mid-.084*F+.084*U],-2)
        rocker=np.stack([end[...,0,:],mid-.068*F+.001*U,mid,mid+.065*F+.001*U,end[...,1,:]],-2)
        return dots,end,rocker
    gs=float(gear_scale) if gear_scale is not None else float(gear['rail'])/GEAR['rail']
    mid=ankle+float(gear['ankle_back'])*f-float(gear['ankle_up'])*u
    rail=float(gear['rail'])
    tail_lift=float(gear['tail_lift'])
    tip_lift=float(gear['tip_lift'])
    end=np.stack([mid-.5*rail*f+tail_lift*u,
                  mid+.5*rail*f+tip_lift*u],-2)
    L=l*gs
    Fg=f*gs
    Ug=u*gs
    side=np.array([[1],[-1]])*L
    dots=np.stack([mid+.094*Fg+.044*Ug-.028*side,mid+.074*Fg+.040*Ug+.030*side,
                   mid-.084*Fg+.084*Ug],-2)
    if rocker_5pt is not None:
        rk=_coerce_rocker_5pt(rocker_5pt)
        rocker=np.stack([mid+rf*f+ru*u for rf,ru in rk],-2)
    else:
        rocker=np.stack([end[...,0,:],mid-.068*Fg+.001*Ug,mid,mid+.065*Fg+.001*Ug,end[...,1,:]],-2)
    return dots,end,rocker
# Segment-centre proxy. Total distributed across 17 joints. Includes boot mass near ankles.
# Only used to track a smooth translation, never passed off as a measured centre of mass.
def mass_weights(n=17):
    q=np.zeros(n)
    for i,v in [(3,.082),(5,.205),(7,.044),(9,.028),(11,.355),(13,.176),(15,.110)]:
        q[i:i+2]=v/2
    return q/q.sum()
def mass(x):
    return np.einsum('...kd,k->...d',x[...,:17,:],mass_weights())
def advance_pose(x,scale=1.0,*,segments=None):
    x=x.copy()
    pel=center(x,11)
    hip=axis(x,11,12)
    shoulder=center(x,5)
    v=shoulder-pel
    if segments is not None:
        tr=float(segments['trunk'])
        shoulder=pel+unit(v)*length(v).clip(tr-.058*scale,tr+.029*scale)
        hip_len=float(segments['hip'])
        sh_len=float(segments['shoulder'])
        seg_map=segments
    else:
        shoulder=pel+unit(v)*length(v).clip(.361*scale,.448*scale)
        hip_len=LENGTHS['hip']*scale
        sh_len=LENGTHS['shoulder']*scale
        seg_map={k:LENGTHS[k]*scale for k in ('upper','fore','femur','tibia')}
    lateral=axis(x,5,6)
    for j,sgn in enumerate([1,-1]):
        x[...,11+j,:]=pel+sgn*hip*.5*hip_len
        x[...,5+j,:]=shoulder+sgn*lateral*.5*sh_len
        for i,k in [(5,'upper'),(7,'fore'),(11,'femur'),(13,'tibia')]:
            d=axis(x,i+2+j,i+j)
            x[...,i+2+j,:]=x[...,i+j,:]+d*float(seg_map[k])
    return x


def enforce_rigid_segments_np(x,segments,*,scale=1.0,hands=None):
    """Project rigid body segments onto exact bound `segments` in float64 while keeping trunk/neck mobility."""
    arr=np.asarray(x,dtype=np.float64).copy()
    sh_mid=center(arr,5)
    pel_mid=center(arr,11)
    ear_mid=center(arr,3)

    sh_len=float(segments['shoulder'])
    hip_len=float(segments['hip'])
    upper_len=float(segments['upper'])
    fore_len=float(segments['fore'])
    palm_len=float(segments.get('palm',LENGTHS['palm']*scale))
    femur_len=float(segments['femur'])
    tibia_len=float(segments['tibia'])
    ears_len=float(segments.get('ears',.134*scale))
    nose_len=float(segments.get('nose',.104*scale))

    def _safe_dir(vec,fallback):
        n=np.linalg.norm(vec,axis=-1,keepdims=True)
        fb=np.broadcast_to(np.asarray(fallback,dtype=np.float64),vec.shape)
        return np.where(n>1.e-8,vec/np.maximum(n,1.e-12),fb)

    sh_dir=_safe_dir(arr[...,5,:]-arr[...,6,:],[0.,1.,0.])
    hip_dir=_safe_dir(arr[...,11,:]-arr[...,12,:],[0.,1.,0.])
    u_upper=_safe_dir(arr[...,7:9,:]-arr[...,5:7,:],[0.,0.,-1.])
    u_fore=_safe_dir(arr[...,9:11,:]-arr[...,7:9,:],[1.,0.,0.])
    u_palm=_safe_dir(arr[...,23:25,:]-arr[...,9:11,:],u_fore)
    u_femur=_safe_dir(arr[...,13:15,:]-arr[...,11:13,:],[0.,0.,-1.])
    u_tibia=_safe_dir(arr[...,15:17,:]-arr[...,13:15,:],[0.,0.,-1.])

    arr[...,5,:]=sh_mid+.5*sh_len*sh_dir
    arr[...,6,:]=sh_mid-.5*sh_len*sh_dir
    arr[...,11,:]=pel_mid+.5*hip_len*hip_dir
    arr[...,12,:]=pel_mid-.5*hip_len*hip_dir

    arr[...,7:9,:]=arr[...,5:7,:]+upper_len*u_upper
    arr[...,9:11,:]=arr[...,7:9,:]+fore_len*u_fore
    arr[...,23:25,:]=arr[...,9:11,:]+palm_len*u_palm

    arr[...,13:15,:]=arr[...,11:13,:]+femur_len*u_femur
    arr[...,15:17,:]=arr[...,13:15,:]+tibia_len*u_tibia

    fw=_safe_dir(arr[...,0,:]-ear_mid,[1.,0.,0.])
    raw_left=arr[...,3,:]-arr[...,4,:]
    raw_left=raw_left-np.sum(raw_left*fw,axis=-1,keepdims=True)*fw
    z_ax=np.broadcast_to(np.array([0.,0.,1.],dtype=np.float64),fw.shape)
    y_ax=np.broadcast_to(np.array([0.,1.,0.],dtype=np.float64),fw.shape)
    alt_left=np.where(np.abs(fw[...,2:3])<.9,np.cross(z_ax,fw),np.cross(y_ax,fw))
    left=_safe_dir(raw_left,_safe_dir(alt_left,[0.,1.,0.]))
    up_h=np.cross(fw,left)

    half_ear=.5*ears_len
    eye_fwd=nose_len*(.081/.104)
    eye_lat=half_ear*(.028/.067)
    arr[...,0,:]=ear_mid+nose_len*fw
    arr[...,1,:]=ear_mid+eye_fwd*fw+.022*scale*up_h+eye_lat*left
    arr[...,2,:]=ear_mid+eye_fwd*fw+.022*scale*up_h-eye_lat*left
    arr[...,3,:]=ear_mid+half_ear*left
    arr[...,4,:]=ear_mid-half_ear*left

    if hands is not None:
        h_arr=np.asarray(hands,dtype=np.float64).copy()
        rel_h=h_arr-h_arr[...,:1,:]
        h_arr=arr[...,9:11,None,:]+rel_h
        h_arr[...,0,:]=arr[...,9:11,:]
        mcp_shift=arr[...,23:25,:]-h_arr[...,9,:]
        h_arr[...,9:13,:]+=mcp_shift[...,None,:]
        return arr,h_arr
    return arr
