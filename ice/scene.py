"""Self-contained animated glTF 2.0 measurement rig. No third-party body mesh.
Reference https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html .
All transformations are baked in metres. Y is up and +Z points back towards
the main camera (x,y,z) in the analysis -> (x,z,-y) in the animation.
"""
from pathlib import Path
import json,math,struct
import numpy as np
from scipy.spatial.transform import Rotation
from .exchange import point_set,FINGER
from .skeleton import unit,norm,BOOT_SECTIONS
from .footwear import ANKLE, CUFF_RADIUS, CUFF_HEIGHT, bound_boot_primitives, inside_shell, steel_strip
from .kinematics import smooth
from .util import probe,write_json

def yup(x):return np.asarray(x)[...,[0,2,1]]*[1,1,-1]
def quaternion(M):
    q=Rotation.from_matrix(M).as_quat()
    signs=np.where((q[1:]*q[:-1]).sum(-1,keepdims=True)<0.,-1.,1.)
    q[1:]*=signs.cumprod(axis=0)
    return q

def segment(v):
    """Cylinder goes from local +0 to +1 on the y axis. Choose its x axis
    by parallel-transporting a transverse direction along the animation."""
    size=norm(v)
    good=size>.00001
    if not good.any():raise ValueError('Zero-length segment')
    y=unit(v)
    y[~good]=[0.,1.,0.]
    # Product of shortest-arc rotations. Keep the material frame continuous
    # around the axis when the bone points through vertical.
    w=np.cross(y[:-1],y[1:])
    dot=(y[:-1]*y[1:]).sum(1)
    q=np.column_stack([w,1+dot])
    bad=norm(q)<1.e-7
    u=y[:-1][bad]
    if len(u):q[bad,:3]=unit(np.cross(u,np.eye(3)[np.argmin(abs(u),1)]))
    A=Rotation.from_quat(q).as_matrix()
    first=unit(np.cross(y[0],np.eye(3)[np.argmin(abs(y[0]))]))
    R=np.concatenate((np.eye(3)[None],A))
    k=1
    while k<len(R):
        R[k:]=R[k:]@R[:-k]
        k*=2
    x=unit(R@first)
    z=unit(np.cross(x,y))
    return quaternion(np.stack([np.cross(y,z),y,z],axis=-1)),size

def shape(rings,count=16):
    """A surface of revolution, with (height, radiusX, radiusZ, offsetX)."""
    pts=[];faces=[]
    for i,(h,w,d,x) in enumerate(rings):
        for j in range(count):
            angle=2*np.pi*j/count
            pts.append([x+w*math.cos(angle),h,d*math.sin(angle)])
            if not i:continue
            a=(i-1)*count+j;b=(i-1)*count+(j+1)%count
            faces.extend([(a,a+count,b),(b,a+count,b+count)])
    for j in range(1,count-1):
        faces.append((0,j,j+1));q=len(pts)-count
        faces.append((q,q+j+1,q+j))
    return np.asarray(pts),np.asarray(faces)
def ball():
    angles=np.linspace(-1.535,1.535,10)
    return shape([(np.sin(a),np.cos(a),np.cos(a),0.) for a in angles],16)
def tapered(start=1.,end=1.,middle=1.):
    return shape([(0.,start,start,0),(.46,middle,middle,0),(1.,end,end,0)],12)
def plate(length,width,radius,depth):
    ring=perimeter(length,width,radius)
    vertices=[[x,y,z]for y in (-depth,0.) for x,z in ring]
    n=len(ring);faces=[]
    for j in range(n):
        k=(j+1)%n
        faces.extend([(j,j+n,k),(k,j+n,k+n)])
    for j in range(1,n-1):faces.extend([(0,j,j+1),(n,n+j+1,n+j)])
    return np.array(vertices),np.array(faces)
def perimeter(length,width,radius):
    pts=[]
    for i,(a,b) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]):
        for t in np.linspace(i*np.pi/2,(i+1)*np.pi/2,23):
            x=a*(length/2-radius)+radius*math.cos(t)
            z=b*(width/2-radius)+radius*math.sin(t)
            if not pts or np.linalg.norm(np.array(pts[-1])-[x,z])>1.e-8:pts.append([x,z])
    if np.linalg.norm(np.subtract(pts[0],pts[-1]))<1.e-8:pts.pop()
    return np.array(pts)
def bands(points,width,y,valid=None):
    """Horizontal stroke geometry. No geometry across invalid data gaps."""
    delta=np.gradient(points,axis=0)
    sides=unit(np.column_stack([-delta[:,1],delta[:,0]]))
    v=np.stack([points-width*.5*sides,points+width*.5*sides],1).reshape(-1,2)
    z=np.column_stack([v[:,0],np.full(len(v),y),v[:,1]])
    ids=np.arange(len(points)-1)
    keep=(norm(points[:-1]-points[1:])>1.e-6)
    if valid is not None:keep&=valid[:-1]&valid[1:]
    f=(2*ids[keep,None]+np.array([0,1,2]))[:,None]+np.array([[0,0,0],[2,0,1]])[None]
    return z,f.reshape(-1,3)

def support_arc(vertices, rotation, position):
    """Parabolic vertical allowance between two sampled rigid transforms.

    During shortest-arc SLERP the height of a vertex is a straight line
    plus a sinusoid. For height curvature bounded above by M, its dip
    below the chord is at most M*t*(1-t)/2. Endpoint clearances h0,h1
    absorb (sqrt(h0)+sqrt(h1))**2 of this coefficient, since the minimum
    of h0/t + h1/(1-t) occurs at the corresponding square-root ratio.
    """
    if len(rotation) < 2:
        return np.empty(0)
    r = Rotation.from_quat(rotation)
    swing = (r[:-1].inv()*r[1:]).as_rotvec()
    theta = norm(swing)
    vertical = r.inv().apply([0.,1.,0.])
    roots = np.sqrt(np.maximum(position[:,1,None] + vertical@vertices.T, 0.))
    allowed = (roots[:-1]+roots[1:])**2
    # Reject vertices whose chord already clears the full curvature bound.
    t,k = np.nonzero(allowed < .5*theta[:,None]**2*norm(vertices))
    correction = np.zeros(len(theta))
    if len(t):
        angle = theta[t]
        axis = swing[t]/angle[:,None]
        v,up = vertices[k],vertical[t]
        # Project the circular component of each vertex into the vertical.
        radial = v - (v*axis).sum(1,keepdims=True)*axis
        a = (radial*up).sum(1)
        b = (np.cross(axis,v)*up).sum(1)
        co,si = np.cos(angle),np.sin(angle)
        lowest = np.minimum(a,a*co+b*si)
        trough = (b<0.) & (b*co-a*si>0.)
        lowest[trough] = -np.hypot(a[trough],b[trough])
        np.maximum.at(correction,t,-.5*angle**2*lowest - allowed[t,k])
    return correction


class Document:
    def __init__(self,t,metadata):
        self.data=bytearray()
        self.animation=dict(name='Metric capture timeline',samplers=[],channels=[])
        self.scene=dict(name='Skating study',nodes=[])
        self.g=dict(asset=dict(version='2.0',generator='Local skating analysis',extras=metadata),
             scene=0,scenes=[self.scene],nodes=[],meshes=[],materials=[],animations=[self.animation],
             buffers=[],bufferViews=[],accessors=[],cameras=[])
        self.times=self.array(t,bounds=True)
        self.clock=np.asarray(t,"f").astype(float)
        self.n=len(t)
        self.materials={}
        self.meshes={}
    def push(self,key,value):
        self.g[key].append(value)
        return len(self.g[key])-1
    def array(self,x,target=0,bounds=False,indices=False):
        a=np.ascontiguousarray(x,dtype='<u4' if indices else '<f4')
        if not np.isfinite(a).all():raise ValueError('Invalid glTF array')
        spec=dict(buffer=0,byteOffset=len(self.data),byteLength=a.nbytes)
        if target:spec['target']=target
        self.data.extend(a.tobytes())
        attr=dict(bufferView=self.push('bufferViews',spec),componentType=5125 if indices else 5126,
                  type='SCALAR' if a.ndim==1 else 'VEC'+str(a.shape[-1]),count=len(a))
        if bounds:
            attr.update(min=np.atleast_1d(a.min(axis=0)).tolist(),max=np.atleast_1d(a.max(axis=0)).tolist())
        return self.push('accessors',attr)
    def material(self,name,hexcolor,metallic=0.,rough=.62,glow=.12):
        srgb=np.array([int(hexcolor[k:k+2],16)for k in (0,2,4)])/255.
        rgb=np.where(srgb<.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
        mat=dict(name=name,doubleSided=True,pbrMetallicRoughness=dict(baseColorFactor=[*rgb.tolist(),1.],
                metallicFactor=metallic,roughnessFactor=rough),emissiveFactor=(glow*rgb).tolist())
        self.materials[name]=self.push('materials',mat)
    def mesh(self,name,parts):
        primitives=[]
        for material,(v,f) in parts:
            if not len(f):continue
            n=np.zeros_like(v,dtype=float)
            a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]]
            normals=unit(np.cross(b-a,c-a))
            for u in f.T:np.add.at(n,u,normals)
            n[norm(n)<1.e-7]=[0.,1.,0.]
            attr=dict(POSITION=self.array(v,34962,True),NORMAL=self.array(unit(n),34962))
            spec=dict(attributes=attr,indices=self.array(f.reshape(-1),34963,indices=True),material=self.materials[material])
            primitives.append(spec)
        if not primitives:return None
        m=self.push('meshes',dict(name=name,primitives=primitives))
        self.meshes[name]=m
        return m
    def node(self,name,parent=None,mesh=None,**fields):
        if mesh is not None:fields['mesh']=self.meshes[mesh] if isinstance(mesh,str) else mesh
        i=self.push('nodes',dict(name=name,**fields))
        if parent is None:self.scene['nodes'].append(i)
        else:self.g['nodes'][parent].setdefault('children',[]).append(i)
        return i
    def animate(self,node,field,values,method='LINEAR'):
        a=np.asarray(values,'f')
        assert a.shape==(self.n,4 if field=='rotation' else 3)
        self.g['nodes'][node][field]=a[0].tolist()
        if np.all(a==a[0]):return
        ix=len(self.animation['samplers'])
        self.animation['samplers'].append(dict(input=self.times,output=self.array(a),interpolation=method))
        self.animation['channels'].append(dict(sampler=ix,target=dict(node=node,path=field)))
    def footwear(self,node,points,rotation,origin,centre,size):
        """Rigid SLERP, with an independently bounded vertical trajectory."""
        def stored(x):
            return np.asarray(x,'f').astype(float)
        local=stored(origin-centre)
        rotation=stored(rotation)
        lift=support_arc(stored(points)*size,rotation,stored(centre)+local)
        if np.any(lift>0.):
            # glTF stores one-sided velocities in metres per second. These
            # tangents add lift*t*(1-t), zero at both measurement times.
            dt=np.diff(self.clock)
            speed=np.diff(local,axis=0)/dt[:,None]
            keys=np.zeros((self.n,3,3),'f')
            keys[:,1]=local
            extra=np.zeros_like(speed)
            extra[:,1]=lift/dt
            keys[:-1,2]=speed+extra
            keys[1:,0]=speed-extra
            self.g['nodes'][node]['translation']=keys[0,1].tolist()
            ix=len(self.animation['samplers'])
            self.animation['samplers'].append(dict(input=self.times,output=self.array(keys.reshape(-1,3)),
                                                   interpolation='CUBICSPLINE'))
            self.animation['channels'].append(dict(sampler=ix,target=dict(node=node,path='translation')))
        else:
            self.animate(node,'translation',local)
        self.animate(node,'rotation',rotation)
    def save(self,path):
        self.g['buffers']=[dict(byteLength=len(self.data))]
        header=json.dumps(self.g,separators=(',',':'),allow_nan=False,ensure_ascii=True).encode('utf8')
        header+=b' '*((-len(header))%4)
        assert len(self.data)%4==0
        with path.open('wb') as f:
            f.write(struct.pack('<4sIII4s',b'glTF',2,len(header)+len(self.data)+28,len(header),b'JSON'))
            f.write(header)
            f.write(struct.pack('<I4s',len(self.data),b'BIN\0'))
            f.write(self.data)


def combine(parts):
    vertices=[];indices=[];offset=0
    for v,f in parts:
        vertices.append(v)
        indices.append(f+offset)
        offset+=len(v)
    return np.concatenate(vertices),np.concatenate(indices)

def paint(doc, source=None):
    for name,rgb in [('left','F45D30'),('right','128CDA'),('frame','243E5C'),('joint','154450'),
                     ('left_link','D26949'),('right_link','1978A8'),('boot','F9FAFD'),('skull','586C81'),
                     ('ice','D5EBF6'),('grid','89ABBD'),('rail','385A7B'),('path','198C79')]:
        doc.material(name,rgb)
    doc.material('steel','BCCCCC',.6,.3)
    doc.material('gold','F4B93D',.05,.32,.52)
    mesh=ball()
    for color in ['left','right','joint','gold','skull']:
        doc.mesh('dot_'+color,[(color,mesh)])
    for color in ['frame','left_link','right_link']:
        doc.mesh('rod_'+color,[(color,tapered(1.02,.83,1.))])
    # The lower boot is rigid. Bound every rest vertex in the same convex
    # support hull as the replay. The upper follows the shin around the ankle.
    origin, ankle, edge, sections_use, planes, gs = bound_boot_primitives(source)
    g_mult = 1.0 if gs is None else gs
    def supported(rings):
        points,faces=shape(rings,24)
        return inside_shell(points[:,[2,0,1]], planes=planes, origin=origin)[:,[1,2,0]],faces
    rings=[(z,d,w,y) for z,w,d,y in sections_use]
    sole=supported(rings[:2])
    shoe=supported(rings[1:]+[(ankle[2],.038*g_mult,.038*g_mult,ankle[1])])
    heel=supported([(.050*g_mult,.025*g_mult,.024*g_mult,-.054*g_mult),
                    (.057*g_mult,.027*g_mult,.026*g_mult,-.053*g_mult),
                    (.081*g_mult,.037*g_mult,.034*g_mult,-.049*g_mult)])
    v,faces=steel_strip(.014*g_mult,.0019*g_mult,edge=edge,planes=planes,origin=origin)
    steel=[(v[:,[1,2,0]],faces)]
    for x,h in [(-.055*g_mult,.053*g_mult),(.068*g_mult,.046*g_mult)]:
        steel.append(supported([(.011*g_mult,.018*g_mult,.005*g_mult,x),(h,.022*g_mult,.013*g_mult,x)]))
    r=CUFF_RADIUS*g_mult
    cuff=shape([(.0,r,r,0.),(.036*g_mult,.036*g_mult,.036*g_mult,0.),(.070*g_mult,r,r,0.)],24)
    trim=shape([(.068*g_mult,r,r,0.),(CUFF_HEIGHT*g_mult,r,r,0.)],24)
    for c in ['left','right']:
        doc.mesh(c+'_skate',[('boot',shoe),('frame',combine([heel,sole])),('steel',combine(steel))])
        doc.mesh(c+'_shaft',[('boot',cuff),(c,trim)])
    return combine([shoe,heel,sole,*steel])[0], combine([cuff,trim])[0], (gs is not None)

def arena(doc,p):
    length,width,r=p.C.dim
    base=doc.node('Ice rink',extras={'length_m':float(length),'width_m':float(width),'radius_m':float(r)})
    r=min(r,width/2-.001)
    plate_mesh=plate(length,width,r,.095)
    outline=perimeter(length,width,r)
    outline=np.vstack((outline[-1:],outline,outline[:1]))
    perimeter_mesh=bands(outline,.105,.002)
    stripes=[]
    for i in range(2):
        u,v=(width/2,length/2) if i else (length/2,width/2)
        for z in np.arange(-5*int(u/5),u,5.):
            if abs(z)>=u-.01:continue
            y=v-r+np.sqrt(max(0.,r*r-max(0.,abs(z)-u+r)**2))
            axis=np.array([[z,-y],[z,y]])
            stripes.append(bands(axis[:,::-1]if i else axis,.020,.0012))
    doc.node('Boundary and 5m grid',base,doc.mesh('Rink',[('ice',plate_mesh),('grid',combine(stripes)),('rail',perimeter_mesh)]))
    trajectory=bands(p.center*[1,-1],.044,.003,p.good&(p.K.count>0))
    if len(trajectory[1]):
        doc.node('Horizontal centre path',base,doc.mesh('Track',[('path',trajectory)]))
    return base

def camera(doc,name,centre,target,angle,near=.02,markers=None):
    z=unit(centre-target)
    x=unit(np.cross([0.,1.,0.],z))
    y=np.cross(z,x)
    axes=np.stack([x,y,z],axis=-1)
    spec=dict(yfov=math.radians(angle),znear=near,zfar=190.,aspectRatio=16/9)
    if markers is not None:
        # One fixed lens for the whole motion, including overhead reaches at jump apex.
        local=(markers-centre[:,None])@axes
        depth=-local[:,:,2]
        if not np.all(depth>near):
            raise ValueError('Marker behind the GLB camera near plane')
        radius=np.maximum(abs(local[:,:,0])/spec['aspectRatio'],abs(local[:,:,1]))
        spec['yfov']=max(spec['yfov'],2*math.atan(np.max(radius/depth)/.95))
    index=doc.push('cameras',dict(name=name,type='perspective',perspective=spec))
    R=quaternion(axes)
    node=doc.node(name,camera=index)
    doc.animate(node,'translation',centre)
    doc.animate(node,'rotation',R)

def create(p,out):
    start,labels,xyz=point_set(p)
    n=len(xyz)
    u=start+np.arange(n)
    known=p.visible[u]
    idx=np.where(known,np.arange(n),0)
    j=np.maximum.accumulate(idx)
    cloud=yup(xyz[j]);sc=p.s
    t=np.arange(n)/p.hz
    meta=dict(source_sha256=probe()['sha256'],first_u=start,rate_hz=p.hz,hidden_u=u[~known].tolist(),
           axes='metres. Analysis (X,Y,Z) -> glTF (X,Z,-Y).',
           display_window=p.display_window,non_metric_u=u[~p.good[u]].tolist(),
           wall_top_m=p.wall_top_m,rink_length_width_radius_m=p.C.dim.tolist(),
           closeup_u=u[p.continued[u]].tolist(),
           warning='Model-derived display. Exclude non_metric_u for research. Boot and anatomical dimensions are estimates.',
           marker_names=labels)
    doc=Document(t,meta)
    lower,upper,metric_boot=paint(doc,p)
    boot_sc=1.0 if metric_boot else sc
    group=doc.node('Tracked athlete')
    doc.animate(group,'translation',cloud[:,0])
    doc.animate(group,'scale',np.repeat(known.astype(float)[:,None],3,axis=1),'STEP')
    P={name:cloud[:,k]for k,name in enumerate(labels)}
    M={}
    for k,name in enumerate(labels):
        first=name[:2]
        side={'L_':'left','R_':'right'}.get(first,'joint')
        radius=.023
        if name.endswith(('shoulder','hip','knee')):radius=.039
        elif name.endswith(('ankle','elbow')):radius=.029
        elif name.endswith(('wrist','palm')):radius=.017
        elif name=='centre':radius=.039;side='gold'
        elif 'eye' in name:radius=.011
        elif name[-1:].isdigit():radius=.006
        elif name.endswith(('tail','pick')):radius=.010
        elif name.endswith(('rocker','mid_rail')):radius=.005
        elif 'toe_' in name or 'heel' in name:radius=.011
        # Retain contact nodes for measurement. A sphere centred on the
        # rocker would extend below the contact plane by its own radius.
        contact=name.endswith(('tail','pick','rocker','mid_rail','toe_in','toe_out','heel'))
        node=doc.node(name,group,None if contact else 'dot_'+side,
                      scale=[radius*sc]*3,extras=dict(markerIndex=k))
        doc.animate(node,'translation',cloud[:,k]-cloud[:,0])
        M[name]=node
    def link(x,y,r,c='frame'):
        R,l=segment(P[y]-P[x])
        rod=doc.node(x+' to '+y,group,'rod_'+c,extras=dict(segment=[x,y]))
        doc.animate(rod,'translation',P[x]-cloud[:,0])
        doc.animate(rod,'rotation',R)
        doc.animate(rod,'scale',np.column_stack([np.full(n,r*sc),l,np.full(n,r*sc)]))
    for side,color,k in [('L_','left',0),('R_','right',1)]:
        for x,y,r in [('shoulder','elbow',.032),('elbow','wrist',.025),
                ('hip','knee',.046),('knee','ankle',.035)]:
            link(side+x,side+y,r,color+'_link')
        for i in range(1,21):
            def label(ix):return side+('palm' if ix==9 else FINGER[ix])
            link(label(i-1 if (i-1)%4 else 0),label(i),.014 if i==9 else .0046,color+'_link')
        F=yup(p.F[u[j],k]);U=yup(p.U[u[j],k]);L=np.cross(F,U)
        Q=quaternion(np.stack([F,U,L],axis=-1))
        boot=doc.node(side+'shoe',group,color+'_skate',scale=[boot_sc]*3,extras={'orientation':'X forward, Y up, Z boot right'})
        doc.footwear(boot,lower,Q,P[side+'mid_rail'],cloud[:,0],boot_sc)
        shaft=doc.node(side+'cuff',group,color+'_shaft',scale=[boot_sc]*3)
        shin=segment(P[side+'knee']-P[side+'ankle'])[0]
        doc.footwear(shaft,upper,shin,P[side+'ankle'],cloud[:,0],boot_sc)
        link(side+'hip',side+'shoulder',.021)
    for x,y,r in [('L_shoulder','R_shoulder',.035),('L_hip','R_hip',.035),('hip_centre','shoulder_mid',.046),
                  ('L_ear','R_ear',.016),('nose','L_ear',.008),('nose','R_ear',.008),
                  ('L_ear','shoulder_mid',.019),('R_ear','shoulder_mid',.019)]:link(x,y,r)
    ear=.5*(P['L_ear']+P['R_ear'])
    forward=unit(P['nose']-ear);left=unit(P['L_ear']-P['R_ear'])
    up=unit(np.cross(forward,left))
    head=doc.node('Head orientation',group,'dot_skull',scale=(sc*np.array([.064,.120,.080])).tolist())
    doc.animate(head,'translation',ear-cloud[:,0])
    doc.animate(head,'rotation',quaternion(np.stack([np.cross(up,forward),up,forward],-1)))
    arena(doc,p)
    target=yup(smooth(p.root,.15*p.hz,p.visible))[u[j]]
    target[:,1]=np.clip(.5*target[:,1]+.46,.76,1.16)
    # The ears can be the highest measured points. Frame the actual crown too.
    framing=np.concatenate([cloud,(ear+.120*sc*up)[:,None]],axis=1)
    camera(doc,'Follow',target+np.array([1.55,.65,3.20]),target,39.,markers=framing)
    scale=max(p.C.dim[:2])
    camera(doc,'Overview',np.tile([0.,.98*scale,.51*scale],(n,1)),np.zeros((n,3)),36.,.1)
    path=out/'motion.glb'
    doc.save(path)
    summary=dict(**meta,samples=n,seconds=t[-1],nodes=len(doc.g['nodes']),channels=len(doc.animation['channels']),
            camera_names=['Follow','Overview'],bytes=path.stat().st_size,
            notes='The time axis starts at the first display sample and uses uniform capture seconds. The two cameras are illustrative. Bones use local Y as their long axis. For comparison to the recording use the synchronized browser viewer.')
    write_json(out/'scene.json',summary)
    print('glTF',path,n,'samples',len(labels),'markers',summary['nodes'],'nodes',round(summary['bytes']/2**20,2),'MiB')
    return summary

if __name__=='__main__':
    from .kinematics import Program
    create(Program(),Path('results'))
