"""Read back animated transforms without the exporter or any rendering library."""
from pathlib import Path
import json,struct
import numpy as np

def rotated(q,v):
    x=q[:,:3]
    return v+2*np.cross(x,np.cross(x,v)+q[:,3:]*v)

def qconj(q):
    return q*np.array([-1.,-1.,-1.,1.])

def qmul(q1,q2):
    x1,y1,z1,w1=q1[...,0],q1[...,1],q1[...,2],q1[...,3]
    x2,y2,z2,w2=q2[...,0],q2[...,1],q2[...,2],q2[...,3]
    return np.stack([
        w1*x2+x1*w2+y1*z2-z1*y2,
        w1*y2-x1*z2+y1*w2+z1*x2,
        w1*z2+x1*y2-y1*x2+z1*w2,
        w1*w2-x1*x2-y1*y2-z1*z2,
    ],axis=-1)

def _slerp(q0,q1,half,dot,s):
    v=np.sinc(half/np.pi)
    w0=(1.-s)*np.sinc((1.-s)*half/np.pi)/v
    w1=s*np.sinc(s*half/np.pi)/v*np.where(dot<0.,-1.,1.)
    return q0*w0[:,None]+q1*w1[:,None]

def mesh_heights(vertices, q, scale, position):
    """Minimum Y per sample from the actual glTF mesh, including bevels."""
    vertical=rotated(qconj(q),[0.,1.,0.])*scale
    height=vertical@vertices.T
    return height.min(1)+position[:,1]


def sweep_mesh(vertices, q, scale, position, times, keys=None, parent=None):
    """Certify the actual glTF interpolation by adaptive chord bounds.

    The second derivative of one rotated vertex in normalized interval
    time has norm at most radius * angle**2. Translation is at most
    cubic, so its vertical second derivative peaks at one of the ends.
    A chord of width w therefore bounds the dip by max(0,M)*w**2/8.
    When an animated parent node (such as Tracked athlete) is present,
    both SLERP stages and parent*child TRS composition are evaluated.
    """
    assert np.all(scale == scale[0]) and np.isfinite(vertices).all()
    q = q/np.linalg.norm(q,axis=1,keepdims=True)
    dot = np.sum(q[:-1]*q[1:],axis=1)
    half = np.arccos(np.minimum(abs(dot),1.))
    omega_c = 2.*half

    if parent is None:
        pq = np.broadcast_to(np.array([0.,0.,0.,1.]),(len(q),4))
        pt = np.zeros_like(position)
        ps = np.ones_like(scale)
    else:
        pq,pt,ps = parent
        assert np.all(ps == ps[0]) and np.allclose(ps[0],ps[0,0])
        pq = pq/np.linalg.norm(pq,axis=1,keepdims=True)

    pdot = np.sum(pq[:-1]*pq[1:],axis=1)
    phalf = np.arccos(np.minimum(abs(pdot),1.))
    omega_p = 2.*phalf
    dq = qmul(pq[1:]*np.where(pdot[:,None]<0.,-1.,1.),qconj(pq[:-1]))
    sin_ph = np.linalg.norm(dq[:,:3],axis=1)
    tilt_p = np.where(sin_ph>1.e-12,omega_p*np.hypot(dq[:,0],dq[:,2])/np.maximum(sin_ph,1.e-12),0.)

    points = vertices*(ps[0]*scale[0])
    u0 = ps[0]*position[:-1]
    u1 = ps[0]*position[1:]
    # Read the actual tangents in seconds, including float32 time steps.
    ua = ub = np.zeros((len(half),3))
    if keys is not None:
        dt = np.diff(times)[:,None]
        delta = np.diff(keys[:,1],axis=0)
        start = dt*keys[:-1,2]-delta
        end = delta-dt*keys[1:,0]
        assert np.max(abs(start-end))<1.e-6
        assert np.max(abs(start[:,[0,2]]))<1.e-6
        assert min(start[:,1].min(),end[:,1].min())>=-1.e-6
        ua = ps[0]*start
        ub = ps[0]*end

    g0 = rotated(qconj(pq[:-1]),[0.,1.,0.])
    g1 = rotated(qconj(pq[1:]),[0.,1.,0.])
    g_mid = .5*(g0+g1)
    curvature = 2.*np.maximum(np.sum(g_mid*(ub-2.*ua),axis=1),np.sum(g_mid*(ua-2.*ub),axis=1))
    if np.any(tilt_p>0.):
        u2_norm = 2.*np.maximum(np.linalg.norm(ub-2.*ua,axis=1),np.linalg.norm(ua-2.*ub,axis=1))
        u0_norm = np.maximum(np.linalg.norm(u0,axis=1),np.linalg.norm(u1,axis=1))+.25*np.maximum(np.linalg.norm(ua,axis=1),np.linalg.norm(ub,axis=1))
        u1_norm = np.linalg.norm(u1-u0,axis=1)+np.linalg.norm(ua,axis=1)+np.linalg.norm(ub,axis=1)
        curvature = curvature+.5*tilt_p*u2_norm+omega_p*tilt_p*u0_norm+2.*tilt_p*u1_norm

    rot_curv = omega_c**2+2.*tilt_p*omega_c+omega_p*tilt_p
    limit = np.maximum(0.,rot_curv[:,None]*np.linalg.norm(points,axis=1)+curvature[:,None])
    wq = qmul(pq,q)
    wpos = pt+rotated(pq,ps*position)
    axis = rotated(qconj(wq),[0.,1.,0.])
    heights = axis@points.T+wpos[:,1,None]
    minimum = heights.min()
    tol = 1.e-5
    assert minimum>=-tol
    i,k = np.nonzero(np.minimum(heights[:-1],heights[1:])-limit/8. < -tol)
    left,right = heights[i,k],heights[i+1,k]
    s = np.full(len(i),.5)
    width = 1.
    count = 0
    for _ in range(16):
        if not len(i):
            break
        count += len(i)
        cq_s = _slerp(q[i],q[i+1],half[i],dot[i],s)
        pq_s = _slerp(pq[i],pq[i+1],phalf[i],pdot[i],s)
        wq_s = qmul(pq_s,cq_s)
        u_s = (1.-s)[:,None]*u0[i]+s[:,None]*u1[i]+(s*(1.-s))[:,None]*((1.-s)[:,None]*ua[i]+s[:,None]*ub[i])
        y = (1.-s)*pt[i,1]+s*pt[i+1,1]+rotated(pq_s,u_s)[:,1]+rotated(wq_s,points[k])[:,1]
        minimum = min(minimum,y.min())
        assert minimum>=-tol, ('subframe below ice',i[y.argmin()],s[y.argmin()],minimum)
        width *= .5
        bound = limit[i,k]*width**2/8. - tol
        lo,hi = np.minimum(left,y)<bound,np.minimum(y,right)<bound
        i,k = np.r_[i[lo],i[hi]],np.r_[k[lo],k[hi]]
        s = np.r_[s[lo]-.5*width,s[hi]+.5*width]
        left,right = np.r_[left[lo],y[hi]],np.r_[y[lo],right[hi]]
    assert not len(i), 'unresolved glTF clearance intervals'
    return dict(intervals=len(half),additional_probes=count,minimum_probe_m=float(minimum),
                maximum_arc_m=float(np.max(np.maximum(ua[:,1],ub[:,1]),initial=0.)/4.),passed=True)


def test(folder,xyz,profile,arrays):
    meta=json.loads((folder/'scene.json').read_text('utf8'))
    raw=(folder/'motion.glb').read_bytes()
    sig,version,size,n,t=struct.unpack_from('<4sIII4s',raw)
    assert sig==b'glTF' and version==2 and size==len(raw)==meta['bytes'] and t==b'JSON'
    g=json.loads(raw[20:20+n])
    m,tag=struct.unpack_from('<I4s',raw,n+20)
    assert n+m+28==size and tag==b'BIN\0'
    assert g['asset']['extras']['source_sha256']==meta['source_sha256']
    content=memoryview(raw)[n+28:]
    def acc(i):
        v=g['accessors'][i]
        assert v['componentType']==5126 and not v.get('normalized',False)
        r=g['bufferViews'][v['bufferView']]
        tex=np.frombuffer(content,'<f4',count=r['byteLength']//4,offset=r.get('byteOffset',0))
        return tex.astype(float).reshape(v['count'],-1)
    n=len(xyz);src=profile['first_u']+np.arange(n)
    assert meta['marker_names']==profile['markers']
    assert meta['first_u']==profile['first_u'] and meta['rate_hz']==profile['rate_hz']
    assert profile['last_u']==src[-1] and 0<=src[0]<=src[-1]<len(arrays['time'])
    assert len(g['cameras'])==2 and meta['samples']==n
    if profile.get('display_window'):
        assert profile['display_window']==meta['display_window']==g['asset']['extras']['display_window']
        assert [src[0],src[-1]]==meta['display_window']['u']
        schema=json.loads((folder/'schema.json').read_text('utf8'))
        for key in ('wall_top_m', 'rink_length_width_radius_m'):
            assert meta[key]==schema[key]==g['asset']['extras'][key]
        assert not meta['hidden_u'] and np.isfinite(xyz).all()
        assert np.array_equal(src[arrays['camera_count'][src]==0],meta['non_metric_u'])
        assert np.array_equal(src[(arrays['capture_flags'][src]&65536)!=0],meta['closeup_u'])
    clip=g['animations'][0]
    nodes=g['nodes']
    names={item['name']:i for i,item in enumerate(nodes)}
    assert len(names)==len(nodes)
    parent_of={}
    for p_idx,nd in enumerate(nodes):
        for c_idx in nd.get('children',()):
            assert c_idx not in parent_of,(p_idx,c_idx)
            parent_of[c_idx]=p_idx
    values={}
    cubic={}
    t=acc(clip['samplers'][0]['input'])[:,0]
    assert np.all(np.diff(t)>0)
    expected=arrays['time'][src]-arrays['time'][src[0]]
    assert np.max(abs(t-np.arange(n)/profile['rate_hz']))<2.e-5
    max_dt=float(np.max(abs(t-expected)))
    assert max_dt<2.e-5
    for item in clip['channels']:
        target=item['target'];index=target['node'];field=target['path']
        sampler=clip['samplers'][item['sampler']]
        assert sampler['input']==clip['samplers'][0]['input']
        assert (index,field) not in values
        a=acc(sampler['output'])
        if sampler.get('interpolation')=='CUBICSPLINE':
            assert field=='translation' and nodes[index]['name'] in ('L_shoe','R_shoe','L_cuff','R_cuff')
            assert np.isfinite(a).all() and a.shape==(3*n,3)
            cubic[index]=a.reshape(n,3,3)
            a=cubic[index][:,1]
        elif field in ('translation','rotation'):
            assert sampler.get('interpolation','LINEAR')=='LINEAR'
        assert np.isfinite(a).all() and len(a)==n
        if field=='rotation':
            assert np.max(np.abs(np.linalg.norm(a,axis=1)-1.))<1.e-6
        values[index,field]=a
    def field(index,key):
        if (index,key) in values:return values[index,key]
        default={'translation':[0.,0.,0.],'rotation':[0.,0.,0.,1.],'scale':[1.,1.,1.]}[key]
        return np.broadcast_to(np.asarray(nodes[index].get(key,default),dtype=float),(n,len(default)))
    world_cache={}
    def world_trs(index,visiting=()):
        if index in world_cache:return world_cache[index]
        assert index not in visiting,'Cycle in glTF node hierarchy'
        lq=field(index,'rotation')
        ls=field(index,'scale')
        lt=field(index,'translation')
        if index in parent_of:
            pq,ps,pt=world_trs(parent_of[index],(*visiting,index))
            assert np.allclose(ps[:,:1],ps,atol=1.e-7,rtol=0.),'Non-uniform parent scale under child transform'
            wq=qmul(pq,lq)
            ws=ps*ls
            wt=pt+rotated(pq,ps*lt)
            res=(wq,ws,wt)
        else:
            res=(lq,ls,lt)
        world_cache[index]=res
        return res
    parent=names['Tracked athlete']
    children=nodes[parent]['children']
    good=np.isfinite(xyz[:,0,0])
    assert np.array_equal(np.flatnonzero(~good)+src[0],meta['hidden_u'])
    parent_q,parent_s,parent_t=world_trs(parent)
    assert np.array_equal(parent_s,np.tile(good[:,None],(1,3)).astype(float))
    if parent in parent_of:
        anc=parent_of[parent]
        while anc is not None:
            assert all((anc,k) not in values for k in ('translation','rotation','scale'))
            anc=parent_of.get(anc)
    point={}
    for k,name in enumerate(profile['markers']):
        i=names[name]
        assert i in children and nodes[i]['extras']['markerIndex']==k
        point[name]=world_trs(i)[2]
    y=np.stack(list(point.values()),1)
    diff=np.max(abs((y[:,:,[0,2,1]]*[1.,-1.,1.]-xyz)[good]))
    assert diff<5.e-6,diff
    ends=[];shoes=[];footwear={}
    for i in children:
        item=nodes[i]
        links=item.get('extras',{}).get('segment')
        if not links:continue
        x,y=links
        lq,ls,first=world_trs(i)
        v=rotated(lq,ls*[0.,1.,0.])
        ends.append(max(np.max(abs(first-point[x])),np.max(abs(first+v-point[y]))))
    for leg,letter in enumerate('LR'):
        i=names[letter+'_shoe']
        sq,_,st=world_trs(i)
        for key,v in [('forward',[1.,0.,0.]),('up',[0.,1.,0.])]:
            r=rotated(sq,v)
            ref=arrays[key][src,leg][:,[0,2,1]]*[1.,1.,-1.]
            shoes.append(np.max(abs(r-ref)[good]))
        assert np.max(abs(st-point[letter+'_mid_rail']))<1.e-5
        if profile.get('display_window'):
            # Read every primitive, independently of any hull or nominal
            # shoe dimensions used by the exporter.
            for part,joint in [('shoe','mid_rail'),('cuff','ankle')]:
                key=letter+'_'+part
                j=names[key]
                assert j in children
                parts=g['meshes'][nodes[j]['mesh']]['primitives']
                vertices=np.concatenate([acc(k['attributes']['POSITION']) for k in parts])
                wq,ws,position=world_trs(j)
                assert np.max(abs(position-point[letter+'_'+joint]))<1.e-5
                low=mesh_heights(vertices,wq,ws,position)
                assert low.min()>=-1.e-5,(key,src[low.argmin()],low.min())
                footwear[key]=dict(
                    vertices=len(vertices),minimum_m=float(low.min()),
                    worst_u=int(src[low.argmin()]),
                    sweep=sweep_mesh(
                        vertices,field(j,'rotation'),field(j,'scale'),field(j,'translation'),
                        t,cubic.get(j),parent=(parent_q,parent_t,parent_s)))
                if part=='cuff':
                    shin=point[letter+'_knee']-position
                    shin/=np.linalg.norm(shin,axis=1,keepdims=True)
                    assert np.max(abs(rotated(wq,[0.,1.,0.])-shin))<1.e-5
                    continue
                # All five measured contacts must occur on the steel.
                for marker in ('tail','rear_rocker','mid_rail','fore_rocker','pick'):
                    delta=point[letter+'_'+marker]-position
                    local=rotated(qconj(wq[:1]),delta[:1])[0]/ws[0]
                    k=np.linalg.norm(vertices-local,axis=1).argmin()
                    assert np.max(abs(rotated(wq,ws*vertices[k])-delta))<1.e-5
    assert max(ends)<1.e-5 and max(shoes)<1.e-5
    # Reproject every marker using only transforms read back from the GLB.
    framing={}
    markers=np.stack(list(point.values()),1)
    if profile.get('display_window'):
        # Validate the animated local Y axis and ear-to-vertex distance in
        # world coordinates. Include the crown in the framing audit.
        i=names['Head orientation']
        hq,hs,hpos=world_trs(i)
        ear=(point['L_ear']+point['R_ear'])*.5
        normal=np.cross(point['nose']-ear,point['L_ear']-point['R_ear'])
        normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
        crown=rotated(hq,hs*[0.,1.,0.])
        scale=json.loads((folder/'summary.json').read_text('utf8'))['body_scale']
        assert np.max(abs(hpos-ear))<1.e-5
        assert np.max(abs(crown-.120*scale*normal))<1.e-5
        markers=np.concatenate([markers,(ear+crown)[:,None]],axis=1)
    for cname in ['Follow','Overview']:
        index=names[cname]
        lens=g['cameras'][nodes[index]['camera']]['perspective']
        q,_,cpos=world_trs(index)
        cam=np.stack([rotated(q,b) for b in np.eye(3)],2)
        view=(markers-cpos[:,None])@cam
        depth=-view[good,:,2]
        assert np.min(depth)>lens['znear'] and np.max(depth)<lens['zfar']
        uv=view[good,:,:2]/(depth[:,:,None]*np.tan(lens['yfov']/2))
        uv[:,:,0]/=lens['aspectRatio']
        extent=abs(uv).max((1,2))
        if profile.get('display_window'):
            assert extent.max()<=1.,(cname,extent.max())
        framing[cname]=dict(p99_extent=float(np.percentile(extent,99)),max_extent=float(extent.max()),
            clipped=int((extent>1).sum()),worst_u=int(src[good][extent.argmax()]))
    return dict(samples=n,rate_hz=profile['rate_hz'],max_time_error_s=max_dt,visible=int(good.sum()),hidden=int((~good).sum()),markers=len(point),links=len(ends),
            framing=framing,footwear=footwear,max_marker_component_m=float(diff),
            max_link_component_m=float(max(ends)),max_axis_component=float(max(shoes)))
if __name__=='__main__':
    folder=Path('results')
    profile=json.loads((folder/'markers.json').read_text('utf8'))
    rows=(folder/'motion.trc').read_text('ascii').splitlines()[6:]
    xyz=np.array([[float(v)if v else np.nan for v in r.split('\t')[2:]]for r in rows]).reshape(len(rows),-1,3)
    with np.load(folder/'pose.npz')as a:
        print(json.dumps(test(folder,xyz,profile,a),allow_nan=False))
