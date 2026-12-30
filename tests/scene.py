"""Read back animated transforms without the exporter or any rendering library."""
from pathlib import Path
import json,struct
import numpy as np

def rotated(q,v):
    x=q[:,:3]
    return v+2*np.cross(x,np.cross(x,v)+q[:,3:]*v)

def mesh_heights(vertices, q, scale, position):
    """Minimum Y per sample from the actual glTF mesh, including bevels."""
    vertical=rotated(q*[-1.,-1.,-1.,1.],[0.,1.,0.])*scale
    height=vertical@vertices.T
    return height.min(1)+position[:,1]


def sweep_mesh(vertices, q, scale, position, times, keys=None):
    """Certify the actual glTF interpolation by adaptive chord bounds.

    The second derivative of one rotated vertex in normalized interval
    time has norm at most radius * angle**2. Translation is at most
    cubic, so its vertical second derivative peaks at one of the ends.
    A chord of width w therefore bounds the dip by max(0,M)*w**2/8.
    """
    assert np.all(scale == scale[0]) and np.isfinite(vertices).all()
    points = vertices*scale[0]
    q = q/np.linalg.norm(q,axis=1,keepdims=True)
    dot = np.sum(q[:-1]*q[1:],axis=1)
    half = np.arccos(np.minimum(abs(dot),1.))
    # Read the actual tangents in seconds, including float32 time steps.
    a = b = np.zeros(len(half))
    if keys is not None:
        dt = np.diff(times)[:,None]
        delta = np.diff(keys[:,1],axis=0)
        start = dt*keys[:-1,2]-delta
        end = delta-dt*keys[1:,0]
        assert np.max(abs(start-end))<1.e-6
        assert np.max(abs(start[:,[0,2]]))<1.e-6
        a,b = start[:,1],end[:,1]
        assert min(a.min(),b.min())>=-1.e-6
    curvature = 2.*np.maximum(b-2.*a,a-2.*b)
    limit = np.maximum(0.,(2.*half[:,None])**2*np.linalg.norm(points,axis=1)+curvature[:,None])
    axis = rotated(q*[-1.,-1.,-1.,1.],[0.,1.,0.])
    heights = axis@points.T+position[:,1,None]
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
        angle = half[i]
        v = np.sinc(angle/np.pi)
        w0 = (1.-s)*np.sinc((1.-s)*angle/np.pi)/v
        w1 = s*np.sinc(s*angle/np.pi)/v*np.where(dot[i]<0.,-1.,1.)
        rotation = q[i]*w0[:,None]+q[i+1]*w1[:,None]
        y = (1.-s)*position[i,1]+s*position[i+1,1]
        y += s*(1.-s)*((1.-s)*a[i]+s*b[i])
        y += rotated(rotation,points[k])[:,1]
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
                maximum_arc_m=float(np.max(np.maximum(a,b),initial=0.)/4.),passed=True)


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
        return np.broadcast_to(np.asarray(nodes[index].get(key,default)),(n,len(default)))
    parent=names['Tracked athlete']
    children=nodes[parent]['children']
    good=np.isfinite(xyz[:,0,0])
    assert np.array_equal(np.flatnonzero(~good)+src[0],meta['hidden_u'])
    assert np.array_equal(field(parent,'scale'),np.tile(good[:,None],(1,3)).astype(float))
    offset=field(parent,'translation')
    point={}
    for k,name in enumerate(profile['markers']):
        i=names[name]
        assert i in children and nodes[i]['extras']['markerIndex']==k
        point[name]=offset+field(i,'translation')
    y=np.stack(list(point.values()),1)
    diff=np.max(abs((y[:,:,[0,2,1]]*[1.,-1.,1.]-xyz)[good]))
    assert diff<5.e-6,diff
    ends=[];shoes=[];footwear={}
    for i in children:
        item=nodes[i]
        links=item.get('extras',{}).get('segment')
        if not links:continue
        x,y=links
        v=rotated(field(i,'rotation'),field(i,'scale')*[0.,1.,0.])
        first=offset+field(i,'translation')
        ends.append(max(np.max(abs(first-point[x])),np.max(abs(first+v-point[y]))))
    for leg,letter in enumerate('LR'):
        i=names[letter+'_shoe']
        for key,v in [('forward',[1.,0.,0.]),('up',[0.,1.,0.])]:
            r=rotated(field(i,'rotation'),v)
            ref=arrays[key][src,leg][:,[0,2,1]]*[1.,1.,-1.]
            shoes.append(np.max(abs(r-ref)[good]))
        assert np.max(abs(field(i,'translation')+offset-point[letter+'_mid_rail']))<1.e-5
        if profile.get('display_window'):
            # Read every primitive, independently of any hull or nominal
            # shoe dimensions used by the exporter.
            for part,joint in [('shoe','mid_rail'),('cuff','ankle')]:
                key=letter+'_'+part
                j=names[key]
                assert j in children
                parts=g['meshes'][nodes[j]['mesh']]['primitives']
                vertices=np.concatenate([acc(k['attributes']['POSITION']) for k in parts])
                q,scale=field(j,'rotation'),field(j,'scale')
                position=offset+field(j,'translation')
                assert np.max(abs(position-point[letter+'_'+joint]))<1.e-5
                low=mesh_heights(vertices,q,scale,position)
                assert low.min()>=-1.e-5,(key,src[low.argmin()],low.min())
                footwear[key]=dict(vertices=len(vertices),minimum_m=float(low.min()),
                                   worst_u=int(src[low.argmin()]),
                                   sweep=sweep_mesh(vertices,q,scale,position,t,cubic.get(j)))
                if part=='cuff':
                    shin=point[letter+'_knee']-position
                    shin/=np.linalg.norm(shin,axis=1,keepdims=True)
                    assert np.max(abs(rotated(q,[0.,1.,0.])-shin))<1.e-5
                    continue
                # All five measured contacts must occur on the steel.
                for marker in ('tail','rear_rocker','mid_rail','fore_rocker','pick'):
                    delta=point[letter+'_'+marker]-position
                    local=rotated(q[:1]*[-1.,-1.,-1.,1.],delta[:1])[0]/scale[0]
                    k=np.linalg.norm(vertices-local,axis=1).argmin()
                    assert np.max(abs(rotated(q,scale*vertices[k])-delta))<1.e-5
    assert max(ends)<1.e-5 and max(shoes)<1.e-5
    # Reproject every marker using only transforms read back from the GLB.
    framing={}
    markers=np.stack(list(point.values()),1)
    if profile.get('display_window'):
        # Validate the animated local Y axis and ear-to-vertex distance in
        # world coordinates. Include the crown in the framing audit.
        i=names['Head orientation']
        ear=(point['L_ear']+point['R_ear'])*.5
        normal=np.cross(point['nose']-ear,point['L_ear']-point['R_ear'])
        normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
        crown=rotated(field(i,'rotation'),field(i,'scale')*[0.,1.,0.])
        scale=json.loads((folder/'summary.json').read_text('utf8'))['body_scale']
        assert np.max(abs(field(i,'translation')+offset-ear))<1.e-5
        assert np.max(abs(crown-.120*scale*normal))<1.e-5
        markers=np.concatenate([markers,(ear+crown)[:,None]],axis=1)
    for cname in ['Follow','Overview']:
        index=names[cname]
        lens=g['cameras'][nodes[index]['camera']]['perspective']
        q=field(index,'rotation')
        cam=np.stack([rotated(q,b) for b in np.eye(3)],2)
        view=(markers-field(index,'translation')[:,None])@cam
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
