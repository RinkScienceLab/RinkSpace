"""Offline, visual comparison of the two skating arc estimates."""
import json,shutil
from pathlib import Path
import numpy as np
from examples.blade_arcs import package_inputs,calculate,leave_tables,plane

def payload(folder,a,g,obs,groups,rows,stats):
    profile=json.loads((folder/'summary.json').read_text('utf8'))
    v=np.array([r['j']for r in rows],int)
    s=np.array([int(r['side']=='R')for r in rows],int)
    u=a['view_to_capture'][v]
    uv=obs['uv'][v,s]
    if len(v) and Path('work/cameras.npz').is_file():
        from .cameras import read as read_cameras
        ground=read_cameras().plane(uv.mean(1),j=v,z=stats['height_m'])[...,:2]
    else:
        ground=plane(uv.mean(1),stats['height_m'],a['camera_centre'][v],a['camera_R'][v],
                     a['camera_focal'][v],a['camera_distortion'][v])
    accepted=obs['ok'][v,s]
    w=a['blade'][u,s,:,:2].mean(1)
    keys=('u j frame pts_s side camera support edge roll_deg row_sensitivity_m fit screened comparison used_points '
          'window_begin_f window_end_f centre_x_m centre_y_m vx_mps vy_mps ax_mps2 ay_mps2 curve_scale_mps '
          'signed_curvature_per_m radius_m bend_left_m travel_cosine travel bend_side midpoint_median_error_px '
          'apparent_bend_px short_bend_m long_bend_m omission_min_bend_m omission_max_bend_m high_mid_bend_m '
          'high_ends_bend_m minus3_bend_m plus3_bend_m minus6_bend_m plus6_bend_m central_test_x_px central_test_y_px '
          'central_test_error_px steady window_ok omission_ok heights_ok pixel3_ok pixel6_ok').split()
    def val(x):
        if isinstance(x,(float,np.floating)):
            return round(float(x),6) if np.isfinite(x) else None
        if isinstance(x,(np.integer,np.bool_)):return int(x)
        return x
    points=[]
    for i,r in enumerate(rows):
        raw=uv[i].round(3).reshape(-1).tolist() if accepted[i] else None
        pos=ground[i].round(5).tolist() if accepted[i] else None
        points.append([val(r[k])for k in keys]+[raw,pos,w[i].round(5).tolist(),
            a['blade_uv'][v[i],s[i]].round(3).reshape(-1).tolist(),round(float(obs['extent'][v[i]]),3),
            round(float(a['time'][u[i]]),6),int(a['shot'][v[i]]),float(a['pts'][r['frame']+1]-r['pts_s'])
             if r['frame']+1<len(a['pts'])else float(a['pts'][-1]-a['pts'][-2])])
    return dict(names=keys+'raw plane location joint span time shot dt'.split(),records=points,
           rink=profile['rink_length_width_radius_m'],duration=profile['source']['duration'],
           step=float(np.median(np.diff(a['time']))),stats=stats)

def build(folder=Path('results')):
    if Path('work/blade.npz').exists():package_inputs(folder)
    if not (folder/'blade_proposals.npz').exists():return
    example=Path(__file__).resolve().parents[1]/'examples/blade_arcs.py'
    dest=folder.parent/'examples/blade_arcs.py'
    project=folder.parent/'ice-project.json'
    linked=project.is_file() and json.loads(project.read_text('utf8')).get('recipe')=='venue'
    if not linked and not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(example,dest)
    data=calculate(folder)
    leave_tables(folder,*data[-2:])
    pack=payload(folder,*data)
    template=Path(__file__).with_name('arcs.html').read_text('utf8')
    if linked:
        template=template.replace('<a href="../examples/blade_arcs.py" download>复算程序 Python ↓</a>','')
    script=Path(__file__).with_name('arcs.js').read_text('utf8')
    html=template.replace('/*PACK*/',json.dumps(pack,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')).replace('/*APP*/',script)
    (folder/'arcs.html').write_text(html,encoding='utf8')
    print('Arc audit',len(pack['records']),'foot contacts')
if __name__=='__main__':build()
