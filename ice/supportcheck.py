"""Source-only post-fit audit. No use by tracking, training or optimization.
Sampling excludes explicit pose/contact/flight reviews and blade/body labels.
The visible-low-boot audit never establishes a load, contact force or true edge.
"""
from pathlib import Path
import json,sys
import numpy as np,cv2
from .util import get,probe,write_json,jpg,label
from .timeline import load,samples
from .cameras import read
from .events import read_motion,review_file
from .rtm import crop
SIZE=240
def design():
    rnd=np.random.default_rng(221017)
    C=read()
    M=read_motion()
    f=C.ids
    avoid=[]
    for rec in json.loads(Path('annotations/blades.json').read_text('utf8')).values():avoid.append(rec['frame'])
    for rec in json.loads(Path('annotations/checks.json').read_text('utf8'))['records']:avoid.append(rec['frame'])
    review=review_file()
    for key in ['pose_relations','limb_review','knee_slide']:
        for a,b,*_ in review.get(key,[]):avoid.extend(range(a,b+1))
    eligible=C.valid&~C.dissolve&~np.isin(f,avoid)&(M.flight==0)&(M.spin==0)&(M.support<0)
    margin=samples(load().rate,.08)
    for e in review['flights']:eligible&=~((f>=e['off']-margin)&(f<=e['on']+margin))
    if Path('ice-project.json').is_file() and json.loads(Path('ice-project.json').read_text('utf8'))['recipe']=='venue':
        from .batch.sampling import stratify
        for key in ['image_order','legs_occluded','hand_ice','hand_support','seated','forearm_ice','low_lunge','settled_kneel','boot_slide','overhead_catch',
                    'boot_occluded','above_knee','visible_free','toe_steps','pick_contact','occlusion_order','rail_order','outline_omissions']:
            for a,b,*_ in review.get(key,[]):eligible&=~((f>=a)&(f<=b))
        extra=Path('annotations/boot_centres.json')
        if extra.is_file():
            marks=json.loads(extra.read_text('utf8'))['labels'].values()
            eligible&=~np.isin(f,[r['frame'] for r in marks])
        selected=[a for a,_ in stratify(C,eligible,160,rnd)]
        rnd.shuffle(selected)
        return selected
    choices=[]
    for key,count in [('main',116),('low',20),('wide',12),('overhead',12)]:
        seq=f[eligible&(C.label==key)]
        for chunk in np.array_split(seq,count):choices.append(int(rnd.choice(chunk)))
    rnd.shuffle(choices)
    return choices

def grid():
    choices=design()
    print('support check selection',len(choices))
    b=np.load('work/boxes.npy')
    specs={}
    for n in range(0,len(choices),20):
        imgs=[]
        for v,i in enumerate(choices[n:n+20]):
            a,M=crop(get(i),b[i],(SIZE,SIZE),pad=1.14)
            specs[str(i)]=M
            marks=a.copy()
            for r in range(1,10):
                u=SIZE*r//10
                color=(82,146,231) if r==5 else (194,117,37)
                cv2.line(marks,(u,18),(u,SIZE-16),color,1)
            a=cv2.addWeighted(a,.65,marks,.35,0)
            a[-14:]=[25,30,32]
            for r in range(1,10):
                u=SIZE*r//10
                cv2.putText(a,str(r*10),(u-7,SIZE-3),0,.32,(220,235,245),1,cv2.LINE_AA)
            label(a,str(n+v+1),4,18,.48)
            a[:,0]=a[:,-1]=[44,38,19]
            imgs.append(a)
        jpg(f'support_{n//20+1}',np.vstack([np.hstack(imgs[j:j+5])for j in range(0,20,5)]),98)
    write_json('work/support_samples.json',dict(frames=choices,transforms=specs))

def encode():
    designfile=json.loads(Path('work/support_samples.json').read_text('utf8'))
    x=Path('work/support_x.txt').read_text('utf8').upper().split()
    seq=designfile['frames']
    assert seq==design() and len(seq)==len(x)
    data=[]
    for k,(f,s) in enumerate(zip(seq,x)):
        row=dict(frame=f,slot=k+1,observation='close_or_level' if s=='=' else 'unreadable' if s=='?' else 'distinct_low_boot')
        if s not in ('=','?'):
            side=s[-1] if s[-1]in 'LR'else None
            xp=float(s[:-1] if side else s)
            M=np.asarray(designfile['transforms'][str(f)])
            assert 0.<xp<100
            row.update(x_percent=xp,x_pixel=float(xp*SIZE*.01*M[0,0]+M[0,2]),crop_side_px=float(M[0,0]*SIZE),anatomical_side=side)
        data.append(row)
    write_json('annotations/support_checks.json',dict(sha256=probe()['sha256'],seed=221017,
       selection='Stratified time blocks by view, shuffled. Excludes manually reviewed support, airborne and spin states, body mark frames, blade annotations, grasp/limb/kneel review.',
       method='Independent inspection of the source alone, 240-px cropped image. If one skate appears clearly below a lifted mate, mark its horizontal centre. Anatomical side optional only if recognisable. Close or level is not a bilateral-contact claim.',
       unit='x_percent is crop-relative. x_pixel belongs to the 1920 by 1080 source canvas.',records=data))
if __name__=='__main__':
    if sys.argv[1]=='grid':grid()
    elif sys.argv[1]=='encode':encode()

def assess(path=Path('results')):
    labels=json.loads(Path('annotations/support_checks.json').read_text('utf8'))
    A=dict(np.load(path/'pose.npz',allow_pickle=False))
    assert labels['sha256']==json.loads((path/'summary.json').read_text('utf8'))['source']['sha256']
    scored=[]
    # A later visual revision may cover some of the original sample slots.
    # Keep the fixed set (including disagreements) and also report the subset
    # without direct cues. Never redraw a more convenient sample.
    review=review_file()
    cues=['observed_support','visible_free','above_knee','knee_slide','hand_ice','hand_support','seated','forearm_ice',
          'low_lunge','settled_kneel','boot_slide','boot_occluded','legs_occluded','limb_review','image_order','toe_steps','pick_contact',
          'pose_relations','overhead_catch','occlusion_order','rail_order','outline_omissions']
    overlap=[]
    for r in labels['records']:
        f=r['frame']
        tags=[key for key in cues if any(a<=f<=b for a,b,*_ in review.get(key,[]))]
        if tags:
            overlap.append(dict(frame=f,cues=tags))
        if r['observation']!='distinct_low_boot':continue
        i=r['frame'];j=A['source_to_view'][i];u=A['view_to_capture'][j]
        assert A['review_support'][j]<0 or 'observed_support' in tags
        # Choose by position alone. Side, boot height and inferred support are
        # never used to decide which prediction the image label should match.
        x=A['blade_uv'][j,:,:,0].mean(-1)
        err=abs(x-r['x_pixel'])/r['crop_side_px']
        k=np.argmin(err)
        resolved=bool(err[k]<.08 and err[1-k]-err[k]>.04)
        item=dict(frame=i,slot=r['slot'],view=str(A['camera_name'][j]),ordered_by='x_only',associated=resolved,
                  relative_best=err[k],relative_margin=err[1-k]-err[k])
        if tags:
            item['later_cues']=tags
        if resolved:
            low,other=A['contact'][u,[k,1-k]]
            item.update(contact_assigned=low,other_free=~other,only_visible_lower=low&~other,
                 associated_to='LR'[k],lifted_foot_clearance_m=A['clearance'][u,1-k],
                 reviewed_side=r['anatomical_side'],same_side=('LR'[k]==r['anatomical_side'])if r['anatomical_side']else None)
        scored.append(item)
    n=len(labels['records'])
    use=[s for s in scored if s['associated']]
    unclear=sum(r['observation']=='unreadable' for r in labels['records'])
    data=dict(source=labels['sha256'],inspected=n,unreadable=unclear,close_or_level=n-len(scored)-unclear,
              distinct_foot=len(scored),associated=len(use),assigned=sum(int(x['contact_assigned'])for x in use),
              unique_support=sum(int(x['only_visible_lower'])for x in use),mate_free=sum(int(x['other_free'])for x in use),
              anatomical_checks=sum(x['same_side']is not None for x in use),anatomical_agreement=sum(x['same_side']is True for x in use),
              caveat='Single-frame appearance of a clearly lower boot. Not a test of true force, bilateral contact or inside/outside edge. Anatomical sides are subjective.',
              association='Nearest horizontal projected rail midpoint within 8% of crop width, runner-up at least four percentage points further away. Side is ignored in matching.',
              records=scored)
    if overlap:
        clean=[x for x in use if not x.get('later_cues')]
        data['later_review']=overlap
        data['without_later_cues']=dict(inspected=n-len(overlap),
              distinct_foot=sum(not x.get('later_cues') for x in scored),associated=len(clean),
              unique_support=sum(int(x['only_visible_lower']) for x in clean),
              anatomical_checks=sum(x['same_side']is not None for x in clean),
              anatomical_agreement=sum(x['same_side']is True for x in clean))
    print({k:v for k,v in data.items()if k!='records'})
    for item in use:
        if not item['only_visible_lower']or item['same_side']is False:print(item)
    write_json('work/contact_checks.json',data)
    write_json(path/'validation/contact_checks.json',data)
    return data
if __name__=='__main__' and sys.argv[1]=='eval':assess()
