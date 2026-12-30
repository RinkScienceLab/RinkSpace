"""Local skate endpoint heatmaps and visibility. Trained on crops annotated from this source.
No identities, test labels, adjacent test frames, world trajectory, or event information are used for training.
"""
import sys,time,math,json,copy
from pathlib import Path
import numpy as np, cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from .util import *
from .timeline import load
from .cameras import read,summarize
from .measure import rough_feet,combine
from .skate_labels import windows
from .paths import asset

DEV='cuda' if torch.cuda.is_available() else 'cpu'
PATCH=96
EXTENT=1.52
SIDE=160
HEAT=PATCH//2
BLADES=Path('weights')
torch.set_num_threads(4)

def patch(im,x,y,sc,extent=EXTENT,side=SIDE):
    scale=(side-1)/max(sc*extent,1.)
    mat=np.array([[scale,0,(side-1)*.5-x*scale],[0,scale,(side-1)*.5-y*scale]])
    return cv2.warpAffine(im,mat,(side,side),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
def training_data(split='train'):
    T=load()
    samples=list(json.loads(Path('annotations/blades.json').read_text()).values())
    # A contiguous slice of each training interval is used only for model selection.
    tw=windows(T)
    select=[]
    for r in samples:
        f=r['frame']
        i=T.idx[f]
        assert (tw[i]==2 if r['subset']=='test' else tw[i]==0)
        val=2.1<((float(T.t[i])-5.1)%7.3)<3.0
        if split=='test':
            if r['subset']!='test':continue
        elif r['subset']!='train' or (split!='full' and val!=(split=='val')):continue
        select.append(r)
    def item(row):
        x,y,sc=row['roi']
        im=patch(get(row['frame']),x,y,sc)
        if row['weight']>0:
            pts=(np.array([row['heel'],row['pick']])-[x,y])/sc
        else:pts=np.zeros((2,2))
        return im,pts,row['weight'],sc,row['frame']
    data=list(zip(*read_many(select,item,threads=6)))
    a=[torch.as_tensor(np.stack(seq),device=DEV) for seq in data]
    a[0]=a[0].permute(0,3,1,2)
    return a[0],a[1].float(),a[2].float(),a[3].float(),a[4]
def grid(n,dev=DEV):
    a=torch.linspace(-.5,.5,n,device=dev)
    return torch.stack(torch.meshgrid(a,a,indexing='xy'),-1)
def transforms(n,dev=DEV,aug=True,flip=False,tilt=0.,zoom=1.):
    u=lambda: torch.rand(n,device=dev)*2-1
    if aug:
        a=u()*.46
        a+=u()*1.55*(torch.rand(n,device=dev)<.21)
        side=torch.sign(u())
        z=1.+u()*.185
        b=torch.stack([u(),u()],-1)*.083
        ratio=1+u()*.065
        shear=u()*.055
    else:
        a=torch.full((n,),float(tilt),device=dev)
        side=-1 if flip else 1
        z=zoom
        ratio=1
        shear=0
        b=torch.zeros((n,2),device=dev)
    c,s=a.cos(),a.sin()
    M=torch.stack([side*c,-s+shear,side*s,c*ratio],1).reshape(n,2,2)
    M=M*(z[:,None,None] if aug else z)
    return M,b
def inverse2(M):
    x,y,z,w=M.reshape(-1,4).unbind(-1)
    return (torch.stack([w,-y,-z,x],1)/(x*w-z*y)[:,None]).view(-1,2,2)
def prepare(im,M,b,g,aug):
    p=(g.reshape(1,-1,2)-b[:,None])@inverse2(M).transpose(1,2)
    f=F.grid_sample(im.float()/255,p.view(len(im),PATCH,PATCH,2)*(2./EXTENT),mode='bilinear',align_corners=True,padding_mode='border')
    if aug:
        def r(c=1):return torch.rand(len(im),c,1,1,device=im.device)*2-1
        blurred=F.avg_pool2d(F.pad(f,(2,2,2,2),mode='reflect'),5,1)
        f=f+(blurred-f)*torch.relu(r())*.91
        f=f*(1+.24*r()+.085*r(3))+.09*r()+.035*r(3)
        f=f+torch.randn_like(f)*(.017*r())
        f=f.clamp(0.,1.)
    y=(f[:,0:1]*.114+f[:,1:2]*.587+f[:,2:3]*.299)
    local=F.avg_pool2d(F.pad(y,(5,5,5,5),mode='reflect'),11,1)
    mean=y.mean(dim=(2,3),keepdims=True)
    sd=(y-mean).square().mean(dim=(2,3),keepdims=True).sqrt().clamp(min=.064)
    coords=g.permute(2,0,1).expand(len(im),2,-1,-1)
    gauss=torch.exp(-12*coords.square().sum(1,keepdim=True))
    return torch.cat([(y-.67)*3,(y-mean)/sd,(y-local)*9,(f[:,0:1]-f[:,2:3])*4,(f[:,1:2]-y)*10,coords*2,gauss],1).clamp(-4,4)

def conv(a,b,s=1,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,s,k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU(inplace=True))
class Residual(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.block=nn.Sequential(conv(c,c),nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c))
    def forward(self,x):return F.silu(x+self.block(x))
class EdgeNet(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        c=width
        self.s0=nn.Sequential(conv(8,c,s=2,k=5),Residual(c))
        self.s1=nn.Sequential(conv(c,c*2,2),Residual(c*2))
        self.s2=nn.Sequential(conv(c*2,c*3,2),Residual(c*3),Residual(c*3))
        self.s3=nn.Sequential(conv(c*3,c*4,2),Residual(c*4),Residual(c*4),nn.Dropout2d(.09),conv(c*4,c*3))
        self.up2=nn.Sequential(conv(c*6,c*3),Residual(c*3),conv(c*3,c*2))
        self.up1=nn.Sequential(conv(c*4,c*2),Residual(c*2),conv(c*2,c))
        self.up0=nn.Sequential(conv(c*2,c),Residual(c),nn.Conv2d(c,3,1))
        self.known=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(c*3,1))
    def forward(self,x):
        a=self.s0(x)
        b=self.s1(a)
        c=self.s2(b)
        d=self.s3(c)
        def merge(low,high):return torch.cat([F.interpolate(low,scale_factor=2,mode='bilinear',align_corners=False),high],1)
        v=self.up2(merge(d,c))
        v=self.up1(merge(v,b))
        return self.up0(merge(v,a)),self.known(d)[:,0]

def loss(out,xy,w,gh):
    u,known=out
    u=u.float()
    truth=torch.cat([xy,xy.mean(1,keepdim=True)],1)
    d2=(truth[:,:,None,None]-gh).square().sum(-1)
    g=torch.exp(-d2/(2*.034**2))
    target=g/g.sum((-1,-2),keepdim=True).clamp(min=1.e-6)
    prob=u.flatten(2).log_softmax(-1).view_as(u)
    ce=-(target*prob).sum((-1,-2))
    valid=(truth.abs().amax(-1)<.51)*w[:,None]
    valid[:,2]*=.55
    # Unlocalized output on crops that even a human could not resolve.
    uncertain=-(w[:,None]==0).float()*prob.flatten(2).mean(-1)
    err=(prob.exp()*d2).sum((-1,-2))
    return ((ce+2.8*err)*valid+.13*uncertain).mean()+.25*F.binary_cross_entropy_with_logits(known.float(),(w>0).float())

def peak(u,g):
    n,c,h,w=u.shape
    flat=u.reshape(n,c,-1)
    p=flat.softmax(-1)
    rough=g.reshape(-1,2)[flat.argmax(2)]
    r2=(rough[:,:,None,None]-g).square().sum(-1)
    w=p.reshape_as(u)*(r2<.085**2)
    mass=w.sum((-1,-2))
    xy=(w[...,None]*g).sum((-2,-3))/mass[...,None].clamp(min=1.e-6)
    return xy,mass
@torch.no_grad()
def predict(net,im,tta=2,bs=96):
    g,gh=grid(PATCH),grid(HEAT)
    ret=[]
    for part in im.split(bs):
        heat=[]
        vis=[]
        for f,t,z in [(False,0,1),(True,0,1),(True,-.17,.97),(False,.17,.97),(True,.045,1.10),(False,-.045,1.10)][:tta]:
            M,b=transforms(len(part),part.device,False,f,t,z)
            x=prepare(part,M,b,g,False)
            with torch.autocast(device_type=DEV,enabled=DEV=='cuda'):
                u,v=net(x.contiguous(memory_format=torch.channels_last))
            h=(gh.reshape(1,-1,2)@M.transpose(1,2)).view(len(part),HEAT,HEAT,2)
            p=u.float().flatten(2).softmax(-1).view_as(u)
            heat.append(F.grid_sample(p,h*2,align_corners=True)*z*z)
            vis.append(v.float().sigmoid())
        xy,mass=peak(torch.stack(heat).mean(0).clamp(min=1.e-8).log(),gh)
        v=torch.stack(vis).mean(0)
        consistency=torch.norm(xy[:,2]-xy[:,:2].mean(1),dim=-1)
        conf=mass[:,:2].mean(1)*v/(1+(consistency/.075)**2)
        ret.append(torch.cat([xy[:,:2].flatten(1),conf[:,None],mass[:,:2]],1))
    return torch.cat(ret)
def errors(out,data):
    im,pts,w,sc,frame=data
    diff=(out[:,:4].view(-1,2,2)-pts).norm(dim=-1)
    err=diff*sc[:,None]
    norm=diff.mean(1)*.47
    opt=(out[:,:4].view(-1,2,2).flip(1)-pts).norm(dim=-1)
    return err,norm,torch.minimum(diff.mean(-1),opt.mean(-1))*.47
def score(out,data):
    err,m,both=errors(out,data)
    w=data[2]
    good=w>.5
    return (m[good].clamp(max=.1).mean()+.5*m[good].median()).item()*1000
def train(seed=124,epochs=140,split='train',width=24,bs=48):
    BLADES.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark=True
    data=training_data(split)
    tr,lab,weight,scale,frame=data
    val=training_data('val') if split=='train' else None
    net=EdgeNet(width).to(DEV,memory_format=torch.channels_last)
    ema=copy.deepcopy(net).eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.0023,weight_decay=.016,fused=DEV=='cuda')
    num=math.ceil(len(tr)/bs)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0026,total_steps=epochs*num,pct_start=.093,div_factor=8,final_div_factor=18)
    scaler=torch.amp.GradScaler('cuda',enabled=DEV=='cuda')
    print('Train',split,len(tr),'dev',len(val[0]) if val else 0,'weights',sum(p.numel() for p in net.parameters()),flush=True)
    g=grid(PATCH)
    gh=grid(HEAT)
    best=1.e6
    use_avg=[p for p in ema.state_dict().values() if p.dtype.is_floating_point]
    from_net=[p for p in net.state_dict().values() if p.dtype.is_floating_point]
    start=time.perf_counter()
    for e in range(epochs):
        losses=[]
        for ix in torch.randperm(len(tr),device=DEV).split(bs):
            M,b=transforms(len(ix))
            x=prepare(tr[ix],M,b,g,True).contiguous(memory_format=torch.channels_last)
            xy=lab[ix]@M.transpose(1,2)+b[:,None]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEV,enabled=DEV=='cuda'):
                pred=net(x)
            l=loss(pred,xy,weight[ix],gh)
            scaler.scale(l).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():torch._foreach_lerp_(use_avg,from_net,.08 if e<8 else .026)
            losses.append(l.detach())
        if (e+1)%5==0 or e==epochs-1 or e==0:
            val_score=score(predict(ema,val[0]),val) if val else -e
            elapsed=time.perf_counter()-start
            print(e+1,round(torch.stack(losses).mean().item(),4),'val',round(val_score,2),'time',round(elapsed,1),flush=True)
            if val_score<best:
                best=val_score
                torch.save(dict(state=ema.state_dict(),width=width,epoch=e+1,seed=seed,split=split),BLADES/f'blade_{split}_{seed}.pt')
    return best

def load_net(path):
    blob=torch.load(path,map_location=DEV,weights_only=True)
    model=EdgeNet(blob['width'])
    model.load_state_dict(blob['state'])
    print('loaded',path.name,'epoch',blob['epoch'],flush=True)
    return model.to(DEV,memory_format=torch.channels_last).eval()
def paths():
    return (sorted(BLADES.glob('blade_full_*.pt')) or sorted(BLADES.glob('blade_train_*.pt'))
            or sorted(asset('weights').glob('blade_full_*.pt')))
def ensemble(nets,images,tta,heads=None):
    pred=torch.stack([predict(net,images,tta) for net in nets])
    if heads is not None:
        heads.append(pred.cpu().numpy())
    if len(nets)==1:return pred[0]
    q=pred[:,:,4]
    avg=(pred*(.02+q[:,:,None])**2).sum(0)/((.02+q)**2).sum(0)[:,None]
    deviation=((pred[:,:,:4]-avg[:,:4])**2).mean((0,2))
    avg[:,4]/=(1+deviation/.061**2)
    return avg
def evaluate(split='val',files=None):
    data=training_data(split)
    nets=[load_net(p) for p in (files or paths())]
    out=ensemble(nets,data[0],6)
    w=data[2].cpu().numpy()
    frame=data[4].cpu().numpy()
    e,m,both=[v.cpu().numpy() for v in errors(out,data)]
    pred=out.cpu().numpy()
    report={}
    for label,sel in [('all_choice',w>0),('clear',w==1),('usable',(w>=.5)),('clear_confident',(w==1)&(pred[:,4]>.5)),('all_confident',(w>0)&(pred[:,4]>.5))]:
        report[label]=dict(n=int(sel.sum()),error_px=summarize(e[sel]),error_relative_to_patch=summarize(m[sel]/.47),unordered_relative=summarize(both[sel]/.47))
        print(label,sel.sum(),np.percentile(e[sel],[50,90,95]).round(2) if np.any(sel) else '-',
              'norm',np.percentile(m[sel]*1000,[50,90]).round(2) if np.any(sel) else '-')
    for key,mask in [('unresolved',w==0),('target',w>0)]:
        report[key]=dict(n=int(mask.sum()),conf=summarize(pred[mask,4]))
    print('score',score(out,data))
    write_json(f'work/blade_{split}_report.json',report)
    np.savez(f'work/blade_{split}_report.npz',frame=frame,w=w,pred=pred,err=e,ref=data[1].cpu().numpy(),scale=data[3].cpu().numpy())
def proposals(T,C):
    """Keep the proposed image regions fixed during a later camera refinement."""
    project=Path('ice-project.json')
    if project.is_file():
        from .batch import load as metadata,sha
        record=metadata(project)
        digest=record.get('blade_proposals_sha256')
        if digest:
            file=Path('annotations/blade_proposals.npz')
            if sha(file)!=digest or sha('input.mp4')!=record['source_sha256']:
                raise ValueError('Blade proposal digest changed')
            with np.load(file,allow_pickle=False) as data:
                xy,side=data['proposal'],data['extent']
                if (str(data['sha256'])!=record['source_sha256'] or not np.array_equal(data['ids'],T.frames)
                    or xy.shape!=(len(T.frames),2,2) or side.shape!=(len(T.frames),)
                    or not np.isfinite(xy).all() or not np.isfinite(side).all() or np.any(side<=0)):
                    raise ValueError('Invalid frozen blade regions')
                return xy,side
    p,_,_,b=combine(False)
    _,_,scale=rough_feet(p,b,C)
    center=p[:,[17,18,19,20,21,22]].reshape(-1,2,3,2).mean(2)
    center[:,:,1]+=.017*scale[:,None]
    return center,scale*.47


def run(tta=4,save_heads=False,files=None,suffix=''):
    ts=time.perf_counter()
    T=load()
    C=read()
    center,roi=proposals(T,C)
    files=files or paths()
    nets=[load_net(path) for path in files]
    heads=[] if save_heads else None
    if not nets:raise ValueError('Missing ice skate weights')
    def prepare_roi(i):
        im=get(T.frames[i])
        return np.stack([patch(im,x,y,roi[i]) for x,y in center[i]])
    allout=[]
    for i in range(0,len(center),160):
        seq=np.stack(list(read_many(range(i,min(i+160,len(center))),prepare_roi,6)))
        x=torch.as_tensor(seq,device=DEV).flatten(0,1).permute(0,3,1,2)
        res=ensemble(nets,x,tta,heads).cpu().numpy().reshape(-1,2,7)
        allout.append(res)
        print(i,round(time.perf_counter()-ts,2),np.percentile(res[:,:,4],[5,50,95]).round(2),flush=True)
    out=np.concatenate(allout)
    uv=out[:,:,:4].reshape(-1,2,2,2)*roi[:,None,None,None]+center[:,:,None]
    conf=out[:,:,4]
    conf[~C.valid&~C.local_body]=0
    np.savez(f'work/blade{suffix}.npz',ids=T.frames,uv=uv,confidence=conf,proposal=center,extent=roi,raw=out)
    if save_heads:
        raw=np.concatenate(heads,axis=1).reshape(len(nets),-1,2,7)
        points=raw[...,:4].reshape(len(nets),-1,2,2,2)*roi[None,:,None,None,None]+center[None,:,:,None]
        np.savez(f'work/blade{suffix}_heads.npz',ids=T.frames,models=[p.name for p in files],
                 uv=points,confidence=raw[...,4],raw=raw,valid=C.valid,tta=tta)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='train':train(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5]) if len(sys.argv)>5 else 24)
    elif mode=='eval':evaluate(sys.argv[2],sys.argv[3:])
    elif mode=='infer':run(int(sys.argv[2]) if len(sys.argv)>2 else 4,'--heads' in sys.argv)
    else:raise ValueError(mode)
