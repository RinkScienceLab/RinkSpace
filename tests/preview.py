"""Offline example reel. Renders the actual 3-D scene at the matching source PTS.
For this film only. Requires headless desktop Chrome, Playwright and local ffmpeg.
"""
from pathlib import Path
import argparse,base64,json,subprocess,time
import numpy as np
from .playback import browser,until

def scene(start,end,rate,layout,view,title,kind,caption,cam='follow',yaw=(15,15),tilt=(14,14),zoom=(1.,1.),n=None,**kwargs):
    return {'from':start,'to':end,'rate':rate,'layout':layout,'view':view,'title':title,'kind':kind,'caption':caption,
            'n':n if n else round((end-start+1)/rate),'cam':cam,'yaw':yaw,'tilt':tilt,'zoom':zoom,**kwargs}
SCENES=[
    scene(118,204,1,'card','全身跟随','花样滑冰的三维重建','自由视角','原片同步  /  同一时刻的两个视角',
          yaw=(-26,47),tilt=(10,21),zoom=(1.02,.95),note=['全身、双手与冰刀','按原片帧号与估计采样时刻索引']),
    scene(548,669,1.5,'full','全场轨迹','速度与滑行路线','冰场俯视','全段估计路程 526.4 米   ·   颜色表示速度',
          cam='rink',path='all',yaw=(-9,0),tilt=(52,79),zoom=(1,.97)),
    scene(839,935,.6,'split','三维跟随','3F + 3T  连跳','动作慢放','两次腾空时长分别约 0.60 秒、0.52 秒',
          yaw=(71,-4),tilt=(14,7),zoom=(1.04,1.02),crop='body'),
    scene(1217,1239,.5,'blend','转播机位','2A  进入与起跳','投影对齐','按原机位透视和镜头畸变投影',
          cam='broadcast',mask=True,path='off'),
    scene(1239,1239,0,'card','腾空定格','环绕观察腾空姿态','定格','时间保持不变  /  虚拟相机环绕',
          n=89,yaw=(-38,247),tilt=(1,28),zoom=(1.,.93),spin=True,note=['离冰至落冰约 0.52 秒','身体中心比离冰时升高约 0.29 米']),
    scene(1239,1261,.5,'blend','转播机位','2A  落冰滑出','投影对齐','绿色轮廓来自原片分割',
          cam='broadcast',mask=True,path='off'),
    scene(1461,1536,.8,'card','全身跟随','跳接燕式旋转','旋转','从肩与髋的连续方位变化计算转速',
          spin=True,yaw=(-48,25),tilt=(17,5),zoom=(.98,.99),note=['整段约 19.22 圈','平均转速约 104 转 / 分钟']),
    scene(2686,2736,.6,'split','侧上方视角','3Lz  勾手三周','跳跃','估计空中水平位移 1.98 米   ·   腾空 0.56 秒',
          yaw=(-83,-129),tilt=(13,36),zoom=(1.02,1.08),crop='body'),
    scene(2861,2931,.86,'split','全身跟随','换足联合旋转','低姿态','低位蹲转  /  伸展与抓刀',
          spin=True,yaw=(31,-16),tilt=(6,12),zoom=(1.05,1.03),crop='body'),
    scene(4329,4383,.5,'split','双刀特写','接续步与用刃','双刀','固定刀向，只反转侧倾角，观察投影差异',
          cam='feet',roll=True,crop='feet',yaw=(35,-25),tilt=(16,11),zoom=(.89,.9)),
    scene(4944,5031,.8,'split','全身跟随','最后一段旋转','同步对比','提刀过头   ·   估计整段平均转速 138 转 / 分钟',
          yaw=(-16,61),tilt=(8,16),zoom=(1,1),crop='body'),
]
def preview(stills=False,folder=Path('.'),output=Path('output/preview.mp4'),only=None):
    target=folder/'tmp/preview'
    target.mkdir(parents=True,exist_ok=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    stamp=time.perf_counter()
    log=[]
    pipe=None
    temp=target/'encoding.mp4'
    if not stills:
        cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-f','image2pipe','-framerate','30','-vcodec','mjpeg','-i','-',
             '-vf','scale=1920:1080:in_range=full:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709',
             '-vcodec','libx264','-crf','15','-preset','fast','-threads','6','-pix_fmt','yuv420p','-color_primaries','bt709',
             '-color_trc','bt709','-colorspace','bt709','-movflags','+faststart','-an','-y',str(temp)]
        pipe=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        with browser(folder=folder/'replay',w=1920,h=1080) as page:
            assert page.evaluate('Ice.s.n===5145 && !Ice.s.fallback && Ice.media.rvfc && !!Ice.a.mirrored')
            # file:// movie and canvas can have distinct origins. Use the
            # viewer's normal, SHA-checked "choose original" file input.
            page.locator('#pickVideo').set_input_files(str((folder/'input.mp4').resolve()))
            until(page,'Ice.media.blob && Ice.media.loaded && !Ice.media.v.seeking && Ice.media.waiting===null')
            page.evaluate("()=>{Ice.$('compare').width=1;Ice.media.draw()}")
            page.evaluate(Path(__file__).with_name('preview.js').read_text('utf8'))
            sha=page.evaluate('Ice.d.profile.sha256')
            for i,row in enumerate(SCENES,1):
                if only and i not in only:continue
                one=dict(row,id=i,count=len(SCENES))
                n=one['n']
                indices=np.linspace(one['from'],one['to'],n).round().astype(int)
                for j in (sorted({0,n//2,n-1}) if stills else range(n)):
                    f=int(indices[j])
                    result,got,pts,u=page.evaluate('q=>window.drawExample(q)',[one,f,j,n])
                    assert got==f
                    jpeg=base64.b64decode(result)
                    log.append((i,j,f,pts,u))
                    if j in (0,n//2,n-1):(target/f'{i:02}_{j:03}.jpg').write_bytes(jpeg)
                    if pipe:pipe.stdin.write(jpeg)
                print(f'Scene {i:02d}, {len(log)} checked, {time.perf_counter()-stamp:.1f}s',flush=True)
    finally:
        if pipe:
            pipe.stdin.close()
            if pipe.wait():raise RuntimeError('Video encoder failed')
    if stills:return
    import av,hashlib
    with av.open(str(temp)) as a:
        v=a.streams.video[0]
        assert v.width==1920 and v.height==1080 and float(v.average_rate)==30 and not a.streams.audio
        frames=0;sample=[]
        for f in a.decode(v):
            assert abs(float(f.pts*f.time_base)-frames/30)<.000001
            if frames%15==0:sample.append(float(np.std(f.to_ndarray(format='gray'))))
            frames+=1
        assert frames==len(log) and min(sample)>20
    temp.replace(output)
    with output.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    checks=dict(source_sha256=sha,preview_sha256=digest,frames=len(log),fps=30,seconds=len(log)/30,
                matched_pts=len(log),visual_std_min=min(sample),resolution=[1920,1080],audio=False,
                description='The same local renderer as the interactive viewer, frame-by-frame. Each decoded picture and the selected pose were checked by source PTS. No invented pose frames.',scenes=SCENES,
                mapping_columns=['scene','local_output_frame','source_f','presented_pts','u'],mapping=log)
    (folder/'work/preview_checks.json').write_text(json.dumps(checks,ensure_ascii=False),encoding='utf8')
    print('Verified',output,len(log),digest)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--stills',action='store_true')
    ap.add_argument('--only',type=int,nargs='+')
    ap.add_argument('--folder',type=Path,default=Path('.'))
    ap.add_argument('--output',type=Path,default=Path('output/preview.mp4'))
    args=ap.parse_args()
    if args.only and not args.stills:raise ValueError('Subsets are only used for still tests')
    preview(**vars(args))
