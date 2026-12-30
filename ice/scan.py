"""Frame-exact decoding and candidate cut detection. Cache the source only locally."""
from pathlib import Path
import argparse, av, cv2, numpy as np, hashlib, json
from concurrent.futures import ThreadPoolExecutor
from collections import deque
cv2.setNumThreads(2)

def cache(i,im,write_frames=True):
    if im.shape[:2]!=(1080,1920):
        im=cv2.resize(im,(1920,1080),interpolation=cv2.INTER_AREA if im.shape[1]>1920 else cv2.INTER_CUBIC)
    small=cv2.resize(im,(240,135),interpolation=cv2.INTER_AREA)
    h=cv2.calcHist([small],[0,1,2],None,[8]*3,[0,256]*3).flatten()/32400.
    path=Path(f'work/frames/{i:05d}.jpg')
    if write_frames and not path.exists():
        if not cv2.imwrite(str(path),im,[cv2.IMWRITE_JPEG_QUALITY,97, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]):
            raise RuntimeError('Image cache failure')
    return small,h

def scan(source,save_thumbnails=False,*,write_frames=True):
    # The standalone control-point editor uses JPEGs. Venue jobs decode from
    # the original stream via util.get, including their first perception pass.
    project=Path('ice-project.json')
    if project.is_file() and json.loads(project.read_text('utf-8-sig')).get('recipe')=='venue':
        write_frames=False
    Path('work/frames' if write_frames else 'work').mkdir(exist_ok=True,parents=True)
    with open(source,'rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    if Path('work/probe.json').exists() and json.loads(Path('work/probe.json').read_text())['sha256']!=sha:
        raise ValueError('Existing frame cache has different source. Use a fresh project folder.')
    with av.open(source) as a, ThreadPoolExecutor(6) as pool:
        v=a.streams.video[0]
        v.thread_type='AUTO'
        if abs(v.width/v.height-16/9)>.015:raise ValueError('Use a square-pixel, landscape 16:9 source')
        probe=dict(width=1920,height=1080,source_width=v.width,source_height=v.height,fps=float(v.average_rate),sha256=sha,source=Path(source).name,codec=v.codec_context.name)
        Path('work/probe.json').write_text(json.dumps(probe))
        q,pts,thumbs,hist=deque(),[],[],[]
        def pop():
            t,h=q.popleft().result()
            thumbs.append(t)
            hist.append(h)
        for i,frame in enumerate(a.decode(v)):
            pts.append(float(frame.pts*frame.time_base))
            q.append(pool.submit(cache,i,frame.to_ndarray(format='bgr24'),write_frames))
            if len(q)>16: pop()
            if i%300==0: print(i,pts[-1],flush=True)
        while q: pop()
    pts=np.array(pts)
    assert (np.diff(pts)>0).all()
    hist=np.array(hist)
    l1=0.5*np.abs(np.diff(hist,axis=0)).sum(axis=1)
    diff=np.array([cv2.mean(cv2.absdiff(x,y))[:3] for x,y in zip(thumbs,thumbs[1:])]).mean(-1)
    score=(l1**.65)*(diff**.35)
    np.savez('work/scan.npz',pts=pts-pts[0],hist=hist,l1=l1,diff=diff,score=score)
    if save_thumbnails:
        np.save('work/thumbnails.npy',np.stack(thumbs))
    for j in np.argsort(-score)[:45]:
        print('%d  %.3fs  %.3f %.3f %.3f'%(j+1,pts[j+1],l1[j],diff[j],score[j]))
    probe.update(frames=len(pts),duration=float(pts[-1]-pts[0]+np.median(np.diff(pts))),cuts=(np.where(score>1.3)[0]+1).tolist())
    print(probe)
    Path('work/probe.json').write_text(json.dumps(probe,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',nargs='?',default='input.mp4')
    ap.add_argument('--save-thumbnails',action='store_true',help='write uncompressed work/thumbnails.npy for debugging')
    opt=ap.parse_args()
    scan(opt.source,save_thumbnails=opt.save_thumbnails)
