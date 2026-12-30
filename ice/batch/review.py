"""Make contact sheets in a program cache for a frame-by-frame visual audit."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from ice.util import get, label, read_many, jpg, write_json
from ice.timeline import load as timeline, samples


def grid(images, cols=5):
    while len(images)%cols:
        images.append(np.zeros_like(images[0]))
    return np.vstack([np.hstack(images[i:i+cols]) for i in range(0,len(images),cols)])


def graphics():
    t = timeline()
    # Require a score bar and the white score box. Compare the text row, as
    # score adjustments alone do not identify a new element.
    def sample(i):
        raw = get(i)
        for top in (107,66,101):
            c = raw[top:top+112,78:391].copy()
            if c[60:104,13:162].mean()<175:
                continue
            if top==107:
                # Blue-to-magenta title in the two-row scoreboard layout.
                b,g,r=c[22:30,15:289].mean((0,1))
                if b-g<88 or r-g<68:continue
            elif c[:30].mean()>155:continue
            y = cv2.cvtColor(c[33:55,19:273],cv2.COLOR_BGR2GRAY)
            text = (y<129).astype('f')
            if .018<text.mean()<.39:
                return i,c,text
        return None
    parts = []
    for pt in read_many(t.frames[::samples(t.rate,.32)],sample,5):
        if pt is None:
            continue
        i,c,s = pt
        if parts and np.abs(parts[-1][-1][2]-s).mean()<.025:
            parts[-1].append(pt)
        else:
            parts.append([pt])
    info,images = [],[]
    for seq in parts:
        if len(seq)<2:
            continue
        i,c,s = seq[len(seq)//2]
        info.append([int(seq[0][0]),int(seq[-1][0]),int(i)])
        images.append(label(c.copy(),i,244,24,.50))
    if images:
        jpg('score_rows',grid(images,3),98)
    write_json('work/score_rows.json',info)
    print('graphics windows',info)


def tile(i, im, center, width, height, side, y_ratio=.5):
    x,y = center
    ratio = width/max(1.,side)
    mat = np.array([[ratio,0,width*.5-ratio*x],[0,ratio,height*y_ratio-ratio*y]])
    view = cv2.warpAffine(im,mat,(width,height),flags=cv2.INTER_AREA if ratio<1 else cv2.INTER_CUBIC)
    return label(view,i,3,16,.46)


def contact(frames,name='contact',cols=6,width=184,aspect=1.06,mode='person',pad=1.18):
    t = timeline()
    boxes = np.load('work/boxes.npy')
    if mode=='feet':
        if Path('work/measure.npz').is_file():
            with np.load('work/measure.npz') as feet:
                points, scale = feet['pts'], feet['scale']
        else:
            from ice.cameras import read
            from ice.measure import combine, rough_feet
            points, _, _, chosen = combine(False)
            _, _, scale = rough_feet(points,chosen,read())
    def one(i):
        im = get(i)
        x,y,w,h = boxes[i,:4]
        side = max(w,h/aspect)*pad
        anchor = .5
        if mode=='feet':
            k = t.idx[i]
            xf = points[k,15:23]
            x,y = xf.mean(0)
            side = max(.59*scale[k],1.30*np.ptp(xf[:,0]),1.25*np.ptp(xf[:,1])/aspect,64)*pad
        elif mode=='base':
            y += h*.42
            side = max(.24*h,.53*w,96)*pad
        elif mode=='full':
            x,y,side = 960,540,1920
        return tile(i,im,(x,y),width,round(width*aspect),side,anchor)
    jpg(name,grid(list(read_many(frames,one)),cols),96)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graphics',action='store_true')
    parser.add_argument('--range',nargs=3,type=int)
    parser.add_argument('--mode',default='person',choices=['full','person','feet','base'])
    opts = parser.parse_args()
    if opts.graphics:
        graphics()
    if opts.range:
        a,b,s = opts.range
        ids = timeline().frames
        contact(ids[(ids>=a)&(ids<=b)][::s],mode=opts.mode)
