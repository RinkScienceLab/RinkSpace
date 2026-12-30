"""Locate the lower edge of the rink kickplate without reading any text."""
from .bg import *
from .ptz import *
from scipy.optimize import least_squares
from scipy.ndimage import median_filter

def board_frame(i):
    im=get(i)
    xs=np.arange(16,1915,20)
    cut=cv2.GaussianBlur(im,(7,3),1.5)[:,xs]
    hsv=cv2.cvtColor(cut,cv2.COLOR_BGR2HSV)
    h,s,v=hsv.transpose(2,0,1)
    blue=(h>=98)&(h<115)&(s>=143)&(v>=80)&(v<247)
    # extract runs of similar blue immediately above neutral ice
    openrun=cv2.morphologyEx(blue.astype('u1'),cv2.MORPH_OPEN,np.ones((5,1),np.uint8))
    closed=cv2.morphologyEx(openrun,cv2.MORPH_CLOSE,np.ones((4,1),np.uint8),anchor=(0,1))
    Y=np.arange(len(closed))[:,None]
    y=np.max(closed*Y,axis=0)
    top=np.maximum.accumulate((1-closed)*Y,axis=0)[y,np.arange(len(y))]+1
    col=np.arange(len(y))
    ok=(y>5)&(y<920)&(y-top>3)&(y-top<180)
    ok&=np.mean([v[np.minimum(y+k,1079),col]>112 for k in (8,19,31)],axis=0)>.3
    for _ in range(2):
        agree=[]
        for j in [-3,-2,-1,1,2,3]:
            agree.append((abs(y-np.roll(y,j))<abs(j)*8+4)&np.roll(ok,j))
        ok&=np.sum(agree,axis=0)>=2
    return np.column_stack([np.full(len(y),i),xs,y+1.,top])[ok]
def yellow_frame(i):
    """Subpixel foot of a yellow board, including the weak band in haze.

    Reflections carry the same hue. Estimate the crossing relative to the
    local peak instead of following the last saturated pixel into the ice.
    The fourth column is the upper edge of the yellow band, not the rail.
    """
    xs=np.arange(16,1915,20)
    image=get(i)
    # Average seven pixels horizontally, without blurring the thin stripe.
    b,g,r=cv2.blur(image,(7,1))[:,xs].astype('f').transpose(2,0,1)
    signal=np.minimum(.76*(r-b),1.15*(g-b))
    signal[(r<g-4)|(r<92)|(g<73)]=0
    signal[:278,xs<560]=0
    signal[900:,xs>1620]=0
    signal=cv2.GaussianBlur(signal,(1,5),.9)
    peak=signal.argmax(0)
    col=np.arange(len(xs))
    level=signal[peak,col]
    threshold=level*.55
    y=np.arange(len(signal))[:,None]
    inside=signal>threshold
    start=np.maximum.accumulate((~inside)*y,axis=0)[peak,col]
    end=np.minimum.accumulate(np.where(inside,len(y),y)[::-1],axis=0)[::-1][peak,col]
    ok=(level>=13)&(peak>12)&(peak<965)&(end-start>=4)&(end-start<=85)
    end=end.clip(1,len(y)-1)
    start=start.clip(0,len(y)-2)
    def crossing(a,b):
        left,right=signal[a,col],signal[b,col]
        return a+(b-a)*np.clip((threshold-left)/np.maximum(.1,right-left),0.,1.)
    bottom=crossing(end,end-1)
    top=crossing(start,start+1)
    for _ in range(2):
        agree=[]
        for shift in (-4,-3,-2,-1,1,2,3,4):
            good=np.roll(ok,shift)&(abs(col-np.roll(col,shift))==abs(shift))
            agree.append(good&(abs(bottom-np.roll(bottom,shift))<abs(shift)*6+3))
        ok&=np.sum(agree,axis=0)>=3
    return np.column_stack([np.full(len(xs),i),xs,bottom,top])[ok]


def extract():
    T=load()
    fn={'blue':board_frame,'yellow':yellow_frame}[config().get('kickplate','blue')]
    all=np.vstack(list(read_many(T.frames,fn,6)))
    print(len(all))
    np.save('work/edge.npy',all)
def test():
    d=np.load('work/edge.npy')
    def draw(i,im):
        pts=d[d[:,0]==i]
        for _,x,y,t in pts:
            cv2.circle(im,(int(x),int(y)),6,(0,255,255),-1)
            cv2.circle(im,(int(x),int(t)),4,(0,255,0),-1)
        return im
    ids=[190,390,473,560,605,692,750,904,1037,1061,1290,1575,2306,2399,2423,2611,2922,3612,4086,4794]
    sheet(ids,4,460,draw,'edges')
if __name__=='__main__':extract();test()
