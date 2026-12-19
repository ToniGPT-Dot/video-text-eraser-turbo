"""White outlined caption recovery for animated material. Coordinates are local to the band."""
import cv2 as cv
import numpy as np
from collections import deque
from functools import lru_cache

@lru_cache(40)
def kernel(n):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*n+1,2*n+1))

def caption(band,area):
    y,z,x,r=area
    roi=band[y:z,x:r]
    if not roi.size:return None
    h,w=roi.shape[:2]
    s=max(1,round(band.shape[1]/320))
    gray=cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
    white=cv.inRange(roi,(189,189,189),(255,255,255))
    dark=cv.inRange(gray,0,66)
    bright=cv.bitwise_and(white,cv.dilate(dark,kernel(s)))
    # Look for repeated dark-light-dark transitions in the selected strip.
    span=min(w//3,s*3)
    if span<2:return None
    runs=(bright>0)&(cv.dilate(dark,np.ones((1,span),np.uint8),anchor=(0,0))>0)&(cv.dilate(dark,np.ones((1,span),np.uint8),anchor=(span-1,0))>0)
    active=(runs.sum(0)>=max(2,s))
    dense=cv.boxFilter(active.astype('float32')[None],-1,(s*10,1))[0]>.32
    if dense.sum()<s*7 or runs.sum()<s*s*14:return None
    # Confirm both horizontal and vertical strokes, then join isolated strokes
    # to their line even if individual columns have too few repeated edges.
    rows=np.count_nonzero(runs.sum(1)>=max(3,s*2))
    if rows<min(h*.38,s*7):return None
    vertical=np.ones((span,1),np.uint8)
    cross=cv.countNonZero(white & cv.dilate(dark,vertical,anchor=(0,0)) & cv.dilate(dark,vertical,anchor=(0,span-1)))
    if cross<s*s*16 and cross<runs.sum()*.35:return None
    cols=np.flatnonzero(dense)
    l=max(0,cols[0]-s*16); end=min(w,cols[-1]+s*16+1)
    near=cv.bitwise_and(white,cv.dilate(dark,kernel(s+1)))
    xs=np.flatnonzero(np.count_nonzero(near[:,l:end],axis=0)>=max(2,s//2))
    if not len(xs):return None
    left=max(0,x+l+int(xs[0])-s*3)
    right=min(band.shape[1],x+l+int(xs[-1])+s*3+1)
    mask=np.zeros(band.shape[:2],np.uint8)
    # Continuous centre prevents holes inside characters. Retain only a small
    # transition outside the dark anti-aliased outline.
    yy=np.flatnonzero(np.count_nonzero(near[:,l:end],axis=1)>max(3,s))
    if not len(yy):return None
    top=max(0,y+int(yy[0])-s*3);bot=min(len(mask),y+int(yy[-1])+s*3+1)
    mask[top:bot,left:right]=255
    return mask

def gray(im):
    return cv.cvtColor(im,cv.COLOR_BGR2GRAY)

def signature(im,area):
    small=cv.resize(im,(48,16),interpolation=cv.INTER_AREA)
    a,b,_,_=area
    small[max(0,int(16*a/len(im))-1):int(16*b/len(im))+2]=0
    return small.astype('int16')


# Keep samples on both sides of each frame. Captioned samples are useful on
# vertical pans because the covered patch moves out from under the letters.
class Sample:
    __slots__=('n','image','g','small','box','sig','color_cast')
    def __init__(self,n,image,m,area):
        self.n=n; self.image=image
        self.g=gray(image)
        self.small=cv.resize(self.g,None,fx=1/3,fy=1/3,interpolation=cv.INTER_AREA)
        self.box=cv.boundingRect(m) if m is not None else None
        self.sig=signature(image,area)
        blue, green, red, _ = cv.mean(self.sig)
        self.color_cast = (blue - green, red - green)

class Bank:
    def __init__(self,path,top,bottom,area,fps):
        self.cap=cv.VideoCapture(path)
        self.top,self.bottom,self.area=top,bottom,area
        self.limit=round(min(320,max(48,fps*4.4)))
        self.step=max(2,round(fps/15))
        self.fast=max(10,round(fps*.86))
        total=max(12,min(180,int(320000000//max(1,(bottom-top)*self.cap.get(3)*4.2))))
        self.step=max(self.step,int(np.ceil((2*self.limit+32)/max(1,total-2))))
        self.samples=deque(maxlen=total)
        self.pos=0; self.done=False
    def advance(self,n):
        while self.samples and self.samples[0].n<n-self.limit-32:self.samples.popleft()
        while self.pos<n+self.limit and not self.done:
            if not self.cap.grab():
                self.done=True
                break
            self.pos+=1
            if self.pos%self.step:continue
            ok,f=self.cap.retrieve()
            if not ok:
                self.done=True;break
            b=f[self.top:self.bottom].copy()
            mask=caption(b,self.area)
            # Keep fewer masked references, while retaining every sampled
            # clean frame at a transition.
            if mask is None or self.pos%(self.step*2)==0:
                self.samples.append(Sample(self.pos,b,mask,self.area))
    def choose(self,target):
        n=target.n
        candidates=[]; near=[]
        for ref in self.samples:
            d=abs(ref.n-n)
            if d>self.limit or d==0:continue
            # A large hue shift in visible context can indicate a shot cut.
            # Optical flow alone can still align repeated edges across that cut.
            if max(abs(a - b) for a, b in zip(target.color_cast, ref.color_cast)) > 18:
                continue
            if ref.box is None:
                score=cv.norm(target.sig,ref.sig,cv.NORM_L1)/ref.sig.size+d*.009
                candidates.append((score,ref))
            elif d<=self.fast and d>=self.step:
                near.append(ref)
        picked=[]
        for score,ref in sorted(candidates,key=lambda x:x[0]):
            if score>32:break
            if all(abs(ref.n-k.n)>self.step*3 for k in picked):
                picked.append(ref)
                if len(picked)==3:break
        return picked,near

def mapped(M,pts):
    return cv.transform(np.asarray(pts,np.float32).reshape(-1,1,2),M).reshape(-1,2)

def visible(ref,points,pad=9):
    u,v=points.T
    h,w=ref.g.shape
    valid=(u>=pad)&(v>=pad)&(u<w-pad)&(v<h-pad)
    if ref.box is not None:
        x,y,a,b=ref.box
        valid&=(u<x-pad)|(u>=x+a+pad)|(v<y-pad)|(v>=y+b+pad)
    return valid

def robust_fit(p,q,min_in=5,tol=2.0):
    # Maps the current frame to the source sample.
    if len(p)<min_in:return None
    M,inl=cv.estimateAffinePartial2D(p,q,ransacReprojThreshold=tol,maxIters=140,refineIters=7)
    if M is None or int(inl.sum())<min_in or not .63<M[0,0]<1.55 or abs(M[1,0])>.14:return None
    if np.ptp(p[inl.ravel()>0,0])<45:return None
    return M

def features(cur):
    x,y,a,b=cur.box
    valid=np.full(cur.g.shape,255,np.uint8)
    valid[max(0,y-14):y+b+14,max(0,x-14):x+a+14]=0
    pts=cv.goodFeaturesToTrack(cur.g,210,.004,9,mask=valid)
    if pts is None:return np.empty((0,2),'float32')
    return pts.reshape(-1,2)

def lk(cur,ref,p,init=None):
    if len(p)<5:return None
    if init is None:
        q=None;flags=0
    else:
        q=mapped(init,p)
        keep=visible(ref,q,10)
        q=q[keep];p=p[keep]
        if len(p)<5:return init
        flags=cv.OPTFLOW_USE_INITIAL_FLOW
    q,st,e=cv.calcOpticalFlowPyrLK(cur.g,ref.g,p,q,winSize=(19,19),maxLevel=3 if init is None else 1,
                                 flags=flags,criteria=(3,16,.035))
    ok=(st.ravel()>0)&(e.ravel()<16)&visible(ref,q,9)
    if init is not None:
        ok&=np.linalg.norm(q-mapped(init,p),axis=1)<5
    M=robust_fit(p[ok],q[ok],min_in=max(5,int(ok.sum()*.28)),tol=1.6)
    return init if M is None else M

def coarse(cur,ref):
    # Wide baseline matches in a downsampled pyramid followed by
    # full-resolution subpixel refinement. The model access cost is paid
    # only if the visible surroundings are insufficient.
    x,y,w,h=cur.box; H,W=cur.g.shape
    a=cur.small; b=ref.small
    d=max(4,round(W/240))
    pairs=[]
    for row in (y-3*d-5,y-12*d,y+h+3*d+4,max(3*d+5,y-25*d)):
        for col in range(max(6*d+6,x-20*d),min(W-6*d,x+w+21*d),15*d):
            i=(col-1)//3; j=(row-1)//3
            if i<2*d or i+2*d>a.shape[1] or j<d or j+d>a.shape[0]:continue
            tile=a[j-d:j+d,i-2*d:i+2*d]
            if cv.meanStdDev(tile)[1][0,0]<4:continue
            l=max(0,i-12*d);t=max(0,j-11*d)
            search=b[t:j+11*d,l:i+12*d]
            _,score,_,(u,v)=cv.minMaxLoc(cv.matchTemplate(search,tile,cv.TM_CCOEFF_NORMED))
            if score>.70:pairs.append((3*i+1,3*j+1,3*(u+l+2*d)+1,3*(v+t+d)+1))
    if len(pairs)<4:return None
    p=np.asarray(pairs,np.float32)
    keep=visible(ref,p[:,2:],3*d-1)
    return robust_fit(p[keep,:2].copy(),p[keep,2:].copy(),min_in=max(4,int(keep.sum()*.27)),tol=3.8)

def crop_map(M,u,v):
    A=M.copy()
    A[:,2]+=A[:,:2]@np.array([u,v])
    return A

def sample_patch(cur,ref,M):
    x,y,w,h=cur.box
    H,W=cur.g.shape
    l=max(x-16,0); t=max(y-18,0); r=min(W,x+w+16); b=min(H,y+h+18)
    roi=np.s_[y-t:y-t+h,x-l:x-l+w]
    A=crop_map(M,l,t)
    size=(r-l,b-t)
    warped=cv.warpAffine(ref.g,A,size,flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE)
    # Valid source pixels must be far enough from a subtitle and frame
    # edges for the cubic filter footprint, even with a rotated warp.
    src=np.full(ref.g.shape,255,np.uint8)
    if ref.box is not None:
        sx,sy,sw,sh=ref.box
        src[max(0,sy-3):sy+sh+3,max(0,sx-3):sx+sw+3]=0
    support=cv.warpAffine(src,A,size,flags=cv.INTER_NEAREST|cv.WARP_INVERSE_MAP)
    if cv.mean(support[roi])[0]<25:return None
    rim=support.copy();rim[roi]=0
    if cv.countNonZero(rim)<w*7:return None
    g=cur.g[t:b,l:r]
    diff=cv.absdiff(g,warped)
    err=cv.mean(diff,mask=rim)[0]
    bad=cv.mean(cv.compare(diff,27,cv.CMP_GT),mask=rim)[0]/255
    if err>32 or bad>.42:return None
    if ref.box is not None:
        # A good fit to a featureless upper edge is insufficient: moving
        # subjects can duplicate if the lower edge does not match.
        bottom=roi[0].stop
        if bottom+6<=len(g):
            bottom_roi=np.s_[bottom:bottom+12,roi[1]]
            if roi[0].start>0 and cv.meanStdDev(g[:roi[0].start])[1][0,0]<9:
                if cv.countNonZero(rim[bottom_roi])<w*6:return None
                base=cur.image[y+h:y+h+12,x:x+w]
                next_edge=cv.warpAffine(ref.image,crop_map(M,x,y+h),(w,len(base)),
                                        flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,
                                        borderMode=cv.BORDER_REPLICATE)
                if sum(cv.mean(cv.absdiff(base,next_edge))[:3])>46:return None
    score=err+bad*45
    sigma=0.
    # Match the shot's focus. Otherwise the subtitle area may flicker
    # between a sharp sample and a blurred target during a focus pull.
    if score>5 and ref.box is None and np.max(np.abs(M-np.eye(2,3)))>.01:
        for rad in (1.45,3.2,5.):
            alt=cv.GaussianBlur(warped,(0,0),rad)
            trial=cv.absdiff(g,alt)
            v=cv.mean(trial,mask=rim)[0]+cv.mean(cv.compare(trial,27,cv.CMP_GT),mask=rim)[0]*(45/255)
            if v>score*.95:break
            score=v;diff=trial;sigma=rad
    return score,ref,M,g,warped,rim,diff,support,roi,sigma

def render(cur,c):
    x,y,w,h=cur.box
    _,ref,M=c[:3]
    tile=cv.warpAffine(ref.image,crop_map(M,x,y),(w,h),flags=cv.INTER_CUBIC|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE)
    if c[9]>0:
        tile=cv.GaussianBlur(tile,(0,0),c[9]*.90)
    return tile

def complete(c):
    return c[0]<9.5 and cv.countNonZero(c[7][c[8]])==c[7][c[8]].size

def near_pans(cur,near,points):
    # Estimate velocity locally, then seek to where the strip has become
    # visible. Never extrapolate pixel values; always re-fit against the
    # actual reference frame before using it.
    x,y,w,h=cur.box
    for direction in (1,-1):
        pool=sorted([s for s in near if (s.n-cur.n)*direction>0],key=lambda s:abs(s.n-cur.n))
        if not pool:continue
        ref=pool[0]
        M=lk(cur,ref,points)
        if M is None and len(pool)>1:
            ref=pool[1]
            M=lk(cur,ref,points)
        if M is None:continue
        dy=(M@np.array([x+w/2,y+h/2,1]))[1]-(y+h/2)
        if dy>-max(3,(abs(ref.n-cur.n)*h*.48/max(1,abs(pool[-1].n-cur.n)))):continue
        reach=abs(ref.n-cur.n)*h*1.50/abs(dy)
        options=sorted(pool,key=lambda s:abs(abs(s.n-cur.n)-reach))
        for candidate in options[:3]:
            t=(candidate.n-cur.n)/(ref.n-cur.n)
            pred=np.eye(2,3)+(M-np.eye(2,3))*t
            if not (.67<pred[0,0]<1.46) or abs(pred[1,0])>.14:continue
            fit=lk(cur,candidate,points,pred)
            yield candidate,fit

def edge_fit(cur,ref):
    # Fit a second plane from the narrow edges of the subtitle rather than
    # the entire field. In a multiplane animation a cloud bank can move in
    # the opposite direction to the foreground.
    x,y,w,h=cur.box
    H,W=cur.g.shape
    d=max(4,round(W/240))
    a=cur.small; b=ref.small
    pairs=[]
    for row in (y-3*d//2-2,y+h+3*d//2+2):
        j=round((row-1)/3)-d//2
        if j<0 or j+d>len(a):continue
        for col in range(max(9*d+3,x-12*d),min(W-9*d,x+w+13*d),13*d):
            i=(col-1)//3
            tile=a[j:j+d,i-3*d:i+3*d]
            if cv.meanStdDev(tile)[1][0,0]<3:continue
            l=max(0,i-24*d);t=max(0,j-4*d)
            search=b[t:j+5*d,l:i+24*d]
            _,score,_,(u,v)=cv.minMaxLoc(cv.matchTemplate(search,tile,cv.TM_CCOEFF_NORMED))
            if score>.80:pairs.append((3*i+1,3*(j+d//2)+1,3*(u+l+3*d)+1,3*(v+t+d//2)+1))
    if len(pairs)<3:return None
    p=np.asarray(pairs,np.float32)
    return robust_fit(p[:,:2].copy(),p[:,2:].copy(),min_in=max(3,int(len(p)*.24)),tol=4.2)

def tighten(cur,ref,M):
    # Subpixel correction using robust least squares on observed pixels only.
    # Work in local coordinates for small matrices on high resolution video.
    x,y,w,h=cur.box
    H,W=cur.g.shape
    l=max(x-36,0); t=max(y-36,0); r=min(W,x+w+36); b=min(H,y+h+36)
    center=np.array([x+w*.5,y+h*.5])
    g=cur.g[t:b,l:r]
    edges=cv.addWeighted(cv.convertScaleAbs(cv.Sobel(g,cv.CV_16S,1,0)),.5,
                        cv.convertScaleAbs(cv.Sobel(g,cv.CV_16S,0,1)),.5,0)
    edges[max(0,y-t-2):y-t+h+2,max(0,x-l-2):x-l+w+2]=0
    Y,X=np.nonzero(edges[::2,::2]>12)
    stride=max(1,len(X)//1300)
    X=X[::stride]*2;Y=Y[::stride]*2
    if len(X)<36:return M
    p=np.column_stack((X+l,Y+t)).astype('float32')
    target=g[Y,X].astype('float32')
    q=mapped(M,p)
    x0=q[:,0].copy();y0=q[:,1].copy()
    def read(dx,dy):
        return cv.remap(ref.g,q[:,0]+dx,q[:,1]+dy,cv.INTER_LINEAR).ravel().astype('float32')
    A=M.copy()
    scale=2/max(1,w)
    ux=(p[:,0]-center[0])*scale;uy=(p[:,1]-center[1])*scale
    for s in (2,1,1,1):
        err=target-read(0,0)
        gx=(read(s,0)-read(-s,0))*(.5/s)
        gy=(read(0,s)-read(0,-s))*(.5/s)
        J=np.stack((gx,gy,gx*ux+gy*uy,gy*ux-gx*uy))
        JW=J*(visible(ref,q,4)/(1+(err/(10*s))**2))
        d=cv.solve(np.einsum('ij,kj->ik',JW,J)+np.eye(4,dtype='float32')*50,np.einsum('ij,j->i',JW,err),flags=cv.DECOMP_CHOLESKY)[1].ravel()
        if not np.isfinite(d).all() or np.max(np.abs(d))>3 or np.max(np.abs(d))<.022:break
        rot=np.array([[d[2],-d[3]],[d[3],d[2]]])*scale
        A[:,:2]+=rot
        A[:,2]+=d[:2]-rot@center
        q=mapped(A,p)
    return A

def zoom_fit(cur,ref):
    # A rapid zoom can leave no feature correspondences above the text.
    # A thin horizontal row spanning the frame is often still distinctive.
    x,y,w,h=cur.box
    best=.52; fit=None
    for top,bot in ((y+h+2,min(len(cur.g),y+h+35)),(max(0,y-54),y-2)):
        i=(top+2)//3;j=bot//3
        if j-i<4:continue
        L=max(0,(x-25)//3);R=min(cur.small.shape[1],(x+w+26)//3)
        patch=cur.small[i:j,L:R]
        if cv.meanStdDev(patch)[1][0,0]<6:continue
        for z in np.arange(.72,1.31,.02):
            pw=round(patch.shape[1]*z);ph=round(patch.shape[0]*z)
            if pw>=ref.small.shape[1]:continue
            u=max(0,i-26); d=min(len(ref.small),j+26)
            sub=cv.resize(patch,(pw,ph))
            _,sc,_,(a,b)=cv.minMaxLoc(cv.matchTemplate(ref.small[u:d],sub,cv.TM_CCOEFF_NORMED))
            if sc>best:
                best=sc
                fit=np.array([[z,0.,3*(a+pw/2-z*(L+R)/2)],[0.,z,3*(b+u+ph/2-z*(i+j)/2)]])
    return fit

def pan_fit(cur,ref,M):
    # Fast parallax: motion on the object about to enter the caption
    # area may differ from that of the background above it. Search from
    # the leading edge for a similarly scaled, unobstructed strip.
    x,y,w,h=cur.box
    H,W=cur.g.shape
    scale=M[0,0]
    if abs(M[1,0])>.05:return
    for top,bot in ((y+h+1,min(H,y+h+31)),(max(0,y-32),y-1)):
        j=(top+2)//3;k=bot//3
        i=(x+1)//3;r=(x+w)//3
        if k-j<4 or r-i<10:continue
        tile=cur.small[j:k,i:r]
        if cv.meanStdDev(tile)[1][0,0]<6:continue
        px,py=M@np.array([x+w*.5,(top+bot)*.5,1.])/3
        L=max(0,round(px-w*scale/6-21));R=min(cur.small.shape[1],round(px+w*scale/6+21))
        t=max(0,round(py-h*.40));b=min(len(ref.small),round(py+h*.40),ref.box[1]//3-1)
        if b-t<6 or L>R:continue
        best=.75;fit=None
        for z in np.arange(scale-.035,scale+.036,.007):
            sub=cv.resize(tile,None,fx=z,fy=z)
            sh,sw=sub.shape
            if sh>b-t or sw>R-L:continue
            _,quality,_,(u,v)=cv.minMaxLoc(cv.matchTemplate(ref.small[t:b,L:R],sub,cv.TM_CCOEFF_NORMED))
            if quality>best:
                best=quality
                fit=np.array([[z,0.,3*(u+L+sw/2-z*(i+r)/2)],[0.,z,3*(v+t+sh/2-z*(j+k)/2)]])
        if fit is not None:yield tighten(cur,ref,fit)

def refine_edges(cur,c):
    # Correct residual vertical parallax at both seams. Only consider
    # candidates whose full pixel footprint is clear of the source title.
    x,y,w,h=cur.box
    score,ref,M,g,warped,rim,diff,support,roi,sigma=c
    if ref.box is None or score<2.8 or cv.countNonZero(support[roi])!=w*h:return c
    offsets=[]
    margin=min(18,y,len(cur.g)-y-h)
    if margin<6:return c
    for top in (y-margin,y+h):
        goal=cur.g[top:top+margin,x:x+w]
        m=round(h*.25)
        strip=cv.warpAffine(ref.g,crop_map(M,x,top-m),(w,margin+2*m),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE)
        def loss(u):
            e=cv.absdiff(goal,strip[m+u:m+u+margin])
            return cv.mean(e)[0]+abs(u)*.18
        best=min(range(-m,m+1),key=loss)
        offsets.append(best if loss(best)<.93*loss(0) else 0)
    if not any(offsets):return c
    delta=(offsets[1]-offsets[0])/(h+margin)
    if abs(delta)>.108:return c
    A=M.copy()
    A[:,1]+=M[:,1]*delta
    A[:,2]+=M[:,1]*(offsets[0]-(y-margin*.5)*delta)
    new=sample_patch(cur,ref,A)
    if new and new[0]<score and cv.countNonZero(new[7][new[8]])==w*h:return new
    return c

def find(cur,bank):
    clean,near=bank.choose(cur)
    points=features(cur)
    candidates=[]
    def add(ref,M):
        if M is None:return False
        c=sample_patch(cur,ref,M)
        if c is None:return False
        c=refine_edges(cur,c)
        candidates.append(c)
        return complete(c) and c[0]<5
    for ref in clean:
        if add(ref,lk(cur,ref,points)):break
        if not any(c[0]<3 for c in candidates) and add(ref,np.eye(2,3)):break
    else:
        for ref,M in near_pans(cur,near,points):
            if add(ref,M):break
            if M is not None:
                for fit in pan_fit(cur,ref,M):add(ref,fit)
                if any(complete(c) and c[0]<4 for c in candidates):break
        else:
            for ref in clean[:2]:
                M=edge_fit(cur,ref)
                if M is not None and add(ref,tighten(cur,ref,M)):break
                if any(complete(c) for c in candidates):break
                M=coarse(cur,ref)
                if M is not None and add(ref,lk(cur,ref,points,M)):break
            if clean and not any(c[0]<10 for c in candidates):
                M=zoom_fit(cur,clean[0])
                if M is not None:add(clean[0],tighten(cur,clean[0],M))
    check=None
    if candidates and not any(complete(c) and c[0]<3 for c in candidates):
        x,y,w,h=cur.box
        check=cv.compare(stencil(cur.image,cur.box),32,cv.CMP_LT)
    def rank(c):
        missing=1-cv.countNonZero(c[7][c[8]])/c[7][c[8]].size
        penalty=0.
        if check is not None:
            ok=cv.bitwise_and(check,c[7][c[8]])
            if cv.countNonZero(ok)>120:
                penalty=cv.mean(c[6][c[8]],mask=ok)[0]*.85
        return c[0]+penalty+min(24,missing*90)+abs(c[1].n-cur.n)*.009+abs(c[2][0,0]-c[2][1,1])*12
    candidates.sort(key=rank)
    return candidates


def stencil(b,box):
    # Cover the white core, the full dark stroke, chroma and antialias
    # fringes. Keep the unoccluded corners and larger gaps in the line.
    x,y,w,h=box
    s=max(1,round(b.shape[1]/320))
    roi=b[y:y+h,x:x+w]
    white=cv.inRange(roi,(160,160,160),(255,255,255))
    dark=cv.inRange(gray(roi),0,100)
    ink=cv.bitwise_and(white,cv.dilate(dark,kernel(s+2)))
    ink=cv.morphologyEx(ink,cv.MORPH_CLOSE,kernel(max(1,s)))
    solid=cv.dilate(ink,kernel(round(s*1.95)))
    # Boundaries of a clip can cut through a letter. Preserve the full
    # rectangle when reliable strokes are sparse.
    if cv.countNonZero(solid)<w*h*.34:solid[:]=255
    return cv.GaussianBlur(solid,(2*s+1,2*s+1),s*.39,borderType=cv.BORDER_CONSTANT)

def layer(cur,candidates):
    if not candidates:return None
    x,y,w,h=cur.box
    best=candidates[0]
    # Prefer strong partial tracks to a low-contrast but incorrect match.
    has_better=any(c[0]+4<best[0] and cv.mean(c[7][c[8]])[0]>100 for c in candidates)
    pan=best[1].box is not None and best[0]<17.5 and cv.countNonZero(best[7][best[8]])==w*h
    texture=cv.meanStdDev(best[3],mask=best[5])[1][0,0]
    flat=texture<13 and best[0]>2.0
    if (pan or (complete(best) and not has_better)) and not flat:
        return render(cur,best),None
    if best[1].box is not None:
        candidates=[best] # do not mix foreground geometry from different instants
    used=[];patch=np.zeros((h,w,3),np.uint8)
    conf=np.zeros((h,w),np.float32)
    ramp=np.linspace(0,1,h,dtype=np.float32)[:,None]
    for c in sorted(candidates,key=lambda v:v[0]):
        score,ref,M,g,warped,rim,diff,support,roi,sigma=c
        if score>34 or len(used)>=4:break
        if ref.box is not None and cv.mean(support[roi])[0]<230 and any(k[0]<20 and cv.mean(k[7][k[8]])[0]>254 for k in candidates):continue
        center=M@np.array([x+w*.5,y+h*.5,1.])
        if any(n==ref.n and np.linalg.norm(z-center)<2 for n,z in used):continue
        used.append((ref.n,center))
        def edge(rows):
            sl=np.s_[rows,roi[1]]
            if not rim[sl].size:return np.zeros((1,w),np.float32)
            def smooth(a):
                return cv.blur(a.astype('float32')[None],(max(15,round(cur.g.shape[1]/25)),1))
            den=smooth((rim[sl]>0).sum(axis=0))
            err=smooth(cv.bitwise_and(diff[sl],rim[sl]).sum(axis=0))/np.maximum(den,1)
            return np.clip((16-err)/12,0,1)*np.clip(den/6,0,1)
        up=edge(slice(0,roi[0].start));down=edge(slice(roi[0].stop,None))
        # Prefer the nearest well-registered layer. Keep a single source
        # at each pixel so two moving outlines never average into a ghost.
        weight=np.maximum(up*(1-ramp**2),down*(1-(1-ramp)**2))
        weight=np.maximum(weight,np.minimum(up,down))
        valid=support[roi]
        if cv.countNonZero(valid)<valid.size:
            weight*=np.clip(cv.distanceTransform(valid,cv.DIST_L2,3)/6,0,1)
        if score>24:weight*=max(.25,(38-score)/14)
        better=cv.compare(weight,conf,cv.CMP_GT)
        if not cv.countNonZero(better):continue
        cv.copyTo(render(cur,c),better,patch)
        cv.max(weight,conf,conf)
    if flat:conf*=.28
    if cv.mean(conf)[0]<.07:return None
    return patch,conf

def combine(pred,proposal):
    if proposal is None:return pred
    detail,confidence=proposal
    if confidence is None:return detail
    # Gate real texture with the coarse prediction in ambiguous regions.
    # Avoid suppressing high-contrast lines for small position errors.
    delta=cv.absdiff(cv.blur(gray(pred),(15,11)),cv.blur(gray(detail),(15,11)))
    agree=np.clip((54-delta.astype('float32'))/32,0,1)
    strength=np.minimum(1,confidence*1.18)*np.maximum(agree,np.clip((confidence-.85)*4,0,.60))
    alpha=np.rint(strength*255).astype('uint8')
    return mix(pred,detail,alpha)

def mix(origin,new,alpha):
    f=alpha.astype('float32')/255
    return cv.blendLinear(new,origin,f,1.-f)

def stabilize(previous,current,following):
    # Reject isolated reconstruction shimmer. A real edge in motion will
    # usually differ between the surrounding frames. Use their interval,
    # never their mean, and keep the original frame outside the stencil.
    if previous is None or current is None or following is None:return
    (x,y,w,h),tile,mask,context=current
    neighbors=[]
    for box,other,_,ctx in (previous,following):
        dx=x-box[0];dy=y-box[1]
        if max(abs(dx),abs(dy),abs(other.shape[1]-w),abs(other.shape[0]-h))>3:return
        if cv.mean(cv.absdiff(context,ctx))[0]>4.2:return
        neighbors.append(cv.copyMakeBorder(other,7,7,7,7,cv.BORDER_REPLICATE)[7+dy:7+dy+h,7+dx:7+dx+w])
    a,b=neighbors
    similar=cv.compare(gray(cv.absdiff(a,b)),9,cv.CMP_LT)
    still=cv.compare(cv.blur(gray(cv.absdiff(a,b)),(9,9)),8,cv.CMP_LT)
    ok=cv.bitwise_and(cv.bitwise_and(similar,still),cv.compare(mask,240,cv.CMP_GT))
    clipped=cv.max(cv.min(a,b),cv.min(tile,cv.max(a,b)))
    cv.copyTo(cv.addWeighted(tile,.22,clipped,.78,0),ok,tile)



def transport(previous,current):
    # Reuse only the residual neural fill of a predominantly registered
    # patch. Estimate the motion from the original visible context and
    # native-resolution texture; never reuse an already blended output.
    box,prop,mask=current
    base,prev,oldmask=previous
    if prop is None or prev is None or prop[1] is None or prev[1] is None:return None
    if abs(box[0]-base[0])>3 or abs(box[1]-base[1])>2:return None
    if abs(box[2]-base[2])>4 or abs(box[3]-base[3])>2:return None
    if cv.mean(prop[1])[0]<.69 or cv.mean(prev[1])[0]<.65:return None
    h=min(box[3],base[3]);w=min(box[2],base[2])
    a=gray(prop[0][:h,:w]);b=gray(prev[0][:h,:w])
    # Independent moving objects and strong chroma edges demand a fresh
    # prediction; single-vector reuse is unsafe if the region breaks up.
    if cv.mean(cv.absdiff(a,b))[0]>4.2:return None
    chroma=cv.absdiff(prop[0][:h,:w,0],prop[0][:h,:w,2])
    if cv.mean(chroma)[0]>20 and cv.countNonZero(cv.compare(cv.absdiff(a,b),8,cv.CMP_GT))>w*h*.013:return None
    support=cv.compare(cv.min(prop[1][:h,:w],prev[1][:h,:w]),.73,cv.CMP_GT)
    if cv.countNonZero(support)<w*h*.47:return None
    p=cv.goodFeaturesToTrack(a,60,.009,7,mask=support)
    A=np.eye(2,3)
    if p is not None and len(p)>=4:
        q,st,e=cv.calcOpticalFlowPyrLK(a,b,p,None,winSize=(15,15),maxLevel=1)
        keep=(st.ravel()>0)&(e.ravel()<8)
        if keep.sum()>=4:
            shift=np.median(q[keep]-p[keep],axis=0).ravel()
            if np.linalg.norm(shift)>4:return None
            A[:,2]=shift
    pred=cv.warpAffine(b,A,(w,h),flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    diff=cv.absdiff(a,pred)
    if cv.mean(diff)[0]>2.8 or cv.countNonZero(cv.compare(diff,30,cv.CMP_GT))>w*h*.012:return None
    if cv.mean(diff,mask=support)[0]>2.5 or cv.mean(cv.compare(diff,24,cv.CMP_GT),mask=support)[0]>5:return None
    return A

def process(sr,bar):
    from backend.inpaint.sttn_auto_inpaint import STTNInpaint
    from backend.tools.video_io import FramePrefetcher
    from backend.tools.inpaint_tools import is_frame_number_in_ab_sections
    import time
    from concurrent.futures import ThreadPoolExecutor
    cv.setNumThreads(1)
    a,b,x,r=map(int,sr.sub_areas[0])
    H,W=sr.mask_size
    height=min(H,max(int(W*3/16),b-a+max(28,round(W/43))))
    top=max(0,min(H-height,(a+b-height)//2))
    bot=top+height
    # Extra context for vertical pans without changing STTN's input scale.
    ext=max(0,top-round(W/8))
    area=(a-ext,b-ext,x,r)
    dev=sr.hardware_accelerator.device
    sr.append_output(f'STTN Hybrid V5 · {dev} · motion tracking')
    fps=sr.video_cap.get(cv.CAP_PROP_FPS) or 30
    bank=Bank(sr.video_path,ext,bot,area,fps)
    reader=FramePrefetcher(sr.video_cap,5)
    sr._active_reader=reader
    model=None
    n=0
    start=time.monotonic()
    count=direct=partial=0
    size=max(4,min(24,92000000//(H*W*3)))
    prior=None
    pending=None
    def emit(previous,current,following):
        saved,state,preview=current
        stabilize(previous,state,following)
        sr.video_writer.write(saved)
        if preview is not None:sr.update_preview_with_comp(preview,saved)

    def examine(item):
        j,frame=item
        band=frame[ext:bot]
        if not is_frame_number_in_ab_sections(j,sr.ab_sections):return None
        mask=caption(band,area)
        if mask is None:return None
        cur=Sample(j+1,band,mask,area)
        prop=layer(cur,find(cur,bank))
        return cur.box,prop,stencil(band,cur.box)

    done=False
    def prepare(offset,pool):
        nonlocal done
        if done:return None
        batch=[]
        for _ in range(size):
            ok,frame=reader.read()
            if not ok:
                done=True
                break
            batch.append(frame)
        if not batch:return None
        bank.advance(offset+len(batch))
        states=list(pool.map(examine,enumerate(batch,offset)))
        keys=[]; links={}; shifts={}; small=[]; last=None
        for j,state in enumerate(states):
            if state is None:continue
            box,prop,_=state
            if prop is not None and prop[1] is None:continue
            mini=cv.resize(batch[j][top:bot],(640,120))
            # Never average unregistered frames. Only reuse a prediction on
            # essentially stationary content with no local movement spike.
            if last is not None and j-keys[-1]<=3 and j-1 in links and states[keys[-1]][0]==box:
                delta=cv.absdiff(mini,last)
                if cv.mean(gray(delta))[0]<1.05 and cv.countNonZero(cv.compare(gray(delta),15,cv.CMP_GT))<200:
                    links[j]=len(keys)-1
                    continue
            if last is not None and j-keys[-1]<=3 and j-1 in links and cv.mean(gray(cv.absdiff(mini,last)))[0]<5.5:
                A=transport(states[keys[-1]],state)
                if A is not None:
                    links[j]=len(keys)-1
                    shifts[j]=A
                    continue
            keys.append(j);links[j]=len(keys)-1;small.append(mini);last=mini
        return batch,states,keys,links,small,shifts

    try:
        # Only one producer advances the decoder and bank. The next batch
        # can register while MPS processes this batch, bounded by a memory budget.
        with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(1) as prep:
            from backend.tools.ffmpeg_cli import FFmpegCLI
            ready=pool.submit(lambda:FFmpegCLI.instance().ffmpeg_path)
            ahead=max(1,min(4,300000000//(size*H*W*3)))
            queue=deque(prep.submit(prepare,i*size,pool) for i in range(ahead))
            offset=ahead*size
            while queue:
                job=queue.popleft().result()
                if job is None:break
                batch,states,keys,links,small,shifts=job
                if len(batch)==size:
                    queue.append(prep.submit(prepare,offset,pool))
                    offset+=size
                fills={}
                if keys:
                    if model is None:model=STTNInpaint(dev,sr.model_config.STTN_AUTO_MODEL_PATH)
                    split=[0]
                    for i in range(1,len(keys)):
                        if keys[i]-keys[i-1]>4 or cv.mean(gray(cv.absdiff(small[i],small[i-1])))[0]>16:
                            split.append(i)
                    split.append(len(keys))
                    for f,g in zip(split,split[1:]):
                        preds=model.inpaint(small[f:g])
                        for idx,pred in enumerate(preds,f):
                            fills[idx]=cv.resize(pred.astype('uint8')[:,:,::-1],(W,height),interpolation=cv.INTER_CUBIC)
                count+=len(keys)
                for j,(frame,state) in enumerate(zip(batch,states)):
                    preview=sr.gui_mode and j==len(batch)-1
                    original=frame.copy() if preview else None
                    record=None
                    if state is not None:
                        (u,v,w,h),prop,alpha=state
                        dest=frame[ext+v:ext+v+h,u:u+w]
                        if j in links:
                            py=ext+v-top
                            if j in shifts:
                                sx,sy,_,_=states[keys[links[j]]][0]
                                A=shifts[j].copy()
                                A[:,2]+=(sx,sy+ext-top)
                                pred=cv.warpAffine(fills[links[j]],A,(w,h),flags=cv.INTER_CUBIC|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE)
                            else:
                                pred=fills[links[j]][py:py+h,u:u+w]
                            pred=cv.addWeighted(pred,1.48,cv.GaussianBlur(pred,(9,9),1.65),-.48,0)
                            patch=combine(pred,prop)
                            partial+=prop is not None
                        else:
                            patch=prop[0]
                            direct+=1
                        context=cv.resize(gray(frame[top:bot]),(256,48),interpolation=cv.INTER_AREA)
                        dest[:]=mix(dest,patch,alpha)
                        record=((u,v,w,h),dest,alpha,context)
                    if pending is not None:
                        emit(prior,pending,record)
                        prior=pending[1]
                    pending=(frame,record,original)
                n+=len(batch)
                sr.update_progress(bar,len(batch))
                speed=n/max(.001,time.monotonic()-start)
                eta=int(max(0,bar.total-n)/speed)
                sr.append_output(f'@V5 {n:,} / {bar.total:,} frames  ·  {speed:.1f} fps  ·  ETA {eta//3600:02}:{eta//60%60:02}:{eta%60:02}')
            if pending is not None:emit(prior,pending,None)
            ready.result()
    finally:
        bank.cap.release()
        reader.stop()
    sr.append_output(f'V5: {n} frames processed, {direct} direct, {partial} layered, {count} STTN predictions')
