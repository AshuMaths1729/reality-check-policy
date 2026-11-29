import cv2
import numpy as np
from zipfile import BadZipFile

F = 180 / np.tan(np.deg2rad(61.1)/2)
SUPPORT=np.array([np.cos(np.arange(72)*np.pi/36),np.sin(np.arange(72)*np.pi/36)])
BLOCK=np.array([[x,y,z] for x in (-.026,.125) for y in (-.115,.115) for z in (0,.115)]
             + [[x,y,z] for x in (-.125,-.026) for y in (-.115,.115) for z in (0,.022)])


def project(p, cam):
    v = (np.asarray(p)-cam[0])@cam[1]
    return np.array([319.5-F*v[0]/v[2],179.5+F*v[1]/v[2]])


def unproject(uv, z, cam):
    d = cam[1]@np.array([(uv[0]-319.5)/F,(179.5-uv[1])/F,-1])
    return cam[0]+d*((z-cam[0][2])/d[2])


def refine_fixture(img,fix,cam):
    """Register the scanned fixture's outline to the known metric footprint."""
    b,g,r=cv2.split(img.astype(np.int16))
    mask=((b-r>26)&(g-r>19)).astype(np.uint8);mask[245:]=0
    cs=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cs:return fix
    c=cv2.convexHull(max(cs,key=cv2.contourArea))[:,0].astype(float)
    obs=np.max(c@SUPPORT,axis=0)
    def predict(f):
        x,y,a=f
        co,si=np.cos(a),np.sin(a)
        world=BLOCK.copy()
        world[:,:2]=world[:,:2]@np.array([[co,si],[-si,co]])+[x,y]
        v=(world-cam[0])@cam[1]
        uv=np.c_[319.5-F*v[:,0]/v[:,2],179.5+F*v[:,1]/v[:,2]]
        return np.max(uv@SUPPORT,axis=0)
    f=fix.copy()
    diff=np.array([.0001,.0001,.001])
    for _ in range(5):
        pred=predict(f)
        res=obs-pred
        j=np.stack([(predict(f+h)-pred)/d for h,d in zip(np.diag(diff),diff)],axis=1)
        wt=1/np.maximum(1,abs(res))
        f+=np.clip(np.linalg.lstsq(j*wt[:,None],res*wt,rcond=None)[0],[-.01,-.01,-.04],[.01,.01,.04])
    return f if np.linalg.norm(f[:2]-fix[:2])<.03 and abs(f[2]-fix[2])<.12 else fix


def features(img):
    # Input is BGR from the contest JPEG, viewed at the scan pose.
    b,g,r = cv2.split(img)
    fx = (b.astype(float)-r>26)&(g.astype(float)-r>19)
    fx[245:]=False
    cs = cv2.findContours(fx.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cs:
        return None,[]
    main = max(cs,key=cv2.contourArea)
    solid=np.zeros(r.shape,np.uint8)
    cv2.drawContours(solid,[main],0,255,-1)
    vs,us = np.where(solid)
    if len(us)<500:
        return None,[]
    centre = np.array([np.mean(us),np.mean(vs)])
    pts=np.c_[us,vs]-centre
    angle=np.arange(32)*np.pi/16
    proj=pts@np.array([np.cos(angle),np.sin(angle)])
    fixfeat=np.r_[centre,np.percentile(proj,[2,98],axis=0).ravel()]
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    neutral=(np.max(img,axis=2).astype(int)-np.min(img,axis=2)<49)
    background=cv2.medianBlur(gray,31)
    mask=(neutral & ((gray>139)|((gray.astype(int)-background>30)&(gray>80))) & (solid==0)).astype(np.uint8)
    mask[243:]=0
    mask[:,:50]=0
    mask[:,610:]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    cs=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    out=[]
    for c in cs:
        x,y,w,h=cv2.boundingRect(c)
        area=cv2.contourArea(c)
        if not (12<area<3000 and 3<=w<=97 and 3<=h<=91):
            continue
        m=cv2.moments(c)
        u,v=m['m10']/m['m00'],m['m01']/m['m00']
        roi=np.zeros((h,w),np.uint8)
        cv2.drawContours(roi,[c-np.array([[[x,y]]],np.int32)],0,1,-1)
        patch=gray[y:y+h,x:x+w]
        cov=np.array([[m['mu20'],m['mu11']],[m['mu11'],m['mu02']]])/area
        val,vec=np.linalg.eigh(cov)
        dist=cv2.distanceTransform(roi,cv2.DIST_L2,3) if not roi.all() else np.zeros_like(roi)
        desc=np.r_[w,h,area,area/(w*h),u,v, val,vec[:,1],gray[round(v),round(u)],
                   np.percentile(patch[roi>0],[10,30,50,70,90]),
                   cv2.resize(roi.astype('float32'),(8,8),interpolation=cv2.INTER_AREA).ravel(),
                   cv2.resize(patch,(8,8),interpolation=cv2.INTER_AREA).ravel()]
        out.append((np.array([u,v]),desc))
    return fixfeat,out


def forest(arr, name, features):
    left,right,split,threshold,value = [arr[f'{name}_{s}'] for s in ('l','r','f','t','v')]
    nodes=np.zeros(len(left),int)
    trees=np.arange(len(left))
    for _ in range(32):
        l=left[trees,nodes]
        if np.all(l<0):
            break
        nxt=np.where(features[split[trees,nodes]]<=threshold[trees,nodes],l,right[trees,nodes])
        nodes=np.where(l>=0,nxt,nodes)
    return value[trees,nodes].mean(0)


def optional_trees(path,spec):
    if not path.is_file():return None
    try:
        with np.load(path,allow_pickle=False) as f:arr=dict(f)
        for name,inputs,outputs in spec:
            l,r,k,t,v=(arr[f'{name}_{s}'] for s in ('l','r','f','t','v'))
            if not(l.ndim==2 and l.size and l.shape==r.shape==k.shape==t.shape and v.shape==(*l.shape,outputs)):
                return None
            if not(all(a.dtype.kind=='i' for a in (l,r,k)) and np.all(np.isfinite(t)) and np.all(np.isfinite(v))):
                return None
            if l.min() < -1 or r.min() < -1 or max(l.max(),r.max())>=l.shape[1] or k.min() < -2 or k.max()>=inputs:
                return None
        return arr
    except (BadZipFile,EOFError,ValueError,KeyError,OSError,TypeError):
        return None
