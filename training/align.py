"""Confirm visually matched pairs using aligned foreground texture."""
from groups import rows, dev
from common import OUT, BASE, DATA
from concurrent.futures import ThreadPoolExecutor
import csv, cv2 as cv, numpy as np

RUN=BASE/'v3'
RUN.mkdir(exist_ok=True)
cv.setNumThreads(1)
def describe(i):
    p,name,_=rows[i]
    x=cv.imdecode(np.frombuffer((DATA/p/name).read_bytes(),np.uint8),cv.IMREAD_GRAYSCALE)
    x=cv.resize(x,(320,320),interpolation=cv.INTER_AREA)
    def side(a):
        k,d=cv.SIFT_create(nfeatures=220,contrastThreshold=.016).detectAndCompute(a,None)
        mask=cv.erode((a<150).astype('uint8'),np.ones((13,13),'uint8'))
        h=a.astype('f')-cv.GaussianBlur(a.astype('f'),(0,0),3)
        return (np.float32([q.pt for q in k]),d,mask,h)
    return side(x),side(x[:,::-1].copy())

def align(pair):
    (i,j),(n,flip)=pair
    a,da,ma,ha=features[i][flip]
    b,db,mb,hb=features[j][0]
    matches=cv.BFMatcher(crossCheck=True).match(da,db)
    pts=np.float32([(a[m.queryIdx],b[m.trainIdx]) for m in matches])
    if len(pts)<6: return i,j,n,flip,0,0,0
    M,mask=cv.estimateAffine2D(pts[:,0].copy(),pts[:,1].copy(),ransacReprojThreshold=2.5)
    if M is None or mask.sum()<6: return i,j,n,flip,0,0,0
    area=np.linalg.det(M[:,:2])
    if not .4<area<2.5: return i,j,n,flip,0,0,0
    overlap=cv.warpAffine(ma,M,(320,320)) & mb
    frac=overlap.sum()/max(mb.sum(),ma.sum()*area,1)
    v=overlap>0
    A=cv.warpAffine(ha,M,(320,320))[v]
    B=hb[v]
    corr=(A*B).sum()/max(np.sqrt((A*A).sum()*(B*B).sum()),1)
    return i,j,n,flip,int(mask.sum()),round(float(frac),4),round(float(corr),4)

if __name__=='__main__':
    edges={}
    for line in list(csv.reader(open(OUT/'matches.csv')))[1:]:
        i,j,flip,n,span=map(int,line)
        if dev[i] and dev[j] and n>=12 and span>=55:
            edge=tuple(sorted([i,j]))
            edges[edge]=max(edges.get(edge,(0,0)),(n,flip))
    ids=sorted({i for pair in edges for i in pair})
    with ThreadPoolExecutor(6) as pool:
        features=dict(zip(ids,pool.map(describe,ids)))
        with open(RUN/'alignments.csv','w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['i','j','matched','flip','inliers','overlap','correlation'])
            w.writerows(pool.map(align,edges.items()))
    print(len(edges),'aligned pairs')
