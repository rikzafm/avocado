from common import *
import cv2 as cv, numpy as np, hashlib, collections
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)
cv.setRNGSeed(211)
rows=list(records())
def extract(i):
    p,n,_=rows[i]
    x=cv.imdecode(np.frombuffer((DATA/p/n).read_bytes(),np.uint8),cv.IMREAD_GRAYSCALE)
    x=cv.resize(x,(320,320),interpolation=cv.INTER_AREA)
    def desc(z):
        k,d=cv.SIFT_create(nfeatures=140,contrastThreshold=.018).detectAndCompute(z,None)
        return np.float32([a.pt for a in k]), d
    return desc(x),desc(x[:,::-1])
sources={}
for i,(_,n,y) in enumerate(rows):
    sources.setdefault(n.split('.rf.')[0],[]).append(i)
ids=[v[0] for v in sources.values()]
with ThreadPoolExecutor(5) as pool:
    features=dict(zip(ids,pool.map(extract,ids)))
print('sources',len(ids))
m=cv.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=45))
m.add([features[i][0][1] for i in ids])
m.train()
with open(OUT/'matches.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['i','j','flip','inliers','span'])
    for i in ids:
        for flip,(pts,desc) in enumerate(features[i]):
            pairs=collections.defaultdict(list)
            for a in m.knnMatch(desc,k=7):
                used=set()
                for b in a:
                    j=ids[b.imgIdx]
                    if i!=j and j not in used and b.distance<295:
                        pairs[j].append((pts[b.queryIdx],features[j][0][0][b.trainIdx]))
                        used.add(j)
            for j,p in pairs.items():
                if len(p)<5: continue
                a,b=np.float32(p).transpose(1,0,2).copy()
                M,mask=cv.estimateAffinePartial2D(a,b,ransacReprojThreshold=4,maxIters=200)
                if M is None or not .55<np.linalg.norm(M[0,:2])<1.85: continue
                good=a[mask.ravel()>0]
                if len(good)>=5:
                    w.writerow([i,j,flip,len(good),round(np.linalg.norm(np.ptp(good,axis=0)))])
print('done')

