"""Screen the historical test set against itself and the retained V3 photos."""
from concurrent.futures import ThreadPoolExecutor
import csv
import align
import cv2 as cv
import numpy as np
from clean import CLEAN, RUN, rows, test, LABELS, family_key

DIR=RUN/'test_audit'
DIR.mkdir(exist_ok=True)
audit=list(csv.DictReader((CLEAN/'audit.csv').open()))
held=np.flatnonzero(test).tolist()
kept=[i for i,r in enumerate(audit) if r['decision']=='keep']

def scan(i):
    # Search both mirror orientations, then confirm matches with V3's full
    # affine registration and foreground texture test.
    bf=cv.BFMatcher(crossCheck=True)
    hits=[]
    for j in kept+[k for k in held if k<i]:
        same=family_key(rows[i][1])==family_key(rows[j][1])
        best=None
        for flip in (0,1):
            a,da,*_=align.features[i][flip]
            b,db,*_=align.features[j][0]
            if not same:
                matches=sorted(bf.match(da,db),key=lambda m:m.distance)[:55]
                if len(matches)<10: continue
                pts=np.float32([(a[m.queryIdx],b[m.trainIdx]) for m in matches])
                M,mask=cv.estimateAffine2D(pts[:,0].copy(),pts[:,1].copy(),
                    ransacReprojThreshold=3,maxIters=100,refineIters=0)
                if M is None or mask.sum()<10: continue
            _,_,_,_,inliers,overlap,corr=align.align(((i,j),(0,flip)))
            if inliers>=35 and overlap>=.85 and corr>=.65:
                hit=(corr,overlap,inliers,flip)
                if best is None or hit>best: best=hit
        if best:
            hits.append([i,j,'test' if test[j] else 'training',rows[i][1],rows[j][1],
                LABELS[rows[i][2]],LABELS[rows[j][2]],*best])
    return hits

if __name__=='__main__':
    ids=held+kept
    with ThreadPoolExecutor(7) as pool:
        align.features=dict(zip(ids,pool.map(align.describe,ids)))
        print('described',len(ids))
        with (DIR/'strong_pairs.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['i','j','other_set','test_file','other_file','test_label',
                        'other_label','correlation','overlap','inliers','flip'])
            for k,hits in enumerate(pool.map(scan,held),1):
                w.writerows(hits)
                if k%10==0: print(k,'of',len(held))
