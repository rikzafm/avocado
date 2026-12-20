from common import *
import numpy as np
from collections import defaultdict,Counter
from hashlib import sha256

rows=list(records())
y=np.array([r[2] for r in rows])
dev=np.array([r[0]!='test' and r[2]>=0 for r in rows])
test=np.array([r[0]=='test' for r in rows])
def cluster(min_matches):
    ids=np.arange(len(rows))
    def join(i,j):
        if ids[i]!=ids[j]:
            ids[ids==max(ids[i],ids[j])]=min(ids[i],ids[j])
    seen={}
    for i,(_,name,_) in enumerate(rows):
        key=name.split('_')[0] if name.startswith('P') else name.split('.rf.')[0]
        join(i,seen.setdefault(key,i))
    with (OUT/'matches.csv').open() as f:
        for r in list(csv.reader(f))[1:]:
            i,j,flip,n,span=map(int,r)
            if n>=min_matches and span>=55: join(i,j)
    return ids

def split(groups,k=4):
    # Stratified assignment of whole groups. No test labels enter balancing.
    counts={a:np.bincount(y[dev & (groups==a)],minlength=3) for a in set(groups[dev])}
    targets=np.sum(list(counts.values()),0)/k
    totals=np.zeros((k,3))
    folds=np.full(len(rows),-1)
    for a in sorted(counts,key=lambda a:(-np.max(counts[a]/targets),a)):
        cost=(((totals+counts[a])/targets)**2-(totals/targets)**2).sum(1)
        j=cost.argmin()
        totals[j]+=counts[a]
        folds[(groups==a)&dev]=j
    print('fold sizes',totals)
    return folds

if __name__=='__main__':
    for n in (6,8,10,12,16,20,25):
        g=cluster(n)
        print(n, len(set(g[dev])),Counter(g[dev]).most_common(6),
              'overlap',sum(np.isin(g[test],g[dev])),
              'unrelated dev',np.bincount(y[dev & ~np.isin(g,g[test])]))
    if len(sys.argv)==1: sys.exit()
    g=cluster(int(sys.argv[1]))
    hashes=defaultdict(set)
    digests=[]
    for p,n,c in rows:
        digest=sha256((DATA/p/n).read_bytes()).hexdigest()
        hashes[digest].add(c)
        digests.append(digest)
    assert all(len(v)==1 for v in hashes.values())
    print('unique file hashes',len(hashes))
    folds=split(g)
    with (OUT/'manifest.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['part','filename','class','group','fold','shared_with_test','sha256'])
        for (p,n,c),a,b,h in zip(rows,g,folds,digests):
            w.writerow([p,n,LABELS[c] if c>=0 else '',a,b,int(a in g[test]),h])
