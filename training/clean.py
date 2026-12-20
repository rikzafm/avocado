"""Make a non-destructive Indonesian dataset, keeping test labels out of cleaning."""
from collections import Counter, defaultdict
from hashlib import sha256
import csv, json, shutil
from PIL import Image
import numpy as np
from common import BASE, ROOT, DATA, OUT, LABELS
from groups import rows, y, dev, test

RUN=BASE/'v3'
CLEAN=ROOT/'dataset'/'indonesia_clean_v3'
manifest=list(csv.DictReader((OUT/'manifest.csv').open()))
folds=np.array([int(r['fold']) for r in manifest])
groups=np.array([int(r['group']) for r in manifest])
assert np.array_equal(folds>=0,dev)

def family_key(name):
    parts=name.split('_')
    return parts[0] if name.startswith('P') else '_'.join(parts[:2])

def audit():
    sources=defaultdict(list)
    for i,(p,name,c) in enumerate(rows):
        r=manifest[i]
        assert (p,name,LABELS[c] if c>=0 else '')==(r['part'],r['filename'],r['class'])
        path=DATA/p/name
        assert sha256(path.read_bytes()).hexdigest()==r['sha256']
        with Image.open(path) as im:
            im.load()
            assert im.size==(640,640)
        if dev[i]: sources[name.split('.rf.')[0]].append(i)
    for ids in sources.values():
        assert len(set(y[ids]))==len(set(folds[ids]))==1
    first=[v[0] for v in sources.values()]
    keys=[family_key(r[1]) for r in rows]
    family=np.arange(len(rows))
    def join(i,j):
        assert folds[i]==folds[j]>=0 and groups[i]==groups[j]
        family[family==max(family[i],family[j])]=min(family[i],family[j])
    pids={}
    for i in first:
        if keys[i].startswith('P'):
            join(i,pids.setdefault(keys[i],i))
    strong=[]
    for r in csv.DictReader((RUN/'alignments.csv').open()):
        i,j=int(r['i']),int(r['j'])
        if int(r['inliers'])>=35 and float(r['overlap'])>=.85 and float(r['correlation'])>=.65:
            strong.append((i,j))
            if keys[i]==keys[j]: join(i,j)
    sets=defaultdict(list)
    for i in first: sets[family[i]].append(i)
    decisions=np.full(len(rows),'missing_label',dtype=object)
    decisions[test]='historical_test'
    source=np.arange(len(rows))
    for ids in sources.values():
        source[ids]=ids[0]
        decisions[ids[1:]]='export_copy'
    votes={}
    for a,ids in sets.items():
        vote=np.bincount(y[ids],minlength=3)
        votes[a]=vote.tolist()
        for i in ids:
            if vote.max()<.75*len(ids): decisions[i]='ambiguous_series'
            elif vote.argmax()!=y[i]: decisions[i]='minority_label'
            else: decisions[i]='keep'
    # Symmetric exclusion for unresolved cross-series clashes. Never relabel by vote.
    conflicts=set()
    for i,j in strong:
        if decisions[i]==decisions[j]=='keep' and y[i]!=y[j]:
            conflicts.update([i,j])
    for i in conflicts: decisions[i]='cross_series_conflict'
    assert not any(decisions[i]==decisions[j]=='keep' and y[i]!=y[j] for i,j in strong)
    return decisions,source,family[source],votes

def write():
    decisions,source,families,votes=audit()
    kept=decisions=='keep'
    assert np.all(dev[kept])
    print(Counter(decisions),np.bincount(y[kept]),'families',len(set(families[kept])))
    print('folds',[np.bincount(y[kept&(folds==k)]).tolist() for k in range(4)])
    CLEAN.mkdir(exist_ok=True)
    paths={}
    for k in range(4):
        dest=CLEAN/f'fold_{k}'
        dest.mkdir(exist_ok=True)
        with (dest/'_classes.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['filename',*LABELS])
            for i in np.flatnonzero(kept&(folds==k)):
                p,name,c=rows[i]
                d=dest/name
                if not d.exists(): shutil.copyfile(DATA/p/name,d)
                assert sha256(d.read_bytes()).hexdigest()==manifest[i]['sha256']
                paths[i]=d.relative_to(CLEAN).as_posix()
                w.writerow([name,*[int(c==j) for j in range(3)]])
    assert set(paths.values())=={p.relative_to(CLEAN).as_posix() for p in CLEAN.glob('fold_*/*.jpg')}
    with (CLEAN/'audit.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','original','label','decision','representative','series','votes_matang',
                    'votes_mentah','votes_terlalu','group','fold','clean_path','sha256'])
        for i,(p,name,c) in enumerate(rows):
            w.writerow([i,p+'/'+name,manifest[i]['class'],decisions[i],source[i],families[i],
                *votes.get(families[i],['','','']),groups[i],folds[i],paths.get(i,''),manifest[i]['sha256']])
    ids={p+'/'+n:i for i,(p,n,c) in enumerate(rows)}
    pairs=Counter()
    with (CLEAN/'review_outcomes.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['rank','first','second','first_decision','second_decision'])
        for r in csv.DictReader((OUT/'review.csv').open()):
            i,j=ids[r['first']],ids[r['second']]
            pairs[int(kept[i])+int(kept[j])]+=1
            w.writerow([r['rank'],r['first'],r['second'],decisions[i],decisions[j]])
    print('pairs by remaining images',pairs)
    summary=dict(counts=dict(Counter(decisions)),classes=np.bincount(y[kept]).tolist(),
                 groups=len(set(groups[kept])),families=len(set(families[kept])),
                 pairs_by_retained_count=dict(pairs))
    (RUN/'cleaning.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__': write()
