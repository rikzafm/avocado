"""Read-only test integrity and model check. Run after check_pairs.py."""
import csv, json
from collections import Counter, defaultdict
from hashlib import sha256
from PIL import Image
from check_pairs import DIR, kept, held, rows, audit, family_key, LABELS, CLEAN, RUN, np
from common import DATA, ROOT
from evaluate import lite, views

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f,skipinitialspace=True))

def inspect():
    labels=read(DATA/'test/_classes.csv')
    assert len(labels)==len(held)==len({r['filename'] for r in labels})
    assert {p.name for p in (DATA/'test').glob('*.jpg')}=={r['filename'] for r in labels}
    for i,r in zip(held,labels):
        assert r['filename']==rows[i][1]
        assert sorted(r[c] for c in LABELS)==['0','0','1']
        assert r[LABELS[rows[i][2]]]=='1'
    hashes=set()
    pixels=set()
    for i in held+kept:
        r=audit[i]
        path=DATA/r['original'] if i in held else CLEAN/r['clean_path']
        assert r['original']=='/'.join(rows[i][:2]) and r['label']==LABELS[rows[i][2]]
        h=sha256(path.read_bytes()).hexdigest()
        assert h==r['sha256']
        with Image.open(path) as im:
            im.load()
            assert im.format=='JPEG' and im.size==(640,640)
            decoded=sha256(im.convert('RGB').tobytes()).hexdigest()
        if i in held:
            assert r['decision']=='historical_test'
            assert h not in hashes and decoded not in pixels
            hashes.add(h)
            pixels.add(decoded)
        else:
            assert h not in hashes and decoded not in pixels
    print(len(hashes),'unique test JPEGs, no byte/pixel duplicate with cleaned training')

def report():
    inspect()
    groups={audit[i]['group'] for i in kept}
    train=defaultdict(list)
    internal=defaultdict(list)
    angle=defaultdict(list)
    for i in held:
        if rows[i][1].startswith('P'): angle[family_key(rows[i][1])].append(i)
    pairs=read(DIR/'strong_pairs.csv')
    for r in pairs:
        i,j=int(r['i']),int(r['j'])
        if r['other_set']=='training': train[i].append(j)
        else:
            internal[i].append(j)
            internal[j].append(i)
    inputs=np.stack([views(DATA/'test'/rows[i][1])[:3] for i in held]).reshape(-1,224,224,3).astype('f')
    app=lite(ROOT/'model/avocado_indonesia_fp16.tflite',inputs)[0].mean(1)
    clean=lite(RUN/'clean_fp16.tflite',inputs)[0][:,0]
    prior={r['filename']:r for r in read(RUN/'benchmark.csv')}
    data=[]
    for k,i in enumerate(held):
        _,name,y=rows[i]
        actual=LABELS[y]
        a,c=LABELS[app[k].argmax()],LABELS[clean[k].argmax()]
        assert (actual,a,c)==tuple(prior[name][s] for s in ('actual','app','clean'))
        side=[j for j in internal[i] if rows[j][2]!=y]
        mixed=[j for j in angle.get(family_key(name),[]) if rows[j][2]!=y]
        conflict=[j for j in train[i] if rows[j][2]!=y]
        data.append(dict(number=k+1,filename=name,label=actual,app=a,v3=c,group=audit[i]['group'],
            shared_group=int(audit[i]['group'] in groups),training_matches=len(train[i]),
            other_training_label=len(conflict),test_matches=len(internal[i]),
            other_test_label=len(side),mixed_angle_labels=int(bool(mixed)),
            review=int(bool(mixed or side or conflict)),
            conflicting_test_numbers=' '.join(str(held.index(j)+1) for j in sorted(set(side+mixed))),
            conflicting_training_examples=' '.join(audit[j]['clean_path'] for j in conflict)))
    with (DIR/'photos.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
    def stats(sub):
        return dict(n=len(sub),labels=dict(Counter(r['label'] for r in sub)),
                    app=sum(r['app']==r['label'] for r in sub),v3=sum(r['v3']==r['label'] for r in sub))
    out={'all':stats(data),'groups':len({r['group'] for r in data}),
         'augmented_names':stats([r for r in data if r['filename'].startswith('aug_')]),
         'angles':stats([r for r in data if r['filename'].startswith('P')]),
         'unshared':stats([r for r in data if not r['shared_group']]),
         'mixed_series':[s for s,idx in angle.items() if len({rows[j][2] for j in idx})>1]}
    for field in ['review','training_matches','other_training_label','test_matches',
                  'other_test_label','mixed_angle_labels','shared_group']:
        out[field]=stats([r for r in data if r[field]])
    for side in ('training','test'):
        hits=[r for r in pairs if r['other_set']==side]
        out[side+'_pairs']=[len(hits),sum(r['test_label']!=r['other_label'] for r in hits)]
    (DIR/'summary.json').write_text(json.dumps(out,indent=2))
    print(out)

if __name__=='__main__': report()
