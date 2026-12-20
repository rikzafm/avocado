"""Evaluate frozen FP16 pipelines on separate external datasets, with no fitting."""
from external_check import EXT, RESULT, Index, sha256, np
from common import BASE, ROOT, LABELS
from PIL import Image, ImageOps
from pathlib import Path
from collections import Counter, defaultdict
import csv, json, io, re, requests, zipfile

G_URL='https://www.kaggle.com/api/v1/datasets/download/gery17/classification-nutritional-levels-in-avocados'
G_LABEL={'Matang':'Matang','Mentah':'Mentah','Stengah Matang':''}

def save_table(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def gery():
    path=EXT/'gery17.zip'
    if not path.exists():
        r=requests.get(G_URL,timeout=60)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            assert len(z.namelist())==120
        path.write_bytes(r.content)
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            m=re.fullmatch(r'Buah Alpukat \(Data Asli\)/Alpukat \((.+?)\)/Alpukat_buah(\d+) \((\d+)\).jpg',name)
            if not m: raise ValueError(name)
            category,fruit,view=m.groups()
            yield name,category,G_LABEL[category],category+'_'+fruit,z.read(name)

def truports():
    labels={'Ripe':'Matang','Overripe':'TerlaluMatang','Unripe':'Mentah','Defected':''}
    with zipfile.ZipFile(EXT/'truports.zip') as z:
        for f in sorted(z.namelist()):
            if f.lower().endswith('.jpg'):
                category=f.split('/')[1]
                yield f,category,labels[category],'',z.read(f)

def mega(crop):
    d=EXT/'mega_originals'
    labels=Counter()
    for f in sorted(d.glob('*.json')):
        r=json.loads(f.read_text())
        a=r['annotation']
        data=f.with_suffix('.jpg').read_bytes()
        assert sha256(data).hexdigest()==r['sha256']
        b=a['boxes'][0]
        label=b['label']
        labels[label]+=1
        if crop:
            with Image.open(io.BytesIO(data)) as img:
                if img.size!=(a['width'],a['height']):
                    img=ImageOps.exif_transpose(img)
                assert img.size==(a['width'],a['height'])
                x,y,w,h=[float(b[k]) for k in ('x','y','width','height')]
                region=img.crop((max(0,round(x-w/2)),max(0,round(y-h/2)),
                    min(img.width,round(x+w/2)),min(img.height,round(y+h/2))))
                dest=io.BytesIO()
                region.save(dest,format='PNG',compress_level=1)
                data=dest.getvalue()
        yield r['split']+'/'+f.with_suffix('.jpg').name,label,label,'',data
    assert labels=={'Matang':43,'Mentah':65},labels

def views(data):
    with Image.open(io.BytesIO(data)) as src:
        im=ImageOps.exif_transpose(src).convert('RGB')
    w,h=im.size
    out=[]
    for scale in (1.,.95,.9):
        a,b=round(w*(1-scale)/2),round(h*(1-scale)/2)
        out.append(np.asarray(im.crop((a,b,w-a,h-b)).resize((224,224),Image.Resampling.BILINEAR)))
    return np.array(out,dtype='f')

def metrics(rows,key):
    truth=[r['target'] for r in rows]
    cm=np.zeros((3,3),int)
    for r in rows:cm[LABELS.index(r['target']),LABELS.index(r[key])]+=1
    tp=cm.diagonal()
    use=cm.sum(1)>0
    return dict(n=len(truth),correct=int(tp.sum()),accuracy=float(tp.sum()/len(rows)),
                macro_f1=float((2*tp[use]/(cm.sum(0)+cm.sum(1))[use]).mean()),matrix=cm.tolist())

def run(name,records):
    from evaluate import lite,digest
    idx=Index()
    photos=[]
    unique=set()
    paths={'app':ROOT/'model/avocado_indonesia_fp16.tflite','v3':BASE/'v3/clean_fp16.tflite'}
    ref=json.loads((BASE/'v3/benchmark.json').read_text())
    for key,path in paths.items():assert digest(path)==ref['app' if key=='app' else 'clean']['sha256']
    batches=[]
    def predict():
        x=np.concatenate(batches,axis=0)
        for key,path in paths.items():
            p=lite(path,x)[0]
            scores=p.mean(1) if key=='app' else p[:,0]
            for r,v in zip(photos[-len(batches):],scores):
                r[key]=LABELS[v.argmax()]
                for label,value in zip(LABELS,v):r[key+'_'+label]=float(value)
        batches.clear()
    for file,category,target,group,data in records:
        sha=sha256(data).hexdigest()
        dist,near=idx.nearest(data)
        reason=('training_duplicate' if sha in idx.exact else 'repeated_file' if sha in unique else
                'unmapped' if not target else '')
        unique.add(sha)
        photos.append(dict(file=file,category=category,target=target,group=group,sha256=sha,
                           distance=dist,nearest=near,excluded=reason))
        batches.append(views(data))
        if len(batches)==32:predict()
    if batches:predict()
    save_table(RESULT/f'{name}_predictions.csv',photos)
    included=[r for r in photos if not r['excluded']]
    stats=dict(total=len(photos),categories=Counter(r['category'] for r in photos),
               exclusions=Counter(r['excluded'] for r in photos if r['excluded']),
               min_hash_distance=min(r['distance'] for r in photos))
    groups=defaultdict(list)
    for r in included:
        if r['group']:groups[r['group']].append(r)
    for key in paths:
        stats[key]=metrics(included,key) if included else None
        if groups:
            votes=[]
            for g,rs in groups.items():
                assert len({r['target'] for r in rs})==1
                probs=np.array([[r[key+'_'+label] for label in LABELS] for r in rs])
                votes.append(dict(target=rs[0]['target'],prediction=LABELS[probs.mean(0).argmax()]))
            stats[key]['by_group']=metrics(votes,'prediction')
    (RESULT/f'{name}_metrics.json').write_text(json.dumps(stats,indent=2))
    print(name,stats,flush=True)

if __name__=='__main__':
    import sys
    sources={'gery17':gery,'truports':truports,'mega_full':lambda:mega(False),'mega_crop':lambda:mega(True)}
    for name in sys.argv[1:] or sources:run(name,sources[name]())
    if not sys.argv[1:]:
        combined=[]
        for name in ('gery17','mega_full','truports','mega_crop'):
            with (RESULT/f'{name}_predictions.csv').open(newline='') as f:
                combined.extend(dict(dataset=name,**r) for r in csv.DictReader(f))
        save_table(RESULT/'predictions.csv',combined)
