"""Paired, grouped validation of label cleaning. Historical test rows stay sealed."""
from clean import CLEAN, RUN, folds, groups, manifest, sha256
from train import fit, score, prob, Trainer, OUT, dev, y, rows, LABELS
import numpy as np
import csv, json

audit=list(csv.DictReader((CLEAN/'audit.csv').open()))
kept=np.array([r['decision']=='keep' for r in audit])
series=np.array([int(r['series']) for r in audit])
reps=np.array([r['id']==r['representative'] for r in audit]) & dev
texture=np.load(OUT/'texture.npy',mmap_mode='r')
assert len(rows)==len(audit)==len(texture) and np.all(dev[kept])
for i,r in enumerate(audit):
    assert int(r['id'])==i and manifest[i]['sha256']==r['sha256']
    if kept[i]:
        assert sha256((CLEAN/r['clean_path']).read_bytes()).hexdigest()==r['sha256']
        assert int(r['fold'])==folds[i] and r['label']==LABELS[y[i]]

def weights(tr,balanced):
    if not balanced: return None
    return 1/np.sqrt(np.maximum(1,np.bincount(series[tr],minlength=len(rows))[series]))

def crossval(gpu,pool,width,balanced,steps,split=folds):
    preds={s:np.zeros((len(rows),3,3),'f') for s in steps}
    a=texture[:,:,:width]
    for k in range(4):
        val=split==k
        tr=pool & ~val
        assert np.all(dev[tr]) and not set(groups[tr]).intersection(groups[val])
        for s,w,b in fit(gpu,a,tr,'normal',steps,weights(tr,balanced)):
            preds[s][val]=prob(a[val,:3]@w+b)
    return preds

def measure(pred,split=folds):
    per_fold=[score(y[split==k],pred[split==k]) for k in range(4)]
    return dict(all_labeled=score(y[dev],pred[dev]),clean_only=score(y[kept],pred[kept]),
                unique_sources=score(y[reps],pred[reps]),folds=per_fold,
                mean_f1=np.mean([r['macro_f1'] for r in per_fold]))

def run():
    gpu=Trainer()
    before=crossval(gpu,dev,456,False,[400])[400].mean(1)
    base=measure(before)
    assert base['all_labeled']['matrix']==json.loads((OUT/'selection.json').read_text())['pooled']['matrix']
    print('reproduced v2',base['all_labeled'])
    reference=crossval(gpu,reps,456,False,[400])[400].mean(1)
    history=[]
    best=None
    for width,balanced in [(456,False),(456,True),(256,False),(136,False),(texture.shape[-1],False)]:
        all_pred=crossval(gpu,kept,width,balanced,[80,200,400,800])
        for s,p in all_pred.items():
            for views in (1,3):
                q=p[:,:views].mean(1)
                stats=measure(q)
                item=dict(width=width,balanced=balanced,steps=s,views=views,**stats)
                history.append(item)
                if s==400 and views==3 and width==456 and not balanced:
                    paired=item
                    paired_q=q
                if best is None or (item['mean_f1'],item['all_labeled']['accuracy'])>(best['mean_f1'],best['all_labeled']['accuracy']):
                    best=item
                    best_q=q
        print(width,balanced,'best so far',best['mean_f1'],best['all_labeled'])
    (RUN/'cv.json').write_text(json.dumps(dict(baseline=base,source_only=measure(reference),
        matched_recipe=paired,selected=best,experiments=history),indent=2))
    print('selected',best)
    with (RUN/'validation.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','filename','fold','group','retained','actual','before','deduplicated','cleaned_same_recipe','selected'])
        for i in np.flatnonzero(dev):
            w.writerow([i,rows[i][1],folds[i],groups[i],int(kept[i]),LABELS[y[i]],
                        *[LABELS[p[i].argmax()] for p in (before,reference,paired_q,best_q)]])

if __name__=='__main__': run()
