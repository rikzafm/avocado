"""Repeat the paired comparison with different whole-group assignments."""
from retrain import *

def assign(seed):
    if not seed: return folds
    rng=np.random.default_rng(seed)
    sizes={g:np.bincount(y[dev & (groups==g)],minlength=3) for g in set(groups[dev])}
    targets=np.sum(list(sizes.values()),0)/4
    totals=np.zeros((4,3))
    result=np.full(len(rows),-1)
    for g in sorted(sizes,key=lambda g:-np.max(sizes[g]/targets)*rng.uniform(.65,1.35)):
        cost=(((totals+sizes[g])/targets)**2-(totals/targets)**2).sum(1)
        k=cost.argmin()
        totals[k]+=sizes[g]
        result[(groups==g)&dev]=k
    return result

def run():
    gpu=Trainer()
    best=json.loads((RUN/'selection.json').read_text())
    combined=np.concatenate([texture[:,:,:456],10*np.load(RUN/'skin.npy')],-1)
    results=[]
    for seed in [0,71,321,9070]:
        split=assign(seed)
        result={'seed':seed}
        predictions={}
        for name,pool,x,s,n in [('before',dev,texture[:,:,:456],400,3),
                                 ('deduplicated',reps,texture[:,:,:456],400,3),
                                 ('clean',kept,combined,best['steps'],best['views'])]:
            q=np.zeros((len(rows),3))
            for k in range(4):
                val=split==k
                tr=pool & ~val
                assert np.all(dev[tr]) and not set(groups[tr]).intersection(groups[val])
                _,w,b=next(fit(gpu,x,tr,'normal',[s]))
                q[val]=prob(x[val,:n]@w+b).mean(1)
            result[name]=measure(q,split)
            predictions[name]=q.argmax(1)
        print(seed,[result[k]['all_labeled']['accuracy'] for k in predictions])
        if not seed:
            assert result['clean']['all_labeled']['matrix']==best['all_labeled']['matrix']
            with (RUN/'paired_predictions.csv').open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['id','filename','fold','group','retained','actual',*predictions])
                for i in np.flatnonzero(dev):
                    w.writerow([i,rows[i][1],folds[i],groups[i],int(kept[i]),LABELS[y[i]],
                                *[LABELS[p[i]] for p in predictions.values()]])
        results.append(result)
    (RUN/'stability.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':run()
