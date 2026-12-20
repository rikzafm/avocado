from train import *

def run():
    trainer=Trainer()
    groups=np.array([int(r['group']) for r in csv.DictReader(open(OUT/'manifest.csv'))])
    # Recover the feature count from the selected classifier.
    from tensorflow import keras
    width=keras.models.load_model(OUT/'candidate.keras',compile=False).layers[-1].kernel.shape[0]
    features=np.load(OUT/'texture.npy')[:,:,:width]
    results=[]
    for seed in [71,321,9070]:
        rng=np.random.default_rng(seed)
        sizes={g:np.bincount(y[dev & (groups==g)],minlength=3) for g in set(groups[dev])}
        targets=np.sum(list(sizes.values()),0)/4
        totals=np.zeros((4,3))
        folds=np.full(len(rows),-1)
        for g in sorted(sizes,key=lambda g:-np.max(sizes[g]/targets)*rng.uniform(.65,1.35)):
            cost=(((totals+sizes[g])/targets)**2-(totals/targets)**2).sum(1)
            k=cost.argmin()
            totals[k]+=sizes[g]
            folds[(groups==g)&dev]=k
        p=np.zeros((len(rows),3))
        for k in range(4):
            val=folds==k
            tr=dev & ~val
            assert not set(groups[tr]).intersection(groups[val])
            _,w,b=next(fit(trainer,features,tr,'normal',[400]))
            p[val]=prob(features[val,:3]@w+b).mean(1)
        results.append(dict(seed=seed,pooled=score(y[dev],p[dev])))
        print(results[-1])
    (OUT/'stability.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
