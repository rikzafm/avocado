from train import *
from texture import stages,keras
from collections import defaultdict

def reliability(tr):
    sources=defaultdict(list)
    for i,(_,name,c) in enumerate(rows):
        if tr[i]:sources[name.split('.rf.')[0]].append(i)
    support=np.zeros((len(rows),3))
    edges={}
    for line in list(csv.reader(open(OUT/'matches.csv')))[1:]:
        i,j,flip,n,span=map(int,line)
        if tr[i] and tr[j] and n>=20 and span>=100:
            edge=tuple(sorted([i,j]))
            edges[edge]=max(edges.get(edge,0),n)
    for (i,j),n in edges.items():
        support[i,y[j]]+=n
        support[j,y[i]]+=n
    weights=np.ones(len(rows))
    for ids in sources.values():
        i=ids[0]
        # Smooth toward 1 on weak evidence and retain at least 10% weight.
        weights[ids]=.1+.9*(support[i,y[i]]+25)/(support[i].sum()+25)
    return weights

if __name__=='__main__':
    x,outputs=stages()
    end=4
    raw=np.load(OUT/'texture.npy')[:,:,:sum(a.shape[-1] for a in outputs[:end])]
    folds=check_manifest()
    trainer=Trainer()
    p=np.zeros((len(rows),3))
    for k in range(4):
        val=folds==k
        tr=dev & ~val
        _,w,b=next(fit(trainer,raw,tr,'normal',[400],reliability(tr)))
        p[val]=prob(raw[val,:3]@w+b).mean(1)
    by_fold=[score(y[folds==k],p[folds==k]) for k in range(4)]
    mean=np.mean([a['macro_f1'] for a in by_fold])
    stats=dict(name='weighted',end=end,steps=400,crops=3,mean_f1=mean,
               pooled=score(y[dev],p[dev]),folds=by_fold)
    print(stats)
    (OUT/'weighted.json').write_text(json.dumps(stats,indent=2))
    prior=json.loads((OUT/'selection.json').read_text())
    if mean>prior['mean_f1'] and stats['pooled']['accuracy']>prior['pooled']['accuracy']:
        _,w,b=next(fit(trainer,raw,dev,'normal',[400],reliability(dev)))
        head=keras.layers.Dense(3,activation='softmax',name='ripeness')
        model=keras.Model(x,head(keras.layers.Concatenate()(outputs[:end])))
        head.set_weights([w,b])
        model.save(OUT/'weighted.keras')
