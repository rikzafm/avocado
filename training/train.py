from groups import rows,y,dev,test
from common import *
import numpy as np
import json, time
from radeon import Trainer

def score(labels,p):
    cm=np.zeros((3,3),int)
    np.add.at(cm,(labels,p.argmax(-1)),1)
    return dict(accuracy=cm.trace()/cm.sum(),macro_f1=np.mean(2*cm.diagonal()/
        (cm.sum(0)+cm.sum(1))),matrix=cm.tolist())

def prob(z):
    p=np.exp(z-z.max(-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)

def fit(trainer,features,idx,mode,steps,reliability=None):
    # Texture, size and color matter. Avoid strong shifts in hue or saturation.
    views=[0,1,2,3,4,5] if mode=='all' else [0,2,3]
    x=features[idx][:,views].reshape(-1,features.shape[-1])
    target=np.repeat(y[idx],len(views))
    mu=x.mean(0)
    sigma=np.sqrt(x.var(0)+np.mean(x.var(0))*.25)
    x=np.column_stack([(x-mu)/sigma,np.ones(len(x),'f')])
    weights=np.sqrt(len(target)/(3*np.bincount(target)[target]))
    if reliability is not None:
        weights*=np.repeat(reliability[idx],len(views))
        weights/=weights.mean()
    for step,w in trainer.fit(x,target,weights,steps=steps):
        kernel=w[:-1]/sigma[:,None]
        bias=w[-1]-mu@kernel
        yield step,kernel,bias

def check_manifest():
    manifest=list(csv.DictReader(open(OUT/'manifest.csv')))
    assert [r['filename'] for r in manifest]==[r[1] for r in rows]
    folds=np.array([int(r['fold']) for r in manifest])
    assert np.array_equal(folds>=0,dev)
    return folds

def main():
    folds=check_manifest()
    trainer=Trainer()
    history=[]
    for name in ('xavier','imagenet'):
        features=np.load(OUT/f'{name}.npy')
        for mode in ['normal','all']:
            t=time.time()
            steps=(20,60,160,400)
            cv={s:np.zeros((len(rows),3,3),'f') for s in steps}
            for k in range(4):
                tr=dev & (folds!=k)
                val=folds==k
                for s,w,b in fit(trainer,features,tr,mode,steps):
                    cv[s][val]=prob(features[val,:3]@w+b)
            for s,p in cv.items():
                for crops in (1,3):
                    q=p[:,:crops].mean(1)
                    stats=score(y[dev],q[dev])
                    by_fold=[score(y[folds==k],q[folds==k]) for k in range(4)]
                    mean=np.mean([a['macro_f1'] for a in by_fold])
                    print(name,mode,s,crops,round(mean,4),round(stats['accuracy'],4))
                    history.append(dict(name=name,mode=mode,steps=s,crops=crops,
                        mean_f1=mean,pooled=stats,folds=by_fold))
            print('seconds',time.time()-t)
    history.sort(key=lambda a:(a['mean_f1'],a['pooled']['accuracy']),reverse=True)
    (OUT/'cv.json').write_text(json.dumps(history,indent=2))
    print('selected',history[0])
    for name in ['xavier','imagenet']:
        choice=next(a for a in history if a['name']==name)
        features=np.load(OUT/f'{name}.npy')
        for k in range(5):
            tr=dev & (folds!=k)
            _,w,b=next(fit(trainer,features,tr,choice['mode'],[choice['steps']]))
            np.savez(OUT/f'{name}_head{k}.npz',w=w,b=b)

if __name__=='__main__':
    main()
