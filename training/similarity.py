"""Fit nonlinear classifiers using only training-fold prototype images."""
from train import *
from texture import stages,keras

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-6)

def nonlinear(raw,tr,gamma,trainer,steps):
    # One normalized prototype per labeled training row, pooling three views.
    x=raw[tr][:,[0,2,3]]
    mu=x.mean((0,1))
    var=x.var((0,1))
    sigma=np.sqrt(var+.25*var.mean())
    centers=unit(unit((x-mu)/sigma).mean(1))
    activ=np.exp(gamma*(unit((raw-mu)/sigma)@centers.T-1))
    for s,w,b in fit(trainer,activ,tr,'normal',steps):
        yield s,prob(activ[:,:3]@w+b),(mu,sigma,centers,w,b)

def run():
    folds=check_manifest()
    trainer=Trainer()
    x,outputs=stages()
    parts=np.split(np.load(OUT/'texture.npy'),np.cumsum([a.shape[-1] for a in outputs[:-2]]),axis=-1)
    parts.append(np.load(OUT/'xavier.npy')[:,:4])
    experiments=[]
    steps=(40,150,400)
    for end,gamma in [(4,3.),(6,3.),(7,3.),(7,6.)]:
        features=np.concatenate(parts[:end],-1)
        cv={s:np.zeros((len(rows),3,3),'f') for s in steps}
        for k in range(4):
            val=folds==k
            for s,p,_ in nonlinear(features,dev & ~val,gamma,trainer,steps):
                cv[s][val]=p[val]
        for s,p in cv.items():
            for crops in (1,3):
                q=p[:,:crops].mean(1)
                by_fold=[score(y[folds==k],q[folds==k]) for k in range(4)]
                mean=np.mean([a['macro_f1'] for a in by_fold])
                experiments.append(dict(name='similarity',end=end,steps=s,gamma=gamma,crops=crops,
                    mean_f1=mean,pooled=score(y[dev],q[dev]),folds=by_fold))
                print(end,gamma,s,crops,round(mean,4),experiments[-1]['pooled']['accuracy'])
    (OUT/'similarity.json').write_text(json.dumps(experiments,indent=2))
    best=max(experiments,key=lambda a:(a['mean_f1'],a['pooled']['accuracy']))
    print('best',best)
    end=best['end']
    gamma=best['gamma']
    _,p,(mu,sigma,centers,w,b)=next(nonlinear(np.concatenate(parts[:end],-1),dev,gamma,trainer,[best['steps']]))
    z=keras.layers.Concatenate()(outputs[:end])
    z=keras.layers.Normalization(mean=mu,variance=sigma**2)(z)
    z=keras.layers.UnitNormalization(axis=-1)(z)
    proj=keras.layers.Dense(len(centers),activation='exponential',trainable=False)
    head=keras.layers.Dense(3,activation='softmax',name='ripeness')
    model=keras.Model(x,head(proj(z)))
    proj.set_weights([gamma*centers.T,np.full(len(centers),-gamma,'f')])
    head.set_weights([w,b])
    model.save(OUT/'similarity.keras')
    (OUT/'similarity_selection.json').write_text(json.dumps(best,indent=2))

if __name__=='__main__':run()
