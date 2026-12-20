from train import *
import tensorflow as tf
from tensorflow import keras

def build(name,k):
    source=network(name)
    base=source if name=='imagenet' else source.layers[1]
    for layer in base.layers:
        layer.trainable=layer.name=='conv_1'
    head=keras.layers.Dense(3,activation='softmax',name='ripeness')
    pool=keras.layers.GlobalAveragePooling2D()
    model=keras.Model(base.inputs[0],head(pool(base.output)))
    weights=np.load(OUT/f'{name}_head{k}.npz')
    head.set_weights([weights['w'],weights['b']])
    z=inputs=keras.Input(shape=(7,7,160))
    for layer in base.layers[-3:]:
        z=layer(z,training=False)
    tail=keras.Model(inputs,head(pool(z)))
    assert len(tail.trainable_weights)==3
    return model,tail

def tune(name,k,epochs,seed):
    keras.utils.set_random_seed(seed)
    rng=np.random.default_rng(seed)
    model,tail=build(name,k)
    folds=check_manifest()
    tr=np.flatnonzero(dev & (folds!=k))
    va=np.flatnonzero(folds==k)
    x=np.load(OUT/f'{name}_spatial.npy',mmap_mode='r')
    weights=np.sqrt(len(tr)/(3*np.bincount(y[tr])))
    optim=keras.optimizers.Adam(learning_rate=.00015)
    @tf.function(reduce_retracing=True)
    def train_batch(img,label,weight):
        with tf.GradientTape() as tape:
            p=tail(img,training=True)
            loss=tf.reduce_mean(weight*keras.losses.sparse_categorical_crossentropy(label,p))
        optim.apply_gradients(zip(tape.gradient(loss,tail.trainable_weights),tail.trainable_weights))
        return loss
    for e in range(1,epochs+1):
        rng.shuffle(tr)
        for j in range(0,len(tr),48):
            idx=tr[j:j+48]
            views=rng.choice([0,0,1,2,3,4,5],len(idx))
            train_batch(x[idx,views].astype('f'),y[idx],weights[y[idx]].astype('f'))
        if k<4:
            val=x[va,:3].reshape(-1,7,7,160)
            p=np.concatenate([tail(val[j:j+96],training=False).numpy()
                              for j in range(0,len(val),96)]).reshape(-1,3,3)
            yield e,va,p
    if k==4:
        model.save(OUT/'candidate.keras')

def main():
    cv=json.loads((OUT/'cv.json').read_text())
    folds=check_manifest()
    results=[]
    for name in ['xavier','imagenet']:
        start=time.time()
        pred=np.zeros((6,len(rows),3,3),'f')
        for k in range(4):
            for e,va,p in tune(name,k,6,313+k):
                pred[e-1,va]=p
            print(name,k,'seconds',time.time()-start)
        for e,p in enumerate(pred,1):
            for crops in (1,3):
                q=p[:,:crops].mean(1)
                by_fold=[score(y[folds==k],q[folds==k]) for k in range(4)]
                mean=np.mean([a['macro_f1'] for a in by_fold])
                results.append(dict(name=name,epochs=e,crops=crops,mean_f1=mean,
                                    pooled=score(y[dev],q[dev]),folds=by_fold))
                print(name,e,crops,round(mean,4),results[-1]['pooled']['accuracy'])
    (OUT/'tuning.json').write_text(json.dumps(results,indent=2))
    best=max(cv+results,key=lambda a:(a['mean_f1'],a['pooled']['accuracy']))
    print('winner',best)
    (OUT/'selection.json').write_text(json.dumps(best,indent=2))
    list(tune(best['name'],4,best.get('epochs',0),313))

if __name__=='__main__':
    main()
