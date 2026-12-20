from train import *
from features import views, tf
from tensorflow import keras

def stages():
    base=network('xavier').layers[1]
    layers=base.layers
    outputs=[]
    for block in [1,3,5,7,10,12]:
        i=layers.index(base.get_layer(f'expanded_conv_{block}_expand_bn'))
        outputs.append(keras.layers.GlobalAveragePooling2D()(layers[i+1].output))
    outputs.append(keras.layers.GlobalAveragePooling2D()(base.output))
    return base.inputs[0],outputs

def extract():
    x,outputs=stages()
    model=keras.Model(x,keras.layers.Concatenate()(outputs[:-1]))
    @tf.function(reduce_retracing=True)
    def run(x):return model(x,training=False)
    data=[]
    for i in range(0,len(rows),12):
        a=np.stack([views(DATA/p/f)[:4] for p,f,_ in rows[i:i+12]])
        data.append(run(tf.constant(a.reshape(-1,224,224,3),tf.float32)).numpy().reshape(len(a),4,-1))
        if i%240==0:print('texture',i)
    np.save(OUT/'texture.npy',np.concatenate(data))

def compare():
    x,outputs=stages()
    parts=np.split(np.load(OUT/'texture.npy'),np.cumsum([a.shape[-1] for a in outputs[:-2]]),axis=-1)
    parts.append(np.load(OUT/'xavier.npy')[:,:4])
    trainer=Trainer()
    folds=check_manifest()
    experiments=[]
    steps=(20,80,200,400)
    for end in (4,6,7):
        features=np.concatenate(parts[:end],-1)
        cv={s:np.zeros((len(rows),3,3),'f') for s in steps}
        for k in range(4):
            val=folds==k
            for s,w,b in fit(trainer,features,dev & ~val,'normal',steps):
                cv[s][val]=prob(features[val,:3]@w+b)
        for s,p in cv.items():
            for crops in (1,3):
                q=p[:,:crops].mean(1)
                by_fold=[score(y[folds==k],q[folds==k]) for k in range(4)]
                mean=np.mean([a['macro_f1'] for a in by_fold])
                experiments.append(dict(name='texture',end=end,steps=s,crops=crops,mean_f1=mean,
                                        pooled=score(y[dev],q[dev]),folds=by_fold))
                print(end,s,crops,round(mean,4),experiments[-1]['pooled']['accuracy'])
    (OUT/'texture.json').write_text(json.dumps(experiments,indent=2))
    prior=json.loads((OUT/'selection.json').read_text())
    best=max([prior]+experiments,key=lambda a:(a['mean_f1'],a['pooled']['accuracy']))
    print('selection',best)
    if best['name']=='texture':
        end=best['end']
        _,w,b=next(fit(trainer,np.concatenate(parts[:end],-1),dev,'normal',[best['steps']]))
        head=keras.layers.Dense(3,activation='softmax',name='ripeness')
        model=keras.Model(x,head(keras.layers.Concatenate()(outputs[:end])))
        head.set_weights([w,b])
        model.save(OUT/'candidate.keras')
        (OUT/'selection.json').write_text(json.dumps(best,indent=2))

if __name__=='__main__':
    if 'extract' in sys.argv: extract()
    else: compare()
