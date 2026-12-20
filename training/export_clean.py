from retrain import *
from skin import skin, keras
from features import views
from evaluate import convert, lite, test_app, digest, test_rows, test, ROOT, DATA
from concurrent.futures import ThreadPoolExecutor

def graph():
    # Reuse only frozen Xavier features. Discard the entire v2 classification head.
    old=keras.models.load_model(OUT/'candidate.keras',compile=False)
    x=old.inputs[0]
    color=keras.layers.Rescaling(10.,name='skin_scale')(skin(x))
    inputs=keras.layers.Concatenate(name='combined')([old.layers[-2].output,color])
    extractor=keras.Model(x,inputs)
    extractor.trainable=False
    head=keras.layers.Dense(3,activation='softmax',name='clean_ripeness')
    return extractor,head,keras.Model(x,head(inputs))

def build(gpu,best):
    assert (best['width'],best['skin'],best['balanced'])==(456,True,False)
    extractor,head,model=graph()
    features=np.concatenate([texture[:,:,:456],10*np.load(RUN/'skin.npy')],-1)
    # Recompute the final training features directly from the new files.
    indices=np.flatnonzero(kept)
    def read(i): return views(CLEAN/audit[i]['clean_path'])[:4]
    with ThreadPoolExecutor(4) as pool:
        for start in range(0,len(indices),12):
            ids=indices[start:start+12]
            inp=np.stack(list(pool.map(read,ids))).reshape(-1,224,224,3).astype('f')
            z=extractor(inp,training=False).numpy().reshape(len(ids),4,-1)
            np.testing.assert_allclose(z,features[ids],atol=.0002,rtol=.0001)
            features[ids]=z
    _,w,b=next(fit(gpu,features,kept,'normal',[best['steps']]))
    head.set_weights([w,b])
    model.save(RUN/'clean.keras')
    print('refitted clean.keras on',len(indices),'photos')
    convert(model,RUN/'clean_fp16.tflite')
    # Separate control retaining all 807 labeled sources before conflict filtering.
    old=keras.models.load_model(OUT/'candidate.keras',compile=False)
    _,w,b=next(fit(gpu,texture[:,:,:456],reps,'normal',[400]))
    old.layers[-1].set_weights([w,b])
    old.save(RUN/'deduplicated.keras')
    convert(old,RUN/'deduplicated_fp16.tflite')

def benchmark(best):
    paths={'app':ROOT/'model/avocado_indonesia_fp16.tflite','v2':OUT/'candidate_fp16.tflite',
           'deduplicated':RUN/'deduplicated_fp16.tflite','clean':RUN/'clean_fp16.tflite'}
    data=np.stack([views(DATA/p/n)[:3] for p,n,_ in test_rows]).reshape(-1,224,224,3).astype('f')
    results={}
    predictions={}
    for name,path in paths.items():
        p,ms=lite(path,data)
        n=best['views'] if name=='clean' else 3
        selected=p[:,:n].mean(1)
        predictions[name]=selected.argmax(1)
        stats=dict(sha256=digest(path),views=n,ms_per_view=ms,
                   single=score(y[test],p[:,0]),three=score(y[test],p.mean(1)))
        if name in ('clean','deduplicated'):
            net=keras.models.load_model(RUN/f'{name}.keras',compile=False)
            ref=np.concatenate([net(data[j:j+30],training=False).numpy()
                                for j in range(0,len(data),30)]).reshape(-1,3,3)
            ref=ref[:,:n].mean(1)
            stats.update(keras=score(y[test],ref),agreement=int(sum(ref.argmax(1)==predictions[name])))
            if name=='clean': stats['app_checked']=test_app(selected,n,path)
        results[name]=stats
        print(name,stats)
    with (RUN/'benchmark.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['filename','actual',*paths])
        for i,(_,name,c) in enumerate(test_rows):
            w.writerow([name,LABELS[c],*[LABELS[a[i]] for a in predictions.values()]])
    (RUN/'benchmark.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    cv=json.loads((RUN/'cv.json').read_text())
    settings=cv['experiments']+json.loads((RUN/'skin.json').read_text())
    best=max(settings,key=lambda r:(r['mean_f1'],r['all_labeled']['accuracy']))
    (RUN/'selection.json').write_text(json.dumps(best,indent=2))
    build(Trainer(),best)
    benchmark(best)
