from train import *
from features import views,tf
import hashlib, tempfile, shutil, uuid, io, platform

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def convert(model, dest=OUT/'candidate_fp16.tflite'):
    converter=tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations=[tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types=[tf.float16]
    dest.write_bytes(converter.convert())

def lite(path,inputs):
    engine=tf.lite.Interpreter(model_path=str(path),num_threads=3)
    engine.allocate_tensors()
    idx=engine.get_input_details()[0]['index']
    out=engine.get_output_details()[0]['index']
    preds=[]
    start=time.perf_counter()
    for x in inputs:
        engine.set_tensor(idx,x[None])
        engine.invoke()
        preds.append(engine.get_tensor(out)[0])
    ms=(time.perf_counter()-start)*1000/len(inputs)
    p=np.stack(preds).reshape(-1,3,3)
    np.testing.assert_allclose(p.sum(-1),1,atol=1e-4)
    return p,ms

def test_app(expected,crops,model_path=OUT/'candidate_fp16.tflite'):
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)
        for f in ('app.py','schema.sql','inference.py','database.py'):
            shutil.copy(ROOT/f,path)
        (path/'model').mkdir()
        shutil.copy(ROOT/'model/labels.txt',path/'model')
        shutil.copy(model_path,path/'model/avocado_indonesia_fp16.tflite')
        if crops==1:
            f=path/'inference.py'
            f.write_text(f.read_text().replace('(1.,.95,.90)','(1.,)').replace('TTA100-95-90','single'))
        sys.path.insert(0,folder)
        os.environ['AVOCADO_DB']=str(path/'bench.sqlite3')
        from app import app
        import inference
        # Release the memory-mapped model before Windows removes the test folder.
        inference.engine=tf.lite.Interpreter(model_content=model_path.read_bytes(),num_threads=3)
        inference.engine.allocate_tensors()
        client=app.test_client()
        client.environ_base['HTTP_X_ALPUKAT']='1'
        batch=str(uuid.uuid4())
        for i,(p,f,_) in enumerate(test_rows):
            r=client.post('/api/scans',data=dict(photo=(io.BytesIO((DATA/p/f).read_bytes()),f),
                          position=str(i),batch=batch))
            assert r.status_code==201 and r.json['prediction']==LABELS[expected[i].argmax()]
        assert len(client.get('/api/history').json['items'][0]['scans'])==len(test_rows)
        return len(test_rows)

test_rows=[r for r in rows if r[0]=='test']
if __name__=='__main__':
    selection=json.loads((OUT/'selection.json').read_text())
    crops=selection['crops']
    net=tf.keras.models.load_model(OUT/'candidate.keras',compile=False)
    convert(net)
    inputs=np.stack([views(DATA/p/f)[:3] for p,f,_ in test_rows]).reshape(-1,224,224,3).astype('f')
    ref=np.concatenate([net(inputs[i:i+30],training=False).numpy()
                        for i in range(0,len(inputs),30)]).reshape(-1,3,3)
    old=ROOT/'model/avocado_indonesia_fp16.tflite'
    new=OUT/'candidate_fp16.tflite'
    baseline,old_ms=lite(old,inputs)
    candidate,new_ms=lite(new,inputs)
    truth=y[test]
    saved={Path(r['file']).name:r for r in csv.DictReader(open(ROOT/'tests/app_results.csv'))}
    assert all(saved[f]['actual']==LABELS[c] and saved[f]['prediction']==LABELS[p.argmax()]
               for (_,f,c),p in zip(test_rows,baseline.mean(1)))
    stats={'tensorflow':tf.__version__,'python':platform.python_version(),'numpy':np.__version__,
           'sha256':{f.name:digest(f) for f in (old,new,OUT/'candidate.keras',ARCHIVE,OUT/'manifest.csv')},
           'baseline_ms_per_view':old_ms,'candidate_ms_per_view':new_ms}
    for name,probs in [('original_keras',np.load(OUT/'old.npy')[test]),('baseline',baseline),
                       ('candidate_keras',ref),('candidate_fp16',candidate)]:
        for count in [1,3]:
            stats[f'{name}_{count}']=score(truth,probs[:,:count].mean(1))
    cp=candidate[:,:crops].mean(1)
    stats['agreement']=int(sum(cp.argmax(1)==ref[:,:crops].mean(1).argmax(1)))
    stats['app_checked']=test_app(cp,crops)
    with (OUT/'benchmark.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['filename','actual','original_app','candidate','correct',*LABELS])
        for (_,n,c),a,b in zip(test_rows,baseline.mean(1),cp):
            w.writerow([n,LABELS[c],LABELS[a.argmax()],LABELS[b.argmax()],c==b.argmax(),*b])
    print(stats)
    (OUT/'benchmark.json').write_text(json.dumps(stats,indent=2))
