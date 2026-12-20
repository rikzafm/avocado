"""Test color and local contrast features pooled over the image."""
from retrain import *
from features import views, tf
from common import DATA
from tensorflow import keras
from concurrent.futures import ThreadPoolExecutor

def skin(x):
    filters=[]
    bias=[]
    def channel(kernel,points,scale):
        for t in points:
            filters.append(kernel/scale)
            bias.append(.5-t/scale)
    for v,lo,hi,step in [([0,-1,0],-150,-30,8),([-1,0,0],-130,-10,8),
                         ([0,0,-1],-120,-10,8),([-1,1,0],-10,48,3),
                         ([0,1,-1],0,60,4),([1,0,-1],-15,42,4),
                         ([-1,2,-1],0,100,5)]:
        a=np.zeros((3,3,3),'f')
        a[1,1]=v
        channel(a,range(lo,hi,step),step)
    for j in range(3):
        a=np.zeros((3,3,3),'f')
        a[:,:,j]=-.125
        a[1,1,j]=1
        for k in [1,-1]: channel(a*k,[2,4,8,12,16,24,32],3)
    conv=keras.layers.Conv2D(len(filters),3,strides=3,trainable=False,name='skin_filters')
    z=conv(x)
    conv.set_weights([np.stack(filters,axis=-1),np.float32(bias)])
    return keras.layers.GlobalAveragePooling2D(name='skin_pool')(
        keras.layers.ReLU(max_value=1.,name='skin_clip')(z))

def extract():
    x=keras.Input((224,224,3))
    model=keras.Model(x,skin(x))
    @tf.function(reduce_retracing=True)
    def run(batch): return model(batch,training=False)
    def read(i):
        if not dev[i]:return np.zeros((4,224,224,3),'uint8')
        p,n,_=rows[i]
        file=CLEAN/audit[i]['clean_path'] if kept[i] else DATA/p/n
        return views(file)[:4]
    results=[]
    with ThreadPoolExecutor(5) as pool:
        for i in range(0,len(rows),12):
            batch=np.stack(list(pool.map(read,range(i,min(i+12,len(rows))))))
            out=run(tf.constant(batch.reshape(-1,224,224,3),tf.float32))
            results.append(out.numpy().reshape(len(batch),4,-1))
    return np.concatenate(results)

def run():
    gpu=Trainer()
    color=extract()
    print('color',color.shape)
    np.save(RUN/'skin.npy',color)
    history=[]
    for width in (0,136,456,1608):
        features=np.concatenate([texture[:,:,:width],color*10],-1)
        steps=[80,200,400,800]
        preds={s:np.zeros((len(rows),3,3),'f') for s in steps}
        for k in range(4):
            val=folds==k
            tr=kept & ~val
            for s,w,b in fit(gpu,features,tr,'normal',steps):
                preds[s][val]=prob(features[val,:3]@w+b)
        for s,p in preds.items():
            for count in [1,3]:
                stats=measure(p[:,:count].mean(1))
                item=dict(width=width,skin=True,balanced=False,steps=s,views=count,**stats)
                history.append(item)
                print(width,s,count,stats['mean_f1'],stats['all_labeled']['accuracy'])
    (RUN/'skin.json').write_text(json.dumps(history,indent=2))

if __name__=='__main__': run()
