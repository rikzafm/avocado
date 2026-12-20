from common import *
import numpy as np
from PIL import Image
import tensorflow as tf
import time

def views(path):
    with Image.open(path) as im:
        im = im.convert('RGB')
    def crop(s):
        w,h = im.size
        a,b = round(w*(1-s)/2),round(h*(1-s)/2)
        return np.asarray(im.crop((a,b,w-a,h-b)).resize((224,224), Image.Resampling.BILINEAR))
    x = crop(1.)
    return np.stack([x,crop(.95),crop(.90),x[:,::-1],x[::-1],x[::-1,::-1]])

if __name__ == '__main__':
    rows = list(records())
    for name in ['xavier','imagenet','old']:
        start = time.perf_counter()
        net = network(name)
        if name!='old':
            backbone = net if name=='imagenet' else net.layers[1]
            print(name,[(l.name,l.output.shape) for l in backbone.layers[-6:]])
            net = tf.keras.Model(backbone.inputs[0],
                [tf.keras.layers.GlobalAveragePooling2D()(backbone.output),
                 backbone.layers[-3].input])
        @tf.function(reduce_retracing=True)
        def run(x):
            return net(x,training=False)
        results = []
        for i in range(0,len(rows),8):
            batch = np.stack([views(DATA/p/f) for p,f,_ in rows[i:i+8]])
            if name=='old':
                batch=batch[:,:3]
            out = run(tf.constant(batch.reshape(-1,224,224,3),tf.float32))
            if name!='old':
                out,spatial = out
                if not i:
                    cache = np.lib.format.open_memmap(OUT/f'{name}_spatial.npy',mode='w+',
                        dtype='float16',shape=(len(rows),6,*spatial.shape[1:]))
                cache[i:i+8] = spatial.numpy().reshape(len(batch),6,*spatial.shape[1:])
            results.append(out.numpy().reshape(len(batch),batch.shape[1],-1))
            if i%200==0: print(name,i,round(time.perf_counter()-start,2))
        np.save(OUT/f'{name}.npy',np.concatenate(results))
        print(name,'finished',time.perf_counter()-start)
