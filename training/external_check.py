"""Screen external photos against both local source collections."""
from common import ROOT, BASE, DATA
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import cv2 as cv
import numpy as np

cv.setNumThreads(1)
EXT=ROOT/'dataset/external'
RESULT=BASE/'external'
EXT.mkdir(exist_ok=True)
RESULT.mkdir(exist_ok=True)

def small(data):
    gray=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_REDUCED_GRAYSCALE_4)
    if gray is None: raise ValueError('Image decoding failed')
    return cv.resize(gray,(32,32),interpolation=cv.INTER_AREA)

def phash(x):
    z=cv.dct(x.astype('f'))[:8,:8]
    return np.packbits(z>np.median(z))

def ref(path):
    data=path.read_bytes()
    return sha256(data).hexdigest(),phash(small(data))

def build():
    files=sorted(DATA.glob('*/*.jpg'))+sorted((ROOT/'dataset/xavier_dataset/xavier_dataset').glob('*.jpg'))
    assert len(files)==15910
    with ThreadPoolExecutor(6) as pool:
        hashes,features=zip(*pool.map(ref,files))
    np.savez(EXT/'reference.npz',paths=[f.relative_to(ROOT).as_posix() for f in files],
             sha=hashes,features=features)
    print('Indexed',len(files),'source photos')

class Index:
    def __init__(self):
        a=np.load(EXT/'reference.npz')
        self.exact=set(a['sha'])
        self.paths=a['paths']
        self.features=a['features']
        self.matcher=cv.BFMatcher(cv.NORM_HAMMING)

    def nearest(self,data):
        x=small(data)
        probes=np.stack([phash(np.rot90(v,k)) for v in [x,x[:,::-1]] for k in range(4)])
        m=min(self.matcher.match(probes,self.features),key=lambda u:u.distance)
        return int(m.distance),str(self.paths[m.trainIdx])

if __name__=='__main__':build()
