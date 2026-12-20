import hashlib
import io
import os
import threading
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
LABELS = (ROOT/'model/labels.txt').read_text().splitlines()
assert LABELS == ['Matang','Mentah','TerlaluMatang']
model = ROOT/'model/avocado_indonesia_fp16.tflite'
VERSION = 'FP16-TTA100-95-90-' + hashlib.sha256(model.read_bytes()).hexdigest()[:12]
engine = tf.lite.Interpreter(model_path=str(model), num_threads=3)
engine.allocate_tensors()
input_id = engine.get_input_details()[0]['index']
output_id = engine.get_output_details()[0]['index']
lock = threading.Lock()


def analyze(stream):
    with lock:
        try:
            with Image.open(stream, formats=['JPEG','PNG','WEBP']) as src:
                if src.width * src.height > 25000000 or getattr(src,'is_animated',False):
                    raise ValueError('Pilih foto diam hingga 25 megapiksel.')
                rgba = ImageOps.exif_transpose(src).convert('RGBA')
                img = Image.new('RGB', rgba.size, 'white')
                img.paste(rgba, mask=rgba.getchannel('A'))
                del rgba
        except (OSError, Image.DecompressionBombError, SyntaxError) as e:
            raise ValueError('Foto tidak dapat dibaca. Gunakan JPG, PNG, atau WebP.') from e
        scores = []
        w,h = img.size
        for scale in (1.,.95,.90):
            a,b = round(w*(1-scale)/2),round(h*(1-scale)/2)
            view = img.crop((a,b,w-a,h-b)) if scale != 1 else img
            # MobileNet already rescales raw RGB internally.
            x = view.resize((224,224), Image.Resampling.BILINEAR)
            engine.set_tensor(input_id,np.asarray(x,dtype=np.float32)[None])
            engine.invoke()
            scores.append(engine.get_tensor(output_id)[0])
        avg = np.mean(scores,axis=0)
        if not np.isfinite(avg).all() or abs(avg.sum()-1) > .001:
            raise RuntimeError('Invalid model output')
        img.thumbnail((640,640))
        buf = io.BytesIO()
        img.save(buf,'JPEG',quality=85)
        return avg.tolist(),buf.getvalue()
