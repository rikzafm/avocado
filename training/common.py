import csv, os, sys, zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
OUT = BASE / 'v2'
OUT.mkdir(exist_ok=True)
sys.path.append(str(BASE / 'deps'))
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','8')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
DATA = ROOT / 'dataset/roboflow_indonesia'
LABELS = (ROOT / 'model/labels.txt').read_text().splitlines()
ARCHIVE = Path(os.getenv('AVOCADO_ARCHIVE','D:/Downloads/Avocado Model.zip'))
STAGES = {'xavier':'stage1_xavier_mobilenetv3.keras',
          'old':'stage2_indonesia_finetuned.keras'}

def records():
    for part in ['train','valid','test']:
        with (DATA/part/'_classes.csv').open() as f:
            reader = csv.reader(f,skipinitialspace=True)
            assert next(reader)[1:] == LABELS
            for name,*hot in reader:
                assert sum(map(int,hot)) <= 1
                yield part,name,hot.index('1') if '1' in hot else -1

def network(name):
    from tensorflow import keras
    if name == 'imagenet':
        dest = OUT/'imagenet.keras'
        if not dest.exists():
            keras.applications.MobileNetV3Large(input_shape=(224,224,3),
                include_top=False,weights='imagenet').save(dest)
        return keras.models.load_model(dest,compile=False)
    with zipfile.ZipFile(ARCHIVE) as z:
        path = z.extract(STAGES[name],OUT)
    return keras.models.load_model(path,compile=False)
