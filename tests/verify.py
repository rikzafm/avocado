"""Run with the labeled ZIP as argument. Uses a disposable history database."""
import os,sys,tempfile,io,zipfile,csv,uuid
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
temp=tempfile.TemporaryDirectory()
os.environ['AVOCADO_DB']=str(Path(temp.name)/'test.sqlite3')
from app import app
app.testing=True
c=app.test_client()
c.environ_base['HTTP_X_ALPUKAT']='1'
batch=str(uuid.uuid4())
def send(i,data,name='test.jpg'):
    return c.post('/api/scans',data={'photo':(io.BytesIO(data),name),'batch':batch,'position':i})
assert send(0,b'bad').status_code==422
assert send(0,b'x'*(10*1024**2+1)).status_code==413
assert not c.get('/api/history').json['items']
hits=0
with zipfile.ZipFile(sys.argv[1]) as z, open(root/'tests/crop_predictions.csv') as f:
    for i,row in enumerate(csv.DictReader(f)):
        data=z.read(row['file'])
        r=send(i,data,Path(row['file']).name)
        assert r.status_code==201,r.data
        hits+=r.json['prediction']==row['actual']
        assert r.json['prediction']==row['mild_zoom'],(i,r.json)
assert hits==77
sid=r.json['id']
assert send(i,data).json['id']==sid
url=f'/api/scans/{sid}'
assert c.get(url+'/preview').data.startswith(b'\xff\xd8')
assert c.patch(url,json={'correction':'bad'}).status_code==400
assert c.patch(url,json={'correction':'Mentah'}).json['prediction']==r.json['prediction']
h=c.get('/api/history').json['items']
assert len(h)==1 and len(h[0]['scans'])==90 and h[0]['scans'][-1]['correction']=='Mentah'
assert c.patch(url,json={'correction':None}).json['correction'] is None
assert c.delete(url).status_code==204 and c.get(url+'/preview').status_code==404
for s in h[0]['scans'][:-1]:
    assert c.delete('/api/scans/'+str(s['id'])).status_code==204
assert not c.get('/api/history').json['items']
print('PASS: 90/90 predictions matched, 77 correct. Upload checks, history, preview, retry, corrections and deletion passed.')
