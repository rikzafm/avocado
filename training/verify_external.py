"""Cross-check deployed inference on the original photo bytes and review hash candidates."""
from external_eval import ROOT, RESULT, gery, mega, truports, Image, io, csv, np
import sys
sys.path.insert(0,str(ROOT))
from inference import analyze, LABELS

def verify(name,source):
    rows=list(csv.DictReader((RESULT/f'{name}_predictions.csv').open()))
    matches=[]
    for row,(file,category,target,group,data) in zip(rows,source,strict=True):
        assert file==row['file'] and target==row['target']
        scores,_=analyze(io.BytesIO(data))
        assert LABELS[np.argmax(scores)]==row['app']
        np.testing.assert_allclose(scores,[float(row['app_'+k]) for k in LABELS],atol=1e-5)
        if int(row['distance'])<=4:
            with Image.open(io.BytesIO(data)) as a, Image.open(ROOT/row['nearest']) as b:
                matches.append((a.convert('RGB').resize((100,100)),b.convert('RGB').resize((100,100))))
    if matches:
        sheet=Image.new('RGB',(1050,110*((len(matches)+4)//5)),'white')
        for i,pair in enumerate(matches):
            for j,pic in enumerate(pair):sheet.paste(pic,((i%5)*210+j*100,(i//5)*110))
        sheet.save(RESULT/f'{name}_review.jpg',quality=90)
    print(name,len(rows),'app predictions and scores verified;',len(matches),'nearest pairs to review')

if __name__=='__main__':
    for name in sys.argv[1:]:
        verify(name,{'gery17':gery,'truports':truports,'mega_full':lambda:mega(False),'mega_crop':lambda:mega(True)}[name]())
