"""Run the actual JS queue against an isolated HTTP server. Requires Node 24 and jsdom."""
import csv, json, os, sys, subprocess, tempfile, threading, zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
with tempfile.TemporaryDirectory() as temp:
    folder=Path(temp)
    os.environ['AVOCADO_DB']=str(folder/'ui.sqlite3')
    from app import app
    from waitress import create_server
    with open(root/'tests/crop_predictions.csv') as f:
        refs=list(csv.DictReader(f))
    with zipfile.ZipFile(sys.argv[1]) as z:
        assert sorted(z.namelist())==sorted(r['file'] for r in refs)
        for i,r in enumerate(refs):
            (folder/f'{i}.jpg').write_bytes(z.read(r['file']))
    (folder/'names.json').write_text(json.dumps([Path(r['file']).name for r in refs]))
    server=create_server(app,host='127.0.0.1',port=0)
    threading.Thread(target=server.run,daemon=True).start()
    try:
        subprocess.run(['node',str(root/'tests/batch_ui.cjs'),str(server.effective_port),temp],check=True)
    finally:
        server.close()
    scans=json.loads((folder/'results.json').read_text())
    report=[]
    for r,s in zip(refs,scans,strict=True):
        assert s['filename']==Path(r['file']).name and s['prediction']==r['mild_zoom']
        report.append(dict(file=r['file'],actual=r['actual'],prediction=s['prediction'],
            correct=r['actual']==s['prediction'],confidence=max(s['matang'],s['mentah'],s['terlalu']),
            Matang=s['matang'],Mentah=s['mentah'],TerlaluMatang=s['terlalu']))
    with open(root/'tests/app_results.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=report[0].keys())
        w.writeheader()
        w.writerows(report)
    from collections import Counter
    print(Counter((r['actual'],r['prediction']) for r in report))
