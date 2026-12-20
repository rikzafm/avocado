import sqlite3, tempfile, sys
from contextlib import closing
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from database import initialize

with tempfile.TemporaryDirectory() as folder:
    path=Path(folder)/'test.db'
    with closing(sqlite3.connect(path)) as c, c:
        c.executescript((root/'tests/legacy.sql').read_text(encoding='utf-8-sig'))
        c.execute("INSERT INTO batches VALUES('x','2026-01-01','fp16')")
        for pos, correction in enumerate(['Mentah',None]):
            c.execute("""INSERT INTO scans(batch_id,position,filename,preview,matang,mentah,terlalu,correction)
                         VALUES('x',?,'photo',x'01',0.9,0.1,0,?)""",(pos,correction))
    initialize(path)
    initialize(path)
    with closing(sqlite3.connect(path)) as c:
        c.execute('PRAGMA foreign_keys=ON')
        assert c.execute('SELECT batch_created,model,prediction,preview FROM scan ORDER BY id').fetchall()==[('2026-01-01','fp16','Matang',b'\x01')]*2
        assert c.execute('SELECT * FROM feedback').fetchall()==[(1,'Mentah',None)]
        c.execute('DELETE FROM scan WHERE id=1')
        assert not c.execute('SELECT * FROM feedback').fetchall()
        assert c.execute('SELECT count(*) FROM scan').fetchone()==(1,)
print('Migration, repeat startup and cascading feedback deletion passed')
