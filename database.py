"""Initialize the local store, migrating the previous two-table layout atomically."""
from contextlib import closing
from pathlib import Path
import sqlite3

def initialize(path):
    schema = Path(__file__).with_name('schema.sql').read_text(encoding='utf-8-sig')
    with closing(sqlite3.connect(path)) as con, con:
        con.executescript('PRAGMA foreign_keys=ON; BEGIN IMMEDIATE;\n' + schema)
        if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scans'").fetchone():
            count, corrected = con.execute('SELECT count(*), count(correction) FROM scans').fetchone()
            copied = con.execute('''INSERT INTO scan
                (id,batch_id,batch_created,model,position,filename,created,preview,matang,mentah,terlalu)
                SELECT s.id,s.batch_id,b.created,b.model,s.position,s.filename,s.created,
                       s.preview,s.matang,s.mentah,s.terlalu
                FROM scans s JOIN batches b ON s.batch_id=b.id''').rowcount
            # Earlier corrections have no recorded timestamp.
            moved = con.execute('''INSERT INTO feedback(scan_id,correction,updated_at)
                SELECT id,correction,NULL FROM scans WHERE correction IS NOT NULL''').rowcount
            if (copied,moved) != (count,corrected):
                raise RuntimeError('Incomplete migration')
            con.execute('DROP TABLE scans')
            con.execute('DROP TABLE batches')
        if con.execute('PRAGMA foreign_key_check').fetchone():
            raise RuntimeError('Invalid feedback reference')
        con.execute('PRAGMA user_version=2')
