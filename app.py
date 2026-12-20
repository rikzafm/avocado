import sqlite3
import os
from database import initialize
from uuid import UUID

from flask import Flask, request, jsonify, Response, abort, g
from waitress import serve
from inference import analyze, VERSION, LABELS, ROOT

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=11*1024**2, MAX_FORM_PARTS=6,
                  TRUSTED_HOSTS=['127.0.0.1','localhost'])
path = os.environ.get('AVOCADO_DB', str(ROOT/'history.sqlite3'))
initialize(path)


def db():
    if 'db' not in g:
        g.db = sqlite3.connect(path)
        g.db.row_factory = sqlite3.Row
        g.db.execute('PRAGMA foreign_keys=ON')
    return g.db


@app.teardown_appcontext
def close(error):
    if 'db' in g:
        g.db.close()


@app.before_request
def local_only():
    if request.method not in ('GET','HEAD') and request.headers.get('X-Alpukat') != '1':
        abort(403)


@app.after_request
def no_cache(response):
    response.headers['Cache-Control'] = 'no-store'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    return response


@app.get('/')
def home():
    return app.send_static_file('index.html')


fields = 'id,batch_id,position,filename,created,matang,mentah,terlalu,prediction,correction'


def scan(sid):
    row = db().execute(f'SELECT {fields} FROM scan LEFT JOIN feedback ON feedback.scan_id=scan.id WHERE id=?',(sid,)).fetchone()
    if not row:
        abort(404)
    return dict(row)


@app.errorhandler(413)
def oversized(error):
    return jsonify(error='Ukuran foto melebihi 10 MB.'),413


@app.post('/api/scans')
def create():
    photo = request.files.get('photo')
    pos = request.form.get('position',type=int)
    try:
        batch = str(UUID(request.form.get('batch','')))
    except ValueError:
        abort(400)
    if not photo or pos is None or pos < 0:
        abort(400)
    if photo.stream.seek(0,2) > 10*1024**2:
        abort(413)
    photo.stream.seek(0)
    try:
        scores,preview = analyze(photo.stream)
    except ValueError as e:
        return jsonify(error=str(e)),422
    with db() as conn:
        conn.execute('''INSERT INTO scan(batch_id,batch_created,model,position,filename,preview,matang,mentah,terlalu)
                        VALUES(?,COALESCE((SELECT batch_created FROM scan WHERE batch_id=? LIMIT 1),
                               strftime('%Y-%m-%dT%H:%M:%fZ','now')),?,?,?,?,?,?,?)
                        ON CONFLICT(batch_id,position) DO NOTHING''',
                     (batch,batch,VERSION,pos,photo.filename[:255],preview,*scores))
        sid = conn.execute('SELECT id FROM scan WHERE batch_id=? AND position=?',(batch,pos)).fetchone()[0]
    return jsonify(scan(sid)),201


@app.get('/api/history')
def history():
    page = max(0,request.args.get('page',0,type=int))
    batches = db().execute('''SELECT batch_id AS id,batch_created AS created,model
                              FROM scan GROUP BY batch_created,batch_id
                              ORDER BY batch_created DESC,batch_id DESC LIMIT 11 OFFSET ?''',
                           (page*10,)).fetchall()
    items = []
    for b in batches[:10]:
        rows = db().execute(f'SELECT {fields} FROM scan LEFT JOIN feedback ON feedback.scan_id=scan.id WHERE batch_id=? ORDER BY position',(b['id'],))
        items.append(dict(b,scans=[dict(r) for r in rows]))
    return jsonify(items=items,more=len(batches)>10)


@app.get('/api/scans/<int:sid>/preview')
def preview(sid):
    row = db().execute('SELECT preview FROM scan WHERE id=?',(sid,)).fetchone()
    if not row:
        abort(404)
    return Response(row[0],mimetype='image/jpeg')


@app.patch('/api/scans/<int:sid>')
def correct(sid):
    body = request.get_json()
    if not isinstance(body,dict) or body.get('correction','') not in [*LABELS,None]:
        abort(400)
    with db() as conn:
        conn.execute('BEGIN IMMEDIATE')
        scan(sid)
        if body['correction'] is None:
            conn.execute('DELETE FROM feedback WHERE scan_id=?',(sid,))
        else:
            conn.execute('''INSERT INTO feedback(scan_id,correction) VALUES(?,?)
                            ON CONFLICT(scan_id) DO UPDATE SET correction=excluded.correction,
                            updated_at=excluded.updated_at''',(sid,body['correction']))
    return jsonify(scan(sid))


@app.delete('/api/scans/<int:sid>')
def remove(sid):
    with db() as conn:
        if not conn.execute('DELETE FROM scan WHERE id=?',(sid,)).rowcount:
            abort(404)
    return '',204


if __name__ == '__main__':
    print('Alpukat Scan http://127.0.0.1:8765',flush=True)
    serve(app,host='127.0.0.1',port=8765,max_request_body_size=12*1024**2)
