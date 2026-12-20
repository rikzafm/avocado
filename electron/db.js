'use strict';

const fs = require('fs');
const path = require('path');
const initSqlJs = require('sql.js');

const SCAN_FIELDS =
  'id,batch_id,position,filename,created,matang,mentah,terlalu,prediction,correction';

let db = null;
let storePath = null;

function resolveWasmFile(file) {
  const distDir = path.dirname(require.resolve('sql.js'));
  const candidate = path.join(distDir, file);
  const unpacked = candidate.replace(/app\.asar([\\/])/, 'app.asar.unpacked$1');
  if (unpacked !== candidate && fs.existsSync(unpacked)) {
    return unpacked;
  }
  return candidate;
}

function ensureDb() {
  if (!db) {
    throw new Error('Database has not been initialized.');
  }
  return db;
}

function persist() {
  const database = ensureDb();
  const data = database.export();
  const tmpPath = `${storePath}.tmp-${process.pid}`;
  fs.writeFileSync(tmpPath, Buffer.from(data));
  fs.renameSync(tmpPath, storePath);
}

function queryAll(sql, params = []) {
  const database = ensureDb();
  const stmt = database.prepare(sql);
  try {
    stmt.bind(params);
    const rows = [];
    while (stmt.step()) {
      rows.push(stmt.getAsObject());
    }
    return rows;
  } finally {
    stmt.free();
  }
}

function queryOne(sql, params = []) {
  const rows = queryAll(sql, params);
  return rows.length > 0 ? rows[0] : null;
}

/**
 * Initialize SQL.js database from disk (if present) and apply schema.sql.
 */
async function init({ dbPath, schemaPath }) {
  if (db) {
    return;
  }
  storePath = dbPath;
  fs.mkdirSync(path.dirname(storePath), { recursive: true });

  const SQL = await initSqlJs({ locateFile: resolveWasmFile });
  const existing = fs.existsSync(storePath) ? fs.readFileSync(storePath) : null;
  db = existing && existing.length > 0 ? new SQL.Database(existing) : new SQL.Database();

  const schema = fs.readFileSync(schemaPath, 'utf8').replace(/^\uFEFF/, '');
  db.run('PRAGMA foreign_keys=ON;');
  db.run(schema);
  persist();
}

/**
 * Close the active SQL.js database instance.
 */
function close() {
  if (db) {
    db.close();
    db = null;
    storePath = null;
  }
}

/**
 * Fetch a single scan record with its optional feedback correction.
 */
function getScan(id) {
  return queryOne(
    `SELECT ${SCAN_FIELDS} FROM scan LEFT JOIN feedback ON feedback.scan_id=scan.id WHERE id=?`,
    [id]
  );
}

/**
 * Insert a scan result (idempotent per batch_id + position) and return the stored scan row.
 */
function insertScan(batchId, model, position, filename, preview, scores) {
  const database = ensureDb();
  const safeName = String(filename || '').slice(0, 255);
  const previewBytes =
    preview instanceof Uint8Array ? preview : new Uint8Array(preview);

  database.run(
    `INSERT INTO scan(batch_id,batch_created,model,position,filename,preview,matang,mentah,terlalu)
     VALUES(?,COALESCE((SELECT batch_created FROM scan WHERE batch_id=? LIMIT 1),
            strftime('%Y-%m-%dT%H:%M:%fZ','now')),?,?,?,?,?,?,?)
     ON CONFLICT(batch_id,position) DO NOTHING`,
    [
      batchId,
      batchId,
      model,
      position,
      safeName,
      previewBytes,
      scores[0],
      scores[1],
      scores[2],
    ]
  );

  const row = queryOne(
    'SELECT id FROM scan WHERE batch_id=? AND position=?',
    [batchId, position]
  );
  persist();
  return row ? getScan(row.id) : null;
}

/**
 * Fetch paginated scan history grouped by batch (10 batches per page).
 */
function getHistory(page = 0) {
  const safePage = Math.max(0, Number.isFinite(page) ? Math.trunc(page) : 0);
  const batches = queryAll(
    `SELECT batch_id AS id,batch_created AS created,model
     FROM scan GROUP BY batch_created,batch_id
     ORDER BY batch_created DESC,batch_id DESC LIMIT 11 OFFSET ?`,
    [safePage * 10]
  );

  const items = batches.slice(0, 10).map((batch) => {
    const scans = queryAll(
      `SELECT ${SCAN_FIELDS} FROM scan LEFT JOIN feedback ON feedback.scan_id=scan.id WHERE batch_id=? ORDER BY position`,
      [batch.id]
    );
    return {
      ...batch,
      scans,
    };
  });

  return {
    items,
    more: batches.length > 10,
  };
}

/**
 * Fetch the JPEG preview buffer for a scan by ID, or null if missing.
 */
function getPreview(id) {
  const row = queryOne('SELECT preview FROM scan WHERE id=?', [id]);
  if (!row || !row.preview) {
    return null;
  }
  return Buffer.from(row.preview);
}

/**
 * Upsert or clear the user's feedback correction for a scan.
 */
function setCorrection(id, correction) {
  const database = ensureDb();
  const existing = getScan(id);
  if (!existing) {
    return null;
  }

  if (correction === null) {
    database.run('DELETE FROM feedback WHERE scan_id=?', [id]);
  } else {
    database.run(
      `INSERT INTO feedback(scan_id,correction) VALUES(?,?)
       ON CONFLICT(scan_id) DO UPDATE SET correction=excluded.correction,
       updated_at=excluded.updated_at`,
      [id, correction]
    );
  }
  persist();
  return getScan(id);
}

/**
 * Delete a scan (and cascading feedback) by ID. Returns true if a row was removed.
 */
function deleteScan(id) {
  const database = ensureDb();
  database.run('PRAGMA foreign_keys=ON;');
  database.run('DELETE FROM scan WHERE id=?', [id]);
  const removed = database.getRowsModified() > 0;
  if (removed) {
    persist();
  }
  return removed;
}

module.exports = {
  init,
  close,
  getScan,
  insertScan,
  getHistory,
  getPreview,
  setCorrection,
  deleteScan,
};
