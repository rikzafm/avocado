'use strict';

const fs = require('fs');
const http = require('http');
const path = require('path');
const Busboy = require('busboy');

const MAX_FILE_SIZE = 10 * 1024 * 1024;
const MAX_JSON_BODY = 64 * 1024;
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const INT_RE = /^\d+$/;

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
};

function setSecurityHeaders(res) {
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
}

function sendJson(res, status, payload) {
  setSecurityHeaders(res);
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(payload));
}

function sendEmpty(res, status) {
  setSecurityHeaders(res);
  res.writeHead(status);
  res.end();
}

function sendFile(res, filePath, isHead) {
  fs.stat(filePath, (err, stat) => {
    if (err || !stat.isFile()) {
      sendEmpty(res, 404);
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] || 'application/octet-stream';
    setSecurityHeaders(res);
    res.writeHead(200, {
      'Content-Type': contentType,
      'Content-Length': stat.size,
    });
    if (isHead) {
      res.end();
      return;
    }
    const stream = fs.createReadStream(filePath);
    stream.on('error', () => {
      if (!res.headersSent) {
        sendEmpty(res, 500);
      } else {
        res.destroy();
      }
    });
    stream.pipe(res);
  });
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on('data', (chunk) => {
      total += chunk.length;
      if (total > MAX_JSON_BODY) {
        const err = new Error('Payload too large');
        err.statusCode = 400;
        req.destroy();
        reject(err);
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        resolve(parsed);
      } catch {
        const err = new Error('Invalid JSON');
        err.statusCode = 400;
        reject(err);
      }
    });
    req.on('error', (err) => reject(err));
  });
}

function parseScanUpload(req) {
  return new Promise((resolve, reject) => {
    const contentType = req.headers['content-type'] || '';
    if (!contentType.toLowerCase().includes('multipart/form-data')) {
      const err = new Error('Expected multipart/form-data');
      err.statusCode = 400;
      reject(err);
      return;
    }

    let bb;
    try {
      bb = Busboy({
        headers: req.headers,
        limits: {
          fileSize: MAX_FILE_SIZE,
          files: 1,
          parts: 6,
        },
      });
    } catch {
      const err = new Error('Malformed multipart request');
      err.statusCode = 400;
      reject(err);
      return;
    }

    const fields = {};
    let photoBuffer = null;
    let photoFilename = null;
    let oversized = false;
    let settled = false;

    const fail = (statusCode, message) => {
      if (settled) return;
      settled = true;
      const err = new Error(message);
      err.statusCode = statusCode;
      reject(err);
    };

    bb.on('field', (name, value) => {
      fields[name] = value;
    });

    bb.on('file', (name, stream, info) => {
      if (name !== 'photo') {
        stream.resume();
        return;
      }
      photoFilename = info && info.filename ? info.filename : '';
      const chunks = [];
      stream.on('data', (chunk) => {
        chunks.push(chunk);
      });
      stream.on('limit', () => {
        oversized = true;
        stream.resume();
      });
      stream.on('end', () => {
        if (!oversized) {
          photoBuffer = Buffer.concat(chunks);
        }
      });
    });

    bb.on('partsLimit', () => fail(400, 'Too many form parts'));
    bb.on('filesLimit', () => fail(400, 'Too many files'));
    bb.on('error', () => fail(400, 'Invalid multipart payload'));

    bb.on('finish', () => {
      if (settled) return;
      settled = true;
      if (oversized) {
        const err = new Error('Ukuran foto melebihi 10 MB.');
        err.statusCode = 413;
        reject(err);
        return;
      }
      resolve({ fields, photoBuffer, photoFilename });
    });

    req.on('error', () => fail(400, 'Request stream error'));
    req.pipe(bb);
  });
}

function parseScanId(segment) {
  if (!INT_RE.test(segment)) {
    return null;
  }
  const id = Number.parseInt(segment, 10);
  return Number.isSafeInteger(id) ? id : null;
}

/**
 * Start the local HTTP server bound to 127.0.0.1 on an ephemeral port.
 */
function startServer({ staticDir, db, inference }) {
  const resolvedStaticDir = path.resolve(staticDir);

  const server = http.createServer(async (req, res) => {
    try {
      const method = req.method || 'GET';
      const isGetOrHead = method === 'GET' || method === 'HEAD';

      if (!isGetOrHead && req.headers['x-alpukat'] !== '1') {
        sendEmpty(res, 403);
        return;
      }

      const urlObj = new URL(req.url || '/', 'http://127.0.0.1');
      const pathname = urlObj.pathname;

      if (isGetOrHead && pathname === '/') {
        sendFile(res, path.join(resolvedStaticDir, 'index.html'), method === 'HEAD');
        return;
      }

      if (isGetOrHead && pathname.startsWith('/static/')) {
        let relPath;
        try {
          relPath = decodeURIComponent(pathname.slice('/static/'.length));
        } catch {
          sendEmpty(res, 400);
          return;
        }
        const targetPath = path.resolve(resolvedStaticDir, relPath);
        if (
          targetPath !== resolvedStaticDir &&
          !targetPath.startsWith(resolvedStaticDir + path.sep)
        ) {
          sendEmpty(res, 404);
          return;
        }
        sendFile(res, targetPath, method === 'HEAD');
        return;
      }

      if (method === 'POST' && pathname === '/api/scans') {
        let upload;
        try {
          upload = await parseScanUpload(req);
        } catch (err) {
          if (err.statusCode === 413) {
            sendJson(res, 413, { error: err.message });
          } else {
            sendEmpty(res, err.statusCode || 400);
          }
          return;
        }

        const { fields, photoBuffer, photoFilename } = upload;
        const batchRaw = typeof fields.batch === 'string' ? fields.batch.trim() : '';
        const posRaw = typeof fields.position === 'string' ? fields.position.trim() : '';

        if (!UUID_RE.test(batchRaw) || !INT_RE.test(posRaw)) {
          sendEmpty(res, 400);
          return;
        }
        const position = Number.parseInt(posRaw, 10);
        if (!Number.isSafeInteger(position) || position < 0 || !photoBuffer) {
          sendEmpty(res, 400);
          return;
        }
        if (photoBuffer.length > MAX_FILE_SIZE) {
          sendJson(res, 413, { error: 'Ukuran foto melebihi 10 MB.' });
          return;
        }

        let result;
        try {
          result = await inference.analyze(photoBuffer);
        } catch (err) {
          if (err.statusCode === 422) {
            sendJson(res, 422, { error: err.message });
          } else {
            sendJson(res, 500, { error: 'Analisis foto gagal.' });
          }
          return;
        }

        const scan = db.insertScan(
          batchRaw.toLowerCase(),
          inference.getVersion(),
          position,
          photoFilename || 'photo.jpg',
          result.previewBuffer,
          result.scores
        );
        sendJson(res, 201, scan);
        return;
      }

      if (isGetOrHead && pathname === '/api/history') {
        const rawPage = urlObj.searchParams.get('page');
        const parsedPage = rawPage === null ? 0 : Number.parseInt(rawPage, 10);
        const page = Math.max(0, Number.isNaN(parsedPage) ? 0 : parsedPage);
        const history = db.getHistory(page);
        if (method === 'HEAD') {
          sendEmpty(res, 200);
        } else {
          sendJson(res, 200, history);
        }
        return;
      }

      const previewMatch = /^\/api\/scans\/([^/]+)\/preview$/.exec(pathname);
      if (isGetOrHead && previewMatch) {
        const sid = parseScanId(previewMatch[1]);
        if (sid === null) {
          sendEmpty(res, 404);
          return;
        }
        const preview = db.getPreview(sid);
        if (!preview) {
          sendEmpty(res, 404);
          return;
        }
        setSecurityHeaders(res);
        res.writeHead(200, {
          'Content-Type': 'image/jpeg',
          'Content-Length': preview.length,
        });
        res.end(method === 'HEAD' ? undefined : preview);
        return;
      }

      const scanMatch = /^\/api\/scans\/([^/]+)$/.exec(pathname);
      if (scanMatch) {
        const sid = parseScanId(scanMatch[1]);
        if (sid === null) {
          sendEmpty(res, 404);
          return;
        }

        if (method === 'PATCH') {
          let body;
          try {
            body = await readJsonBody(req);
          } catch {
            sendEmpty(res, 400);
            return;
          }

          const validLabels = inference.getLabels();
          const hasCorrection =
            body !== null &&
            typeof body === 'object' &&
            !Array.isArray(body) &&
            Object.prototype.hasOwnProperty.call(body, 'correction');

          if (
            !hasCorrection ||
            (body.correction !== null && !validLabels.includes(body.correction))
          ) {
            sendEmpty(res, 400);
            return;
          }

          const updated = db.setCorrection(sid, body.correction);
          if (!updated) {
            sendEmpty(res, 404);
            return;
          }
          sendJson(res, 200, updated);
          return;
        }

        if (method === 'DELETE') {
          const deleted = db.deleteScan(sid);
          sendEmpty(res, deleted ? 204 : 404);
          return;
        }
      }

      sendEmpty(res, 404);
    } catch {
      if (!res.headersSent) {
        sendEmpty(res, 500);
      } else {
        res.destroy();
      }
    }
  });

  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      server.removeListener('error', reject);
      const addr = server.address();
      const port = addr.port;
      resolve({
        server,
        port,
        url: `http://127.0.0.1:${port}`,
      });
    });
  });
}

module.exports = {
  startServer,
};
