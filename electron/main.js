'use strict';

const fs = require('fs');
const path = require('path');
const { app, BrowserWindow, dialog } = require('electron');

const db = require('./db');
const inference = require('./inference');
const { startServer } = require('./server');

let mainWindow = null;
let httpServer = null;
let serverUrl = null;

function resolveDbPath() {
  if (process.env.PORTABLE_EXECUTABLE_DIR) {
    try {
      const portableDataDir = path.join(process.env.PORTABLE_EXECUTABLE_DIR, 'alpukat-scan-data');
      fs.mkdirSync(portableDataDir, { recursive: true });
      fs.accessSync(portableDataDir, fs.constants.W_OK);
      return path.join(portableDataDir, 'history.sqlite3');
    } catch (_) {
      // Fall back to standard OS userData directory if portable folder is read-only.
    }
  }
  return path.join(app.getPath('userData'), 'history.sqlite3');
}

function resolveResources() {
  const base = app.isPackaged ? process.resourcesPath : path.join(__dirname, '..');
  return {
    staticDir: path.join(base, 'static'),
    modelPath: path.join(base, 'model', 'avocado_indonesia_v4.onnx'),
    labelsPath: path.join(base, 'model', 'labels.txt'),
    schemaPath: path.join(base, 'schema.sql'),
    dbPath: resolveDbPath(),
  };
}

function resolveIcon() {
  const devIcon = path.join(__dirname, 'build', 'icon.png');
  if (fs.existsSync(devIcon)) {
    return devIcon;
  }
  return undefined;
}

function createWindow() {
  const icon = resolveIcon();
  const options = {
    width: 1120,
    height: 820,
    minWidth: 640,
    minHeight: 560,
    title: 'Alpukat Scan',
    autoHideMenuBar: true,
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  };
  if (icon) {
    options.icon = icon;
  }

  mainWindow = new BrowserWindow(options);
  mainWindow.loadURL(serverUrl);
  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

async function bootstrap() {
  const { staticDir, modelPath, labelsPath, schemaPath, dbPath } = resolveResources();

  await db.init({ dbPath, schemaPath });
  await inference.init({ modelPath, labelsPath });

  const started = await startServer({ staticDir, db, inference });
  httpServer = started.server;
  serverUrl = started.url;

  createWindow();
}

app.whenReady().then(() => {
  bootstrap().catch((err) => {
    dialog.showErrorBox(
      'Alpukat Scan Gagal Dimulai',
      err && err.stack ? err.stack : String(err)
    );
    app.quit();
  });
});

app.on('activate', () => {
  if (BrowserWindow.getAllWindows().length === 0 && serverUrl) {
    createWindow();
  }
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app.on('before-quit', () => {
  if (httpServer) {
    httpServer.close();
    httpServer = null;
  }
  db.close();
});
