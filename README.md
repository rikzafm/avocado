# Avocado (Alpukat Scan)

A local application that classifies Hass avocado ripeness from a photo as **mentah** (unripe), **matang** (ripe), or **terlalu matang** (overripe). Available as an offline **Electron desktop app** (Windows & macOS, ONNX Runtime) or a local **Python/Flask web app** (TFLite), with scan history stored in a local SQLite database.

## Model

The deployed classifier is **V4 EfficientNetV2B2 (Track 2 Multi-Roboflow Soup)**, replacing the original V1 `MobileNetV3Large` model:

- **TFLite (Web App):** `model/avocado_indonesia_fp16.tflite` (V1 `MobileNetV3Large` backup kept at `model/avocado_indonesia_fp16_v1_backup.tflite`)
- **ONNX (Desktop App):** `model/avocado_indonesia_v4.onnx`

### Benchmark highlights (3-view TTA)

- **Official 90-image Roboflow Indonesia test set:** **87.78%** accuracy (79/90, Macro F1 **89.47%**, up from 85.56% in V1)
- **External holdouts:** **96.97%** (32/33) on *Alpukat 4 Class* and **100.00%** (14/14) on *Avocado Freshness*
- **`Matang` recall:** **+10.4%** improvement (**82.8%** vs **72.4%** in V1)

See [`training/v4/REPORT.md`](training/v4/REPORT.md) for the full training methodology, cross-validation results, and per-dataset benchmarks.

## Desktop App (Electron)

Prebuilt installers for **Windows (`.exe`)** and **macOS (`.dmg` / `.zip`)** are available on **GitHub Releases**. No Python installation is required — the desktop app runs completely offline using ONNX Runtime (`model/avocado_indonesia_v4.onnx`) and stores scan history in a local SQLite database.

> **macOS first launch:** Releases built without an Apple Developer ID certificate are ad-hoc signed, so macOS Gatekeeper may show *"Alpukat Scan.app is damaged and can't be opened"* when downloaded via a browser. Move **Alpukat Scan.app** to **Applications** and run once in Terminal:
>
> ```bash
> xattr -cr "/Applications/Alpukat Scan.app"
> codesign --force --deep --sign - "/Applications/Alpukat Scan.app"
> ```

### Run or build locally

Requires Node.js (v22 recommended, matching CI). From the `electron/` directory:

```bash
cd electron
npm install
npm start
```

To build distributable installers locally:

```bash
npm run build:win   # Windows installer (.exe)
npm run build:mac   # macOS disk image (.dmg)
```

To build on macOS and upload the `.dmg` and `.zip` to a GitHub Release manually:

```bash
git pull origin main
cd electron
npm install
CSC_IDENTITY_AUTO_DISCOVERY=false npm run build:mac
gh release upload v1.0.0 dist/Alpukat-Scan-1.0.0-arm64.dmg dist/Alpukat-Scan-1.0.0-arm64.zip --clobber
```

## Web App (Python / Flask)

### Requirements

- Windows with Python 3.12 (x64)
- A modern browser

### Quick start

Double-click `Start.cmd`. On first run it creates `.venv` and installs `requirements.txt`. It then starts the server and opens <http://127.0.0.1:8765/>. If the server is already running, it just opens the page.

### Manual

From the project folder in PowerShell:

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe launch.py

`launch.py` starts the server on `127.0.0.1:8765` and opens the browser. Press Ctrl+C to stop. To run the Flask app directly instead, use `.\.venv\Scripts\python.exe app.py`.

If port 8765 is busy, find the process with:

    Get-NetTCPConnection -LocalPort 8765 -State Listen

## Using the app

1. Pick photos from the gallery, drag them onto the drop zone, or use the camera button.
2. Use one centered Hass avocado per photo. JPEG, PNG and WebP are supported, up to 10 MiB and 25 megapixels each.
3. Select **Scan** and keep the app or tab open. Each finished photo is saved to history right away.
4. Review the predicted class, all three scores and the advice. You can correct a label or delete a result. History is paged ten batches at a time.

All users of an instance share one history, so keep the web app on localhost. The model always picks one of three classes, even for unrelated images. Scores are model outputs, not a certification of ripeness or food safety.

## Tests

    .\.venv\Scripts\python.exe tests\verify.py "path\to\avocado test images.zip"

This runs against an isolated temporary database and compares against the saved prediction CSVs. It is a regression check, not an independent accuracy evaluation.

## Project layout

| Path | Purpose |
| --- | --- |
| `electron/` | Offline Electron desktop app (ONNX Runtime + SQLite) |
| `.github/workflows/release.yml` | GitHub Actions workflow to build Windows/macOS installers and publish releases |
| `app.py` | Flask app and API |
| `inference.py` | TFLite model loading and prediction |
| `database.py`, `schema.sql` | SQLite history storage |
| `launch.py`, `Start.cmd` | Web app launchers |
| `model/` | V4 FP16 TFLite model, V1 backup, V4 ONNX export, and labels |
| `static/` | Front-end assets |
| `training/` | Training, evaluation, and V4 retraining scripts & reports |
| `tests/` | Verification scripts |
| `reference.html` | Original UI mockup |

See `DESIGN.md` for implementation, API and SQL decisions, and `RETRAINING_PLAN.md` for the retraining plan.

## Dataset

The `dataset/` folder is not tracked in git. To retrain, place the datasets (`roboflow_indonesia`, `xavier_dataset`) in `dataset/` yourself.

## License

MIT, see `LICENSE`.
