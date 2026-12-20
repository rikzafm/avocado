# Avocado (Alpukat Scan)

A local web app that classifies Hass avocado ripeness from a photo as **mentah** (unripe), **matang** (ripe) or **terlalu matang** (overripe). It runs a TFLite model on your own machine with a Flask server, and keeps scan history in a local SQLite database.

## Requirements

- Windows with Python 3.12 (x64)
- A modern browser

## Run it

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
3. Select **Scan** and keep the tab open. Each finished photo is saved to history right away.
4. Review the predicted class, all three scores and the advice. You can correct a label or delete a result. History is paged ten batches at a time.

All users of an instance share one history, so keep it on localhost. The model always picks one of three classes, even for unrelated images. Scores are model outputs, not a certification of ripeness or food safety.

## Tests

    .\.venv\Scripts\python.exe tests\verify.py "path\to\avocado test images.zip"

This runs against an isolated temporary database and compares against the saved prediction CSVs. It is a regression check, not an independent accuracy evaluation.

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Flask app and API |
| `inference.py` | TFLite model loading and prediction |
| `database.py`, `schema.sql` | SQLite history storage |
| `launch.py`, `Start.cmd` | Launchers |
| `model/` | FP16 TFLite model and labels |
| `static/` | Front-end assets |
| `training/` | Training and retraining scripts |
| `tests/` | Verification scripts |
| `reference.html` | Original UI mockup |

See `DESIGN.md` for implementation, API and SQL decisions, and `RETRAINING_PLAN.md` for the retraining plan.

## Dataset

The `dataset/` folder is not tracked in git. To retrain, place the datasets (`roboflow_indonesia`, `xavier_dataset`) in `dataset/` yourself.

## License

MIT, see `LICENSE`.
