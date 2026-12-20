# Implementation plan and architecture

## Delivery stages

| Stage | Implementation | Acceptance check |
| --- | --- | --- |
| 1. Inference | Bundle Indonesian FP16 weights and original class order. Reproduce three-view preprocessing. | Match all 90 previous predicted labels. |
| 2. Persistence | Initialize SQLite from schema.sql and expose scan, preview, correction, deletion and history endpoints. | Verify score constraints, duplicate requests, persistent feedback and automatic feedback deletion. |
| 3. Interface | Adapt the supplied Indonesian layout and theme. Replace demo classification with a queue, progress, individual result cards and grouped history. | Process two valid photos and one damaged photo together. Confirm both valid results remain available. |
| 4. Local release | Pin Python packages, serve static files and API together, provide Start.cmd and a repeatable regression test. | Check localhost and empty history after testing. |
| 5. Future deployment | Before network access, add HTTPS, authentication, ownership on every query, quotas, retention policy and backups. For background jobs persist item states and use a bounded worker queue. | Test isolation between accounts, recovery and camera permissions on target devices. |

Stages 1 through 4 are implemented for one local workstation. Stage 5 is future work.

## Components and request flow

    Browser (static/index.html, app.css, app.js)
        | same-origin HTTP, one photo at a time per tab
    Waitress on 127.0.0.1:8765 -> Flask (app.py)
        |-- Pillow -> MobileNetV3Large FP16 -> averaged scores (inference.py)
        |-- SQLite (history.sqlite3) -> result metadata + preview
        +-- JSON result -> individual result card

The existing HTML uses native JavaScript, so the app needs no frontend build or remote assets. Each selection gets a new random UUID at scan time. Each file receives its original zero-based position. Independent requests keep memory use bounded and let successful results survive a failed file. Repeating a batch UUID and position returns the existing scan. Selecting the same file in a new batch creates a new scan. Closing the tab stops unsent requests.

A single interpreter is loaded once. A lock serializes decoding and inference across threads. The server applies EXIF orientation and composites transparency on white. Full, 95% and 90% center crops are bilinearly resized to 224 by 224. Float32 RGB values stay in the range 0 to 255 because the model rescales internally. The arithmetic mean of three probability vectors determines the class. Outputs follow labels.txt order, Matang, Mentah, TerlaluMatang. Display order is independent. Below 60% the UI suggests another photo. This heuristic never changes the predicted class.

## HTTP contract

| Method | Path | Request and result |
| --- | --- | --- |
| POST | /api/scans | Multipart photo, batch UUID, position. Returns one saved result. Oversized files get 413 and unreadable images get 422. |
| GET | /api/history?page=0 | Newest batches first. Returns items and more. |
| GET | /api/scans/{id}/preview | JPEG preview, longest edge up to 640 px. |
| PATCH | /api/scans/{id} | JSON correction set to a label from labels.txt or null to clear. Returns updated result. |
| DELETE | /api/scans/{id} | Removes the scan and its feedback in one transaction. Returns 204. |

Writes require the X-Alpukat header set to 1. The server accepts localhost and 127.0.0.1 hostnames. These protections do not authenticate users.

## SQL design

    scan (1) ---------------------- feedback (0 or 1)
    id INTEGER PK                   scan_id INTEGER PK, FK to scan.id
    batch_id UUID                   correction TEXT
    batch_created UTC               updated_at UTC
    model TEXT
    position INTEGER
    filename TEXT, created UTC
    preview JPEG BLOB
    matang, mentah, terlalu REAL
    prediction generated
    UNIQUE(batch_id, position)

Each successful photo creates one scan row, including single-photo uploads. Rows in one selection share batch_id and batch_created. The first successful upload sets the batch time. History groups rows by these two fields and orders photos by position. Deleting the first photo preserves the group timestamp. Deleting the last removes the group from history automatically. Failed uploads appear only in the active UI.

The model field identifies the FP16 weights and crop settings. Probability constraints enforce the score range and sum. SQLite derives prediction from the largest probability in model label order. The UI computes confidence from the same scores.

The Label salah? Koreksi panel writes one optional feedback row per scan. Choosing Mentah, Matang or TerlaluMatang inserts or updates the correction and timestamp. Clearing a correction deletes the feedback row. Deleting a scan cascades to feedback. The API left joins feedback for history and returns a nullable correction. Feedback never modifies the prediction or trains the model.

schema.sql defines both tables and their indexes. database.py migrates the previous layout in one transaction, preserving IDs, batch times, filenames, previews, scores and corrections. Older corrections have unknown update times stored as NULL. Run tests/migration.py for a disposable migration test. Stop the server before copying history.sqlite3 for backup.
