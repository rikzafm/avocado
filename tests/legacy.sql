CREATE TABLE IF NOT EXISTS batches (
    id TEXT PRIMARY KEY NOT NULL,
    created TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    model TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK(position >= 0),
    filename TEXT NOT NULL,
    created TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    preview BLOB NOT NULL,
    matang REAL NOT NULL CHECK(matang BETWEEN 0 AND 1),
    mentah REAL NOT NULL CHECK(mentah BETWEEN 0 AND 1),
    terlalu REAL NOT NULL CHECK(terlalu BETWEEN 0 AND 1),
    prediction TEXT GENERATED ALWAYS AS (
        CASE WHEN matang >= max(mentah,terlalu) THEN 'Matang'
             WHEN mentah >= terlalu THEN 'Mentah' ELSE 'TerlaluMatang' END
    ) STORED,
    correction TEXT CHECK(correction IN ('Matang','Mentah','TerlaluMatang')),
    UNIQUE(batch_id,position),
    CHECK(abs(matang+mentah+terlalu-1)<0.001)
);
CREATE INDEX IF NOT EXISTS recent_batches ON batches(created DESC,id DESC);
