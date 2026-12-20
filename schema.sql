PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS scan (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL,
    batch_created TEXT NOT NULL,
    model TEXT NOT NULL,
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
    UNIQUE(batch_id,position),
    CHECK(abs(matang+mentah+terlalu-1)<0.001)
);
CREATE INDEX IF NOT EXISTS scan_groups ON scan(batch_created DESC,batch_id DESC,model);

CREATE TABLE IF NOT EXISTS feedback (
    scan_id INTEGER PRIMARY KEY REFERENCES scan(id) ON DELETE CASCADE,
    correction TEXT NOT NULL CHECK(correction IN ('Matang','Mentah','TerlaluMatang')),
    updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
