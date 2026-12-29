CREATE TABLE IF NOT EXISTS models (
    sha TEXT PRIMARY KEY NOT NULL CHECK(length(sha)=64),
    bytes INTEGER NOT NULL CHECK(bytes>0)
) STRICT;
CREATE TABLE IF NOT EXISTS sources (
    sha TEXT NOT NULL REFERENCES models(sha),
    path TEXT NOT NULL,
    details TEXT NOT NULL,
    UNIQUE(sha,path,details)
) STRICT;
CREATE TABLE IF NOT EXISTS names (
    name TEXT PRIMARY KEY NOT NULL,
    sha TEXT NOT NULL REFERENCES models(sha)
) STRICT;
CREATE TABLE IF NOT EXISTS runs (
    folder TEXT PRIMARY KEY NOT NULL,
    run_id TEXT,
    kind TEXT NOT NULL,
    manifest TEXT NOT NULL,
    finish TEXT
) STRICT;
CREATE TABLE IF NOT EXISTS attempts (
    folder TEXT NOT NULL REFERENCES runs(folder),
    attempt INTEGER NOT NULL,
    flight TEXT,
    details TEXT NOT NULL,
    PRIMARY KEY(folder,attempt)
) STRICT;
CREATE TABLE IF NOT EXISTS games (
    folder TEXT NOT NULL REFERENCES runs(folder),
    number INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    details TEXT NOT NULL,
    PRIMARY KEY(folder,number)
) STRICT;
CREATE TABLE IF NOT EXISTS checkpoints (
    sha TEXT NOT NULL REFERENCES models(sha),
    run_id TEXT NOT NULL,
    round INTEGER NOT NULL,
    PRIMARY KEY(sha,run_id,round)
) STRICT;
CREATE TABLE IF NOT EXISTS parents (
    sha TEXT NOT NULL REFERENCES models(sha),
    position INTEGER NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY(sha,source,position)
) STRICT;
