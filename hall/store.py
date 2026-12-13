import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(os.environ.get("HALL_HOME", Path(__file__).resolve().parents[1])).resolve()
STATE, DATA, RUNS = (ROOT / p for p in (".state", "data", "runs"))
WEB = Path(__file__).resolve().parents[1] / "apps/web/dist"


def init():
    for path in (STATE, DATA, RUNS):
        path.mkdir(parents=True, exist_ok=True)
    with db() as c:
        c.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,kind TEXT,state TEXT,
          config TEXT,created REAL,updated REAL,error TEXT, result TEXT,priority INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,job TEXT,
          created REAL,kind TEXT,body TEXT);
        CREATE INDEX IF NOT EXISTS event_job ON events(job,seq);
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
        PRAGMA user_version=1;
        """)


@contextmanager
def db():
    con = sqlite3.connect(STATE / "lab.sqlite", timeout=15)
    con.row_factory = sqlite3.Row
    try:
        with con:
            yield con
    finally:
        con.close()


def replace_file(source, destination):
    # Short-lived shared readers on Windows can deny delete sharing at rename.
    for attempt in range(9):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 8:
                raise
            time.sleep(min(0.01 * 2**attempt, 0.25))


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_bytes(content)
        replace_file(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, value):
    atomic(
        path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode()
    )


def read(path):
    # Windows can briefly deny a new read handle while replacing an existing file.
    for attempt in range(9):
        try:
            return json.loads(path.read_bytes())
        except PermissionError:
            if attempt == 8:
                raise
            time.sleep(min(0.01 * 2**attempt, 0.25))


def digest(content):
    return hashlib.sha256(content).hexdigest()


def safe_id(identifier):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,80}", identifier):
        raise ValueError("Недопустимый идентификатор")
    return identifier


def submit(kind, config, priority=0):
    identifier = uuid.uuid4().hex[:16]
    now = time.time()
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        if (
            c.execute("SELECT COUNT(*) FROM jobs WHERE state='queued'").fetchone()[0]
            >= 64
        ):
            raise ValueError("Очередь заполнена (64 задачи)")
        c.execute(
            "INSERT INTO jobs VALUES(?,?,?,?,?,?,NULL,NULL,?)",
            (identifier, kind, "queued", json.dumps(config), now, now, priority),
        )
    return identifier


def emit(job, kind, body):
    with db() as c:
        c.execute(
            "INSERT INTO events(job,created,kind,body) VALUES(?,?,?,?)",
            (
                job,
                time.time(),
                kind,
                json.dumps(body, ensure_ascii=False, allow_nan=False),
            ),
        )


def jobs(offset=0, limit=200, state=None):
    with db() as c:
        rows = c.execute(
            "SELECT * FROM jobs WHERE (? IS NULL OR state=?) ORDER BY created DESC LIMIT ? OFFSET ?",
            (state, state, limit, offset),
        ).fetchall()
    return [
        dict(
            dict(row),
            config=json.loads(row["config"]),
            result=json.loads(row["result"] or "null"),
        )
        for row in rows
    ]
