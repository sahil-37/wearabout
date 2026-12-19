"""Operational store (SQLite): requests, query crops, feedback, jobs, events.

The API writes requests/feedback; the worker reads them to decide when to
retrain and writes job progress; the dashboard reads everything. SQLite in WAL
mode is enough for one API process and one worker sharing a volume.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY, ts REAL, endpoint TEXT, model_version TEXT, catalog TEXT,
    status TEXT, error TEXT, latency_ms REAL, stage_ms TEXT, n_queries INTEGER,
    categories TEXT, top1 REAL
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts);
CREATE TABLE IF NOT EXISTS queries (
    request_id TEXT, det_idx INTEGER, category TEXT, confidence REAL, source TEXT,
    crop_path TEXT, top1 REAL, result_ids TEXT, PRIMARY KEY (request_id, det_idx)
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, request_id TEXT, det_idx INTEGER,
    item_id TEXT, label INTEGER, model_version TEXT, category TEXT,
    UNIQUE (request_id, det_idx, item_id)
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL, started REAL, finished REAL,
    kind TEXT, trigger TEXT, reason TEXT, status TEXT, progress REAL DEFAULT 0,
    stage TEXT DEFAULT '', log TEXT DEFAULT '', version TEXT, run_id TEXT,
    metrics TEXT, champion_metrics TEXT, decision TEXT, gate TEXT, feedback_max_id INTEGER
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, kind TEXT, detail TEXT
);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT, ts REAL);
"""

JSON_COLS = {"stage_ms", "categories", "result_ids", "metrics", "champion_metrics", "gate", "detail", "value"}
ACTIVE = ("queued", "running")


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    for k in JSON_COLS & d.keys():
        if isinstance(d[k], str):
            try:
                d[k] = json.loads(d[k])
            except json.JSONDecodeError:
                pass
    return d


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self.conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock, self.conn() as c:
            return c.execute(sql, args)

    def query(self, sql: str, args: tuple = ()) -> list[dict]:
        with self.conn() as c:
            return [_row(r) for r in c.execute(sql, args).fetchall()]

    # ---- serving ----------------------------------------------------------
    def log_request(self, **r) -> None:
        r.setdefault("ts", time.time())
        for k in ("stage_ms", "categories"):
            if k in r:
                r[k] = json.dumps(r[k])
        cols = ", ".join(r)
        self._exec(f"INSERT INTO requests ({cols}) VALUES ({', '.join('?' * len(r))})", tuple(r.values()))

    def log_query(self, request_id: str, det_idx: int, category: str, confidence: float, source: str,
                  crop_path: str, top1: float, result_ids: list[str]) -> None:
        self._exec("INSERT OR REPLACE INTO queries VALUES (?,?,?,?,?,?,?,?)",
                   (request_id, det_idx, category, confidence, source, crop_path, top1, json.dumps(result_ids)))

    def get_query(self, request_id: str, det_idx: int) -> dict | None:
        rows = self.query("SELECT * FROM queries WHERE request_id=? AND det_idx=?", (request_id, det_idx))
        return rows[0] if rows else None

    def add_feedback(self, request_id: str, det_idx: int, item_id: str, label: int,
                     model_version: str | None, category: str | None) -> int:
        cur = self._exec(
            "INSERT INTO feedback (ts, request_id, det_idx, item_id, label, model_version, category) "
            "VALUES (?,?,?,?,?,?,?) ON CONFLICT(request_id, det_idx, item_id) "
            "DO UPDATE SET label=excluded.label, ts=excluded.ts",
            (time.time(), request_id, det_idx, item_id, label, model_version, category))
        return cur.lastrowid

    def feedback_since(self, after_id: int = 0) -> list[dict]:
        return self.query(
            "SELECT f.*, q.crop_path FROM feedback f JOIN queries q "
            "ON q.request_id=f.request_id AND q.det_idx=f.det_idx WHERE f.id > ? ORDER BY f.id", (after_id,))

    def max_feedback_id(self) -> int:
        return self.query("SELECT COALESCE(MAX(id), 0) AS m FROM feedback")[0]["m"]

    def prune_query_crops(self, max_age_hours: float) -> int:
        """Delete saved query photos that never received feedback.

        Crops are only needed as training pairs for rated results, so a
        request without feedback older than ``max_age_hours`` loses its photos
        (its log row and metrics stay).
        """
        import shutil

        cutoff = time.time() - max_age_hours * 3600
        rows = self.query(
            "SELECT DISTINCT q.request_id, q.crop_path FROM queries q JOIN requests r ON r.id = q.request_id "
            "WHERE r.ts < ? AND q.crop_path != '' AND NOT EXISTS "
            "(SELECT 1 FROM feedback f WHERE f.request_id = q.request_id)", (cutoff,))
        dirs = {Path(r["crop_path"]).parent for r in rows}
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)
        ids = sorted({r["request_id"] for r in rows})
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            self._exec(f"UPDATE queries SET crop_path='' WHERE request_id IN ({','.join('?' * len(chunk))})",
                       tuple(chunk))
        return len(dirs)

    # ---- jobs -------------------------------------------------------------
    def enqueue(self, kind: str, trigger: str, reason: str) -> int:
        cur = self._exec("INSERT INTO jobs (created, kind, trigger, reason, status) VALUES (?,?,?,?, 'queued')",
                         (time.time(), kind, trigger, reason))
        self.event("trigger", {"job_id": cur.lastrowid, "kind": kind, "trigger": trigger, "reason": reason})
        return cur.lastrowid

    def active_job(self) -> dict | None:
        rows = self.query("SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY id LIMIT 1")
        return rows[0] if rows else None

    def claim_job(self) -> dict | None:
        with self._lock, self.conn() as c:
            r = c.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY id LIMIT 1").fetchone()
            if not r:
                return None
            c.execute("UPDATE jobs SET status='running', started=? WHERE id=?", (time.time(), r["id"]))
        return self.job(r["id"])

    def job(self, job_id: int) -> dict | None:
        rows = self.query("SELECT * FROM jobs WHERE id=?", (job_id,))
        return rows[0] if rows else None

    def jobs(self, limit: int = 50) -> list[dict]:
        return self.query("SELECT id, created, started, finished, kind, trigger, reason, status, progress, stage, "
                          "version, metrics, champion_metrics, decision, gate FROM jobs ORDER BY id DESC LIMIT ?",
                          (limit,))

    def update_job(self, job_id: int, **fields) -> None:
        for k in JSON_COLS & fields.keys():
            fields[k] = json.dumps(fields[k])
        sets = ", ".join(f"{k}=?" for k in fields)
        self._exec(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), job_id))

    def append_log(self, job_id: int, line: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self._exec("UPDATE jobs SET log = log || ? WHERE id=?", (f"[{stamp}] {line}\n", job_id))

    def last_finished(self, kinds: tuple[str, ...] = ("train",), statuses: tuple[str, ...] = ("succeeded",)) -> dict | None:
        q = (f"SELECT * FROM jobs WHERE kind IN ({','.join('?' * len(kinds))}) "
             f"AND status IN ({','.join('?' * len(statuses))}) ORDER BY finished DESC LIMIT 1")
        rows = self.query(q, (*kinds, *statuses))
        return rows[0] if rows else None

    def fail_stale_jobs(self) -> int:
        cur = self._exec("UPDATE jobs SET status='failed', finished=?, decision='worker restarted mid-job' "
                         "WHERE status='running'", (time.time(),))
        return cur.rowcount

    # ---- misc -------------------------------------------------------------
    def event(self, kind: str, detail: dict) -> None:
        self._exec("INSERT INTO events (ts, kind, detail) VALUES (?,?,?)", (time.time(), kind, json.dumps(detail)))

    def events(self, limit: int = 50) -> list[dict]:
        return self.query("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))

    def set_kv(self, key: str, value) -> None:
        self._exec("INSERT OR REPLACE INTO kv VALUES (?,?,?)", (key, json.dumps(value), time.time()))

    def get_kv(self, key: str, default=None):
        rows = self.query("SELECT value, ts FROM kv WHERE key=?", (key,))
        return (rows[0]["value"], rows[0]["ts"]) if rows else (default, None)
