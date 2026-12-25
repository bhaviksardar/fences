"""
Decisions and spans go to the server from one background thread, in order, so
log_decision() and recorded calls never block the agent on a network round trip.
Consecutive spans of a run go in one request.

With a spool (init(spool="path")), each item is written to that file first and
removed once the server answers; a network error, 409, 429 or 5xx keeps it to send
again, after a restart too. At least once: decision_id and span_id make a resend
stored once. What's written is what would be sent (after redact and capture).
"""
import json
import logging
import os
import queue
import sqlite3
import threading
import time
from typing import Optional

log = logging.getLogger("agentfences")

SPAN_BATCH = 50
LABELS = ("fences.feedback", "fences.outcome")  # one-shot judgments of a run, sent once: retried until delivered
LABEL_TRIES = 7  # about a minute of backoff (1, 2, 4 … 32 s), past the breaker's 30 s
LABEL_RETRY_S = 90.0  # however long the server's Retry-After asks for, the outbox isn't held longer
MAX_QUEUED = 10_000  # a slow server can't make a runaway agent eat memory; extra items are dropped
SPOOL_MAX_BYTES = 64 << 20  # the spool's cap by default: past it, the oldest go
SPOOL_RETRY_MAX_S = 60.0

# Items: ("decision", client, payload) or ("span", client, run_id, span)
_queue: "queue.Queue" = queue.Queue(MAX_QUEUED)
_worker: Optional[threading.Thread] = None
_worker_lock = threading.Lock()
spans_supported = True  # off once a server says it has no spans endpoint
_spool: Optional["Spool"] = None


class Spool:
    """The file items wait in until the server has them: one table, oldest first, capped by bytes."""

    def __init__(self, path: str, max_bytes: int):
        os.close(os.open(path, os.O_CREAT | os.O_RDONLY, 0o600))  # the owner's only, before SQLite opens it
        os.chmod(path, 0o600)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, "
                        "run_id TEXT NOT NULL, data TEXT NOT NULL)")
        self.lock, self.max_bytes, self.dropped = threading.Lock(), max_bytes, 0
        self.bytes = self.db.execute("SELECT COALESCE(SUM(LENGTH(data)), 0) FROM items").fetchone()[0]
        self.ready = threading.Event()
        if self.bytes:
            self.ready.set()

    def add(self, kind: str, run_id: str, payload: dict):
        data = json.dumps(payload, default=str)
        with self.lock:
            self.db.execute("INSERT INTO items (kind, run_id, data) VALUES (?, ?, ?)", (kind, run_id, data))
            self.bytes += len(data)
            while self.bytes > self.max_bytes:  # ponytail: one oldest at a time; fine for items of a few KB
                row = self.db.execute("SELECT id, LENGTH(data) FROM items ORDER BY id LIMIT 1").fetchone()
                if row is None:
                    break
                self.db.execute("DELETE FROM items WHERE id = ?", (row[0],))
                self.bytes -= row[1]
                self.dropped += 1
                log.debug("agentfences: spool full, dropped the oldest item")
        self.ready.set()

    def oldest(self, n: int) -> list:
        with self.lock:
            return self.db.execute("SELECT id, kind, run_id, data FROM items ORDER BY id LIMIT ?", (n,)).fetchall()

    def remove(self, ids: list):
        with self.lock:
            q = ",".join("?" * len(ids))
            self.bytes -= self.db.execute(f"SELECT COALESCE(SUM(LENGTH(data)), 0) FROM items WHERE id IN ({q})", ids).fetchone()[0]
            self.db.execute(f"DELETE FROM items WHERE id IN ({q})", ids)

    def empty(self) -> bool:
        with self.lock:
            return self.db.execute("SELECT 1 FROM items LIMIT 1").fetchone() is None


_spool_client = None  # the client the spool's items go out with (after a restart, the one init made)
_spool_worker: Optional[threading.Thread] = None


def configure_spool(path: Optional[str], max_bytes: int = SPOOL_MAX_BYTES, client=None):
    """init(spool=...): items wait on disk until the server has them. None: in memory, as before."""
    global _spool, _spool_client, _spool_worker
    _spool_client = client
    if path is None:
        _spool = None
        return
    if _spool is None or getattr(_spool, "path", None) != path:
        _spool = Spool(path, max_bytes)
        _spool.path = path
    _spool.max_bytes = max_bytes
    with _worker_lock:
        if _spool_worker is None or not _spool_worker.is_alive():
            _spool_worker = threading.Thread(target=_spool_work, name="agentfences-spool", daemon=True)
            _spool_worker.start()
    if not _spool.empty():
        _spool.ready.set()  # what an earlier process left: sent now


def put_decision(client, payload: dict):
    if _spool is not None:
        _spool_set_client(client)
        _spool.add("decision", payload["run_id"], payload)
        return
    _put(("decision", client, payload))


def put_span(client, run_id: str, span: dict):
    if _spool is not None:
        _spool_set_client(client)
        _spool.add("span", run_id, span)
        return
    _put(("span", client, run_id, span))


def _spool_set_client(client):
    global _spool_client
    if client is not None:
        _spool_client = client


def _put(item):
    _start()
    try:
        _queue.put_nowait(item)
    except queue.Full:
        log.debug("agentfences: outbox full, dropped a %s", item[0])


def wait(deadline: float):
    """Block until everything queued has been sent, or time.time() passes deadline. With a spool, what's left stays in
    the file for next time."""
    while _queue.unfinished_tasks and time.time() < deadline:
        time.sleep(0.02)
    while _spool is not None and not _spool.empty() and time.time() < deadline:
        time.sleep(0.02)


def _spool_keep(resp) -> bool:
    """Worth sending again: no answer, rate limited, a conflict or a server error. A refusal (an unknown run) isn't."""
    return isinstance(resp, dict) and (_retryable(resp) or resp.get("status") == 409 or "conflict" in resp)


def _spool_work():
    global spans_supported
    failures = 0
    while True:
        spool = _spool
        if spool is None:
            return
        spool.ready.wait(1.0)
        rows = spool.oldest(SPAN_BATCH)
        if not rows:
            spool.ready.clear()
            continue
        client = _spool_client
        if client is None:
            time.sleep(0.5)
            continue
        first, run_id = rows[0][1], rows[0][2]
        batch = [rows[0]] if first == "decision" else [r for r in _consecutive(rows, run_id)]
        try:
            if first == "decision":
                p = json.loads(batch[0][3])
                resp = client.log_decision(**p)
            elif not spans_supported:
                resp = {"ok": True}
            else:
                resp = client.log_spans(run_id, [json.loads(r[3]) for r in batch])
                if isinstance(resp, dict) and resp.get("unsupported"):
                    spans_supported = False
        except Exception as e:  # delivery must never break the agent; kept for next time
            resp = {"network_error": str(e)}
        if _spool_keep(resp):
            failures += 1
            time.sleep(min(2 ** (failures - 1), SPOOL_RETRY_MAX_S))
            continue
        failures = 0
        spool.remove([r[0] for r in batch])


def _consecutive(rows: list, run_id: str) -> list:
    out = []
    for r in rows:
        if r[1] != "span" or r[2] != run_id:
            break
        out.append(r)
    return out


def _send(item, more: list):
    global spans_supported
    if item[0] == "decision":
        item[1].log_decision(**item[2])
        return
    _, client, run_id, span = item
    batch = [span]
    while more and more[0][0] == "span" and more[0][2] == run_id and len(batch) < SPAN_BATCH:
        batch.append(more.pop(0)[3])
    if not spans_supported:
        return
    resp = client.log_spans(run_id, batch)
    labels = any(s.get("name") in LABELS for s in batch)
    give_up = time.monotonic() + LABEL_RETRY_S
    for wait in (2 ** n for n in range(LABEL_TRIES - 1)):
        if not (labels and _retryable(resp)) or time.monotonic() >= give_up:
            break
        after = _retry_after(resp)
        time.sleep(min(wait if after is None else after, max(give_up - time.monotonic(), 0)))  # ponytail: holds the outbox meanwhile; the server is pushing back anyway
        resp = client.log_spans(run_id, batch)
    if labels and _retryable(resp):
        log.warning("agentfences: couldn't deliver feedback or outcome labels for run %s; they're lost", run_id)
    if resp.get("unsupported"):
        spans_supported = False
        log.warning("agentfences: this Fences server doesn't accept tool and model call events yet; "
                    "they're kept on the run locally but not sent")


def _retryable(resp: dict) -> bool:
    """No answer, rate limited or a server error: worth another try. Not a 4xx like an unknown run."""
    return "network_error" in resp or resp.get("status") == 429 or (resp.get("status") or 0) >= 500


def _retry_after(resp: dict) -> Optional[float]:
    try:
        return min(max(float(resp.get("retry_after")), 0.0), 60.0)
    except (TypeError, ValueError):  # absent, or an HTTP date: back off on our own
        return None


def _work():
    pending: list = []
    while True:
        if not pending:
            pending.append(_queue.get())
        while True:  # take everything queued so far, so a burst of spans goes out together
            try:
                pending.append(_queue.get_nowait())
            except queue.Empty:
                break
        item = pending.pop(0)
        before = len(pending)
        try:
            _send(item, pending)
        except Exception:  # delivery must never break the agent
            pass
        finally:
            for _ in range(1 + before - len(pending)):  # this item plus any batched with it
                _queue.task_done()


def _start():
    global _worker
    with _worker_lock:  # one worker, or items could go out of order
        if _worker is None:
            _worker = threading.Thread(target=_work, name="agentfences-outbox", daemon=True)
            _worker.start()
