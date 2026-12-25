"""
The disk spool (init(spool=...)): decisions and spans wait in a file the owner alone can read until the server has
them. A network error, 409, 429 or 5xx keeps them to send again, after a crash too, each with its own id so a resend
is stored once; a refusal drops them, as without a spool. Capped by size, oldest first. What's on disk is what would be
sent: after capture and redact. No network: the server is a stand-in.

    pip install ./sdk && python tests/test_spool.py
"""
import os
import sqlite3
import subprocess
import sys
import tempfile
import time

import agentfences
from agentfences import outbox
from test_local import RecordingClient, wait_for  # also blocks the network

D = tempfile.mkdtemp()


class Flaky(RecordingClient):
    """A server that's down until told otherwise, then answers as it's told."""
    def __init__(self):
        super().__init__()
        self.down, self.status, self.decisions, self.span_ids = True, None, [], []

    def answer(self):
        if self.down:
            return {"network_error": "connection refused"}
        if self.status:
            return {"ok": False, "status": self.status}
        return {"ok": True}

    def log_decision(self, run_id, iteration, reasoning, action, decision_id=None, at=None):
        out = self.answer()
        if out.get("ok"):
            self.decisions.append({"run_id": run_id, "reasoning": reasoning, "decision_id": decision_id, "at": at})
        return out

    def log_spans(self, run_id, spans):
        out = self.answer()
        if out.get("ok"):
            self.span_ids += [s.get("span_id") for s in spans]
        return out


def rows(path):
    with sqlite3.connect(path) as db:
        return db.execute("SELECT kind, data FROM items").fetchall()


def spooled(path, client, **kw):
    """Cloud mode with this spool, its sends going to the stand-in."""
    agentfences.init(api_key="fc_test", endpoint="https://fences.invalid", spool=path, **kw)
    agentfences.core._client = agentfences.control._client = client
    outbox._spool_client = client
    outbox.SPOOL_RETRY_MAX_S = 0.05


def check_crash_and_resend():
    # A process records, can't reach the server, and is killed: everything is in the file
    path = os.path.join(D, "crash.spool")
    child = f"""
import os, agentfences
agentfences.init(api_key="fc_test", endpoint="http://127.0.0.1:9", allow_http=True, spool={path!r})
agentfences.core.GovClient.start_run = lambda *a, **k: {{"ok": True}}
@agentfences.tool
def search(q):
    return q
@agentfences.governed(budget_usd=1)
def run():
    for i in range(3):
        agentfences.log_decision(f"step {{i}}", action="go")
        search("cats")
run()
os._exit(9)
"""
    subprocess.run([sys.executable, "-c", child], check=False, timeout=60,
                   env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    left = rows(path)
    assert [k for k, _ in left].count("decision") == 3 and [k for k, _ in left].count("span") == 3, left
    assert os.stat(path).st_mode & 0o777 == 0o600, oct(os.stat(path).st_mode)
    # The next process sends them, once the server is back; a failed try keeps them
    server = Flaky()
    spooled(path, server)
    time.sleep(0.3)
    assert len(rows(path)) == 6 and server.decisions == [], "down: kept"
    server.down = False
    wait_for(lambda: not rows(path), 10)
    assert [d["reasoning"] for d in server.decisions] == ["step 0", "step 1", "step 2"]
    assert all(len(d["decision_id"]) == 32 and d["at"] for d in server.decisions) and len(set(server.span_ids)) == 3
    agentfences.flush()


def check_errors_and_refusals():
    path = os.path.join(D, "codes.spool")
    server = Flaky()
    server.down = False
    spooled(path, server)

    @agentfences.governed(budget_usd=1)
    def one(text):
        agentfences.log_decision(text, action="x")

    for status, kept in ((503, True), (429, True), (409, True), (404, False), (422, False)):
        server.status = status
        one(f"at {status}")
        time.sleep(0.25)
        assert bool(rows(path)) == kept, (status, rows(path))
        server.status = None
        wait_for(lambda: not rows(path), 5)
    sent = [d["reasoning"] for d in server.decisions]
    assert sent == ["at 503", "at 429", "at 409"], sent
    agentfences.flush()


def check_cap_and_redaction():
    path = os.path.join(D, "cap.spool")
    server = Flaky()  # down throughout
    spooled(path, server, spool_max_bytes=2_000, redact=lambda e: {**e, "reasoning": "[redacted]"} if e.get("type") == "decision" else e)

    @agentfences.governed(budget_usd=1)
    def many():
        for i in range(40):
            agentfences.log_decision(f"secret-{i:02d} " + "x" * 80, action="go")

    many()
    time.sleep(0.2)
    data = rows(path)
    assert data and sum(len(d) for _, d in data) <= 2_000 and len(data) < 40, len(data)
    assert outbox._spool.dropped == 40 - len(data)
    raw = open(path, "rb").read()
    assert b"secret-" not in raw and b"[redacted]" in raw, "what's on disk is what would be sent"
    outbox.configure_spool(None)


def check_late_times_kept():
    # Two days offline: each decision keeps when it was made, for the server to store at that time
    path = os.path.join(D, "late.spool")
    server = Flaky()
    spooled(path, server)
    made = time.time()

    @agentfences.governed(budget_usd=1)
    def one():
        agentfences.log_decision("while offline", action="go")

    one()
    time.sleep(0.2)
    server.down = False
    wait_for(lambda: server.decisions, 5)
    assert abs(server.decisions[0]["at"] - made) < 5
    agentfences.flush()


def check_no_spool_as_before():
    agentfences.init(api_key="fc_test", endpoint="https://fences.invalid")
    assert outbox._spool is None
    try:
        agentfences.init(api_key="fc_test", endpoint="https://fences.invalid", spool="")
        raise AssertionError("an empty path is refused")
    except ValueError:
        pass


if __name__ == "__main__":
    for check in (check_crash_and_resend, check_errors_and_refusals, check_cap_and_redaction, check_late_times_kept, check_no_spool_as_before):
        check()
        print("ok", check.__name__)
    print("all spool checks passed")
