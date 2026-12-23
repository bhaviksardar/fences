"""Handoffs between agents (PROTOCOL.md, POST /api/runs/start: Handoffs).

The agent handing work on adds handoff_headers() to its outgoing call; the one receiving it starts its run inside
handed_off(request.headers), or with @governed(parent=...), so its run names the run that sent the work and the trace
it carries. What a run says about its parent is shown by Fences, never trusted: anything that can call the receiver can
set these headers. Nothing is allowed or refused because of them.
"""
import contextlib
import os
import re
from typing import Any, Mapping, Union

from . import events
from .run import get_active_run

PARENT_KEY, TRACE_KEY = "fences.parent_run_id", "fences.trace_id"  # reserved context keys
PARENT_HEADER = "X-Fences-Parent-Run"
_TRACEPARENT = re.compile(r"^00-([0-9a-f]{32})-[0-9a-f]{16}-[0-9a-f]{2}$")


def handoff_headers() -> dict:
    """Headers for a call that hands work to another governed agent: the W3C traceparent (this run's trace, started
    here if it has none) and this run's id. Outside a governed run, none."""
    run = get_active_run()
    if run is None:
        return {}
    if not run.trace_id:
        run.trace_id = run.context.get(TRACE_KEY) or os.urandom(16).hex()
    return {"traceparent": f"00-{run.trace_id}-{os.urandom(8).hex()}-01", PARENT_HEADER: run.run_id}


def parent_context(source: Union[None, str, Mapping[str, Any]]) -> dict:
    """The reserved context keys from where the work came from: an incoming call's headers (any mapping, any case),
    or a parent run's id. Anything unrecognised is left out."""
    if not source:
        return {}
    if isinstance(source, str):
        return {PARENT_KEY: source[:128]}
    headers = {str(k).lower(): v for k, v in source.items()}
    out = {}
    parent = headers.get(PARENT_HEADER.lower())
    if isinstance(parent, str) and parent.strip():
        out[PARENT_KEY] = parent.strip()[:128]
    m = _TRACEPARENT.match(str(headers.get("traceparent") or "").strip())
    if m and m.group(1) != "0" * 32:
        out[TRACE_KEY] = m.group(1)
    return out


@contextlib.contextmanager
def handed_off(source: Union[None, str, Mapping[str, Any]]):
    """Runs started inside name the run that handed them this work:

        @app.post("/summarize")
        async def summarize(request: Request):
            with agentfences.handed_off(request.headers):
                return await summarizer(await request.json())
    """
    with events.context(**parent_context(source)):
        yield


def start_with(parent, start, args, kwargs):
    """@governed(parent=...): start the run with its parent, from the call's own arguments."""
    if parent is None:
        return start()
    with handed_off(parent(*args, **kwargs) if callable(parent) else parent):
        return start()

