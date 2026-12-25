"""
init(), @governed and checkpoint(): starting and ending runs, checking every step against
its limits (the server decides in cloud mode, the same rules apply here otherwise), and
recording decisions and spans.
"""
import asyncio
import atexit
import functools
import inspect
import logging
import math
import threading
import secrets
import time
import uuid
from typing import Callable, Optional

from . import control, events, handoff, outbox
from . import export as _export
from .client import GovClient
from .exceptions import AgentQuarantined, FencesStop
from .pricing import cost_of, set_custom_prices
from .results import CheckpointResult, breach_result
from .run import RunState, get_active_run, reserve_lock, _set_active_run, _reset_active_run

log = logging.getLogger("agentfences")

_client: Optional[GovClient] = None
_local_only: bool = False
_fail_closed: bool = False
_on_breach: Optional[str] = None
_tags: dict = {}  # init(tags=...)


def _check_on_breach(value: Optional[str]) -> Optional[str]:
    if value not in (None, "hold"):
        raise ValueError(f'on_breach must be None or "hold", not {value!r}')
    return value


def init(
    api_key: Optional[str] = None,
    endpoint: str = "http://localhost:8000",
    local_only: bool = False,
    fail_closed: bool = False,
    prices: Optional[dict] = None,
    environment: Optional[str] = None,
    release: Optional[str] = None,
    redact: Optional[Callable[[dict], Optional[dict]]] = None,
    instrument: bool = False,
    heartbeat_s: float = 15.0,
    pause_timeout_s: float = 3600.0,
    stop_grace_s: Optional[float] = 30.0,
    on_stop: Optional[Callable[[dict], None]] = None,
    on_quarantine: Optional[Callable[[dict], None]] = None,
    on_breach: Optional[str] = None,
    tool_arguments: str = "names",
    allow_http: bool = False,
    capture: str = "full",
    tags: Optional[dict] = None,
    export: Optional[str] = None,
    mask: Optional[list] = None,
    spool: Optional[str] = None,
    spool_max_bytes: int = 64 << 20,
):
    """
    Initialize Fences. Call once at startup before using @governed.

    Local mode — no backend required:
        agentfences.init(local_only=True)

    Cloud mode — connects to a Fences backend, which is authoritative for limits:
        agentfences.init(api_key="fc_...", endpoint="https://...")

    If the backend can't be reached, limits are enforced locally (fail open).
    Pass fail_closed=True to treat an unreachable backend as a breach instead.

    checkpoint(response) prices most OpenAI, Anthropic, Gemini, Mistral, DeepSeek, xAI
    and Groq models itself. Add or override others in USD per 1M tokens:
        agentfences.init(local_only=True, prices={"my-model": {"input": 1.0, "output": 3.0}})

    environment and release tag every run, e.g. environment="prod", release="v1.4.2".

    tags label every run for filtering and grouping, e.g. tags={"pipeline": "pcr", "team": "ops"}: up
    to 20 keys of a-z, 0-9, _ . - (40 characters at most), each a string of 100 characters at most.
    @governed(tags=...) adds to them, its values winning. They're metadata: capture="metadata" keeps them.

    redact(event) sees every event before it leaves the process (run start context,
    decisions, run errors) and returns it, changed or not, or None to drop it. If it
    raises, the event is dropped rather than sent unredacted.

    instrument=True records every OpenAI and Anthropic model call made inside a governed
    run (model, tokens, cost, latency, errors) without changing your code.

    In cloud mode a background heartbeat reports live runs every heartbeat_s seconds and
    brings back dashboard commands (stop, pause, resume, limits, approval answers). A paused
    run waits at its next checkpoint, for up to pause_timeout_s seconds. If an async run
    doesn't reach a checkpoint within stop_grace_s seconds of a stop (say, it's stuck in a
    tool), it's cancelled and the governed call raises FencesStop. A sync run is halted the
same way: FencesStop is raised in its thread at once if it's running Python code, or as soon
as a blocking call it's in (a socket read, a sleep) returns (CPython only). A streaming run
(async generator) is cancelled only while its own code runs, never its consumer's. None
never halts.

    on_stop and on_quarantine run in the agent's process, in a background thread, when a
    stop or quarantine arrives from the dashboard, to contain what Fences can't reach (say,
    revoke a credential the agent holds). They get {"type", "run_id", "agent_name", "id",
    "by", "reason"}. on_stop runs once per run, on_quarantine once per quarantine; whether
    each worked, failed or timed out (30 s) is reported to Fences.

    endpoint must use https://, except on this machine (localhost, 127.0.0.1, ::1): over plain
    HTTP anyone on the network path could read the API key and rewrite the server's replies,
    limits included. allow_http=True permits it, for a trusted private network.

    tool_arguments: what a recorded tool call carries of its arguments: "names" (the default:
    `query, limit`), "full" (`query='cats', limit=5`, each value shortened) or "none". A guarded
    tool's check and an approval request still send the values, which rules and approvers need;
    the redact hook can change or drop them.

    mask=["patient_name", "address"]: those argument and field names (any depth, any case) are sent as
    "[masked]" wherever a tool call's argument values would go: a guarded tool's check, an approval
    request and tool_arguments="full" spans. The tool itself still gets the real values. Masking
    happens before the redact hook; JSON arguments that can't be parsed aren't sent at all.

    capture="metadata" sends nothing the agent or its users wrote, for regulated data (health, finance):
    run context keeps its keys but not their values (environment, release and tags stay); a decision
    is sent only as a fences.decision span with its length; errors keep their type, category and
    HTTP status but not their message; tool call spans carry no arguments, whatever tool_arguments
    says. Names, models, tokens, cost, timings and statuses are sent as usual. A guarded tool's check
    and an approval request still send what rules and approvers need (the arguments; the reason).
    It runs before the redact hook, which sees only what it kept. The default, "full", sends everything.

    export="file:///path/to/dir" also writes every event that leaves the process (run starts and ends,
    spans, decisions; after capture and the redact hook) as JSON lines to {dir}/{agent}/{YYYY-MM-DD}.jsonl
    (UTC date), in local and cloud mode. Written in the background; a failed write warns once.

    spool="/var/lib/agent/fences.spool" keeps decisions and spans in that file until the server has them, so a
    network outage or a crash doesn't lose them: sent again after an error or a restart, and stored once
    (each carries its own id). The file is the owner's only (0600) and holds at most spool_max_bytes
    (64 MB): past it, the oldest go. What's written is what would be sent, after capture and redact.
    Without it, they wait in memory and a network error loses them.

    on_breach="hold" makes runs wait at a limit instead of ending: when the server says a
    limit is crossed, checkpoint() waits (as if paused) until someone raises it and resumes
    the run, then returns ok and the agent carries on. A model call or guarded tool refused
    for budget waits the same way. A stop ends the wait, and after pause_timeout_s the
    breach is returned as usual. Cloud mode only. Override per agent in @governed.
    """
    global _client, _local_only, _fail_closed, _on_breach, _tags
    _on_breach = _check_on_breach(on_breach)
    _tags = events.check_tags(tags)
    from . import spans
    if tool_arguments not in spans.TOOL_ARGUMENTS:
        raise ValueError(f"tool_arguments must be one of {spans.TOOL_ARGUMENTS}, not {tool_arguments!r}")
    spans.tool_arguments = tool_arguments
    set_custom_prices(prices)
    events.configure(environment, release, redact, capture, mask)
    _export.configure(export)
    if instrument:
        from .instrument import instrument as patch_clients
        patch_clients()
    _local_only = local_only
    _fail_closed = fail_closed
    outbox.spans_supported = True  # a new server gets asked again
    if spool is not None and (not isinstance(spool, str) or not spool or int(spool_max_bytes) <= 0):
        raise ValueError("spool must be a file path, and spool_max_bytes above 0")

    if local_only:
        _client = None
        outbox.configure_spool(None)
        control.configure(None, heartbeat_s, pause_timeout_s, stop_grace_s, on_stop, on_quarantine)
        return

    if not api_key:
        raise ValueError(
            "api_key is required unless local_only=True. "
            "Use agentfences.init(local_only=True) for local usage."
        )
    _check_endpoint(endpoint, allow_http)
    _client = GovClient(api_key=api_key, endpoint=endpoint)
    outbox.configure_spool(spool, int(spool_max_bytes), _client)
    control.configure(_client, heartbeat_s, pause_timeout_s, stop_grace_s, on_stop, on_quarantine)


LOOPBACK = ("localhost", "127.0.0.1", "::1", "[::1]")


def _check_endpoint(endpoint: str, allow_http: bool):
    # Parsed the way requests (urllib3) will parse it, so the host checked is the host connected to;
    # a username or a backslash in it could otherwise make the two disagree
    from urllib3.util import parse_url
    try:
        url = parse_url(endpoint)
    except ValueError:
        url = None
    if url is None or url.scheme not in ("http", "https") or not url.host or url.auth or "\\" in endpoint:
        raise ValueError(f"endpoint must be an https:// URL with no username or backslash, not {endpoint!r}")
    if url.scheme == "https":
        return
    local = url.host.lower() in LOOPBACK
    if not (local or allow_http):
        raise ValueError(
            f"endpoint {endpoint!r} uses plain HTTP: the API key and the server's replies, limits included, "
            "would cross the network unencrypted. Use https://, or pass allow_http=True for a trusted private network.")


def _require_init():
    if not _local_only and _client is None:
        raise RuntimeError(
            "Call agentfences.init() before using Fences. "
            "For local usage: agentfences.init(local_only=True)"
        )


def _warn_unreachable(run: RunState, err: str, ending: bool = False):
    if not run.warned:
        run.warned = True
        log.warning("Fences backend unreachable for run %s (%s); %s", run.run_id, err,
                    "ending the run" if ending else "enforcing limits locally")


# ── Decorator ─────────────────────────────────────────────────────────────────

DEFAULT_LIMITS = {"max_iterations": 100, "max_duration_ms": 300_000, "max_tokens": 0}  # when set nowhere


def governed(
    budget_usd: Optional[float] = None,
    max_iterations: Optional[int] = None,
    max_duration_ms: Optional[int] = None,
    max_tokens: Optional[int] = None,
    on_breach: Optional[str] = None,
    tags: Optional[dict] = None,
    parent=None,
):
    """
    Decorator that applies governance policy to an agent function.
    Works on sync functions, async functions and async generators (streaming agents).

    Args:
        budget_usd: Maximum spend allowed for this run in USD.
        max_iterations: Maximum number of checkpoint() calls allowed.
        max_duration_ms: Maximum wall-clock duration in milliseconds.
        max_tokens: Maximum total tokens (input + output) allowed. 0 = no limit.
        on_breach: "hold" to wait at a limit for someone to raise it (see init); defaults to init's.
        tags: labels for this agent's runs, added to init's (these win); same limits as init's.
        parent: where its work came from, when another agent handed it on: a function of the call's arguments that
            returns the incoming call's headers (or the parent run's id), e.g. parent=lambda request: request.headers.
            The run then names its parent (see handoff_headers). What it names is shown, never trusted.

    Every limit is optional. In cloud mode a limit left out here comes from the agent's
    page in the Fences dashboard. Limits set nowhere default to 100 steps, 5 minutes and
    no token limit, and no budget: the run is unlimited in spend and Fences warns about it.

    checkpoint() never raises: a crossed limit comes back as a CheckpointResult with
    breached=True, so the agent can wrap up gracefully.

    Usage:
        agentfences.init(local_only=True)

        @governed(budget_usd=0.50, max_iterations=20)
        async def run_agent(query: str):
            response = call_llm(query)
            result = await checkpoint(response)
            if result.breached:
                messages.append({"role": "system", "content": result.system_prompt})
                final = call_llm_summarize(messages)
                return final
            return response
    """
    _check_on_breach(on_breach)
    tags = events.check_tags(tags)

    def decorator(func: Callable) -> Callable:
        begin = functools.partial(_start_run, func.__name__, budget_usd, max_iterations, max_duration_ms, max_tokens, on_breach, tags)
        start = lambda args, kwargs: handoff.start_with(parent, begin, args, kwargs)  # noqa: E731

        if inspect.isasyncgenfunction(func):
            @functools.wraps(func)
            async def agen_wrapper(*args, **kwargs):
                _require_init()
                run = await asyncio.to_thread(start, args, kwargs)
                run.loop = asyncio.get_running_loop()
                token, exc, stream = _set_active_run(run), None, func(*args, **kwargs)
                try:
                    while True:
                        # Cancellable after an unseen stop only while the stream's own code runs, never its consumer's
                        run.task = asyncio.current_task()
                        try:
                            item = await stream.__anext__()
                        except StopAsyncIteration:
                            break
                        finally:
                            run.task = None
                        yield item
                except BaseException as e:
                    exc = _stopped(run, e)
                    if exc is not e:
                        raise exc from None
                    raise
                finally:
                    run.task = None
                    _reset_active_run(token)
                    await asyncio.to_thread(_end_run, run, *_outcome(run, exc))
            return agen_wrapper

        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                _require_init()
                run = await asyncio.to_thread(start, args, kwargs)
                run.task, run.loop = asyncio.current_task(), asyncio.get_running_loop()
                token, exc = _set_active_run(run), None
                try:
                    return await func(*args, **kwargs)
                except BaseException as e:
                    exc = _stopped(run, e)
                    if exc is not e:
                        raise exc from None
                    raise
                finally:
                    run.task = None  # first, so a late cancel can't land in the cleanup below
                    _reset_active_run(token)
                    await asyncio.to_thread(_end_run, run, *_outcome(run, exc))
            return async_wrapper

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            _require_init()
            run = start(args, kwargs)
            token, exc = _set_active_run(run), None
            try:
                try:
                    run.thread = threading.get_ident()  # halted (control.Halt) if a stop goes unseen past stop_grace_s
                    return func(*args, **kwargs)
                finally:
                    control.disarm(run)  # first, so a halt can't land in the cleanup below
            except BaseException as e:
                exc = _stopped(run, e)
                if exc is not e:
                    raise exc from None
                raise
            finally:
                _reset_active_run(token)
                _end_run(run, *_outcome(run, exc))
        return sync_wrapper

    return decorator


def _stopped(run: RunState, e: BaseException) -> BaseException:
    """A cancellation or halt Fences made after an unseen stop becomes FencesStop; anything else is unchanged
    (a halt meant for an outer run passes through an inner one)."""
    if not run.cancelled:
        return e
    if isinstance(e, control.Halt):
        control.disarm(run)  # it may have landed before the code's own disarm
        # One Halt reaches a thread however many of its nested runs were halted: an outer one's
        # must keep going, past this run, or the outer run would never be halted again
        return e if control.halted_outer(run) else FencesStop(_result(run))
    if not isinstance(e, asyncio.CancelledError):
        return e
    task = asyncio.current_task()
    if hasattr(task, "uncancel"):  # 3.11+: the caller's task isn't being cancelled, only this run
        task.uncancel()
    return FencesStop(_result(run))


def _outcome(run: RunState, exc: Optional[BaseException]):
    """(status, error) to report when the governed function exits."""
    if exc is None or isinstance(exc, GeneratorExit):  # GeneratorExit: consumer stopped a stream early
        return ("breached" if run.last_breach else "success"), None
    if isinstance(exc, FencesStop):  # a framework integration halted the agent on a breach
        return "breached", None
    if isinstance(exc, control.Halt):  # an outer run, halted after a stop, took this one with it
        run.last_breach = run.last_breach or "stopped_by_user"
        return "breached", None
    run.exception = events.exception_info(exc)  # includes cancellation
    # The run end has no field for its category, and older servers may refuse new ones: a span carries it.
    # Not the message: that's on the run end, where existing redact hooks look for it
    _span(run, "fences.run.error", 0.0, {}, exc, message=False)
    e = run.exception
    return "error", f"{e['type']}: {e['message']}" if e["message"] else e["type"]


_noticed: set = set()  # (agent, code) pairs already logged by this process


def _notice(agent_name: str, code: str, message: str):
    """Log a server or SDK notice about an agent once per process, e.g. that it has no budget."""
    if (agent_name, code) not in _noticed:
        _noticed.add((agent_name, code))
        log.warning("agentfences: %s", message)


def _start_run(agent_name, budget_usd, max_iterations, max_duration_ms, max_tokens, on_breach=None, tags=None) -> RunState:
    run_id = str(uuid.uuid4())
    in_code = {"max_iterations": max_iterations, "max_duration_ms": max_duration_ms, "max_tokens": max_tokens}
    run = RunState(
        run_id=run_id,
        agent_name=agent_name,
        budget_usd=budget_usd,
        **{k: DEFAULT_LIMITS[k] if v is None else v for k, v in in_code.items()},
        context=events.current_context(),
        tags={**_tags, **(tags or {})},
        on_breach=on_breach or _on_breach,
        budget_in_code=budget_usd is not None,
    )
    client = _client
    if not client and budget_usd is None:
        _notice(agent_name, "no_budget", f"{agent_name} has no budget, so its spend isn't capped. "
                                         f"Set one with @governed(budget_usd=...).")
    # The run must start even if redaction drops its context: limits depend on it
    context = events.with_tags(run.context, run.tags) if client or _export.active() else None
    sent = (events.redact({"type": "run_start", "agent_name": agent_name, "context": context}) or {}).get("context") if context else None
    if client:
        # Limits left out in code go as null: the server fills them from the agent's dashboard settings
        resp = client.start_run(run_id, agent_name, budget_usd, max_iterations, max_duration_ms, max_tokens, context=sent)
        if resp.get("quarantined"):  # refused before any agent code runs
            raise AgentQuarantined(agent_name, resp.get("detail"))
        # The server caps limits at the agent's ceilings: enforce the same numbers if it becomes unreachable later
        # A null budget (unlimited) is taken only for a run whose code set none: a reply can't lift a budget from the code
        if resp.get("sensitive") is True:  # the team is marked sensitive: metadata only from here on, whatever init said
            events.capture = "metadata"  # process-wide (one API key, one team); only init() sets it back
        limits = resp.get("limits")
        control.adopt(run, limits if isinstance(limits, dict) else {}, control.LIMIT_FIELDS, null_budget=budget_usd is None)
        for n in resp.get("notices") if isinstance(resp.get("notices"), list) else ():
            if isinstance(n, dict):
                _notice(agent_name, n.get("code", ""), n.get("message", "") + (f" {n['url']}" if n.get("url") else ""))
        if "limits" not in resp and run.budget_usd is None and "network_error" not in resp:
            _notice(agent_name, "no_budget", f"{agent_name} has no budget, so its spend isn't capped. "
                                             f"Set one on its page in the Fences dashboard.")
        if "network_error" in resp:
            _warn_unreachable(run, resp["network_error"])
    _export.write(agent_name, run_id, {"type": "run_start", "agent_name": agent_name, "budget_usd": budget_usd,
                                      "max_iterations": max_iterations, "max_duration_ms": max_duration_ms,
                                      "max_tokens": max_tokens, **({"context": sent} if sent else {})})
    control.register(run)
    return run


def _end_run(run: RunState, status: str, error: Optional[str] = None):
    control.unregister(run)
    client = _client
    if not (client or _export.active()):
        return
    # The run must end even if redaction drops its error details
    sent = (events.redact({"type": "run_end", "status": status, "error": error, "exception": run.exception}) or {}) if error else {}
    breach = run.last_breach if status == "breached" else None
    if client:
        client.end_run(run.run_id, status=status, error=sent.get("error"), exception=sent.get("exception"), breach=breach)
    _export.write(run.agent_name, run.run_id, {"type": "run_end", "status": status, "error": sent.get("error"),
                                              **({"exception": sent["exception"]} if sent.get("exception") else {}),
                                              **({"breach": breach} if breach else {})})


# ── Checkpoint ────────────────────────────────────────────────────────────────

def _local_breach(run: RunState) -> Optional[str]:
    # Limits trip only once exceeded, same rule as the backend.
    if run.budget_usd is not None and round(run.cost_usd, 9) > run.budget_usd:  # round away float drift (0.02*5 != 0.10)
        return "budget_exceeded"
    if run.iterations > run.max_iterations:
        return "iteration_limit"
    if run.duration_ms > run.max_duration_ms:
        return "time_limit"
    if run.max_tokens > 0 and run.tokens_used > run.max_tokens:
        return "token_limit"
    return None


def _server_check(run: RunState, cost_delta_usd: float, tokens_delta: int) -> dict:
    # A step_id per step: a retried checkpoint is counted once on servers that support it
    return _client.checkpoint(run.run_id, cost_delta_usd, run.iterations, run.duration_ms, tokens_delta, step_id=uuid.uuid4().hex)


def _decide(run: RunState, resp: Optional[dict]) -> CheckpointResult:
    """
    Cloud mode: the backend decides. It sees spend from other processes and limits
    changed from the dashboard, so a raised limit lets the next checkpoint pass.
    Local rules apply in local_only mode, or when the backend can't be reached.
    """
    if resp is None or "network_error" in resp:
        if resp is not None:
            ending = _fail_closed or bool(resp.get("auth_rejected"))  # a key revoked mid-run: the run can't go on unchecked
            _warn_unreachable(run, resp["network_error"], ending)
            if ending:
                run.last_breach = "fences_unreachable"
                return _result(run)
        run.last_breach = _local_breach(run)
    else:
        control.apply(run, resp.get("commands"))
        # Backend is authoritative: adopt its totals and (on a breach) its current limits
        control.adopt(run, resp, control.TOTAL_FIELDS)
        control.adopt(run, resp, control.LIMIT_FIELDS, null_budget=not run.budget_in_code)
        breach = resp.get("breach") if isinstance(resp.get("breach"), str) else None  # an odd one is still a breach
        if resp.get("ok") is True:
            run.last_breach = None
        else:  # a fresh breach, or a 409 because the run is still fenced from an earlier one
            run.last_breach = breach or run.last_breach or "limit_reached"
    return _result(run)


def _result(run: RunState) -> CheckpointResult:
    if run.stopped:  # a stop from the dashboard sticks, whatever a later response says
        run.last_breach = "stopped_by_user"
        run.stop_seen = True
    elif run.pause_expired:
        run.last_breach = "paused"
    return _breach(run) if run.last_breach else CheckpointResult(spent_usd=run.cost_usd)


def _breach(run: RunState) -> CheckpointResult:
    result = breach_result(
        run.last_breach,
        spent=run.cost_usd,
        limit=run.budget_usd or 0,  # None (no budget) can't be formatted; only budget breaches show it
        iterations=run.iterations,
        tokens_used=run.tokens_used,
        duration_ms=run.duration_ms,
    )
    result.spent_usd = run.cost_usd
    return result


def _holds_at(run: RunState, resp: Optional[dict], result: CheckpointResult) -> bool:
    """Wait at this breach? Only one the server decided: an unreachable server can't have its limit raised."""
    return (result.breach_type in control.HOLDABLE and control.holds(run)
            and resp is not None and "network_error" not in resp)


def _after_hold(run: RunState, breach: CheckpointResult) -> CheckpointResult:
    outcome = control.end_hold(run)
    if outcome == "released":  # an operator raised the limit and resumed the run
        run.last_breach = None
        return CheckpointResult(spent_usd=run.cost_usd)
    return _result(run) if outcome == "stopped" else breach  # timed out: the limit it was held at


def _record_step(cost_delta_usd: float, tokens_used: int, response=None) -> Optional[RunState]:
    run = get_active_run()
    if run is not None:
        with reserve_lock:  # the actual cost replaces the hold of the call it prices, in one step
            run.cost_usd += cost_delta_usd
            # Another finished call's hold stays until its own checkpoint: its cost isn't recorded yet.
            # ponytail: an unpriced hold (a stream without usage) goes at any checkpoint; nothing names its cost
            done = [h for h in run.holds if h[1] and (h[2] is None or h[2] is response)]
            run.holds[:] = [h for h in run.holds if not any(h is d for d in done)]
            run.reserved_usd -= sum(h[0] for h in done)
        run.tokens_used += tokens_used
        run.iterations += 1
    return run


def check_amount(value, what: str) -> float:
    """
    A cost or count as a float: a finite number, zero or more (an int, float or Decimal). A NaN
    or negative one would switch the budget off, so it raises instead.
    """
    if isinstance(value, (str, bytes, bool)) or not hasattr(value, "__float__"):
        raise TypeError(f"{what} must be a number, not {value!r}")
    number = float(value)
    if number != number:
        raise TypeError(f"{what} must be a number, not {value!r}")
    if not 0 <= number < float("inf"):
        raise ValueError(f"{what} must be zero or more and finite, not {value!r}")
    return number


def _measure(response, cost_delta_usd: float, tokens_used: int):
    """(cost, tokens) for one step: the response's priced usage plus any extra amounts passed."""
    if isinstance(response, (int, float)):  # checkpoint(0.02) would otherwise price 0.02 as a "response"
        raise TypeError("checkpoint() takes the model's response first; pass a cost as checkpoint(cost_delta_usd=...)")
    cost_delta_usd = check_amount(cost_delta_usd, "cost_delta_usd")
    check_amount(tokens_used, "tokens_used")
    if response is None:
        return cost_delta_usd, tokens_used
    cost, tokens = cost_of(response)
    return cost + cost_delta_usd, tokens + tokens_used


async def checkpoint(response=None, cost_delta_usd: float = 0.0, tokens_used: int = 0) -> CheckpointResult:
    """
    Record one step's spend and tokens, then check all governance limits.

    Call it after each model call with the model's response; Fences reads the model
    and token usage from it and works out the cost:

        resp = client.chat.completions.create(...)
        result = await checkpoint(resp)

    Returns a CheckpointResult — check result.breached before continuing.
    The backend call runs in a worker thread, so it never blocks the event loop.

    Args:
        response: The model's response (OpenAI, Anthropic, Gemini, LangChain, or any
            object or dict with the same usage fields). Optional.
        cost_delta_usd: Extra spend for this step in USD, e.g. a paid tool call.
            Without a response, the step's whole cost.
        tokens_used: Extra tokens for this step, added to the response's.

    Returns:
        CheckpointResult with:
            .ok            — True if within all limits
            .breached      — True if a limit was crossed
            .breach_type   — which limit was crossed
            .message       — human-readable, ready to return to user
            .system_prompt — inject into LLM context for graceful summarisation
            .spent_usd     — the run's total spend so far
    """
    if get_active_run() is None:
        return CheckpointResult()
    cost, tokens = _measure(response, cost_delta_usd, tokens_used)
    run = _record_step(cost, tokens, response)
    resp = await asyncio.to_thread(_server_check, run, cost, tokens) if _client else None
    result = _decide(run, resp)
    if _holds_at(run, resp, result):  # on_breach="hold": wait here for someone to raise the limit
        control.start_hold(run, "breach")
        await control.wait_if_paused_async(run)
        return _after_hold(run, result)
    if run.paused and not result.breached:  # paused from the dashboard: wait here until resumed
        await control.wait_if_paused_async(run)
        result = _result(run)
    return result


def checkpoint_sync(response=None, cost_delta_usd: float = 0.0, tokens_used: int = 0) -> CheckpointResult:
    """checkpoint() for synchronous agents. Same arguments and result."""
    if get_active_run() is None:
        return CheckpointResult()
    cost, tokens = _measure(response, cost_delta_usd, tokens_used)
    run = _record_step(cost, tokens, response)
    resp = _server_check(run, cost, tokens) if _client else None
    result = _decide(run, resp)
    if _holds_at(run, resp, result):
        control.start_hold(run, "breach")
        control.wait_if_paused(run)
        return _after_hold(run, result)
    if run.paused and not result.breached:
        control.wait_if_paused(run)
        result = _result(run)
    return result


# ── Decision trail and spans ──────────────────────────────────────────────────

def flush(timeout: float = 5.0):
    """Wait up to `timeout` seconds for queued decisions and events to reach the backend, and for
    on_stop/on_quarantine hooks to finish. Runs automatically at exit; call it yourself in serverless handlers."""
    deadline = time.time() + timeout
    outbox.wait(deadline)
    _export.wait(deadline)
    control.drain(max(0.0, deadline - time.time()))  # containment hooks, and command acknowledgements


def record_span(name: str, elapsed_s: float, attributes: dict, error: Optional[BaseException] = None):
    """
    Add a tool or model call to the active run's evidence as an OpenTelemetry-shaped span
    (GenAI semantic conventions): kept on the run, and sent to the backend through the
    redact hook in cloud mode. Does nothing outside a run.
    """
    run = get_active_run()
    if run is not None:
        _span(run, name, elapsed_s, attributes, error)


_UNKNOWN_AS = {"execute_tool": "tool_error", "chat": "model_error"}  # what an unknown failure of a call is


def _span(run: RunState, name: str, elapsed_s: float, attributes: dict, error: Optional[BaseException] = None,
          message: bool = True):
    end = time.time()
    attrs = {k: v for k, v in attributes.items() if v is not None}
    attrs["fences.iteration"] = run.iterations
    if error is not None:
        attrs["error.type"] = type(error).__qualname__
        if message:
            attrs["fences.error.message"] = events.error_text(error)
        category = events.categorize(error)
        attrs["fences.error.category"] = _UNKNOWN_AS.get(attrs.get("gen_ai.operation.name"), category) if category == "unknown" else category
        status = events.http_status(error)
        if status is not None:  # e.g. 429 rate limit, 529 overloaded
            attrs["http.response.status_code"] = status
    span = {"name": name, "start_ts": end - elapsed_s, "end_ts": end, "status": "error" if error else "ok", "attributes": attrs}
    run.events.append(span)
    client = _client
    sending = client is not None and outbox.spans_supported
    if not (sending or _export.active()):
        return
    sent = events.redact({"type": "span", **span})
    if sent:
        sent["span_id"] = secrets.token_hex(8)  # a resend is stored once
        _export.write(run.agent_name, run.run_id, sent)
        sent.pop("type", None)
        if sending:
            outbox.put_span(client, run.run_id, sent)


atexit.register(flush)


def _label_span(run_id: str, name: str, attrs: dict):
    """A span on a run that may have ended, or run in another process: sent to the server, written to the export."""
    try:
        uuid.UUID(str(run_id))
    except ValueError:
        raise ValueError(f"run_id must be a run's id (get_active_run().run_id), not {run_id!r}") from None
    now = time.time()
    sent = events.redact({"type": "span", "name": name, "start_ts": now, "end_ts": now, "status": "ok",
                          "attributes": {k: v for k, v in attrs.items() if v is not None}})
    if not sent:
        return
    _export.write("_labels", str(run_id), sent)  # its agent isn't known here
    sent.pop("type", None)
    if _client is not None and outbox.spans_supported:
        outbox.put_span(_client, str(run_id), sent)


def feedback(run_id: str, outcome: str, reason: Optional[str] = None, note: Optional[str] = None):
    """
    Label a run good or bad, from your own code (a thumbs-down, a reviewer's verdict), any time after it
    started, from any process:

        agentfences.feedback(run_id, "bad", reason="wrong_code", note="billed A0429, chart says A0427")

    outcome: "good" or "bad". reason: a label (1 to 40 of a-z, 0-9, _ . -). note: free text (up to 1000
    characters), not sent with capture="metadata". A `fences.feedback` span on the run; local mode sends nothing.
    """
    if outcome not in ("good", "bad"):
        raise ValueError(f'outcome must be "good" or "bad", not {outcome!r}')
    if reason is not None and not (isinstance(reason, str) and events.is_label(reason)):
        raise ValueError(f"reason must be 1 to 40 of a-z, 0-9, _ . -, not {reason!r}")
    _label_span(run_id, "fences.feedback", {"fences.feedback.outcome": outcome, "fences.feedback.reason": reason,
                                            "fences.feedback.note": None if note is None else str(note)[:1000]})


def outcome(run_id: str, key: str, value):
    """
    Link a business outcome to a run, when it's known (often hours later):

        agentfences.outcome(run_id, "ticket_reopened", True)
        agentfences.outcome(run_id, "qa_score", 0.62)

    key: a label (1 to 40 of a-z, 0-9, _ . -). value: a bool, a number or a string of up to 100 characters,
    sent in every capture mode like a tag, so keep it free of personal data. A `fences.outcome` span on the run.
    """
    if not (isinstance(key, str) and events.is_label(key)):
        raise ValueError(f"key must be 1 to 40 of a-z, 0-9, _ . -, not {key!r}")
    if not (isinstance(value, (bool, int)) or isinstance(value, float) and math.isfinite(value)
            or isinstance(value, str) and len(value) <= events.MAX_TAG_VALUE):
        raise ValueError(f"value must be a bool, a finite number or a string of at most {events.MAX_TAG_VALUE} characters, not {value!r}")
    _label_span(run_id, "fences.outcome", {"fences.outcome.key": key, "fences.outcome.value": value})


def fallback(from_model: str, to_model: str, reason=None):
    """
    Record that the agent moved from one model to another, e.g. after the first one failed:

        try:
            resp = client.chat.completions.create(model="gpt-4o", messages=messages)
        except openai.RateLimitError as e:
            agentfences.fallback("gpt-4o", "gpt-4o-mini", e)
            resp = client.chat.completions.create(model="gpt-4o-mini", messages=messages)

    reason: the exception that caused it (recorded as its error category, see categorize()) or a short
    label (up to 100 characters). A `fallback {from}→{to}` span. Does nothing outside a run.
    """
    if isinstance(reason, BaseException):
        category = events.categorize(reason)
        reason = "model_error" if category == "unknown" else category
    record_span(f"fallback {from_model}→{to_model}", 0.0, {
        "fences.fallback.from": str(from_model), "fences.fallback.to": str(to_model),
        "fences.fallback.reason": None if reason is None else str(reason)[:100]})


def log_decision(reasoning: str, action: Optional[str] = None):
    """
    Record the agent's reasoning at this step.

    Args:
        reasoning: Why the agent is taking this action.
        action: Short label for the action (e.g. "web_search").
    """
    run = get_active_run()
    if run is None:
        return

    entry = {
        "timestamp": time.time(),
        "iteration": run.iterations,
        "reasoning": reasoning,
        "action": action,
    }
    run.decisions.append(entry)

    client = _client
    if events.capture == "metadata":  # only that a decision was made, and how long it was
        _span(run, "fences.decision", 0.0, {"fences.decision.length": len(str(reasoning))})
        return
    sent = events.redact({"type": "decision", "reasoning": reasoning, "action": action}) if client or _export.active() else None
    if sent and sent.get("reasoning"):
        _export.write(run.agent_name, run.run_id, {"type": "decision", "iteration": run.iterations,
                                                  "reasoning": sent["reasoning"], "action": sent.get("action")})
        if client:
            outbox.put_decision(client, {"run_id": run.run_id, "iteration": run.iterations,
                                         "reasoning": sent["reasoning"], "action": sent.get("action"),
                                         "decision_id": secrets.token_hex(16), "at": entry["timestamp"]})


# ── Asking Fences about yourself ──────────────────────────────────────────────

def my_context() -> Optional[dict]:
    """
    What Fences knows about this agent, from its API key: its limits, tools that need approval, the rules that apply
    to it, its open incidents, what's normal for it over the last 7 days, the tools and models it uses, and how its
    tools did in the last 15 minutes ("tools_now"). None when Fences can't say (local mode, unreachable, an older
    server): carry on as usual. It waits for Fences (up to the client's timeout): in async code,
    `await asyncio.to_thread(agentfences.my_context)`.
    """
    return _client.my_context() if _client else None


def tool_health(*tools: str) -> dict:
    """
    How calls to these tools went in the last 15 minutes, across the team's agents: {tool: {"state", "calls",
    "failed", "last_error", "last_at"}}. state is "ok", "some failures", "failing" or "no recent calls"; "unknown"
    when Fences can't say. Check before calling a tool that may be down:

        if fences.tool_health("fetch_pdf")["fetch_pdf"]["state"] == "failing":
            ...  # wait, or take another way

    Like my_context, it waits for Fences: in async code, `await asyncio.to_thread(agentfences.tool_health, "fetch_pdf")`.
    """
    got = _client.my_context(list(tools)) if _client and tools else None
    now = {t["tool"]: t for t in (got or {}).get("tools_now", [])}
    return {t: now.get(t, {"tool": t, "state": "unknown"}) for t in tools}
