<h1><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bhaviksardar/fences/main/docs/logo-dark.svg"><img src="https://raw.githubusercontent.com/bhaviksardar/fences/main/docs/logo.svg" alt="Fences" width="300"></picture></h1>

[![test](https://github.com/bhaviksardar/fences/actions/workflows/test.yml/badge.svg)](https://github.com/bhaviksardar/fences/actions/workflows/test.yml)

The open-source SDK for Fences, the control plane for AI agents: visibility and control over every agent interacting with your systems, wherever it runs and whoever built it. It records what your agent decides and why, enforces limits the agent can't raise, and lets you stop a run from the Fences dashboard. Works offline too: local limits, no account.

```python
import agentfences
from agentfences import governed, checkpoint, log_decision

agentfences.init(local_only=True)

@governed(budget_usd=0.50, max_iterations=20, max_tokens=50_000)
async def run_agent(query: str, messages: list):
    while True:
        log_decision(reasoning="calling LLM", action="llm_call")
        response = call_llm(messages)

        result = await checkpoint(response)  # Fences reads the usage and prices the call

        if result.breached:
            # Agent handles the limit gracefully — no exception, no crash
            messages.append({"role": "system", "content": result.system_prompt})
            return call_llm(messages)  # LLM summarises what it found

        if response.is_done():
            return response
```

## Python and TypeScript

This README covers the Python SDK (`pip install agentfences`). There's also a TypeScript SDK for Node 18+ (`npm install agentfences`, see [sdk-js](sdk-js/README.md)). Both talk to Fences the same way ([PROTOCOL.md](https://github.com/bhaviksardar/fences-gateway/blob/main/spec/PROTOCOL.md)).

| | Python | TypeScript |
|---|---|---|
| Limits, cost tracking, decision trail, tool calls, run context, redaction | ✅ 0.3.0 | ✅ 0.3.0 |
| Live control: stop, pause and approvals from the dashboard | ✅ 0.3.0 | ✅ 0.4.0 |
| Automatic OpenAI/Anthropic recording (`instrument=True`; TypeScript: `instrument(client)`) | ✅ 0.3.0 | ✅ 0.8.0 |
| LangChain/LangGraph and OpenAI Agents SDK integrations | ✅ 0.3.0 | not yet |
| Guarded tools, tool timeouts, halting a stuck run after a stop | ✅ 0.4.0 (sync and streaming runs: 0.8.0) | ✅ 0.6.0 |
| Budget prechecks before model calls (needs instrumentation or a framework integration) | ✅ 0.4.0 | ✅ 0.8.0 |
| Containment hooks (`on_stop`, `on_quarantine`), acknowledging every dashboard command | ✅ 0.5.2 | ✅ 0.6.0 |
| Waiting at a limit for someone to raise it (`on_breach="hold"`) | ✅ 0.6.0 | ✅ 0.6.0 |
| Error categories, `fallback()` and retries, tags, metadata-only capture, local trace export | ✅ 0.10.0 | ✅ 0.10.0 |
| A disk spool, so an outage or a crash doesn't lose decisions and spans (`spool=`) | ✅ 0.11.0 | not yet |

What each part guarantees, and what it can't, is in [ENFORCEMENT.md](ENFORCEMENT.md).

## Install

```bash
pip install agentfences
```

## How it works

`checkpoint()` returns a `CheckpointResult` after every call — not an exception. The agent reads it and decides what to do: stop, summarise, ask for more budget. No try/catch in your orchestration layer.

```python
result = await checkpoint(response)

result.ok           # True if within all limits
result.breached     # True if a limit was crossed
result.breach_type  # "budget_exceeded" | "iteration_limit" | "time_limit" | "token_limit"
result.message      # "I've reached my budget limit... I'll summarise what I found."
result.system_prompt  # ready to inject into LLM conversation context
result.spent_usd    # the run's total spend so far
```

## Cost tracking

Pass the model's response to `checkpoint()` and Fences works out what the call cost. It reads the model name and token usage, including cache reads and writes and reasoning tokens, and prices them from a built-in table of current list prices:

```python
response = client.chat.completions.create(model="gpt-4o", messages=messages)
result = await checkpoint(response)
print(result.spent_usd)  # the run's total so far
```

- **Supported responses:** OpenAI (Chat Completions and Responses), Anthropic, Gemini and LangChain messages, or any object or dict with the same usage fields. If a gateway such as OpenRouter reports the billed cost, that is used instead.
- **Built-in prices:** about 290 models from OpenAI, Anthropic, Google, Mistral, DeepSeek, xAI and Groq, including long-context pricing. They come from [LiteLLM's price list](https://github.com/BerriAI/litellm) and are refreshed each release.
- **Other models:** a model missing from the table still has its tokens counted, and Fences logs a warning once, because `budget_usd` can't stop a model it can't price. Add prices in USD per 1M tokens:
  ```python
  agentfences.init(local_only=True, prices={"my-finetune": {"input": 2.0, "output": 6.0}})  # input and output are required
  ```
- **Extra costs:** add a paid tool call or anything else to the step with `checkpoint(response, cost_delta_usd=0.01)`. Without a response, `cost_delta_usd` is the step's whole cost.
- **Streaming:** pass the final message, or the last chunk once it carries usage (OpenAI: `stream_options={"include_usage": True}`).

## Quickstart — no backend needed

```python
import asyncio
import agentfences
from agentfences import governed, checkpoint, log_decision

agentfences.init(local_only=True)  # no account, no API key

@governed(budget_usd=0.10, max_iterations=5, max_tokens=2000)
async def my_agent(query: str):
    for step in range(100):
        log_decision(reasoning=f"step {step}: searching", action="search")

        result = await checkpoint(cost_delta_usd=0.02, tokens_used=200)
        if result.breached:
            return result.message  # or inject result.system_prompt into your LLM

    return "done"

print(asyncio.run(my_agent("hello")))
# I've reached my budget limit (spent $0.1200 of $0.1000). I'll summarize what I found so far.
```

## Limits

| Limit | Parameter | `result.breach_type` |
|---|---|---|
| Spend | `budget_usd` | `budget_exceeded` |
| Iterations | `max_iterations` | `iteration_limit` |
| Duration | `max_duration_ms` | `time_limit` |
| Tokens | `max_tokens` | `token_limit` |

A limit trips once it is exceeded, not when it is reached: a $0.10 budget allows exactly $0.10 of spend.

Every limit is optional. On Fences Cloud, a limit left out of `@governed(...)` comes from the agent's page in the dashboard, so `@governed()` on its own works. Limits set nowhere default to 100 steps, 5 minutes and no token limit, and no budget: the run still starts, but its spend isn't capped, and Fences logs a warning once per agent (and flags the agent in the dashboard).

On Fences Cloud a run can also stop with `stopped_by_user` (someone pressed Stop in the dashboard), `paused` (paused and not resumed in time), `key_daily_budget` or `key_monthly_budget` (the agent's daily or monthly cap across all its runs). With `init(fail_closed=True)`, an unreachable backend stops it with `fences_unreachable`, as does an API key revoked during the run. Each comes with its own `message` and `system_prompt`.

## Sync agents and streaming

`@governed` works on sync functions, async functions and async generators. Sync agents use `checkpoint_sync()`, which takes the same arguments and returns the same `CheckpointResult`:

```python
from agentfences import governed, checkpoint_sync

@governed(budget_usd=0.50)
def my_agent(query: str):
    while True:
        response = call_llm(query)
        result = checkpoint_sync(response)
        if result.breached:
            return result.message
```

A governed async generator (a streaming agent) stays governed until the stream is exhausted. Concurrent agents in one event loop and nested `@governed` calls each get their own run.

## Frameworks: LangChain, LangGraph and the OpenAI Agents SDK

Agents built on a framework need no decorators. Each model call is prechecked against the budget before it's sent (see "Budgets are prechecked" below; set `max_tokens` on the model for small budgets), then recorded with its tokens and cost and checkpointed, so limits apply, and each tool call is recorded. Limits work as in `@governed` and are all optional.

Callbacks and hooks can't hand a result back to the agent, so when a limit is crossed these integrations raise `FencesStop`. It carries the same `breach_type`, `message` and `system_prompt` as a breached `checkpoint()`.

**LangChain and LangGraph** (needs `langchain-core`):

```python
from agentfences import FencesStop
from agentfences.langchain import FencesCallbackHandler

try:
    graph.invoke(inputs, config={"callbacks": [FencesCallbackHandler(budget_usd=2)]})
except FencesStop as stop:
    answer = stop.message
```

The outermost run becomes a Fences run named after it (or `agent_name=...`), and joins the run if it's already inside `@governed`. Sync and async graphs both work. LangChain logs its own "Error in FencesCallbackHandler.on_llm_end callback" line when the handler stops a graph; that's expected.

**OpenAI Agents SDK** (needs `openai-agents`, Python 3.10+):

```python
from agentfences import FencesStop, openai_agents

try:
    result = await openai_agents.run(agent, "Research cats", budget_usd=2)   # Runner.run, governed
except FencesStop as stop:
    answer = stop.message
```

Already inside `@governed`? Use `Runner.run(agent, input, hooks=openai_agents.FencesRunHooks())`.

With a framework integration, don't also pass `instrument=True` or decorate tools with `@agentfences.tool`: each call would be recorded twice.

## Live control

In cloud mode the SDK keeps a heartbeat with Fences, so whoever is on call can act on a run while it's going:

- **Stop:** the run's next `checkpoint()` returns `breach_type="stopped_by_user"` with its message, so the agent wraps up gracefully. A stop sticks, whatever later responses say. If an async run doesn't reach a checkpoint within `stop_grace_s` (default 30 seconds) of the stop, because it's stuck in a tool say, it's cancelled and the governed call raises `FencesStop`. `init(stop_grace_s=None)` turns that off. A synchronous run is halted the same way: `FencesStop` is raised in its thread at once if it's running Python code, or as soon as a blocking call it's in (a socket read, a sleep) returns. This needs CPython; elsewhere a sync run stops at its next checkpoint or guarded tool. A streaming run (async generator) is cancelled only while its own code is running, never while its consumer's is.
- **Pause and resume:** a paused run waits inside its next `checkpoint()` until it's resumed, then carries on. If no one resumes it within `pause_timeout_s` (default one hour), the checkpoint returns `breach_type="paused"`.
- **Change limits:** new limits apply to the run immediately.
- **Quarantine:** calling a governed function for a quarantined agent raises `AgentQuarantined` before any of its code runs. Its runs already going hold at their next checkpoint until the quarantine is released, and their guarded tools are blocked.

An agent can also ask a person before doing something risky:

```python
approval = await agentfences.request_approval("Refund $240 to order 1182?", amount_usd=240, timeout_s=600)
if not approval.granted:
    return f"I didn't issue the refund: {approval.note}"
```

The answer has `granted`, `by`, `note` and `amount_usd`; an approved amount raises the run's budget by that much. `request_approval_sync()` does the same for synchronous agents. It never hangs and never raises: in local mode, outside a run, or when the server can't take requests it returns denied right away, and with no answer it returns denied after `timeout_s`.

**Waiting at a limit** (from 0.6.0). By default a crossed limit ends the run: the agent gets the breach and wraps up. With `on_breach="hold"`, it waits instead, so whoever is on call can raise the limit and the agent carries on where it was:

```python
agentfences.init(api_key="fc_...", on_breach="hold")   # or per agent: @governed(on_breach="hold")
```

When the server says a limit is crossed, `checkpoint()` waits, as if paused, and the dashboard shows the run held at its limit. "Raise limits & resume" there returns `ok` from that checkpoint. A model call refused by the budget precheck, or a guarded tool denied for budget, waits the same way and is checked again once the budget is raised. A stop ends the wait (`stopped_by_user`). With no one acting, after `pause_timeout_s` (default one hour), the agent gets the breach it was held at. It's cloud mode only, since locally there's no one to raise the limit. Don't hold an agent that has a person waiting on it, such as a chat request.

**Containment hooks** run in your agent's process when a stop or quarantine arrives, to contain what Fences can't reach, such as a credential the agent holds:

```python
def revoke(event):  # {"type": "quarantine", "run_id", "agent_name", "id", "by", "reason"}
    vault.revoke(f"agent/{event['agent_name']}")

agentfences.init(api_key="fc_...", on_quarantine=revoke, on_stop=lambda event: ...)
```

Each runs in a background thread: `on_stop` once per run, `on_quarantine` once per quarantine however many runs it reaches. Fences records whether the hook worked, raised (and why) or ran past 30 seconds, on the incident's timeline. A process that exits right after a stop waits for its hooks to finish first, up to 30 seconds; in serverless handlers, `flush()` does the same.

**Acknowledgements:** the SDK confirms every dashboard command it receives, so the dashboard can tell "the agent has it" from "the agent hasn't acknowledged". A process that's dead, cut off or stuck in synchronous code gets flagged within about 30 seconds.

The heartbeat reports live runs every 15 seconds (`init(heartbeat_s=...)`), and every 2 seconds while a run is paused or waiting for approval. A Fences server without these features gets one warning: stops still apply at the next checkpoint, and approval requests are denied.

## Guarded tools

A checkpoint runs after a step, so on its own it notices a limit once it's crossed. For actions with consequences (refunds, payments, writes to production), guard the tool, and it asks Fences **before** it runs:

```python
@agentfences.tool(cost_usd=lambda order_id, amount: amount, approve=True)
def issue_refund(order_id: str, amount: float): ...

@agentfences.tool(guard=True, timeout_s=30)
async def deploy(service: str): ...
```

- The tool runs only if its run isn't stopped, paused, over a limit or quarantined. Otherwise it raises `ToolBlocked` (with `reason` and `breach_type`) and its code never runs. The model can't talk its way past this: the check is in the tool itself.
- `cost_usd` (a number, or a function of the tool's arguments) is **reserved** before the call and charged after, so five parallel $40 refunds against a $100 budget can't all go through: two do. A call that raises is released uncharged. One that times out is charged, because it may have happened.
- `approve=True` asks a person on the dashboard before each call (see `request_approval` above). The dashboard can also require approval for a tool, and the SDK then asks for it.
- **Guards fail closed:** if Fences can't be reached, or doesn't support guarded tools yet, the tool is blocked. In local mode the SDK applies the same rules itself, and `approve=True` is always denied, as there's no one to ask.

`timeout_s` works on any tool, guarded or not: past it, the call raises `TimeoutError`. An async tool is cancelled; a sync one can't be, so it finishes in a background thread while the agent moves on.

**MCP tools** (from 0.7.0): wrap an MCP `ClientSession` and every `call_tool` is recorded, with no decorator per tool. The tools you name are guarded as above:

```python
session = agentfences.mcp.wrap(session, guard=["send_email"], cost_usd={"refund": lambda args: args["amount"]})
```

`guard=True` guards every tool, and `approve=[...]` names tools a person approves first. A result with `isError` is recorded as a failed call and still comes back to the agent.

## Evidence: tool calls and model calls

On-call can only explain what was recorded. Fences records two kinds of call on the run automatically, alongside your `log_decision()` entries.

**Tool calls.** Decorate your agent's tools:

```python
@agentfences.tool
def web_search(query: str, limit: int = 5) -> list: ...

@agentfences.tool(name="fetch")
async def fetch_page(url: str) -> str: ...
```

Each call records the tool's name, its argument names (`query, limit`), whether it succeeded (and the error if not) and how long it took. Exceptions still reach your code, and outside a governed run the tool is just called.

**Argument values stay in your process by default** (from 0.9.0). `init(tool_arguments="full")` records a short summary of the values too (`query='cats', limit=5`, each value shortened, 300 characters at most), and `"none"` records neither. A guarded tool's check and an approval request still send the values, since dashboard rules and the person approving need them; the `redact` hook can change or drop those.

**Model calls.** Pass `instrument=True` to record every OpenAI and Anthropic call made inside a governed run, and precheck it against the budget, with no other code changes:

```python
agentfences.init(api_key="fc_...", endpoint="https://...", instrument=True)
```

Each call records the model, tokens (including cache reads and writes), cost, latency, and the error and status code if it failed (a 429 rate limit, say). It doesn't count as a checkpoint, so keep calling `checkpoint(response)` where limits should be checked. Streamed calls are recorded without token counts.

**Budgets are prechecked.** In a run with a budget, each instrumented call, and each call made through a framework integration, is checked before it's sent. If its worst-case cost could take the run past the budget, it raises `FencesStop` (`budget_exceeded`) and never reaches the provider:

```python
try:
    resp = client.chat.completions.create(model="gpt-4o", messages=msgs, max_tokens=1000)
except agentfences.FencesStop as stop:
    return stop.message  # "I can't make another model call without risking going over my budget ..."
```

The worst case is the request's input, estimated high, plus its output cap at the output rate. The cap is `max_tokens` if you set it, otherwise the model's whole output limit (16,384 tokens for gpt-4o), so **set `max_tokens` on calls in runs with small budgets**. Each call's worst case is held while it's in flight, so parallel calls can't overspend together. Calls you make without instrumentation are only checked afterwards, by `checkpoint()`. See [ENFORCEMENT.md](ENFORCEMENT.md).

Both kinds of call are recorded as spans named by the OpenTelemetry GenAI conventions (`chat gpt-4o`, `execute_tool web_search`, with `gen_ai.*` attributes plus Fences' `fences.cost_usd`). They're kept on the run (`get_active_run().events`, newest 1,000) and, in cloud mode, sent to Fences in the background in batches. They pass through the `redact` hook first as `tool_call` (`name`, `args`, `error`) and `llm_call` (`model`, `error`) events. A Fences server that doesn't accept them yet gets a single warning and nothing else changes.

**Error categories, fallbacks and retries** (from 0.10.0). Every failed call's span carries `fences.error.category`: `rate_limit`, `overloaded`, `timeout`, `auth`, `bad_request`, `server`, `network`, `cancelled`, `blocked` (Fences refused it), `tool_error`, `model_error` or `unknown`. It's read from the HTTP status and the exception's class names, so it works for OpenAI, Anthropic, Gemini, `requests` and `httpx` errors alike (`agentfences.categorize(exc)` gives you the same answer). A run that ends in an error sends its category too, in a `fences.run.error` span. When you switch models, say so:

```python
try:
    resp = client.chat.completions.create(model="gpt-4o", messages=msgs)
except openai.RateLimitError as e:
    agentfences.fallback("gpt-4o", "gpt-4o-mini", e)   # a `fallback gpt-4o→gpt-4o-mini` span, reason "rate_limit"
    resp = client.chat.completions.create(model="gpt-4o-mini", messages=msgs)
```

With `instrument=True`, a model call made right after a failed one also carries `fences.retry.attempt` (1, 2, …) and `fences.retry.of` (the model that failed). LangChain's `with_fallbacks` isn't recorded as a fallback: its callbacks can't tell which `with_fallbacks` a failed call belonged to, so call `fallback()` where you choose the next model.

## Context, errors and redaction

Tag runs so on-call can see which deploy and which customer a run belongs to:

```python
agentfences.init(api_key="fc_...", endpoint="https://...", environment="prod", release="v1.4.2")

with agentfences.context(user_id="u_123", session_id="s_9", trace_id=span_id):
    await support_agent(question)   # every run started in here carries these values
```

Blocks nest (inner values win), and `get_active_run().context` shows a run's values from inside the agent.

**Tags** (from 0.10.0) label an agent's runs for filtering and grouping on the dashboard. Set them for every run in `init()`, and per agent in `@governed` (its values win):

```python
agentfences.init(api_key="fc_...", endpoint="https://...", tags={"pipeline": "pcr", "team": "ops"})

@governed(budget_usd=0.50, tags={"team": "billing", "stage": "triage"})   # this agent's runs: pipeline=pcr, team=billing, stage=triage
async def triage_agent(ticket): ...
```

Up to 20 keys of `a-z`, `0-9`, `_ . -` (40 characters at most), each value a string of 100 characters at most; anything else raises at `init()` or when the decorator is applied. Tags are metadata, so `capture="metadata"` keeps them. They go to Fences in the run's context as `tag.<key>` (the `redact` hook sees them there), and `get_active_run().tags` shows them.

When a governed run raises, Fences records the exception type, message and the last 15 stack frames with the run, and its error reads `ValueError: page 7 returned 403` rather than just the message. The exception still reaches your code as usual.

Everything that leaves your process (a run's context, decisions, and a failed run's error) passes through an optional `redact` hook first. Return the event, changed or not, or `None` to drop it:

```python
def redact(event):
    if event["type"] == "decision":
        event["reasoning"] = EMAIL.sub("[email]", event["reasoning"])
    return event

agentfences.init(api_key="fc_...", endpoint="https://...", redact=redact)
```

Events have a `type` of `run_start` (`context`), `decision` (`reasoning`, `action`), `guard` (`tool`, `arguments` of a guarded call: dropping it still lets the check happen, without arguments), `span` (a tool or model call: change its `attributes`, e.g. `gen_ai.tool.call.arguments` or `fences.error.message`) or `run_end` (`status`, `error`, `exception`). If the hook raises, that event is dropped rather than sent unredacted, and a warning is logged once. Runs still start and end, so limits keep working.

### Handoffs between agents

When one governed agent hands work to another over HTTP, add `handoff_headers()` to the call, and start the receiving run inside `handed_off(...)`:

```python
# the sender, inside its governed run
requests.post(summarizer_url, json=job, headers=agentfences.handoff_headers())

# the receiver
@app.post("/summarize")
async def summarize(request: Request):
    with agentfences.handed_off(request.headers):
        return await summarizer(await request.json())
```

Or name the parent on the decorator: `@governed(budget_usd=0.5, parent=lambda request: request.headers)`. Fences links the runs into a chain, shows who hands work to whom, and follows handoffs when it says what a failure affects. The headers are W3C `traceparent` and `X-Fences-Parent-Run`. A link is what the agent said, never proof: nothing is allowed because of it.

### Metadata only: for regulated data

**Recommended for regulated data (healthcare, finance) and anything personal.** `capture="metadata"` (TypeScript: `capture: "metadata"`) keeps everything the agent or its users wrote in your process, and still sends what on-call and analytics need:

```python
agentfences.init(api_key="fc_...", endpoint="https://...", capture="metadata", environment="prod")
```

| Sent | Not sent |
|---|---|
| Tool names, models, tokens, cost, timings, statuses, steps | Tool call arguments (as if `tool_arguments="none"`) |
| Context keys, and `environment` and `release` values | Other context values (sent as `""`) |
| That a decision happened, and its length (a `fences.decision` span) | Decision reasoning and action |
| Error type, category and HTTP status, and the stack's file, line and function | Error messages |

It runs before the `redact` hook, which sees only what it kept, so the two work together and a hook can't send back what was dropped. Two things still go out as they do today, because Fences needs them to work: a guarded tool's check carries its arguments (dashboard rules match on them), and an approval request carries its reason (the person approving reads it). Use the `redact` hook to change or drop the guard's arguments, and keep approval reasons free of personal data. The default, `capture="full"`, sends everything as before.

To keep named fields out of those too, mask them. They're sent as `"[masked]"` (at any depth, any case, inside dicts, lists, dataclasses, namedtuples and pydantic models) in a guarded tool's check, an approval request and `tool_arguments="full"` spans, while the tool itself still gets the real values:

```python
agentfences.init(api_key="fc_...", capture="metadata", mask=["patient_name", "dob", "address"])
```

If your team is marked sensitive in the Fences dashboard's Settings, the SDK switches to `capture="metadata"` from that team's first run start reply on, whatever `init` says (nothing from the server can loosen it). Set `capture="metadata"` in code as well: the very first run start's context goes out before the reply arrives (the server scrubs it).

TypeScript: `mask: ["patient_name", ...]`, for fields of object arguments. Masking runs before the `redact` hook. Arguments given as text that isn't a JSON object (some LangChain tools) are sent as `"[masked]"` whole when a mask is set.

### Feedback and outcomes

Label a run from your own code once you know how it went: a user's thumbs-down, a reviewer's verdict, or a business result that lands hours later. Both work after the run ended, from any process, given its id (`get_active_run().run_id` while it runs):

```python
agentfences.feedback(run_id, "bad", reason="wrong_code", note="billed A0429, chart says A0427")
agentfences.outcome(run_id, "ticket_reopened", True)
agentfences.outcome(run_id, "qa_score", 0.62)
```

`reason` and `key` are labels (1 to 40 of a-z, 0-9, `_ . -`); an outcome's value is a bool, a number or a string of up to 100 characters. They're sent as `fences.feedback` and `fences.outcome` spans on the run, in the background, and retried for about a minute if Fences is rate limiting or unreachable (honoring `Retry-After`); `flush()` before a short script exits. With `capture="metadata"` the `note` stays in your process; reasons, keys and values are sent in every mode, like tags, so keep personal data out of them. TypeScript: `feedback(runId, "bad", { reason, note })`, `outcome(runId, key, value)`.

### Local trace export

`export="file:///path/to/dir"` (from 0.10.0) also writes every event that leaves the process, as sent (after `capture` and the `redact` hook), as JSON lines to `{dir}/{agent}/{YYYY-MM-DD}.jsonl` (UTC date): one line per run start, span, decision and run end, each with its `run_id`. It works in `local_only=True` mode too, so you can keep a trace without a server:

```python
agentfences.init(local_only=True, capture="metadata", export="file:///var/log/fences")
```

Lines are written in the background; a failed write logs one warning and never reaches the agent. `agentfences.flush()` waits for them.

### Store and forward

Decisions and spans go to Fences in the background. Without a spool they wait in memory, so a network outage or a crash loses them. `spool="path"` (from 0.11.0) keeps them in that file until the server has them:

```python
agentfences.init(api_key="fc_...", endpoint="https://...", spool="/var/lib/my-agent/fences.spool")
```

- A network error, a `429` or `5xx` keeps them, to send again in order. After a restart, the next `init()` with the same file sends what's left.
- Each carries its own id (`decision_id`, `span_id`), so a resend is stored once, and its own time: the dashboard puts it where it happened, marked "arrived late", and nobody is paged for it.
- The file is readable by its owner only (`0600`) and holds at most `spool_max_bytes` (64 MB by default). Past that, the oldest go first.
- It holds what would be sent: after `capture` and the `redact` hook.

## Modes

**Local (free)** — governance runs entirely in-process. No account, no backend, no API key.
```python
agentfences.init(local_only=True)
```

**Cloud (coming soon)** — persistent audit trails, live dashboard, server-authoritative enforcement. Same code, one line changes.
```python
agentfences.init(api_key="fc_...", endpoint="https://your-fences-instance.com")
```

In cloud mode the backend is authoritative: it sees spend from every process sharing a run, so one process can't overspend because it didn't see another's spend. On Fences Cloud, a limit raised from the dashboard lets the run's next `checkpoint()` pass, so a fenced agent can resume. Backend calls run off the event loop and `log_decision()` never blocks; decisions are sent in the background and flushed at exit (call `agentfences.flush()` yourself before a serverless handler returns).

If the backend can't be reached, limits are enforced locally and a warning is logged once per run. To treat an unreachable backend as a breach instead:
```python
agentfences.init(api_key="fc_...", endpoint="https://...", fail_closed=True)
```

**Use HTTPS.** `endpoint` must be an `https://` URL unless the server is on the same machine (`localhost`, `127.0.0.1`, `::1`): over plain HTTP anyone on the network path could read the API key and rewrite the server's replies, limits included. For a trusted private network, `init(..., allow_http=True)` permits it (from 0.9.1). The server is authoritative for limits, so a reply can raise a budget (that's how the dashboard lets a fenced run carry on), but it can't make a budget set in code unlimited.

A rejected API key raises `agentfences.FencesAuthError` (a `PermissionError`) when a run starts, before any agent code runs. A key revoked during a run ends it at its next checkpoint with `fences_unreachable`, and blocks its guarded tools.

**When Fences is down.** Agents keep working, and keep their limits:

- Each call to Fences times out after 3 seconds. After 3 failed calls in a row (no connection, a timeout or a 5xx; a 429 is the server pushing back, not an outage), the SDK stops calling for about 30 seconds and then lets one call through to test the server (a circuit breaker). An outage costs at most a few slow steps, not 3 seconds on every step.
- Meanwhile checkpoints are enforced locally with the numbers the SDK last had (or end the run with `fences_unreachable` under `fail_closed=True`), guarded tools are blocked, approvals are denied, and heartbeats back off with jitter.
- A checkpoint that hits a connection error is sent once more, with the same `step_id`, so the server counts it once. That's only on servers that show they deduplicate steps; a timeout is never retried.
- Overshoot during a network split: up to one step per process for a limit the server enforces across processes (a daily cap shared with other runs, say), plus any model call that wasn't checked before it was sent. Guarded tools never overshoot: they're blocked.
- Records that were never sent (decisions, tool and model calls) are lost if the process crashes. Limits aren't affected.
- Redirects aren't followed: a redirect from the endpoint reads as no answer, so the API key never goes to another host (from 0.9.1).

**Overhead per step.** Local mode: about 5 microseconds for `checkpoint(response)` in Python, under 1 in TypeScript. Cloud mode adds one round trip to your Fences server per checkpoint (off the event loop in async agents). Decisions and call records are sent in the background and never add to a step.

**Serverless and short-lived processes.** Call `agentfences.flush()` (TypeScript: `await flush()`) before the handler returns: it sends queued records and lets `on_stop` / `on_quarantine` hooks finish. Behind an HTTP proxy, `requests` (Python) reads `HTTPS_PROXY` and `NO_PROXY` as usual; Node's built-in `fetch` doesn't, so pass a dispatcher yourself if you need a proxy there.

## Project layout

```
fences/
├── docs/       landing page
├── sdk/        agentfences Python package
└── sdk-js/     agentfences TypeScript package (npm)
    └── agentfences/
```

## License

MIT
