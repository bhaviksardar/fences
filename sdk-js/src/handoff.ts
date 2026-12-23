/**
 * Handoffs between agents (PROTOCOL.md, POST /api/runs/start: Handoffs).
 *
 * The agent handing work on adds handoffHeaders() to its outgoing call; the one receiving it starts its run inside
 * handedOff(request.headers, fn), or with governed(fn, { parent }), so its run names the run that sent the work and the
 * trace it carries. What a run says about its parent is shown by Fences, never trusted: anything that can call the
 * receiver can set these headers. Nothing is allowed or refused because of them.
 */
import { randomBytes } from "node:crypto";
import * as events from "./events.js";
import { getActiveRun } from "./run.js";

export const PARENT_KEY = "fences.parent_run_id", TRACE_KEY = "fences.trace_id";  // reserved context keys
export const PARENT_HEADER = "X-Fences-Parent-Run";
const TRACEPARENT = /^00-([0-9a-f]{32})-[0-9a-f]{16}-[0-9a-f]{2}$/;

/** Where handed-on work came from: an incoming call's headers (a Headers, a plain object, entries), or a parent run's id. */
export type HandoffSource = string | { get(name: string): string | null } | Record<string, unknown> | Iterable<[string, string]> | null | undefined;

/**
 * Headers for a call that hands work to another governed agent: the W3C traceparent (this run's trace, started here
 * if it has none) and this run's id. Outside a governed run, none.
 *
 *     await fetch(summarizerUrl, { method: "POST", headers: { ...handoffHeaders(), "Content-Type": "application/json" }, body })
 */
export function handoffHeaders(): Record<string, string> {
  const run = getActiveRun();
  if (!run) return {};
  run.traceId ??= run.context[TRACE_KEY] ?? randomBytes(16).toString("hex");
  return { traceparent: `00-${run.traceId}-${randomBytes(8).toString("hex")}-01`, [PARENT_HEADER]: run.runId };
}

function header(source: Exclude<HandoffSource, string | null | undefined>, name: string): unknown {
  if (typeof (source as { get?: unknown }).get === "function" && !(source instanceof Map)) return (source as { get(n: string): string | null }).get(name);
  const entries = Symbol.iterator in source ? [...(source as Iterable<[string, string]>)] : Object.entries(source);
  return entries.find(([k]) => String(k).toLowerCase() === name.toLowerCase())?.[1];
}

/** The reserved context keys from where the work came from; anything unrecognised is left out. */
export function parentContext(source: HandoffSource): Record<string, string> {
  if (!source) return {};
  if (typeof source === "string") return { [PARENT_KEY]: source.slice(0, 128) };
  const out: Record<string, string> = {};
  const parent = header(source, PARENT_HEADER);
  if (typeof parent === "string" && parent.trim()) out[PARENT_KEY] = parent.trim().slice(0, 128);
  const m = TRACEPARENT.exec(String(header(source, "traceparent") ?? "").trim());
  if (m && m[1] !== "0".repeat(32)) out[TRACE_KEY] = m[1];
  return out;
}

/**
 * Runs started inside fn name the run that handed them this work:
 *
 *     app.post("/summarize", (req, res) => handedOff(req.headers, () => summarizer(req.body)).then(r => res.json(r)))
 */
export function handedOff<T>(source: HandoffSource, fn: () => T): T {
  return events.context(parentContext(source), fn);
}
