/**
 * Decisions and spans go to the server in the background, in order, so logDecision() and
 * recorded calls never wait on a network round trip. Consecutive spans of a run go together.
 */
import type { FencesClient } from "./client.js";
import type { Span } from "./run.js";

const SPAN_BATCH = 50;
const LABELS = ["fences.feedback", "fences.outcome"];  // one-shot judgments of a run, sent once: retried until delivered
const LABEL_TRIES = 7;  // about a minute of backoff (1, 2, 4 … 32 s), past the breaker's 30 s
const LABEL_RETRY_MS = 90_000;  // however long the server's Retry-After asks for, the outbox isn't held longer
const MAX_QUEUED = 10_000;  // a slow server can't make a runaway agent eat memory; extra items are dropped
type Item = { kind: "decision"; client: FencesClient; runId: string; body: Record<string, unknown> }
  | { kind: "span"; client: FencesClient; runId: string; span: Span };
const queue: Item[] = [];
let draining: Promise<void> | null = null;
/** Off once a server says it has no spans endpoint. */
export let spansSupported = true;
export const resetSpans = (): void => { spansSupported = true; };

export function enqueue(item: Item): void {
  if (queue.length >= MAX_QUEUED) return;
  queue.push(item);
  draining ??= drain().finally(() => { draining = null; });
}

/** Wait up to timeoutMs for everything queued to be sent. */
export async function wait(timeoutMs: number): Promise<void> {
  if (draining) await Promise.race([draining, new Promise((r) => setTimeout(r, timeoutMs).unref())]);
}

async function drain(): Promise<void> {
  while (queue.length) {
    const item = queue.shift()!;
    try {
      if (item.kind === "decision") {
        await item.client.logDecision(item.runId, item.body);
        continue;
      }
      const batch = [item.span];
      while (queue[0]?.kind === "span" && queue[0].runId === item.runId && batch.length < SPAN_BATCH) {
        batch.push((queue.shift() as Extract<Item, { kind: "span" }>).span);
      }
      if (!spansSupported) continue;
      let resp = await item.client.logSpans(item.runId, batch);
      const labels = batch.some((s) => LABELS.includes(s.name));
      const giveUp = Date.now() + LABEL_RETRY_MS;
      for (let n = 0; labels && retryable(resp) && n < LABEL_TRIES - 1 && Date.now() < giveUp; n++) {
        const after = Number(resp.retry_after);  // absent, or an HTTP date: back off on our own
        const ms = resp.retry_after != null && Number.isFinite(after) ? Math.min(Math.max(after, 0), 60) * 1000 : 1000 * 2 ** n;
        // ponytail: holds the outbox meanwhile; the server is pushing back anyway. Unref'd: it doesn't keep a script alive
        await new Promise((ok) => setTimeout(ok, Math.min(ms, Math.max(giveUp - Date.now(), 0))).unref());
        resp = await item.client.logSpans(item.runId, batch);
      }
      if (labels && retryable(resp)) console.warn(`agentfences: couldn't deliver feedback or outcome labels for run ${item.runId}; they're lost`);
      if (resp.unsupported) {
        spansSupported = false;
        console.warn("agentfences: this Fences server doesn't accept tool and model call spans yet; " +
          "they're kept on the run locally but not sent");
      }
    } catch { /* never let delivery break the agent */ }
  }
}

/** No answer, rate limited or a server error: worth another try. Not a 4xx like an unknown run. */
const retryable = (resp: Record<string, unknown>): boolean =>
  "network_error" in resp || resp.status === 429 || Number(resp.status ?? 0) >= 500;
