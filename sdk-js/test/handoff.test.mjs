// Handoffs between agents: headers out of a run, read back (any case, Headers or a plain object) into the next run's
// context; a bad trace is left out; the trace goes on unchanged; metadata mode keeps the ids.
import { test } from "node:test";
import assert from "node:assert/strict";
import * as af from "../dist/index.js";
import { parentContext } from "../dist/handoff.js";
import { metadataOnly } from "../dist/events.js";

const TRACE = "4bf92f3577b34da6a3ce929d0e0e4736";

test("handoffs: headers read into the next run, the trace handed on", async () => {
  af.init({ localOnly: true });
  assert.deepEqual(af.handoffHeaders(), {}, "outside a run");
  assert.deepEqual(parentContext({ TRACEPARENT: `00-${TRACE}-00f067aa0ba902b7-01`, "x-fences-parent-run": " r-1 " }),
    { "fences.parent_run_id": "r-1", "fences.trace_id": TRACE });
  assert.deepEqual(parentContext(new Headers({ traceparent: `00-${TRACE}-00f067aa0ba902b7-01` })), { "fences.trace_id": TRACE }, "a fetch Headers");
  assert.deepEqual(parentContext({ traceparent: `00-${"0".repeat(32)}-00f067aa0ba902b7-01` }), {}, "an all-zero trace isn't one");
  assert.deepEqual(parentContext({ traceparent: "garbage" }), {});
  assert.deepEqual(parentContext("r-9"), { "fences.parent_run_id": "r-9" });
  const seen = {};
  const child = af.governed(async () => { seen.ctx = { ...af.getActiveRun().context }; seen.out = af.handoffHeaders(); },
    { name: "child", budgetUsd: 0.1, parent: h => h });
  await child({ traceparent: `00-${TRACE}-00f067aa0ba902b7-01`, "X-Fences-Parent-Run": "r-1" });
  assert.equal(seen.ctx["fences.parent_run_id"], "r-1");
  assert.equal(seen.out.traceparent.split("-")[1], TRACE, "the trace goes on");
  assert.notEqual(seen.out["X-Fences-Parent-Run"], "r-1");
  await af.handedOff({ "X-Fences-Parent-Run": "r-2" }, () => child(null));
  assert.equal(seen.ctx["fences.parent_run_id"], "r-2", "handedOff() around the call");
  const sent = metadataOnly({ type: "run_start", context: { "fences.parent_run_id": "r-1", user_id: "u9" } });
  assert.deepEqual(sent.context, { "fences.parent_run_id": "r-1", user_id: "" }, "metadata mode keeps the ids");
});
