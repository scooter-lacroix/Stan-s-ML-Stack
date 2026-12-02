// Gate the user's actual input and navigation, not the idle tail of a fixed
// interval sample. This gate measures rAF in the hosted software WebView; it
// is neither a physical display certification nor an application frame cap.
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {pathToFileURL} from "node:url";

const slot = Math.ceil(1_000 / 60); // WebKit returns millisecond-quantized rAF timestamps.
function activeTrace(sample, label) {
  const raw = sample?.phaseTrace?.fullWorkload;
  assert.ok(Number.isInteger(raw?.count) && raw.count >= 2, label + ": missing active frame samples");
  for (const name of ["p50","p95","p99","max"]) {
    assert.ok(Number.isFinite(raw.percentilesMs?.[name]) && raw.percentilesMs[name] >= 0, label + ": invalid " + name);
  }
  const {p50,p95,p99,max} = raw.percentilesMs;
  assert.ok(p50 <= p95 && p95 <= p99 && p99 <= max, label + ": inconsistent frame distribution");
  assert.ok(Number.isInteger(raw.above34Ms) && raw.above34Ms >= 0 && raw.above34Ms <= raw.count,
    label + ": missing count of long frames");
  assert.equal(raw.above34Ms > 0, max > 2 * slot, label + ": inconsistent long-frame count");
  const counts = new Map();
  for (const {phase} of sample.observedEvents ?? []) counts.set(phase,(counts.get(phase) ?? 0) + 1);
  for (const phase of ["navigation-click:components","navigation-click:overview","overview-reentry","beforeinput","input"]) {
    assert.ok(counts.get(phase) >= 4, label + ": incomplete navigation or typing workload (" + phase + ")");
  }
  return {count:raw.count,p50,p95,p99,max,overTwoSlots:raw.above34Ms};
}

export function assess(evidence) {
  const app = activeTrace(evidence?.pureFrameInteraction,"product");
  const control = activeTrace(evidence?.controls?.simpleInteractive,"matched minimal WebView");
  const passes = app.p95 <= slot && app.p99 <= slot && app.overTwoSlots === 0;
  return {passes,app,control,slot};
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const result = assess(JSON.parse(await readFile(process.argv[2],"utf8")));
  const format = trace => trace.count + " active frames; p50/p95/p99/max " +
    [trace.p50,trace.p95,trace.p99,trace.max].join("/") + " ms; " + trace.overTwoSlots + " >34 ms";
  console.log("Installed AppImage, software WebKit: " + format(result.app));
  console.log("Matched minimal WebView (diagnostic only): " + format(result.control));
  console.log("Target: active p95 and p99 <= " + result.slot + " ms, no interval >34 ms. Physical presentation is unverified.");
  if (!result.passes) {
    console.error("Release blocked: the measured app interaction did not sustain the 60-Hz frame budget.");
    process.exitCode = 1;
  }
}
