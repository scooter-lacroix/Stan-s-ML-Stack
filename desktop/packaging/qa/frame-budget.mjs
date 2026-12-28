// Gate the user's actual input and navigation, not the idle tail of a fixed
// interval sample. This gate measures rAF in the hosted software WebView; it
// is neither a physical display certification nor an application frame cap.
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {pathToFileURL} from "node:url";
import {analyzeScrollTrace} from "./scroll-trace.mjs";

const slot = Math.ceil(1_000 / 60); // WebKit returns millisecond-quantized rAF timestamps.
function activeTrace(sample, label) {
  const raw = sample?.phaseTrace?.fullWorkload;
  assert.ok(Number.isInteger(raw?.count) && raw.count >= 2, label + ": missing active frame samples");
  const b = sample.phaseTrace.activeFrameBoundariesMs;
  assert.ok(b && [b.first,b.workloadStart,b.workloadEnd,b.last].every(Number.isFinite)
    && b.first < b.workloadStart && b.workloadStart < b.workloadEnd && b.workloadEnd <= b.last,
    label + ": actual frames do not bracket the complete navigation and typing workload");
  const events = sample.observedEvents ?? [];
  assert.ok(events[0]?.at === b.workloadStart && events.every(({at},index) =>
    Number.isFinite(at) && at <= b.workloadEnd && (index===0 || at>=events[index-1].at)),
    label + ": observed inputs do not match the recorded active frame boundaries");
  for (const name of ["p50","p95","p99","max"]) {
    assert.ok(Number.isFinite(raw.percentilesMs?.[name]) && raw.percentilesMs[name] >= 0, label + ": invalid " + name);
  }
  const {p50,p95,p99,max} = raw.percentilesMs;
  assert.ok(p50 <= p95 && p95 <= p99 && p99 <= max, label + ": inconsistent frame distribution");
  assert.ok(Number.isInteger(raw.above34Ms) && raw.above34Ms >= 0 && raw.above34Ms <= raw.count,
    label + ": missing count of long frames");
  assert.equal(raw.above34Ms > 0, max > 2 * slot, label + ": inconsistent long-frame count");
  const counts = new Map();
  for (const {phase} of events) counts.set(phase,(counts.get(phase) ?? 0) + 1);
  for (const phase of ["navigation-click:components","navigation-click:overview","overview-reentry","beforeinput","input"]) {
    assert.ok(counts.get(phase) >= 4, label + ": incomplete navigation or typing workload (" + phase + ")");
  }
  return {count:raw.count,p50,p95,p99,max,overTwoSlots:raw.above34Ms};
}

function displayScroll(evidence) {
  const {fullWorkload,movements,trustedWheels,motionSpanMs} = analyzeScrollTrace(evidence);
  return {count:fullWorkload.count,...fullWorkload.percentilesMs,overTwoSlots:fullWorkload.above34Ms,
    aboveOne60HzInterval:fullWorkload.aboveOne60HzInterval,aboveTwo60HzIntervals:fullWorkload.aboveTwo60HzIntervals,
    trustedWheels,movements,motionSpanMs};
}

const passesFrameBudget = sample => sample.p95 <= slot && sample.p99 <= slot && sample.overTwoSlots === 0;

export function assess(evidence) {
  const app = activeTrace(evidence?.pureFrameInteraction,"product");
  const control = activeTrace(evidence?.controls?.simpleInteractive,"matched minimal WebView");
  assert.ok(!evidence?.scrollErrors?.product,"product: actual X11 wheel observation failed: " + evidence?.scrollErrors?.product);
  const scroll = displayScroll(evidence?.scrollInteraction);
  let scrollControl = null;
  let scrollControlError = evidence?.scrollErrors?.simpleControl ?? null;
  if (!scrollControlError && evidence?.controls?.simpleScroll) {
    try { scrollControl = displayScroll(evidence.controls.simpleScroll); }
    catch (error) { scrollControlError = error.message; }
  }
  const navigationPasses = passesFrameBudget(app);
  const scrollPasses = passesFrameBudget(scroll);
  return {passes:navigationPasses && scrollPasses,navigationPasses,scrollPasses,app,control,scroll,scrollControl,scrollControlError,slot};
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const result = assess(JSON.parse(await readFile(process.argv[2],"utf8")));
  const format = trace => trace.count + " active frames; p50/p95/p99/max " +
    [trace.p50,trace.p95,trace.p99,trace.max].join("/") + " ms; " + trace.overTwoSlots + " >34 ms";
  const scrollFormat = trace => format(trace) + "; " + trace.trustedWheels + " trusted wheel events / " +
    trace.movements.downPx + " px down and " + trace.movements.upPx + " px up; crossings >1/>2 ideal periods " +
    trace.aboveOne60HzInterval + "/" + trace.aboveTwo60HzIntervals;
  console.log("Installed AppImage navigation/typing, software WebKit: " + format(result.app));
  console.log("Matched minimal WebView navigation (diagnostic only): " + format(result.control));
  console.log("Installed AppImage actual X11 wheel, software WebKit: " + scrollFormat(result.scroll));
  if (result.scrollControl) console.log("Matched equally-scrollable WebView (diagnostic only): " + scrollFormat(result.scrollControl));
  else if (result.scrollControlError) console.warn("Matched scroll control unavailable (diagnostic only): " + result.scrollControlError);
  console.log("Target for both active product workloads: p95 and p99 <= " + result.slot +
    " ms and no interval >34 ms. Ideal-period crossing counts use coarse rAF timestamps; physical presentation is unverified.");
  if (!result.passes) {
    console.error("Release blocked: 60-Hz budget missed by " +
      [result.navigationPasses ? null : "navigation/typing",result.scrollPasses ? null : "actual wheel scrolling"].filter(Boolean).join(" and ") + ".");
    process.exitCode = 1;
  }
}
