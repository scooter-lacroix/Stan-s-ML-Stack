// Only records previously admitted by the private Sysprof reader. A
// zero-duration mark can denote an unpaired phase end or a point marker;
// it is not elapsed timing evidence, even if its phase name is allowed.
import assert from "node:assert/strict";

export function summarizeRendererPhases(tsv) {
  const timings=new Map(), untimed=new Map();
  for (const line of tsv.split("\n")) {
    if (!line) continue;
    // A mark reader line is the fixed process class, exact phase, then
    // a nonnegative integer duration in nanoseconds; no message contents.
    const row=/^(WebKit \(Web\))\t([A-Za-z]+)\t(0|[1-9][0-9]*)$/.exec(line);
    assert.ok(row,"Invalid scoped WebKit mark row");
    const key=row[1]+"/"+row[2], ns=Number(row[3]);
    assert.ok(Number.isSafeInteger(ns),"Invalid scoped WebKit mark duration");
    if (ns===0) {
      untimed.set(key,(untimed.get(key)??0)+1);
      continue;
    }
    if (!timings.has(key)) timings.set(key,[]);
    timings.get(key).push(ns);
  }
  const marks=Object.fromEntries(Array.from(timings,([key,times])=>{
    times.sort((a,b)=>a-b);
    const q=p=>times[Math.ceil(times.length*p)-1]/1e6;
    return [key,{count:times.length,p50Ms:q(.5),p95Ms:q(.95),p99Ms:q(.99),maxMs:q(1)}];
  }));
  return {marks,zeroDurationMarks:Object.fromEntries(untimed)};
}

export function timedProfileStatus(samples,supportedSeries) {
  const profiled=samples.filter(sample=>sample.profiled);
  assert.ok(profiled.length>0,"No profiled native run was observed");
  const timed=profiled.filter(sample=>Object.keys(sample.marks).length>0);
  if (timed.length===profiled.length) return "observed";
  if (timed.length) return "incomplete-marks";
  if (profiled.some(sample=>Object.keys(sample.zeroDurationMarks).length>0)) return "untimed-markers-only";
  return supportedSeries?"no-allowed-marks":"unsupported-phase-map";
}
