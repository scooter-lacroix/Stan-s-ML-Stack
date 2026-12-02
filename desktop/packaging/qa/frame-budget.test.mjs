import assert from "node:assert/strict";
import test from "node:test";
import {assess} from "./frame-budget.mjs";

const trace = (p95=17,p99=17,max=24) => ({
  observedEvents:Array.from({length:4},() => ["navigation-click:components","navigation-click:overview","overview-reentry","beforeinput","input"].map(phase => ({phase}))).flat(),
  percentilesMs:{p95:16,p99:16},
  phaseTrace:{fullWorkload:{count:100,percentilesMs:{p50:16,p95,p99,max},above34Ms:Number(max>34)}}
});
const evidence = (app,control=trace()) => ({pureFrameInteraction:app,controls:{simpleInteractive:control}});
test("active product frame tails, not idle frames or a minimal baseline, decide readiness",()=>{
  assert.equal(assess(evidence(trace())).passes,true);
  assert.equal(assess(evidence(trace(22,33,43),trace(24,55,56))).passes,false);
  assert.equal(assess(evidence(trace(17,17,44))).passes,false);
  assert.equal(assess(evidence(trace(17,19,23))).passes,false);
});
test("empty/corrupt samples or missing real navigation never qualify",()=>{
  const missing=trace(); missing.observedEvents.pop();
  assert.throws(()=>assess(evidence(missing)),/incomplete/);
  const mismatch=trace(); mismatch.phaseTrace.fullWorkload.above34Ms=1;
  assert.throws(()=>assess(evidence(mismatch)),/inconsistent/);
  assert.throws(()=>assess(evidence(trace(),{})),/missing active/);
});
