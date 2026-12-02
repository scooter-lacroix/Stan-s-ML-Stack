import test from "node:test";
import assert from "node:assert/strict";
import {assessWindows} from "./windows-native-frame-gate.mjs";

const clean = () => ({functional:{verified:true},cold:{startupWindow:{verified:true,firstUsable:{window:{
  identity:{title:"Rusty Stack",pid:240},withinWorkArea:true,clientWidth:600,clientHeight:480,effectiveMinWidth:600,effectiveMinHeight:480
}}}}});
const fast = () => Array(100).fill(16.666);
const cdp = () => ({verified:true,elapsedMs:2800,completedNavigationPairs:9,framesMs:fast()});

test("does not turn successful UIA with absent attributable timestamps into a frame pass",()=>{
  const result = assessWindows({...clean(),debugger:{unavailable:"private endpoint absent"},presentMon:{reason:"no owned CSV"}});
  assert.equal(result.passed,false);
  assert.equal(result.measured,false);
  assert.match(result.reason,/no owned CSV.*private endpoint absent/);
});

test("scores only validated active data; prefer actual attributable ETW to a scheduling proxy",()=>{
  const evidence={...clean(),debugger:{matchedTarget:true},interaction:cdp()};
  assert.equal(assessWindows(evidence).passed,true);
  evidence.interaction.completedNavigationPairs=1;
  assert.throws(()=>assessWindows(evidence),/sustained active navigation/);
  evidence.interaction=cdp();
  evidence.presentMon={verified:true,motion:{observedMovement:true,presses:58,qpcStartMs:200,qpcEndMs:4770},
    target:{pid:351,role:"gpu-process"},swapchain:"0x00AB54",observedInteractiveSpanMs:2960,
    displayedIntervalsMs:[...fast(),55]};
  const measured = assessWindows(evidence);
  assert.equal(measured.passed,false);
  assert.equal(measured.measured,true);
  assert.match(measured.source,/PresentMon/);
  evidence.presentMon.displayedIntervalsMs = Array(100).fill(16.9);
  assert.equal(assessWindows(evidence).passed,false,"fractional-millisecond OS presents must not get a rounded 17 ms browser budget");
  evidence.presentMon.displayedIntervalsMs = Array(100).fill(16.667);
  assert.equal(assessWindows(evidence).passed,true);
});

test("initial helper, undersized, or zero-client HWND cannot accidentally qualify",()=>{
  const evidence=clean();
  assert.throws(()=>assessWindows({...evidence,cold:{}}),/usable first-window/);
  const window=evidence.cold.startupWindow.firstUsable.window;
  window.clientWidth=0;
  assert.throws(()=>assessWindows(evidence),/usable first-window/);
  window.clientWidth=600;
  window.identity.title="GDI+ Window";
  assert.throws(()=>assessWindows(evidence),/usable first-window/);
});
