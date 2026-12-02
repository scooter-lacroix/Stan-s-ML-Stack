import test from "node:test";
import assert from "node:assert/strict";
import {summarizePresentMon} from "./windows-native-presentmon.mjs";

const header = "Application,ProcessID,SwapChainAddress,PresentMode,CPUStartQPCTime,DisplayLatency,DisplayedTime";
const target = {pid:41,role:"gpu-process"};
const motion = {observedMovement:true,qpcStartMs:10000,qpcEndMs:14600};
const row = (time,displayed=16.667,swapchain="0xAB",pid=41) =>
  "msedgewebview2.exe," + pid + "," + swapchain + ",Composed: Flip," + time + ",11," + displayed;
const representative = (chain="0xAB") => Array.from({length:145},(_,i)=>row(10100+i*27,16.667,chain));
const analyze = rows => summarizePresentMon([header,...rows].join("\r\n"),target,motion);

test("display-frame analysis excludes out-of-window and partially displayed frames",()=>{
  const result = analyze([row(1,400), ...representative(),row(14597,120),row(14700,200), row(10500,"NA")]);
  assert.equal(result.verified,true);
  assert.equal(result.displayedIntervalsMs.length,145);
  assert.equal(result.notDisplayedRowsWhileActive,1);
  assert.equal(result.frameTimeMs.p95,16.667);
});

test("rejects unowned PIDs, ambiguous chains, sparse timing and fake activity",()=>{
  assert.equal(analyze([...representative(), row(1,16.667,"0xAB",99)]).verified,false);
  assert.equal(analyze([...representative(), ...representative("0xBC")]).verified,false);
  assert.equal(analyze(representative().slice(0,12)).verified,false);
  assert.equal(summarizePresentMon([header,...representative()].join("\n"),target,{...motion,observedMovement:false}).verified,false);
});
