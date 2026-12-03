// This gate runs after evidence upload. Genuine function and native timing
// are separate: a usable UI is not evidence that Windows sustained 60 Hz.
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {pathToFileURL} from "node:url";
import {validateUiaFrameReceipt,validateUiaFrameViewport} from "./windows-native-uia-frames.mjs";

const ideal = 1000 / 60;

export function assessWindows(evidence) {
  const startup = evidence?.cold?.startupWindow;
  const first = startup?.firstUsable?.window;
  assert.ok(evidence?.functional?.verified && startup?.verified &&
    first?.identity?.title === "Rusty Stack" && Number.isInteger(first.identity.pid) &&
    first.withinWorkArea && first.clientWidth >= first.effectiveMinWidth && first.clientHeight >= first.effectiveMinHeight &&
    first.effectiveMinWidth > 0 && first.effectiveMinHeight > 0,
  "Installed Windows functional/usable first-window QA must pass before measuring frame readiness.");

  // Existing reports remain assessable offline. Current runs do not collect
  // presentation data, so a historical or mixed-in record cannot certify one.
  const presentationDeclared = Object.hasOwn(evidence,"presentation");
  const etw = presentationDeclared ? undefined : evidence.presentMon;
  const cdp = evidence.interaction;
  const uia = evidence.uiaFrame;
  let raw, source, slot;
  if (etw?.verified) {
    const motion = etw.motion;
    assert.ok(motion?.observedMovement && motion.presses >= 20 && motion.qpcEndMs-motion.qpcStartMs >= 3500 &&
      Number.isInteger(etw.target?.pid) && etw.target.pid > 0 &&
      ["gpu-process","renderer"].includes(etw.target?.role) && /^0x[0-9a-f]+$/i.test(etw.swapchain) &&
      etw.observedInteractiveSpanMs >= 2000,
    "Claimed ETW sample did not prove active native motion and attribution to a single owned WebView swapchain.");
    // ETW exports fractional milliseconds. Do not round an OS display
    // interval to a whole millisecond as for a browser scheduling timestamp.
    slot = Math.ceil(ideal * 1000) / 1000;
    raw = etw.displayedIntervalsMs;
    source = "Intel PresentMon / virtual Windows compositor";
  } else if (cdp?.verified) {
    assert.ok(evidence.debugger?.matchedTarget && cdp.elapsedMs >= 2000 && cdp.completedNavigationPairs >= 8,
      "Claimed WebView2 rAF sample did not prove sustained active navigation on the owned app.");
    slot = Math.ceil(ideal);
    raw = cdp.framesMs;
    source = "Windows WebView2 / active rAF scheduling (not physical presentation)";
  } else if (uia?.verified) {
    assert.ok(!evidence.debugger?.matchedTarget,
      "An owned visible UIA frame viewport must qualify independently of debugging.");
    validateUiaFrameViewport(uia.viewport,first.identity.pid);
    raw = validateUiaFrameReceipt(uia,first.identity.pid).framesMs;
    slot = Math.ceil(ideal);
    source = "Windows WebView2 / local opt-in frame timing and native UIA pointer focus + keyboard (rAF scheduling, not physical presentation)";
  } else {
    const presentation = presentationDeclared ? "OS/compositor presentation was not measured"
      : "PresentMon: " + (etw?.reason ?? "no attributable active trace");
    const label = presentationDeclared ? "Windows 60-Hz scheduling evidence" : "Windows 60-Hz evidence";
    return {passed:false,measured:false,reason:label + " is unverified. " + presentation + ". WebView2: " +
      (evidence.debugger?.unavailable ?? "no complete active navigation trace") + ". Local UIA frame timing: " +
      (uia?.reason ?? "no complete owned readonly capture")};
  }

  assert.ok(Array.isArray(raw) && raw.length >= 40 && raw.every(value => Number.isFinite(value) && value > 0),
    "Frame evidence has too few valid active intervals.");
  const sorted = raw.slice().sort((a,b)=>a-b);
  const p = quantile => sorted[Math.ceil(sorted.length*quantile)-1];
  const p95 = p(.95), p99 = p(.99);
  const aboveTwo = sorted.filter(value=>value>2*slot).length;
  return {passed:p95<=slot && p99<=slot && aboveTwo===0,measured:true,source,count:sorted.length,
    p50:p(.50),p95,p99,max:sorted.at(-1),aboveTwo,slot,
    aboveOne60HzInterval:sorted.filter(value=>value>ideal).length,
    aboveTwo60HzIntervals:sorted.filter(value=>value>2*ideal).length};
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const result = assessWindows(JSON.parse(await readFile(process.argv[2],"utf8")));
  if (result.measured) {
    console.log(result.source + ": " + result.count + " active frames; p50/p95/p99/max " +
      [result.p50,result.p95,result.p99,result.max].join("/") + " ms; " + result.aboveTwo + " >" + 2*result.slot + " ms; threshold " + result.slot + " ms; ideal-period crossings " +
      result.aboveOne60HzInterval + "/" + result.aboveTwo60HzIntervals);
  }
  if (!result.passed) {
    console.error(result.reason ?? "Release blocked: measured Windows interaction did not sustain the 60-Hz frame budget.");
    process.exitCode = 1;
  }
}
