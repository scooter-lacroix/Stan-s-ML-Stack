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

function ownedUia() {
  const evidence=clean();
  const viewport=structuredClone(evidence.cold.startupWindow.firstUsable.window);
  const startedAtMs=12000, offset=12-startedAtMs;
  const events=[], navigation=[];
  let previous="checks";
  function record(time,kind,route,extra) {
    const event={id:events.length+1,atMs:time-offset,kind,route,focused:true,...extra};
    events.push(event);
    return event;
  }
  for (let i=0;i<16;i++) {
    const route=i%2===0 ? "components" : "overview";
    const heading=route==="components" ? "Explore components." : "Your ML workstation.";
    const tabPressedMs=160+i*168, pressedMs=tabPressedMs+18, observedMs=pressedMs+28;
    navigation.push({fromRoute:previous,route,heading,tabPressedMs,pressedMs,observedMs,nativeKeys:["Tab","Enter"]});
    record(tabPressedMs+3,"keyboard",previous,{action:"focus-navigation"});
    record(pressedMs+2,"keyboard",previous,{action:"activate"});
    const request=record(pressedMs+5,"route-request",previous,{targetRoute:route,controlFocused:true});
    record(pressedMs+13,"route-arrived",route,{fromRoute:previous,requestId:request.id,viewFocused:true});
    previous=route;
  }
  evidence.uiaFrame={verified:true,freshProfile:true,viewport,observation:{
    windowPid:240,route:"Frames",foregroundVerified:true,reportReadMethod:"readonly-ui-automation",
    arm:{pressedMs:1,observedMs:30},reopen:{pressedMs:8230,observedMs:8250},readAtMs:8290,navigation
  },capture:{
    schemaVersion:1,status:"completed",captureId:"1234567890abcdef01234567",
    requestedDurationMs:8000,startRoute:"checks",endRoute:"overview",startedAtMs,endedAtMs:startedAtMs+8000,
    frameTimestampsMs:Array.from({length:500},(_,i)=>startedAtMs+16*i),
    events,limits:{frames:4096,events:512},
    full:{status:"bogus",p95Ms:5000},active:{status:"bogus",p99Ms:5000}
  }};
  evidence.debugger={unavailable:"private endpoint absent",matchedTarget:false};
  evidence.presentMon={verified:false,reason:"no attributable frames"};
  return evidence;
}

test("validates an app-local readonly UIA capture with native keyboard proof, not the app's display percentiles",()=>{
  const evidence=ownedUia();
  const measured=assessWindows(evidence);
  assert.equal(measured.measured,true);
  assert.equal(measured.passed,true);
  assert.match(measured.source,/UIA keyboard.*not physical presentation/);
  assert.equal(measured.p99,16);
  assert.ok(measured.count>=40 && measured.count<evidence.uiaFrame.capture.frameTimestampsMs.length-1);
  evidence.debugger.matchedTarget=true;
  assert.throws(()=>assessWindows(evidence),/independently of debugging/);
});

test("counts active post-arrival latency, but excludes slow idle tail",()=>{
  const evidence=ownedUia();
  const {capture}=evidence.uiaFrame;
  capture.frameTimestampsMs=capture.frameTimestampsMs.filter(at=>at<capture.startedAtMs+5500 || at>capture.startedAtMs+6020);
  assert.equal(assessWindows(evidence).passed,true,"idle tail must not enter active p99");
  const last=capture.events.at(-1).atMs;
  capture.frameTimestampsMs=capture.frameTimestampsMs.filter(at=>at<last-8 || at>last+38);
  const result=assessWindows(evidence);
  assert.equal(result.measured,true);
  assert.equal(result.passed,false,"the interval enclosing the last arrival cannot be silently dropped");
  assert.equal(result.aboveTwo,1);
});

test("rejects replayable, unfocused, incomplete or synthetic app and native action timelines",()=>{
  for (const [edit,diagnostic] of [
    [e=>e.uiaFrame.freshProfile=false,/fresh private profile/],
    [e=>e.uiaFrame.observation.windowPid=281,/owned foreground window/],
    [e=>e.uiaFrame.observation.foregroundVerified=false,/owned foreground window/],
    [e=>e.uiaFrame.observation.reportReadMethod="clipboard",/owned foreground window/],
    [e=>e.uiaFrame.capture.captureId="previous-run",/stale/],
    [e=>e.uiaFrame.capture.events[4].focused=false,/focused capture/],
    [e=>e.uiaFrame.capture.events.slice(4,8).forEach(event=>{event.atMs+=70}),/cannot be aligned/],
    [e=>e.uiaFrame.capture.events[6].controlFocused=false,/trusted focused keyboard/],
    [e=>e.uiaFrame.capture.events[7].requestId=null,/matched route transition/],
    [e=>e.uiaFrame.capture.events[7].viewFocused=false,/matched route transition/],
    [e=>e.uiaFrame.capture.events[10].kind="catalog-edit",/matched route transition/],
    [e=>e.uiaFrame.observation.navigation[11].heading="Fake Overview",/visible heading/],
    [e=>e.uiaFrame.observation.navigation[7].nativeKeys=["Enter"],/keyboard route/],
    [e=>e.uiaFrame.observation.navigation.pop(),/exactly eight trusted/],
    [e=>e.uiaFrame.capture.events.pop(),/exactly eight trusted/],
    [e=>e.uiaFrame.observation.reopen.pressedMs=1800,/natural completion/],
    [e=>e.uiaFrame.capture.frameTimestampsMs[1]=e.uiaFrame.capture.frameTimestampsMs[0],/malformed/],
    [e=>e.uiaFrame.capture.frameTimestampsMs.splice(130),/did not cover it/]
  ]) {
    const candidate=ownedUia();
    edit(candidate);
    assert.throws(()=>assessWindows(candidate),diagnostic);
  }
  for (const status of ["cancelled","hidden","focus-lost","overflow","unavailable"]) {
    const candidate=ownedUia();
    candidate.uiaFrame.capture.status=status;
    assert.throws(()=>assessWindows(candidate),/stale, incomplete/);
  }
});

test("does not substitute a fast local UIA run for slow genuine ETW or CDP evidence",()=>{
  const evidence=ownedUia();
  evidence.presentMon={verified:true,motion:{observedMovement:true,presses:58,qpcStartMs:200,qpcEndMs:4770},
    target:{pid:351,role:"gpu-process"},swapchain:"0x00AB54",observedInteractiveSpanMs:2960,
    displayedIntervalsMs:[...fast(),55]};
  assert.match(assessWindows(evidence).source,/PresentMon/);
  assert.equal(assessWindows(evidence).passed,false);
  evidence.presentMon.verified=false;
  evidence.debugger.matchedTarget=true;
  evidence.interaction={...cdp(),framesMs:[...fast(),55]};
  assert.match(assessWindows(evidence).source,/active rAF scheduling/);
  assert.equal(assessWindows(evidence).passed,false);
});
