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
  // Mirrors the installed window RPC (not the startup verifier's snapshot).
  const viewport={identity:{title:"Rusty Stack",pid:240,hwnd:"0x20216",windowClass:"Tauri Window"},
    dpi:96,clientWidth:984,clientHeight:657,outerWidth:1000,outerHeight:696,outerX:12,outerY:12,
    workWidth:1024,workHeight:720,workX:0,workY:0,clientX:20,clientY:43,
    effectiveMinWidth:600,effectiveMinHeight:480,withinWorkArea:true};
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
    const heading=route==="components" ? "Component library" : "Control room";
    const tabPressedMs=160+i*168, pressedMs=tabPressedMs+18, observedMs=pressedMs+28;
    const links={checks:"Checks",components:"Components",overview:"Workspace"};
    const titles={checks:"System checks",components:"Component library",overview:"Control room"};
    const pointer={x:120,y:220,atMs:tabPressedMs-14,observedMs:tabPressedMs-4,hitVerified:true,
      link:links[previous],heading:titles[previous]};
    navigation.push({fromRoute:previous,route,heading,pointer,tabPressedMs,tabObservedMs:tabPressedMs+8,pressedMs,observedMs,
      enterKey:"Enter",tabChord:previous==="overview"?"Tab":"Shift+Tab",tabFocusedLink:links[route]});
    record(tabPressedMs+3,"keyboard",previous,{action:"focus-navigation"});
    record(pressedMs+2,"keyboard",previous,{action:"activate"});
    const request=record(pressedMs+5,"route-request",previous,{targetRoute:route,controlFocused:true});
    record(pressedMs+13,"route-arrived",route,{fromRoute:previous,requestId:request.id,viewFocused:true});
    previous=route;
  }
  const profile = {parentPid:240,browserPid:241,browserStartTicks:"638600000000000999",ownerStartTicks:"638600000000000000",
    location:"EBWebView",localStateBytes:1024,localStateBirthMs:1002};
  evidence.uiaFrame={verified:true,viewport,profileProof:{allocatedAtMs:1000,before:{...profile,checkedAtMs:2000},
    after:{...profile,checkedAtMs:10600}},observation:{
    windowPid:240,route:"Frames",foregroundVerified:true,inputMode:"owned-pointer-focus-and-keyboard",
    reportReadMethod:"readonly-ui-automation",
    arm:{pressedMs:1,observedMs:30},reopen:{pressedMs:8400,observedMs:8420},readAtMs:8460,navigation
  },capture:{
    schemaVersion:1,status:"completed",captureId:"1234567890abcdef01234567",
    requestedDurationMs:8000,startRoute:"checks",endRoute:"overview",startedAtMs,endedAtMs:startedAtMs+8000,
    frameTimestampsMs:Array.from({length:501},(_,i)=>startedAtMs+16*i),
    events,limits:{frames:4096,events:512},coverage:{status:"complete"},
    full:{status:"bogus",p95Ms:5000},active:{status:"bogus",p99Ms:5000}
  }};
  evidence.debugger={unavailable:"private endpoint absent",matchedTarget:false};
  evidence.presentMon={verified:false,reason:"no attributable frames"};
  return evidence;
}

test("validates an app-local readonly UIA capture with native pointer and keyboard proof, not the app's display percentiles",()=>{
  const evidence=ownedUia();
  const measured=assessWindows(evidence);
  assert.equal(measured.measured,true);
  assert.equal(measured.passed,true);
  assert.match(measured.source,/UIA pointer focus.*keyboard.*not physical presentation/);
  assert.equal(measured.p99,16);
  assert.ok(measured.count>=40 && measured.count<evidence.uiaFrame.capture.frameTimestampsMs.length-1);
  evidence.debugger.matchedTarget=true;
  assert.throws(()=>assessWindows(evidence),/independently of debugging/);
});

test("rejects raw HWND geometry without actual DPI-adjusted frame viewport minimums",()=>{
  const evidence=ownedUia();
  const {viewport}=evidence.uiaFrame;
  viewport.effectiveMinWidth=viewport.effectiveMinHeight=0;
  assert.throws(()=>assessWindows(evidence),/recomputed nonzero DPI/);
  viewport.effectiveMinWidth=600;
  viewport.effectiveMinHeight=viewport.clientHeight+1;
  assert.throws(()=>assessWindows(evidence),/usable client/);
  viewport.effectiveMinHeight=480;
  viewport.dpi=0;
  assert.throws(()=>assessWindows(evidence),/DPI/);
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

test("an interval ending exactly at the first key is idle, but an interval crossing the key is active",()=>{
  const evidence=ownedUia();
  const {capture}=evidence.uiaFrame;
  const first=capture.events[0].atMs;
  const original=capture.frameTimestampsMs;
  function endLongFrame(at) {
    capture.frameTimestampsMs=[...original.filter(frame=>frame<first-55),first-55,at,
      ...original.filter(frame=>frame>at)];
    return assessWindows(evidence);
  }
  const exact=endLongFrame(first);
  assert.equal(exact.passed,true,"an adjacent idle long interval is not active at exact first-key equality");
  assert.equal(exact.aboveTwo,0);
  const crossed=endLongFrame(first+1);
  assert.equal(crossed.passed,false,"a real 56ms interval spanning the first key must still fail");
  assert.equal(crossed.aboveTwo,1);
});

test("an interval starting exactly at the final route arrival remains active",()=>{
  const evidence=ownedUia();
  const {capture}=evidence.uiaFrame;
  const last=capture.events.at(-1).atMs;
  const original=capture.frameTimestampsMs;
  capture.frameTimestampsMs=[...original.filter(frame=>frame<last),last,last+55,
    ...original.filter(frame=>frame>last+55)];
  const result=assessWindows(evidence);
  assert.equal(result.passed,false);
  assert.equal(result.aboveTwo,1);
});

test("requires actual leading and deadline-crossing frames instead of a claimed completion time",()=>{
  const full=ownedUia();
  const {capture}=full.uiaFrame;
  const raw=capture.frameTimestampsMs;
  const lastAction=capture.events.at(-1).atMs;
  assert.equal(assessWindows(full).passed,true);
  capture.frameTimestampsMs=raw.filter(at=>at<=lastAction+30);
  assert.ok(capture.frameTimestampsMs.at(-1)>lastAction,"fixture retains the whole active range");
  assert.throws(()=>assessWindows(full),/full eight-second acquisition/);
  capture.frameTimestampsMs=raw.slice(0,-1);
  assert.throws(()=>assessWindows(full),/full eight-second acquisition/,"a nominally finished but pre-deadline sample is incomplete");
  capture.frameTimestampsMs=raw.filter(at=>at>capture.startedAtMs+250);
  assert.throws(()=>assessWindows(full),/full eight-second acquisition/);
  capture.frameTimestampsMs=[...raw.slice(0,-1),capture.startedAtMs+8251];
  capture.endedAtMs=capture.startedAtMs+8251;
  assert.throws(()=>assessWindows(full),/full eight-second acquisition/,"a frame after the watchdog is not a full sample");
  capture.frameTimestampsMs=raw;
  capture.endedAtMs=capture.startedAtMs+8300;
  assert.throws(()=>assessWindows(full),/full eight-second acquisition/,"elapsed time alone does not prove recording happened");
  capture.endedAtMs=capture.startedAtMs+8000;
  capture.coverage.status="incomplete";
  assert.throws(()=>assessWindows(full),/full eight-second acquisition/);
});

test("rejects replayable, unfocused, incomplete or synthetic app and native action timelines",()=>{
  for (const [edit,diagnostic] of [
    [e=>delete e.uiaFrame.profileProof,/fresh private profile/],
    [e=>e.uiaFrame.observation.windowPid=281,/owned foreground window/],
    [e=>e.uiaFrame.observation.foregroundVerified=false,/owned foreground window/],
    [e=>e.uiaFrame.observation.reportReadMethod="clipboard",/owned foreground window/],
    [e=>e.uiaFrame.capture.captureId="previous-run",/stale/],
    [e=>e.uiaFrame.capture.events[4].focused=false,/focused capture/],
    [e=>e.uiaFrame.capture.events.slice(4,8).forEach(event=>{event.atMs+=70}),/cannot be aligned/],
    [e=>e.uiaFrame.capture.events[6].controlFocused=false,/trusted focus navigation/],
    [e=>e.uiaFrame.capture.events[7].requestId=null,/matched route transition/],
    [e=>e.uiaFrame.capture.events[7].viewFocused=false,/matched route transition/],
    [e=>e.uiaFrame.capture.events[10].kind="catalog-edit",/matched route transition/],
    [e=>e.uiaFrame.observation.navigation[11].heading="Fake Overview",/visible heading/],
    [e=>e.uiaFrame.observation.navigation[7].tabFocusedLink="Checks",/keyboard route/],
    [e=>e.uiaFrame.observation.navigation.pop(),/exactly eight trusted/],
    [e=>e.uiaFrame.capture.events.pop(),/exactly eight trusted/],
    [e=>e.uiaFrame.observation.reopen.pressedMs=1800,/natural completion/],
    [e=>e.uiaFrame.capture.frameTimestampsMs[1]=e.uiaFrame.capture.frameTimestampsMs[0],/malformed/],
    [e=>e.uiaFrame.capture.frameTimestampsMs.splice(130),/full eight-second acquisition/]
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

test("requires exact owned pointer focus before a single correct native tab",()=>{
  for(const [edit,reason] of [
    [s=>{s.pointer.hitVerified=false;},/named unchanged route/],
    [s=>{s.pointer.x=19;},/owned frame viewport/],
    [s=>{s.pointer.y=700;},/owned frame viewport/],
    [s=>{s.pointer.link="Components";},/named unchanged route/],
    [s=>{s.pointer.heading="Component library";},/named unchanged route/],
    [s=>{s.pointer.observedMs=s.tabPressedMs+1;},/missing or out of order/],
    [s=>{s.tabChord="Tab";},/keyboard route/],
    [s=>{s.tabFocusedLink="Workspace";},/focused link/]
  ]) {
    const evidence=ownedUia();
    edit(evidence.uiaFrame.observation.navigation[0]);
    assert.throws(()=>assessWindows(evidence),reason);
  }
  const extra=ownedUia();
  const first=extra.uiaFrame.capture.events[0];
  extra.uiaFrame.capture.events.splice(1,0,{...first});
  assert.throws(()=>assessWindows(extra),/no unpaired activity/);
});

test("structured partial native evidence never qualifies regardless of remaining complete-looking fields",()=>{
  const evidence=ownedUia();
  evidence.uiaFrame.observation.failure={stage:"tab-to-next-rail-link",turn:3,foreground:true,
    reason:"Expected link lost focus",lastOwnedFocus:{name:"Components",controlType:"ControlType.Hyperlink"}};
  evidence.uiaFrame.verified=false;
  evidence.uiaFrame.reason="Native UIA tab-to-next-rail-link (turn 3): Expected link lost focus";
  const result=assessWindows(evidence);
  assert.equal(result.measured,false);
  assert.match(result.reason,/turn 3/);
  evidence.uiaFrame.verified=true;
  assert.throws(()=>assessWindows(evidence),/owned foreground window/);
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

test("current receipt does not pass from owned Catalog scroll or from a mixed-in historical trace",()=>{
  const evidence={...clean(),catalogScroll:{verified:true,observedMovement:true,presses:57,elapsedMs:4501},
    presentation:{osCompositor:"not-measured",physicalDisplay:"not-measured",physicalGpu:"not-measured"},
    presentMon:{verified:true,motion:{observedMovement:true,presses:58,qpcStartMs:200,qpcEndMs:4770},
      target:{pid:351,role:"gpu-process"},swapchain:"0x00AB54",observedInteractiveSpanMs:2960,
      displayedIntervalsMs:fast()}};
  const unverified=assessWindows(evidence);
  assert.equal(unverified.passed,false);
  assert.equal(unverified.measured,false);
  assert.match(unverified.reason,/OS\/compositor presentation was not measured/);

  evidence.debugger={matchedTarget:true};
  evidence.interaction={...cdp(),framesMs:Array(100).fill(17.01)};
  const slow=assessWindows(evidence);
  assert.equal(slow.passed,false);
  assert.equal(slow.slot,17);
  assert.match(slow.source,/active rAF scheduling/);
  evidence.interaction.framesMs=fast();
  evidence.catalogScroll={verified:false,reason:"catalog-scroll-unavailable"};
  assert.equal(assessWindows(evidence).passed,true,"separate functional scroll does not change measured scheduling");
});
