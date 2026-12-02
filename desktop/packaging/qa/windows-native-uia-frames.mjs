// Independently correlate a normal in-app diagnostic to the installed
// Windows app's foreground, real pointer and keyboard input, and accessible route headings.
// This is WebView scheduling, not compositor presentation.
import assert from "node:assert/strict";
import {validateProfileProof} from "./windows-native-profile.mjs";

const durationMs = 8000;
const captureGraceMs = 250;
const pairCount = 8;
const slackMs = 8;
const titles = Object.freeze({checks:"Check your workstation.",components:"Explore components.",overview:"Your ML workstation."});
const links = Object.freeze({checks:"Checks",components:"Components",overview:"Overview"});
const isTime = value => Number.isFinite(value) && value >= 0;
const monotonic = values => values.every((n,i)=>isTime(n) && (i===0 || n>=values[i-1]));

export function validateUiaFrameViewport(viewport,ownerPid) {
  assert.ok(viewport?.withinWorkArea===true && viewport.identity?.pid===ownerPid &&
    viewport.identity.title==="Rusty Stack" && Number.isInteger(viewport.dpi) && viewport.dpi>0 &&
    Number.isInteger(viewport.effectiveMinWidth) && viewport.effectiveMinWidth>0 &&
    Number.isInteger(viewport.effectiveMinHeight) && viewport.effectiveMinHeight>0 &&
    Number.isInteger(viewport.clientWidth) && Number.isInteger(viewport.clientHeight) &&
    viewport.clientWidth>=viewport.effectiveMinWidth && viewport.clientHeight>=viewport.effectiveMinHeight,
  "The owned native frame viewport needs recomputed nonzero DPI/work-area minimums and a usable client.");
}

export function validateUiaFrameReceipt(receipt,ownerPid) {
  const {observation,capture,profileProof,viewport} = receipt ?? {};
  assert.ok(Number.isInteger(ownerPid) && ownerPid>0 && observation?.windowPid===ownerPid &&
    observation.route==="Frames" && observation.foregroundVerified===true && !observation.failure &&
    observation.inputMode==="owned-pointer-focus-and-keyboard" &&
    observation.reportReadMethod==="readonly-ui-automation",
  "Frame receipt did not come from the owned foreground window.");
  validateProfileProof(profileProof,ownerPid);
  assert.ok(capture?.schemaVersion===1 && capture.status==="completed" && /^[0-9a-f]{24}$/.test(capture.captureId) &&
    capture.requestedDurationMs===durationMs && capture.startRoute==="checks" && capture.endRoute==="overview" &&
    capture.limits?.frames===4096 && capture.limits?.events===512,
  "Frame capture is stale, incomplete, cancelled, unfocused, or has an unknown schema.");

  const {startedAtMs:start,endedAtMs:end,frameTimestampsMs:frames,events} = capture;
  const targetEnd = start+durationMs;
  assert.ok(monotonic([start,end]) && end-start>=durationMs-slackMs && end-start<=durationMs+2000,
    "Frame capture did not complete its natural eight-second acquisition.");
  assert.ok(Array.isArray(frames) && frames.length>=41 && frames.length<=capture.limits.frames &&
    frames.every((at,i)=>isTime(at) && (i===0 || at>frames[i-1])) &&
    frames[0]>=start-34 && frames.at(-1)<=end+slackMs,
  "Frame capture has malformed or incomplete raw rAF timestamps.");
  // The watchdog may report an incomplete attempt. A late endedAtMs or a
  // purported completed summary cannot stand in for a real terminal frame.
  // These are acquisition edges, not a frame-budget tolerance.
  assert.ok(capture.coverage?.status==="complete" && frames[0]<=start+captureGraceMs &&
    frames.at(-1)>=targetEnd && frames.at(-1)<=targetEnd+captureGraceMs &&
    end-frames.at(-1)<=captureGraceMs+slackMs,
  "Raw rAF timestamps did not cover the full eight-second acquisition edges.");

  const {arm,reopen,readAtMs,navigation} = observation;
  assert.ok(monotonic([arm?.pressedMs,arm?.observedMs,reopen?.pressedMs,reopen?.observedMs,readAtMs]) &&
    arm.observedMs-arm.pressedMs<=2000 && reopen.pressedMs-arm.observedMs>=durationMs+captureGraceMs &&
    readAtMs-reopen.pressedMs<=7000,
  "External arm, natural completion, reopen, and readonly read did not form one bounded acquisition.");
  assert.ok(Array.isArray(navigation) && navigation.length===2*pairCount &&
    Array.isArray(events) && events.length===4*navigation.length && events.length<=capture.limits.events &&
    events.every((event,i)=>event?.id===i+1 && event.focused===true &&
      isTime(event.atMs) && event.atMs>=start && event.atMs<=end &&
      (i===0 || event.atMs>=events[i-1].atMs)),
  "A complete focused capture must contain exactly eight trusted Tab/Enter route pairs with no unpaired activity.");

  // performance.now and Windows QPC have separate origins. Every app event
  // must fall inside its matching independently measured native action
  // bracket using one shared offset, anchored to the actual confirmation key.
  let low=arm.pressedMs-start-slackMs;
  let high=arm.observedMs-start+slackMs;
  const bound = (eventAt,earliest,latest) => {
    low=Math.max(low,earliest-eventAt-slackMs);
    high=Math.min(high,latest-eventAt+slackMs);
  };
  let from="checks", priorObserved=arm.observedMs;
  const {clientX,clientY,clientWidth,clientHeight} = viewport ?? {};
  const containsPoint = point => Number.isInteger(point?.x) && Number.isInteger(point?.y) &&
    Number.isInteger(clientX) && Number.isInteger(clientY) &&
    point.x>=clientX && point.x<clientX+clientWidth && point.y>=clientY && point.y<clientY+clientHeight;
  for (const [i,observed] of navigation.entries()) {
    const to=i%2===0 ? "components" : "overview";
    const pointer=observed?.pointer;
    assert.ok(pointer?.hitVerified===true && pointer.link===links[from] && pointer.heading===titles[from] && containsPoint(pointer),
    "Native pointer focus did not verify the named unchanged route inside the owned frame viewport.");
    const expectedTab=from==="overview" ? "Tab" : "Shift+Tab";
    assert.ok(observed.fromRoute===from && observed.route===to && observed.heading===titles[to] &&
      observed.enterKey==="Enter" && observed.tabChord===expectedTab && observed.tabFocusedLink===links[to] &&
      monotonic([priorObserved,pointer.atMs,pointer.observedMs,observed.tabPressedMs,observed.tabObservedMs,
        observed.pressedMs,observed.observedMs,reopen.pressedMs]),
    "Externally observed keyboard route, focused link, or visible heading is missing or out of order.");
    // The pointer clicks the already-current link. The product emits no route
    // request for it; native hit-testing, focus and unchanged heading prove it.
    const [tab,enter,request,arrived]=events.slice(i*4,i*4+4);
    assert.ok(tab.kind==="keyboard" && tab.action==="focus-navigation" && tab.route===from &&
      enter.kind==="keyboard" && enter.action==="activate" && enter.route===from &&
      request.kind==="route-request" && request.route===from && request.targetRoute===to && request.controlFocused===true &&
      arrived.kind==="route-arrived" && arrived.route===to && arrived.fromRoute===from &&
      arrived.requestId===request.id && arrived.viewFocused===true,
    "App did not record the trusted focus navigation and matched route transition observed by Windows.");
    bound(tab.atMs,observed.tabPressedMs,observed.tabObservedMs);
    for (const event of [enter,request,arrived]) bound(event.atMs,observed.pressedMs,observed.observedMs);
    from=to;
    priorObserved=observed.observedMs;
  }
  high=Math.min(high,reopen.pressedMs-end+slackMs);
  assert.ok(low<=high,"App and external native timestamps cannot be aligned to one keyboard acquisition.");

  // Keep the raw interval containing each endpoint. A frame ending exactly
  // at the first key belongs to the preceding idle period; a frame starting
  // at the final arrival still includes its downstream rendering.
  // Ignore summaries displayed by the app and the idle end of acquisition.
  const first=events[0].atMs, last=events.at(-1).atMs;
  assert.ok(last-first>=2000 && navigation.at(-1).observedMs-navigation[0].tabPressedMs>=2000 &&
    frames[0]<=first && frames.at(-1)>last,"Native navigation was too short or the raw rAF sample did not cover it.");
  const framesMs=[];
  for (let i=1;i<frames.length;i++) {
    if (frames[i]>first && frames[i-1]<=last) framesMs.push(frames[i]-frames[i-1]);
  }
  assert.ok(framesMs.length>=40,"Too few genuine active scheduling intervals to verify Windows navigation.");
  return {framesMs,captureId:capture.captureId,activeFromMs:first,activeToMs:last,
    elapsedMs:last-first,completedNavigationPairs:pairCount};
}
