// Independently correlate a normal in-app diagnostic to the installed
// Windows app's foreground, real SendInput, and accessible route headings.
// This is WebView scheduling, not compositor presentation.
import assert from "node:assert/strict";

const durationMs = 8000;
const pairCount = 8;
const slackMs = 8;
const routes = Object.freeze({components:"Explore components.",overview:"Your ML workstation."});
const isTime = value => Number.isFinite(value) && value >= 0;
const monotonic = values => values.every((n,i)=>isTime(n) && (i===0 || n>=values[i-1]));

export function validateUiaFrameReceipt(receipt,ownerPid) {
  const {observation,capture,freshProfile} = receipt ?? {};
  assert.ok(Number.isInteger(ownerPid) && ownerPid>0 && observation?.windowPid===ownerPid &&
    observation.route==="Frames" && observation.foregroundVerified===true &&
    observation.reportReadMethod==="readonly-ui-automation" && freshProfile===true,
  "Frame receipt did not come from the owned foreground window and fresh private profile.");
  assert.ok(capture?.schemaVersion===1 && capture.status==="completed" && /^[0-9a-f]{24}$/.test(capture.captureId) &&
    capture.requestedDurationMs===durationMs && capture.startRoute==="checks" && capture.endRoute==="overview" &&
    capture.limits?.frames===4096 && capture.limits?.events===512,
  "Frame capture is stale, incomplete, cancelled, unfocused, or has an unknown schema.");

  const {startedAtMs:start,endedAtMs:end,frameTimestampsMs:frames,events} = capture;
  assert.ok(monotonic([start,end]) && end-start>=durationMs-slackMs && end-start<=durationMs+2000,
    "Frame capture did not complete its natural eight-second acquisition.");
  assert.ok(Array.isArray(frames) && frames.length>=41 && frames.length<=capture.limits.frames &&
    frames.every((at,i)=>isTime(at) && (i===0 || at>frames[i-1])) &&
    frames[0]>=start-34 && frames.at(-1)<=end+slackMs,
  "Frame capture has malformed or incomplete raw rAF timestamps.");

  const {arm,reopen,readAtMs,navigation} = observation;
  assert.ok(monotonic([arm?.pressedMs,arm?.observedMs,reopen?.pressedMs,reopen?.observedMs,readAtMs]) &&
    arm.observedMs-arm.pressedMs<=2000 && reopen.pressedMs-arm.observedMs>=durationMs &&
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
  for (const [i,observed] of navigation.entries()) {
    const to=i%2===0 ? "components" : "overview";
    assert.ok(observed?.fromRoute===from && observed.route===to && observed.heading===routes[to] &&
      Array.isArray(observed.nativeKeys) && observed.nativeKeys.length===2 &&
      observed.nativeKeys[0]==="Tab" && observed.nativeKeys[1]==="Enter" &&
      monotonic([priorObserved,observed.tabPressedMs,observed.pressedMs,observed.observedMs,reopen.pressedMs]),
    "Externally observed keyboard route or visible heading is missing or out of order.");
    const [tab,enter,request,arrived]=events.slice(i*4,i*4+4);
    assert.ok(tab.kind==="keyboard" && tab.action==="focus-navigation" && tab.route===from &&
      enter.kind==="keyboard" && enter.action==="activate" && enter.route===from &&
      request.kind==="route-request" && request.route===from && request.targetRoute===to && request.controlFocused===true &&
      arrived.kind==="route-arrived" && arrived.route===to && arrived.fromRoute===from &&
      arrived.requestId===request.id && arrived.viewFocused===true,
    "App did not record the trusted focused keyboard and matched route transition observed by Windows.");
    bound(tab.atMs,observed.tabPressedMs,observed.pressedMs);
    for (const event of [enter,request,arrived]) bound(event.atMs,observed.pressedMs,observed.observedMs);
    from=to;
    priorObserved=observed.observedMs;
  }
  high=Math.min(high,reopen.pressedMs-end+slackMs);
  assert.ok(low<=high,"App and external native timestamps cannot be aligned to one keyboard acquisition.");

  // Retain all raw adjacent intervals touching first key to final route
  // arrival, including an enclosing interval that crosses either endpoint.
  // Ignore summaries displayed by the app and the idle end of acquisition.
  const first=events[0].atMs, last=events.at(-1).atMs;
  assert.ok(last-first>=2000 && navigation.at(-1).observedMs-navigation[0].tabPressedMs>=2000 &&
    frames[0]<=first && frames.at(-1)>last,"Native navigation was too short or the raw rAF sample did not cover it.");
  const framesMs=[];
  for (let i=1;i<frames.length;i++) {
    if (frames[i]>=first && frames[i-1]<=last) framesMs.push(frames[i]-frames[i-1]);
  }
  assert.ok(framesMs.length>=40,"Too few genuine active scheduling intervals to verify Windows navigation.");
  return {framesMs,captureId:capture.captureId,activeFromMs:first,activeToMs:last,
    elapsedMs:last-first,completedNavigationPairs:pairCount};
}
