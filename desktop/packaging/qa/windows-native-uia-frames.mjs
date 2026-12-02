// Independently correlate a normal in-app diagnostic to the installed
// Windows app's foreground, real SendInput, and accessible route headings.
// This is WebView scheduling, not compositor presentation.
import assert from "node:assert/strict";
import {validateProfileProof} from "./windows-native-profile.mjs";

const durationMs = 8000;
const captureGraceMs = 250;
const pairCount = 8;
const maxTabsPerRoute = 12;
const slackMs = 8;
const routes = Object.freeze({components:"Explore components.",overview:"Your ML workstation."});
const isTime = value => Number.isFinite(value) && value >= 0;
const monotonic = values => values.every((n,i)=>isTime(n) && (i===0 || n>=values[i-1]));

export function validateUiaFrameViewport(viewport,ownerPid) {
  assert.ok(viewport?.withinWorkArea===true && viewport.identity?.pid===ownerPid &&
    viewport.identity.title==="Rusty Stack" && Number.isInteger(viewport.dpi) && viewport.dpi>0 &&
    Number.isInteger(viewport.effectiveMinWidth) && viewport.effectiveMinWidth>0 &&
    Number.isInteger(viewport.effectiveMinHeight) && viewport.effectiveMinHeight>0 &&
    viewport.clientWidth>=viewport.effectiveMinWidth && viewport.clientHeight>=viewport.effectiveMinHeight,
  "The owned native frame viewport needs recomputed nonzero DPI/work-area minimums and a usable client.");
}

export function validateUiaFrameReceipt(receipt,ownerPid) {
  const {observation,capture,profileProof} = receipt ?? {};
  assert.ok(Number.isInteger(ownerPid) && ownerPid>0 && observation?.windowPid===ownerPid &&
    observation.route==="Frames" && observation.foregroundVerified===true &&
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
    Array.isArray(events) && events.length>=4*navigation.length && events.length<=capture.limits.events &&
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
  let from="checks", priorObserved=arm.observedMs, cursor=0;
  for (const [i,observed] of navigation.entries()) {
    const to=i%2===0 ? "components" : "overview";
    const tabs=observed?.tabPressesMs;
    assert.ok(observed?.fromRoute===from && observed.route===to && observed.heading===routes[to] &&
      observed.enterKey==="Enter" && observed.tabChord==="Shift+Tab" &&
      Array.isArray(tabs) && tabs.length>0 && tabs.length<=maxTabsPerRoute &&
      monotonic([priorObserved,...tabs,observed.pressedMs,observed.observedMs,reopen.pressedMs]),
    "Externally observed keyboard route or visible heading is missing or out of order.");
    for (const [tabIndex,nativeAt] of tabs.entries()) {
      const tab=events[cursor++];
      assert.ok(tab?.kind==="keyboard" && tab.action==="focus-navigation" && tab.route===from,
        "App did not observe every trusted native reverse Tab.");
      bound(tab.atMs,nativeAt,tabs[tabIndex+1] ?? observed.pressedMs);
    }
    const [enter,request,arrived]=events.slice(cursor,cursor+3);
    cursor+=3;
    assert.ok(enter?.kind==="keyboard" && enter.action==="activate" && enter.route===from &&
      request?.kind==="route-request" && request.route===from && request.targetRoute===to && request.controlFocused===true &&
      arrived?.kind==="route-arrived" && arrived.route===to && arrived.fromRoute===from &&
      arrived.requestId===request.id && arrived.viewFocused===true,
    "App did not record the trusted focused keyboard and matched route transition observed by Windows.");
    for (const event of [enter,request,arrived]) bound(event.atMs,observed.pressedMs,observed.observedMs);
    from=to;
    priorObserved=observed.observedMs;
  }
  assert.equal(cursor,events.length,"A complete focused sample cannot include unpaired activity.");
  high=Math.min(high,reopen.pressedMs-end+slackMs);
  assert.ok(low<=high,"App and external native timestamps cannot be aligned to one keyboard acquisition.");

  // Keep the raw interval containing each endpoint. A frame ending exactly
  // at the first key belongs to the preceding idle period; a frame starting
  // at the final arrival still includes its downstream rendering.
  // Ignore summaries displayed by the app and the idle end of acquisition.
  const first=events[0].atMs, last=events.at(-1).atMs;
  assert.ok(last-first>=2000 && navigation.at(-1).observedMs-navigation[0].tabPressesMs[0]>=2000 &&
    frames[0]<=first && frames.at(-1)>last,"Native navigation was too short or the raw rAF sample did not cover it.");
  const framesMs=[];
  for (let i=1;i<frames.length;i++) {
    if (frames[i]>first && frames[i-1]<=last) framesMs.push(frames[i]-frames[i-1]);
  }
  assert.ok(framesMs.length>=40,"Too few genuine active scheduling intervals to verify Windows navigation.");
  return {framesMs,captureId:capture.captureId,activeFromMs:first,activeToMs:last,
    elapsedMs:last-first,completedNavigationPairs:pairCount};
}
