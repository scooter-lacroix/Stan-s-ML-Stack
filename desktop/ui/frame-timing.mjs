// Bounded in-memory recorder. The browser supplies its own monotonic clock;
// summarizing only after capture keeps computation out of the frame callback.
export const CAPTURE_DURATION_MS = 8000;
export const EDGE_ACQUISITION_MS = 250;
const LIMITS = Object.freeze({frames:4096,events:512});
const ROUTES = ["overview","components","checks","guide"];
const KEY_ACTIONS = ["activate","focus-navigation","scroll-navigation","dismiss"];
const RANGE_FIELDS = {
  firstFrameIndex:null,lastFrameIndex:null,intervalCount:0,
  p50Ms:null,p95Ms:null,p99Ms:null,maxMs:null,over20Ms:null,over34Ms:null
};
const emptyRange = status => ({status,...RANGE_FIELDS});

function rangeSummary(timestamps, firstFrameIndex, lastFrameIndex) {
  if (firstFrameIndex < 0 || lastFrameIndex < 0 || firstFrameIndex >= lastFrameIndex) return emptyRange("insufficient-frames");
  const sorted = [];
  for (let i=firstFrameIndex+1; i<=lastFrameIndex; i++) sorted.push(timestamps[i]-timestamps[i-1]);
  sorted.sort((a,b) => a-b);
  const quantile = p => sorted[Math.ceil(sorted.length*p)-1];
  return {
    status:"ok",firstFrameIndex,lastFrameIndex,intervalCount:sorted.length,
    p50Ms:quantile(.5),p95Ms:quantile(.95),p99Ms:quantile(.99),maxMs:sorted.at(-1),
    over20Ms:sorted.filter(ms=>ms>20).length,over34Ms:sorted.filter(ms=>ms>34).length
  };
}

function activeRange(capture, full) {
  const {events,frameTimestampsMs}=capture;
  const requests=new Map();
  const matched=new Set();
  let observedRoute=capture.startRoute;
  let unmatchedRouteArrivals=0;
  let unfocusedEvents=0;
  let first=null,last=null,actionCount=0;
  for (const event of events) {
    const badFocus = !event.focused || (event.kind==="route-arrived" && !event.viewFocused)
      || (event.kind==="catalog-edit" && !event.controlFocused);
    if (badFocus) unfocusedEvents++;
    if (event.kind==="route-request") requests.set(event.id,event);
    if (event.kind==="route-arrived") {
      const request=requests.get(event.requestId);
      if (!request || matched.has(request.id) || request.route!==observedRoute || event.fromRoute!==observedRoute
          || request.targetRoute!==event.route || request.atMs>event.atMs || !request.focused || badFocus) {
        unmatchedRouteArrivals++;
      } else {
        matched.add(request.id);
      }
      observedRoute=event.route;
    } else if (!badFocus && event.route===observedRoute) {
      actionCount++;
      first ??= event;
      last=event;
      continue;
    } else if (!badFocus) {
      // Real input in a route that never had an observed arrival is not
      // sufficient evidence for a matched, finite active interval.
      unmatchedRouteArrivals++;
    }
    // Include the actual rendered arrival as the end if it follows the final
    // action. Count keyboard/click/edit actions separately from arrivals.
    if (event.kind==="route-arrived" && first) last=event;
  }
  const details={
    fromMs:first?.atMs??null,toMs:last?.atMs??null,firstEventId:first?.id??null,lastEventId:last?.id??null,
    actionCount,matchedRouteCount:matched.size,unmatchedRouteRequests:requests.size-matched.size,unmatchedRouteArrivals,unfocusedEvents
  };
  if (details.unmatchedRouteRequests || unmatchedRouteArrivals || unfocusedEvents || observedRoute!==capture.endRoute) {
    return {...emptyRange("unmatched-events"),...details};
  }
  if (!first || !last || first===last) return {...emptyRange("no-actions"),...details};
  if (full.status!=="ok") return {...emptyRange(full.status),...details};
  // Cover both observed action boundaries. Include the whole interval
  // straddling the first action and the first frame strictly after the last.
  // Missing endpoints fail; never substitute a shorter, prettier window.
  const firstFrameIndex=frameTimestampsMs.findLastIndex(ms=>ms<=first.atMs);
  const lastFrameIndex=frameTimestampsMs.findIndex(ms=>ms>last.atMs);
  if (firstFrameIndex < 0 || lastFrameIndex < 0) return {...emptyRange("uncovered-actions"),...details};
  return {...rangeSummary(frameTimestampsMs,firstFrameIndex,lastFrameIndex),...details};
}

function coverageFor(capture, observed, status) {
  const frames=capture.frameTimestampsMs;
  const targetEndAtMs=capture.startedAtMs+CAPTURE_DURATION_MS;
  const firstFrameAtMs=Number.isFinite(frames[0]) ? frames[0] : null;
  const lastFrameAtMs=Number.isFinite(frames.at(-1)) ? frames.at(-1) : null;
  const leadingGapMs=firstFrameAtMs===null ? null : Math.max(0,firstFrameAtMs-capture.startedAtMs);
  const trailingGapMs=lastFrameAtMs===null ? null : Math.max(0,targetEndAtMs-lastFrameAtMs);
  const observedDurationMs=observed.status==="ok" ? lastFrameAtMs-firstFrameAtMs : null;
  let reason;
  if (observed.status!=="ok") reason=observed.status;
  else if (status!=="completed") reason="interrupted";
  else if (leadingGapMs>EDGE_ACQUISITION_MS) reason="late-start";
  else if (lastFrameAtMs<targetEndAtMs) reason="before-deadline";
  else if (lastFrameAtMs>targetEndAtMs+EDGE_ACQUISITION_MS || capture.endedAtMs>targetEndAtMs+EDGE_ACQUISITION_MS)
    reason="late-close";
  else reason="complete";
  return {status:reason,targetEndAtMs,firstFrameAtMs,lastFrameAtMs,leadingGapMs,trailingGapMs,observedDurationMs};
}

export function createFrameRecorder(host) {
  let capture=null,frameId=null,deadlineId=null,pendingRequest=null;
  function finish(status) {
    if (!capture) return;
    const completed=capture;
    capture=null;
    pendingRequest=null;
    if (frameId!==null) host.cancelFrame(frameId);
    if (deadlineId!==null) host.cancelDeadline(deadlineId);
    frameId=deadlineId=null;
    completed.endedAtMs=host.now();
    completed.endRoute=host.route();
    // The browser can move out of focus before its queued lifecycle event
    // reaches the recorder. A deadline cannot publish a nominal success then.
    if (status==="completed") {
      if (host.hidden()) status="hidden";
      else if (!host.focused()) status="focus-lost";
    }
    const values=completed.frameTimestampsMs;
    const validClock=values.every((ms,i)=>Number.isFinite(ms) && (!i || ms>values[i-1]));
    const observed=validClock ? rangeSummary(values,0,values.length-1) : emptyRange("invalid-clock");
    const coverage=coverageFor(completed,observed,status);
    completed.status=status!=="completed" || coverage.status==="complete" ? status
      : observed.status==="ok" ? "incomplete" : "unavailable";
    completed.coverage=coverage;
    completed.observed=observed;
    completed.full=completed.status==="completed" ? observed
      : emptyRange(observed.status==="ok" ? "incomplete-coverage" : observed.status);
    completed.active=activeRange(completed,observed);
    host.onResult(completed);
  }
  function frame(timestamp) {
    frameId=null;
    if (!capture) return;
    if (capture.frameTimestampsMs.length===LIMITS.frames) {
      finish("overflow");
      return;
    }
    capture.frameTimestampsMs.push(timestamp);
    if (timestamp>=capture.startedAtMs+CAPTURE_DURATION_MS) finish("completed");
    else frameId=host.requestFrame(frame);
  }
  function add(kind, route, fields) {
    if (!capture || !ROUTES.includes(route)) return null;
    if (capture.events.length===LIMITS.events) {
      finish("overflow");
      return null;
    }
    const entry={id:capture.events.length+1,kind,atMs:host.now(),route,focused:host.focused(),...fields};
    capture.events.push(entry);
    return entry;
  }
  return {
    isRecording() {return capture!==null;},
    start() {
      if (capture) return false;
      capture={
        schemaVersion:1,captureId:host.id(),startedAtMs:host.now(),requestedDurationMs:CAPTURE_DURATION_MS,
        startRoute:host.route(),frameTimestampsMs:[],events:[],limits:LIMITS
      };
      if (host.hidden()) finish("hidden");
      else if (!host.focused()) finish("focus-lost");
      else {
        // Allow a real frame to cross the requested end. One eventual
        // watchdog exposes the uncovered tail if the observer stalls.
        deadlineId=host.scheduleDeadline(()=>finish("completed"),CAPTURE_DURATION_MS+EDGE_ACQUISITION_MS);
        frameId=host.requestFrame(frame);
      }
      return capture!==null;
    },
    finish,
    routeRequest(targetRoute, controlFocused) {
      if (!capture) return;
      const from=host.route();
      if (targetRoute===from || !ROUTES.includes(targetRoute)) return;
      pendingRequest=add("route-request",from,{targetRoute,controlFocused});
    },
    routeArrived(fromRoute, route, viewFocused) {
      if (!capture) return;
      const request=pendingRequest;
      pendingRequest=null;
      const requestId=request?.route===fromRoute && request.targetRoute===route ? request.id : null;
      add("route-arrived",route,{fromRoute,requestId,viewFocused});
    },
    catalogEdit(controlFocused) {
      if (capture && host.route()==="components") add("catalog-edit","components",{controlFocused});
    },
    keyboard(action) {
      if (capture && KEY_ACTIONS.includes(action)) add("keyboard",host.route(),{action});
    }
  };
}

