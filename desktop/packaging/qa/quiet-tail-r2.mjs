// Private, opt-in QA adapter; not imported by any shipped or CI entry point.
import {setTimeout as delay} from "node:timers/promises";

export const quietTailMs = 100;
const trialTimeoutMs = 2000;
const arms = ["clear-only", "clear-overview"];
const tokenKey = "__rustyQaClearQuietTail";

function armRecorder(owner, arm, surface, key, tailMs, timeoutMs) {
  if (window[key]) return "recorder-already-active";
  const input = document.getElementById("catalog-search");
  if (location.hash !== "#components" || document.activeElement !== input ||
      input?.value !== "rocm" || document.querySelector("dialog[open]")) return "start-state-mismatch";
  let initialRowIds = null;
  if (surface === "product") {
    const rows = [...document.querySelectorAll("#catalog-list [data-library-row]")];
    initialRowIds = rows.map(row => row.dataset.libraryRow);
    if (rows.length !== 22 || initialRowIds.some(id => !id) ||
        new Set(initialRowIds).size !== 22 || rows.filter(row => !row.hidden).length !== 2 ||
        document.getElementById("catalog-category")?.value !== "" ||
        document.querySelector("#catalog-list input[type=checkbox]:checked, #catalog-list [data-library-open][aria-expanded=true]")) {
      return "catalog-state-mismatch";
    }
  }

  const now = () => performance.now();
  const deadline = now() + timeoutMs;
  const callbacks = [];
  const listeners = [];
  const waiters = [];
  let clearAt = null, overviewClickAt = null, overviewHashAt = null, tailStartAt = null;
  let ready = false, result = null, timer, raf;
  function listen(target, type, callback) {
    target.addEventListener(type,callback,{capture:true,passive:true});
    listeners.push([target,type,callback]);
  }
  function captureOutcome() {
    // Never read outcome DOM during the measured window or between A's clear
    // and B's click. This snapshot follows the end-bracketing callback.
    const field = document.getElementById("catalog-search");
    const view = document.getElementById("view");
    const outcome = {
      at:now(),
      route:location.hash,
      heading:document.getElementById("page-title")?.textContent ?? null,
      sameField:field === input,
      fieldFocused:!!field && document.activeElement === field,
      fieldEmpty:!!field && field.value === "",
      fieldHidden:field?.hidden ?? null,
      mainFocused:!!view && document.activeElement === view,
      dialogOpen:!!document.querySelector("dialog[open]"),
    };
    if (arm === "clear-only" && surface === "product") {
      const rows = [...document.querySelectorAll("#catalog-list [data-library-row]")];
      outcome.initialRowIds = initialRowIds;
      outcome.rowIds = rows.map(row => row.dataset.libraryRow);
      outcome.visibleCount = rows.filter(row => !row.hidden).length;
      outcome.allCategories = document.getElementById("catalog-category")?.value === "";
      outcome.selectedOrExpanded = !!document.querySelector("#catalog-list input[type=checkbox]:checked, #catalog-list [data-library-open][aria-expanded=true]");
    }
    // B only witnesses the preceding trusted empty-input action and the
    // completed Overview transition; it cannot prove the unmounted rows.
    return outcome;
  }
  function settle(reason) {
    if (result) return;
    cancelAnimationFrame(raf);
    clearTimeout(timer);
    for (const [target,type,callback] of listeners) target.removeEventListener(type,callback,true);
    // Keep marker/callback evidence even if the outcome cannot be read.
    let outcome = null, outcomeError = null;
    if (reason === null) {
      try { outcome = captureOutcome(); }
      catch (error) { outcomeError = String(error?.message ?? error); }
    }
    result = {arm,surface,reason,deadline,callbacks,clearAt,overviewClickAt,overviewHashAt,tailStartAt,
      routeAtEnd:location.hash,outcome,outcomeError};
    for (const {phase,done} of waiters.splice(0)) done(phase === "ready" ? ready : result);
  }
  function startTail(at) { tailStartAt = at; }
  function frame(at) {
    callbacks.push(at);
    if (now() >= deadline) return settle("recorder-timeout");
    if (callbacks.length === 2) {
      ready = true;
      for (let i=waiters.length-1;i>=0;i--) {
        if (waiters[i].phase === "ready") waiters.splice(i,1)[0].done(true);
      }
    }
    if (tailStartAt !== null && at >= tailStartAt + tailMs) return settle(null);
    raf = requestAnimationFrame(frame);
  }

  // Mark the terminal trusted action on the WebView clock, before its DOM work;
  // never start the timer at a later WebDriver round trip or wait for paints.
  listen(document,"input",event => {
    if (!ready || !event.isTrusted) return;
    if (event.target !== input || clearAt !== null || input.value !== "") return settle("unexpected-catalog-input");
    clearAt = now();
    if (arm === "clear-only") startTail(clearAt);
  });
  listen(document,"click",event => {
    if (!ready || !event.isTrusted) return;
    if (arm !== "clear-overview" || clearAt === null || overviewClickAt !== null ||
        event.target?.closest?.("[data-route]")?.dataset.route !== "overview") {
      return settle("unexpected-click");
    }
    overviewClickAt = now();
    startTail(overviewClickAt);
  });
  listen(window,"hashchange",event => {
    if (!ready) return;
    if (!event.isTrusted || arm !== "clear-overview" || overviewClickAt === null ||
        overviewHashAt !== null || location.hash !== "#overview") return settle("unexpected-route");
    overviewHashAt = now();
  });
  const rejectExtraWork = event => {
    if (ready && clearAt !== null && event.isTrusted) settle("quiet-tail-interrupted");
  };
  listen(document,"keydown",rejectExtraWork);
  listen(document,"wheel",rejectExtraWork);
  listen(document,"visibilitychange",() => {
    if (document.hidden) settle("document-hidden");
  });

  window[key] = {
    owner,
    wait(phase, done) {
      if (phase === "ready" && (ready || result)) done(ready && !result);
      else if (phase === "result" && result) done(result);
      else waiters.push({phase,done});
    },
    stop:() => settle("cleaned-up"),
  };
  if (document.hidden) settle("document-hidden");
  else {
    timer = setTimeout(() => settle("recorder-timeout"),timeoutMs);
    raf = requestAnimationFrame(frame);
  }
  return "armed";
}

function waitRecorder(owner,key,phase,done) {
  const recorder = window[key];
  if (recorder?.owner !== owner) return done(null);
  recorder.wait(phase,done);
}
function cleanRecorder(owner,key) {
  const recorder = window[key];
  if (recorder?.owner !== owner) return;
  recorder.stop();
  delete window[key];
}

const inject = (fn, ...args) => "return (" + fn.toString() + ")(" + args.map(arg => JSON.stringify(arg)).join(",") + ");";
const awaitScript = (owner,phase) => "(" + waitRecorder.toString() + ")(" +
  [owner, tokenKey, phase].map(x => JSON.stringify(x)).join(",") + ", arguments[0]);";

export function scoreQuietTail(trace) {
  const callbacks = Array.isArray(trace?.callbacks) ? trace.callbacks : [];
  const startAt = trace?.tailStartAt ?? null;
  const endAt = Number.isFinite(startAt) ? startAt + quietTailMs : null;
  const base = {arm:trace?.arm,surface:trace?.surface,windowMs:quietTailMs,
    startAt,endAt,clearAt:trace?.clearAt ?? null,overviewClickAt:trace?.overviewClickAt ?? null,
    overviewHashAt:trace?.overviewHashAt ?? null,markerToClickMs:null,
    beforeAt:null,afterAt:null,count:null,maxMs:null,over34Ms:null,timingOnly:null,
    actionCompletion:null,clearInputObserved:Number.isFinite(trace?.clearAt)};
  const fail = reason => ({...base,status:"unqualified",reason});
  if (trace?.reason) return fail(trace.reason);
  if (!arms.includes(trace?.arm) || !["product","minimal"].includes(trace.surface) ||
      !Number.isFinite(trace.clearAt) || !Number.isFinite(startAt)) return fail("action-marker-missing");
  if (trace.arm === "clear-only") {
    if (trace.overviewClickAt !== null || trace.overviewHashAt !== null ||
        startAt !== trace.clearAt || trace.routeAtEnd !== "#components") return fail("clear-only-witness-mismatch");
  } else {
    if (!Number.isFinite(trace.overviewClickAt) || !Number.isFinite(trace.overviewHashAt) ||
        startAt !== trace.overviewClickAt || trace.clearAt > startAt ||
        trace.overviewHashAt < startAt || trace.routeAtEnd !== "#overview") return fail("overview-witness-missing");
    base.markerToClickMs = trace.overviewClickAt - trace.clearAt;
  }
  if (callbacks.some((at,i) => !Number.isFinite(at) || (i > 0 && at <= callbacks[i-1]))) {
    return fail("callback-clock-invalid");
  }
  const head = callbacks.findLastIndex(at => at <= startAt);
  const foot = callbacks.findIndex(at => at >= endAt);
  base.beforeAt = head < 0 ? null : callbacks[head];
  base.afterAt = foot < 0 ? null : callbacks[foot];
  if (head < 0 || foot <= head) return fail("quiet-window-not-bracketed");
  let maxMs = 0, over34Ms = 0;
  for (let i=head+1;i<=foot;i++) {
    // Score full callback gaps, including intervals crossing either edge. Do
    // not clip them to 100 ms or include an interval starting at the end.
    const delta = callbacks[i] - callbacks[i-1];
    maxMs = Math.max(maxMs,delta);
    over34Ms += Number(delta > 34);
  }
  const metrics = {count:foot-head,maxMs,over34Ms};
  // An honest timing-only receipt is useful even if the requested action
  // never completed. Keep qualified metrics null and preserve raw trace.
  const outcomeFailure = reason => ({...fail(reason),timingOnly:metrics});
  const outcome = trace.outcome;
  if (!outcome || !Number.isFinite(outcome.at) || outcome.at < base.afterAt) {
    return outcomeFailure("action-outcome-missing");
  }
  if (outcome.route !== trace.routeAtEnd || outcome.dialogOpen !== false) {
    return outcomeFailure("action-outcome-mismatch");
  }
  if (trace.arm === "clear-only") {
    if (outcome.heading !== "Component library" || outcome.sameField !== true ||
        outcome.fieldFocused !== true || outcome.fieldEmpty !== true || outcome.fieldHidden !== false) {
      return outcomeFailure("clear-field-outcome-mismatch");
    }
    if (trace.surface === "product") {
      const {initialRowIds,rowIds,visibleCount,allCategories,selectedOrExpanded} = outcome;
      const validIds = ids => Array.isArray(ids) && ids.length === 22 &&
        ids.every(id => typeof id === "string" && !!id) && new Set(ids).size === 22;
      if (!validIds(initialRowIds) || !validIds(rowIds) ||
          initialRowIds.some(id => !rowIds.includes(id)) || visibleCount !== 22 ||
          allCategories !== true || selectedOrExpanded !== false) {
        return outcomeFailure("clear-catalog-outcome-mismatch");
      }
    }
  } else {
    if (outcome.heading !== "Control room" || outcome.mainFocused !== true) {
      return outcomeFailure("overview-outcome-mismatch");
    }
    if (trace.surface === "minimal" && (outcome.sameField !== true ||
        outcome.fieldEmpty !== true || outcome.fieldHidden !== true)) {
      return outcomeFailure("minimal-overview-outcome-mismatch");
    }
  }
  const actionCompletion = trace.arm === "clear-overview" ? "overview-with-clear-input-only" :
    trace.surface === "product" ? "clear-restored-catalog" : "clear-retained-field";
  return {...base,status:"qualified",reason:null,...metrics,actionCompletion};
}

/**
 * Run this instead of the previous diagnostic observation, once per arm.
 * Host adapter supplies distinct owner, ready Components state, original
 * trusted actions, and the existing owned WebDriver sync/async entry points.
 */
export async function runQuietTailTrial({owner,arm,surface,prepare,execute,executeAsync,clear,openOverview}) {
  if (typeof owner !== "string" || !owner || !arms.includes(arm) ||
      !["product","minimal"].includes(surface)) throw TypeError("Invalid quiet-tail trial identity");
  let trace = {arm,surface,reason:"diagnostic-not-started",callbacks:[]};
  let attempted = false;
  try {
    await prepare({arm,surface});
    attempted = true;
    const installed = await execute(inject(armRecorder,owner,arm,surface,tokenKey,quietTailMs,trialTimeoutMs));
    if (installed !== "armed") {
      trace.reason = installed || "recorder-did-not-arm";
    } else if (await executeAsync(awaitScript(owner,"ready"))) {
      await clear();
      if (arm === "clear-overview") await openOverview();
      // Host-side pacing avoids injecting the collection command during the
      // normal quiet window. This delay supplies no timestamp or proof.
      await delay(quietTailMs + 25);
      trace = await executeAsync(awaitScript(owner,"result")) ??
        {arm,surface,reason:"recorder-lost",callbacks:[]};
    } else {
      trace = await executeAsync(awaitScript(owner,"result")) ??
        {arm,surface,reason:"recorder-not-ready",callbacks:[]};
    }
  } catch (error) {
    trace = {...trace,reason:"trial-driver-error",driverError:String(error?.message ?? error)};
  } finally {
    if (attempted) {
      try { await execute(inject(cleanRecorder,owner,tokenKey)); }
      catch (error) { trace = {...trace,reason:"recorder-cleanup-error",cleanupError:String(error?.message ?? error)}; }
    }
  }
  return {trace,tail:scoreQuietTail(trace)};
}
