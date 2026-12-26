// Private, opt-in extension to the accepted R2 QA adapter. Not shipped or a gate.
// Clock diagnostics and Foundation no-restore control; mutation qualification is untimed.
import {setTimeout as delay} from "node:timers/promises";

export const quietTailMs = 100;
const trialTimeoutMs = 2000;
const arms = ["clear-only", "clear-overview"];
const tokenKey = "__rustyQaClearQuietTail";
const exactRows = ["rocm","rocm-smi","pytorch","triton","onnx","migraphx","migraphx-python","flash-attn",
  "flash-attn-triton","flash-attn-ck","mpi4py","megatron","aiter","deepspeed","vllm","bitsandbytes","wandb",
  "comfyui","vllm-studio","textgen","permanent-env","llama-cpp"];
const scopes = ["all","foundation"];

function armRecorder(owner, arm, surface, key, tailMs, timeoutMs, catalogScope, expectedIds, qualifyMutations) {
  if (window[key]) return "recorder-already-active";
  const input = document.getElementById("catalog-search");
  if (location.hash !== "#components" || document.activeElement !== input ||
      input?.value !== "rocm" || document.querySelector("dialog[open]")) return "start-state-mismatch";
  let initialRowIds = null, initialRows = null, initialTally = null, initialVisibleIds=null, initialCategory=null, tally = null;
  if (surface === "product") {
    const rows = [...document.querySelectorAll("#catalog-list [data-library-row]")];
    initialRows = rows;
    initialRowIds = rows.map(row => row.dataset.libraryRow);
    tally = document.getElementById("library-results-count");
    initialTally = tally?.textContent;
    initialVisibleIds = rows.filter(row => !row.hidden).map(row => row.dataset.libraryRow).sort();
    initialCategory = document.getElementById("catalog-category")?.value;
    if (input.type !== "search" || rows.length !== 22 || initialRowIds.some(id => !expectedIds.includes(id)) ||
        new Set(initialRowIds).size !== 22 || JSON.stringify(initialVisibleIds) !== '["rocm","rocm-smi"]' ||
        initialTally !== "2 of 22 shown" ||
        initialCategory !== (catalogScope === "foundation" ? "Foundation" : "") ||
        document.querySelector("#catalog-list input[type=checkbox]:checked, #catalog-list [data-library-open][aria-expanded=true]")) {
      return "catalog-state-mismatch";
    }
  }

  const now = () => performance.now();
  const deadline = now() + timeoutMs;
  const callbacks = [], callbackEntries = [];
  let clearEvent = null, clearExitAt = null, clearEntryIndex = null, clearExitIndex = null;
  const mutationCounts = {hidden:[],tally:0,other:0,beforeClear:0,afterClearDispatch:0};
  let observer;
  function readMutations(records) {
    // Delivered and pending records must belong to this event envelope;
    // no background work before/after the exact trusted clear gets credit.
    if (clearAt === null) { mutationCounts.beforeClear+=records.length; return; }
    if (clearExitAt !== null) { mutationCounts.afterClearDispatch+=records.length; return; }
    for (const record of records) {
      if (record.type === "attributes" && initialRows.includes(record.target)) {
        mutationCounts.hidden.push(record.target.dataset.libraryRow);
      } else if (record.target === tally || tally.contains(record.target)) mutationCounts.tally++;
      else mutationCounts.other++;
    }
  }
  // Separate non-timing qualification arm; no observer in either clock arm.
  if (qualifyMutations) {
    observer = new MutationObserver(readMutations);
    observer.observe(document.getElementById("catalog-list"),{attributes:true,attributeFilter:["hidden"],childList:true,subtree:true});
    observer.observe(tally,{childList:true,characterData:true,subtree:true});
  }
  const listeners = [];
  const waiters = [];
  let clearAt = null, overviewClickAt = null, overviewHashAt = null, tailStartAt = null;
  let ready = false, result = null, timer, raf;
  function listen(target, type, callback) {
    target.addEventListener(type,callback,{capture:true,passive:true});
    listeners.push([target,type,callback,true]);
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
      fieldType:field?.type ?? null,
      mainFocused:!!view && document.activeElement === view,
      dialogOpen:!!document.querySelector("dialog[open]"),
    };
    if (arm === "clear-only" && surface === "product") {
      const rows = [...document.querySelectorAll("#catalog-list [data-library-row]")];
      outcome.initialRowIds = initialRowIds;
      outcome.rowIds = rows.map(row => row.dataset.libraryRow);
      outcome.visibleCount = rows.filter(row => !row.hidden).length;
      outcome.visibleIds = rows.filter(row => !row.hidden).map(row=>row.dataset.libraryRow).sort();
      outcome.sameRows = rows.every((row,i)=>row===initialRows[i]) && rows.length===initialRows.length;
      outcome.category = document.getElementById("catalog-category")?.value;
      outcome.allCategories = outcome.category === "";
      outcome.initialTally = initialTally;
      outcome.tally = document.getElementById("library-results-count")?.textContent;
      outcome.sameTally = tally === document.getElementById("library-results-count");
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
    for (const [target,type,callback,capture] of listeners) target.removeEventListener(type,callback,capture);
    if (observer) {
      readMutations(observer.takeRecords());
      observer.disconnect();
    }
    // Keep marker/callback evidence even if the outcome cannot be read.
    let outcome = null, outcomeError = null;
    if (reason === null) {
      try { outcome = captureOutcome(); }
      catch (error) { outcomeError = String(error?.message ?? error); }
    }
    result = {arm,surface,catalogScope,qualifyMutations,reason,deadline,callbacks,callbackEntries,
      clearAt,clearExitAt,clearEntryIndex,clearExitIndex,overviewClickAt,overviewHashAt,tailStartAt,
      initialVisibleIds,initialCategory,initialTally,
      mutationCounts:qualifyMutations?mutationCounts:null,routeAtEnd:location.hash,outcome,outcomeError};
    for (const {phase,done} of waiters.splice(0)) done(phase === "ready" ? ready : result);
  }
  function startTail(at) { tailStartAt = at; }
  function frame(at) {
    const entered = now();
    if (callbacks.length >= 512) return settle("recorder-overflow");
    callbacks.push(at);
    callbackEntries.push(entered);
    if (entered >= deadline) return settle("recorder-timeout");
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
    if (observer) readMutations(observer.takeRecords());
    clearAt = now();
    clearEntryIndex = callbacks.length;
    clearEvent = event;
    if (arm === "clear-only") startTail(clearAt);
  });
  // The exact app attaches input on #view. This Window bubble listener is
  // downstream of that app handler; never read layout or DOM here. It is an
  // event-envelope endpoint, not native WebKit layout/paint or JS self-time.
  function markExit(event) {
    if (!ready || !event.isTrusted || event !== clearEvent) return;
    if (clearExitAt !== null) return settle("duplicate-input-exit");
    if (observer) readMutations(observer.takeRecords());
    clearExitAt = now();
    clearExitIndex = callbacks.length;
  }
  window.addEventListener("input",markExit,{capture:false,passive:true});
  listeners.push([window,"input",markExit,false]);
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
  // The browser can commit the newly emptied search value on blur before
  // the intended Overview click. Permit that exact field's one trusted
  // commit after clear; don't require it or interpret it as another input.
  let clearCommitted=false;
  listen(document,"change",event => {
    if (!ready || !event.isTrusted) return;
    if (event.target !== input || clearAt === null || input.value !== "" || clearCommitted)
      return settle("unexpected-change");
    clearCommitted=true;
  });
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
  if (!scopes.includes(trace?.catalogScope)) return fail("invalid-catalog-scope");
  if (trace.catalogScope === "foundation" && (trace.surface!=="product"||trace.arm!=="clear-only"))
    return fail("invalid-foundation-control");
  if (trace.surface === "product" && (JSON.stringify(trace.initialVisibleIds)!=='["rocm","rocm-smi"]'||
    trace.initialCategory!==(trace.catalogScope==="foundation"?"Foundation":"")||trace.initialTally!=="2 of 22 shown"))
    return fail("catalog-initial-witness-mismatch");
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
      const {initialRowIds,rowIds,visibleCount,visibleIds,allCategories,selectedOrExpanded,sameRows,
        category,initialTally,tally,sameTally} = outcome;
      const validIds = ids => Array.isArray(ids) && ids.length === 22 &&
        ids.every(id => exactRows.includes(id)) && new Set(ids).size === 22;
      const foundation=trace.catalogScope === "foundation";
      const expectedVisible=(foundation?["rocm","rocm-smi"]:exactRows).slice().sort();
      if (!validIds(initialRowIds) || !validIds(rowIds) ||
          initialRowIds.some(id => !rowIds.includes(id)) || visibleCount !== expectedVisible.length ||
          JSON.stringify(visibleIds)!==JSON.stringify(expectedVisible) || sameRows!==true ||
          allCategories !== !foundation || category !== (foundation?"Foundation":"") ||
          initialTally!=="2 of 22 shown" || tally!==expectedVisible.length+" of 22 shown" ||
          sameTally!==true || outcome.fieldType!=="search" || selectedOrExpanded !== false) {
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
    trace.surface === "product" ? (trace.catalogScope==="foundation"?"clear-unchanged-foundation":"clear-restored-catalog") : "clear-retained-field";
  return {...base,status:"qualified",reason:null,...metrics,actionCompletion};
}

/**
 * Run this instead of the previous diagnostic observation, once per arm.
 * Host adapter supplies distinct owner, ready Components state, original
 * trusted actions, and the existing owned WebDriver sync/async entry points.
 */
export async function runQuietTailTrial({owner,arm,surface,catalogScope="all",qualifyMutations=false,
  prepare,execute,executeAsync,clear,openOverview}) {
  if (typeof owner !== "string" || !owner || !arms.includes(arm) ||
      !["product","minimal"].includes(surface) || !scopes.includes(catalogScope) ||
      typeof qualifyMutations!=="boolean" ||
      ((catalogScope==="foundation"||qualifyMutations) && (surface!=="product"||arm!=="clear-only")))
    throw TypeError("Invalid quiet-tail trial identity");
  let trace = {arm,surface,reason:"diagnostic-not-started",callbacks:[]};
  let attempted = false;
  try {
    await prepare({arm,surface,catalogScope,qualifyMutations});
    attempted = true;
    const installed = await execute(inject(armRecorder,owner,arm,surface,tokenKey,quietTailMs,trialTimeoutMs,
      catalogScope,exactRows,qualifyMutations));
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
  const tail=scoreQuietTail(trace);
  if (qualifyMutations) return {trace,tail:null,clockEvidence:null,mutationQualification:scoreMutationQualification(trace)};
  return {trace,tail,clockEvidence:scoreClockEvidence(trace),mutationQualification:null};
}

// Distinct from the existing rAF scores: elapsed entry-clock versus rAF
// timestamps, signed lag, and actual event-envelope time. A missing bubble,
// bad clock sequence or insufficient bracket never yields qualified metrics.
export function scoreClockEvidence(trace) {
  const tail=scoreQuietTail(trace);
  const fail=reason=>({status:"unqualified",reason});
  if (tail?.status!=="qualified" || trace?.qualifyMutations!==false || trace.mutationCounts!==null) return fail("not-qualified-clock-arm");
  const stamps=trace.callbacks, entries=trace.callbackEntries, exit=trace.clearExitAt;
  const next=trace.clearExitIndex, first=trace.clearEntryIndex-1;
  if (!Array.isArray(entries)||entries.length!==stamps.length||entries.length>512||
      entries.some((value,index)=>!Number.isFinite(value)||value<0||(index>0&&value<entries[index-1]))||
      entries.at(-1)>trace.outcome.at||!Number.isFinite(exit)||exit<trace.clearAt||exit>trace.outcome.at||
      (trace.arm==="clear-overview"&&exit>trace.overviewClickAt)||
      !Number.isSafeInteger(trace.clearEntryIndex)||trace.clearEntryIndex<2||
      next!==trace.clearEntryIndex||next>=entries.length||
      entries[first]>trace.clearAt||entries[next]<exit) return fail("event-or-entry-clock-invalid");
  // Use dispatch order, not ties from the coarse clock, to identify the
  // exact next callback. Both entry and bubble are in one dispatch.
  const last=entries.findIndex((value,i)=>i>=next&&value>=tail.endAt);
  if (last<next) return fail("entry-clock-window-not-bracketed");
  const gaps=[];
  for (let i=first+1;i<=last;i++) {
    gaps.push({stampStart:stamps[i-1],stampEnd:stamps[i],stampGapMs:stamps[i]-stamps[i-1],
      entryStart:entries[i-1],entryEnd:entries[i],entryGapMs:entries[i]-entries[i-1],
      startLagMs:entries[i-1]-stamps[i-1],endLagMs:entries[i]-stamps[i],
      ...(trace.arm==="clear-overview"?{wallBeforeClickMs:Math.max(0,Math.min(entries[i],trace.overviewClickAt)-entries[i-1])}:{})});
  }
  return {status:"qualified",reason:null,eventEnvelopeMs:exit-trace.clearAt,
    clearEntryAt:trace.clearAt,clearExitAt:exit,firstCallbackAfterExitMs:entries[next]-exit,
    maxEntryGapMs:Math.max(...gaps.map(gap=>gap.entryGapMs)),
    maxStampGapMs:Math.max(...gaps.map(gap=>gap.stampGapMs)),gaps};
}

export function scoreMutationQualification(trace) {
  const tail=scoreQuietTail(trace);
  const fail=reason=>({status:"unqualified",reason});
  if (tail?.status!=="qualified"||trace?.qualifyMutations!==true||
      trace.arm!=="clear-only"||trace.surface!=="product"||!Number.isFinite(trace.clearExitAt)||
      trace.clearExitAt<trace.clearAt||trace.clearExitAt>trace.outcome.at||
      !Number.isSafeInteger(trace.clearEntryIndex)||trace.clearEntryIndex<2||
      trace.clearExitIndex!==trace.clearEntryIndex||trace.clearExitIndex>=trace.callbacks.length)return fail("not-qualified-mutation-arm");
  const expectedHidden=trace.catalogScope==="foundation"?[]:exactRows.filter(id=>!["rocm","rocm-smi"].includes(id)).sort();
  const observed=trace.mutationCounts;
  if (!observed||!Array.isArray(observed.hidden)||
      JSON.stringify(observed.hidden.slice().sort())!==JSON.stringify(expectedHidden)||
      observed.tally!==(expectedHidden.length?1:0)||observed.other!==0||
      observed.beforeClear!==0||observed.afterClearDispatch!==0)
    return fail("unexpected-catalog-mutation");
  return {status:"qualified",reason:null,hiddenTransitions:observed.hidden.length,tallyTransitions:observed.tally,
    rowIds:observed.hidden.slice().sort(),timing:"not scored; mutation-only qualification"};
}
