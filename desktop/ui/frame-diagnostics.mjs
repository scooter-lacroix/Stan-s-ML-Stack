import {createFrameRecorder} from "./frame-timing.mjs";
import {frameDiagnosticIntro} from "./presentation.mjs";

const KEY_ACTIONS = new Map([
  ["Enter","activate"],[" ","activate"],["Tab","focus-navigation"],["Escape","dismiss"],
  ["ArrowUp","scroll-navigation"],["ArrowDown","scroll-navigation"],["ArrowLeft","scroll-navigation"],["ArrowRight","scroll-navigation"],
  ["PageUp","scroll-navigation"],["PageDown","scroll-navigation"],["Home","scroll-navigation"],["End","scroll-navigation"]
]);
const CAPTURING_COPY = "Capturing for 8 seconds, with a brief wait for the final frame if needed. Navigate or filter as usual, then return to Checks. Keep this window visible and focused.";
const OUTCOME = {
  completed:"Capture complete.",
  incomplete:"Capture incomplete. The WebView did not supply enough evidence at the start or end of the measurement.",
  cancelled:"Capture canceled. The report contains only the frames and actions observed before cancellation.",
  hidden:"Capture stopped when the window became hidden. Keep this window visible for a full measurement.",
  "focus-lost":"Capture stopped when the window lost focus. Keep it active for a full measurement.",
  overflow:"Capture stopped at its local sample limit. The incomplete report cannot be used as a full measurement.",
  unavailable:"The WebView did not provide a usable frame sample. Keep the window visible and try again."
};
const RANGE_REASON = {
  "incomplete-coverage":"The requested window was not fully observed. The partial intervals are reported separately.",
  "no-actions":"No measurable action window. Next time, switch views or enter a component filter during capture.",
  "unmatched-events":"Some action and route records did not match, or the document did not retain focus. Check the raw results before retrying.",
  "uncovered-actions":"The sample does not contain a frame before and after the action window. Wait briefly before the first interaction and after the last one.",
  "insufficient-frames":"Not enough frame timestamps were observed.",
  "invalid-clock":"The WebView reported a non-monotonic frame clock."
};

function rangeCopy(label, range) {
  if (range.status!=="ok") return '<p class="quiet"><strong>'+label+':</strong> '+RANGE_REASON[range.status]+'</p>';
  const ms=value=>value.toFixed(1)+" ms";
  return '<p class="quiet"><strong>'+label+':</strong> '+range.intervalCount+' intervals; median '+ms(range.p50Ms)
    +', 95th percentile '+ms(range.p95Ms)+', 99th percentile '+ms(range.p99Ms)+', longest '+ms(range.maxMs)+'.</p>';
}

function coverageCopy(coverage) {
  const detail = {
    "late-start":"The first frame arrived too late to cover the start.",
    "before-deadline":"No frame reached the requested end. Frame scheduling may have stalled or been suspended.",
    "late-close":"The final frame arrived outside the capture window.",
  }[coverage.status] ?? "";
  if (coverage.firstFrameAtMs===null || coverage.lastFrameAtMs===null) return "";
  return '<p class="quiet">First frame wait: '+coverage.leadingGapMs.toFixed(1)
    +' ms. Unobserved time before the requested end: '+coverage.trailingGapMs.toFixed(1)+' ms. '+detail+'</p>';
}

export function createFrameDiagnostics(route) {
  let section=null,prepared=false,result=null,listeners=null;
  const recorder=createFrameRecorder({
    now:()=>performance.now(),
    id:()=>Array.from(crypto.getRandomValues(new Uint8Array(12)),n=>n.toString(16).padStart(2,"0")).join(""),
    route,focused:()=>document.hasFocus(),hidden:()=>document.hidden,
    requestFrame:callback=>requestAnimationFrame(callback),cancelFrame:id=>cancelAnimationFrame(id),
    scheduleDeadline:(callback,ms)=>setTimeout(callback,ms),cancelDeadline:id=>clearTimeout(id),
    onResult(report) {
      listeners?.abort();
      listeners=null;
      result=report;
      const restore=section?.contains(document.activeElement);
      render();
      if (restore) section.querySelector("h2")?.focus({preventScroll:true});
    }
  });

  function actionButton(label, action, kind="ghost") {
    return '<button class="button '+kind+'" type="button" data-frame-action="'+action+'">'+label+'</button>';
  }
  function render() {
    if (!section) return;
    const heading=result && !prepared && !recorder.isRecording() ? "Frame timing results" : "Frame diagnostics";
    let body;
    if (recorder.isRecording()) {
      body='<p class="quiet" role="status">'+CAPTURING_COPY+'</p>'
        +'<div class="actions">'+actionButton("Cancel frame capture","cancel")+'</div>';
    } else if (prepared) {
      body='<p class="quiet" role="status" id="frame-capture-instructions">Wait briefly after starting, then switch between Overview and Components or try a component filter. Finish before the 8 seconds end and return to Checks for results or to cancel. Keep this window visible and active.</p>'
        +'<p class="quiet">The app records WebView frame timestamps and coarse actions, never the text you type. This only measures frame scheduling, not what your display presents. Nothing is sent or saved.</p>'
        +'<div class="actions">'+actionButton("Start 8-second capture","start","primary")+actionButton("Back","back")+'</div>';
    } else if (result) {
      body='<p class="quiet" role="status">'+OUTCOME[result.status]+'</p>'
        +rangeCopy("Whole capture",result.full)
        +(result.full.status!=="ok" && result.observed.status==="ok" ? rangeCopy("Partial observed intervals",result.observed) : "")
        +rangeCopy(result.full.status==="ok" ? "Observed action window" : "Partial action window",result.active)
        +coverageCopy(result.coverage)
        +'<p class="quiet">These timestamps measure when the WebView scheduled frames, not physical display output. The latest capture is only kept in this window.</p>'
        +'<div class="actions"><button type="button" class="button ghost" data-frame-action="json" aria-expanded="false" aria-controls="frame-timing-json-panel">Show frame timing JSON</button>'
        +actionButton("Measure frame timing","prepare")+'</div><div id="frame-timing-json-panel" hidden></div>';
    } else {
      body=frameDiagnosticIntro
        +'<div class="actions">'+actionButton("Measure frame timing","prepare")+'</div>';
    }
    section.innerHTML='<h2 id="frame-diagnostics-title" tabindex="-1">'+heading+'</h2>'+body;
  }

  function visible() {
    if (document.hidden) recorder.finish("hidden");
  }
  function onRouteRequest(event) {
    if (!event.isTrusted || event.button!==0 || !(event.target instanceof Element)) return;
    const control=event.target.closest('a[href^="#"],button[data-go]');
    if (!control || control.disabled) return;
    const targetRoute=control.dataset.go ?? control.getAttribute("href")?.slice(1);
    recorder.routeRequest(targetRoute,document.activeElement===control);
  }
  function onInput(event) {
    if (!event.isTrusted || event.target?.id!=="catalog-search") return;
    recorder.catalogEdit(document.activeElement===event.target);
  }
  function onKey(event) {
    if (!event.isTrusted || !(event.target instanceof Element)) return;
    const action=KEY_ACTIONS.get(event.key);
    if (!action) return;
    if (event.target.closest("#frame-diagnostics")) {
      // Keep the actual keyboard transition out of the armed control,
      // without recording diagnostic commands or text-field interactions.
      const leavingCancel=action==="focus-navigation" && !event.ctrlKey && !event.altKey && !event.metaKey
        && event.target.matches('button[data-frame-action="cancel"]');
      if (!leavingCancel) return;
    }
    if (action!=="focus-navigation" && (event.target.isContentEditable || event.target.matches("input:not([type=checkbox]),textarea,select"))) return;
    recorder.keyboard(action);
  }
  function start(button) {
    prepared=false;
    result=null;
    listeners=new AbortController();
    const options={capture:true,signal:listeners.signal};
    document.addEventListener("click",onRouteRequest,options);
    document.addEventListener("input",onInput,options);
    document.addEventListener("keydown",onKey,options);
    document.addEventListener("visibilitychange",visible,options);
    window.addEventListener("pagehide",()=>recorder.finish("hidden"),options);
    window.addEventListener("blur",()=>recorder.finish(document.hidden?"hidden":"focus-lost"),{signal:listeners.signal});
    if (recorder.start()) {
      // Replacing a focused button can briefly blur the native WebView and
      // interrupt capture. Keep the armed button and its focus in place.
      section.querySelector("#frame-capture-instructions").textContent=CAPTURING_COPY;
      section.querySelector('[data-frame-action="back"]').hidden=true;
      button.dataset.frameAction="cancel";
      button.classList.replace("primary","ghost");
      button.textContent="Cancel frame capture";
    }
  }
  function showJson(button) {
    const panel=section.querySelector("#frame-timing-json-panel");
    const opening=panel.hidden;
    const existing=panel.querySelector("textarea");
    if (opening) {
      const text=document.createElement("textarea");
      text.className="output frame-json";
      text.rows=6;
      text.readOnly=true;
      text.spellcheck=false;
      text.setAttribute("aria-label","Frame timing JSON");
      text.value=JSON.stringify(result);
      panel.append(text);
    } else {
      existing?.remove();
    }
    panel.hidden=!opening;
    button.setAttribute("aria-expanded",String(opening));
    button.textContent=opening?"Hide frame timing JSON":"Show frame timing JSON";
  }
  function onClick(event) {
    if (!event.isTrusted || !(event.target instanceof Element)) return;
    const button=event.target.closest("button[data-frame-action]");
    if (!button) return;
    switch (button.dataset.frameAction) {
      case "prepare":
      case "back":
        prepared=button.dataset.frameAction==="prepare";
        render();
        section.querySelector('[data-frame-action="'+(prepared?"start":"prepare")+'"]').focus({preventScroll:true});
        break;
      case "start":
        if (prepared && !recorder.isRecording()) start(button);
        break;
      case "cancel":
        recorder.finish("cancelled");
        break;
      case "json":
        if (result) showJson(button);
        break;
    }
  }
  return {
    mount(node,initialActivation) {
      section=node;
      prepared=Boolean(initialActivation);
      section.addEventListener("click",onClick);
      render();
      if (initialActivation?.focusStart) section.querySelector('[data-frame-action="start"]').focus({preventScroll:true});
    },
    unmount() {
      section?.removeEventListener("click",onClick);
      section=null;
      prepared=false;
    },
    routeArrived(from,to,mainFocused) {
      recorder.routeArrived(from,to,mainFocused);
    }
  };
}

