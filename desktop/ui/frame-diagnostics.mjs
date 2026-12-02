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

// Some platform accessibility providers truncate a whole editor value.
const PART_BYTES = 4096;
const utf8Width = scalar => scalar < 0x80 ? 1 : scalar < 0x800 ? 2 : scalar < 0x10000 ? 3 : 4;

function exceedsPartSize(raw) {
  if (raw.length > PART_BYTES) return true;
  if (raw.length * 3 <= PART_BYTES) return false;
  let size=0;
  for (const scalar of raw) {
    size+=utf8Width(scalar.codePointAt(0));
    if (size > PART_BYTES) return true;
  }
  return false;
}

export function indexReportParts(raw) {
  const offsets=[0];
  let position=0,bytes=0,partBytes=0;
  for (const scalar of raw) {
    const width=utf8Width(scalar.codePointAt(0));
    if (partBytes + width > PART_BYTES) {
      offsets.push(position);
      partBytes=0;
    }
    position+=scalar.length;
    bytes+=width;
    partBytes+=width;
  }
  offsets.push(position);
  return {offsets,bytes};
}

function jsonEditor(label,raw) {
  const editor=document.createElement("textarea");
  editor.className="output frame-json";
  editor.rows=6;
  editor.readOnly=true;
  editor.spellcheck=false;
  editor.setAttribute("aria-label",label);
  editor.value=raw;
  return editor;
}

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
  let disclosure=null,disclosureId=0;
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
    disclosure=null;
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
  function showFullJson(focusEditor) {
    const {panel,raw}=disclosure;
    const editor=jsonEditor("Frame timing JSON",raw);
    if (disclosure.split) {
      panel.innerHTML='<div class="actions">'+actionButton("Read report in parts","parts")+'</div>';
      panel.append(editor);
    } else panel.replaceChildren(editor);
    if (focusEditor) editor.focus();
  }
  function showJson(button) {
    const panel=section.querySelector("#frame-timing-json-panel");
    const opening=panel.hidden;
    panel.hidden=!opening;
    button.setAttribute("aria-expanded",String(opening));
    button.textContent=opening?"Hide frame timing JSON":"Show frame timing JSON";
    if (opening) {
      const raw=JSON.stringify(result);
      disclosure={panel,raw,id:++disclosureId,split:exceedsPartSize(raw),parts:null};
      showFullJson(false);
    } else {
      disclosure=null;
      panel.replaceChildren();
    }
  }
  async function reportDigest(raw,id) {
    let message="SHA-256 unavailable";
    try {
      const hash=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(raw));
      message="SHA-256: "+Array.from(new Uint8Array(hash),byte=>byte.toString(16).padStart(2,"0")).join("");
    } catch { /* The exact report remains available without a checksum. */ }
    if (disclosure?.id!==id) return;
    disclosure.parts.digest=message;
    renderPartMetadata();
  }
  function renderPartMetadata(announcePosition=false) {
    const {panel,parts}=disclosure;
    const field=panel.querySelector("#frame-timing-part-metadata");
    if (!field) return; // The user can switch back to the whole report during hashing.
    const position="Part "+(parts.index+1)+" of "+(parts.offsets.length-1);
    field.value=["Capture ID: "+result.captureId,"UTF-8 bytes: "+parts.bytes,position,parts.digest].join("\n");
    const status=panel.querySelector("#frame-timing-part-position");
    if (announcePosition) status.textContent=position;
    else status.textContent=parts.digest.startsWith("SHA-256: ")?"Report SHA-256 ready.":parts.digest;
  }
  function selectPart(index,button) {
    const {panel,raw,parts}=disclosure;
    const count=parts.offsets.length-1;
    if (index < 0 || index >= count) return;
    parts.index=index;
    const editor=panel.querySelector("#frame-timing-part-editor textarea");
    editor.value=raw.slice(parts.offsets[index],parts.offsets[index+1]);
    editor.setSelectionRange(0,0);
    editor.scrollTop=0;
    renderPartMetadata(true);
    panel.querySelector('[data-frame-action="part-prev"]').disabled=index===0;
    panel.querySelector('[data-frame-action="part-next"]').disabled=index===count-1;
    if (button?.disabled) editor.focus();
  }
  function showReportParts() {
    if (!disclosure?.split) return;
    const {panel,raw,id}=disclosure;
    if (!disclosure.parts) {
      disclosure.parts={...indexReportParts(raw),index:0,digest:"Computing SHA-256…"};
      void reportDigest(raw,id);
    }
    panel.innerHTML='<section aria-labelledby="frame-timing-parts-title">'
      +'<div class="actions"><h3 id="frame-timing-parts-title" tabindex="-1">Frame timing JSON parts</h3></div>'
      +'<p class="quiet">Join the parts in order without adding spaces or line breaks to recover the original JSON.</p>'
      +'<div id="frame-timing-part-details" role="group" aria-label="Frame timing JSON part details">'
      +'<span class="announcer" id="frame-timing-part-position" role="status"></span></div>'
      +'<div id="frame-timing-part-editor"></div><div class="actions">'
      +actionButton("Previous report part","part-prev")+actionButton("Next report part","part-next")
      +actionButton("Read full JSON","whole")+'</div></section>';
    const metadata=jsonEditor("Frame timing JSON part metadata","");
    metadata.id="frame-timing-part-metadata";
    metadata.classList.add("frame-part-metadata");
    metadata.rows=4;
    panel.querySelector("#frame-timing-part-details").append(metadata);
    const editor=jsonEditor("Frame timing JSON part","");
    panel.querySelector("#frame-timing-part-editor").append(editor);
    selectPart(disclosure.parts.index);
    panel.querySelector("#frame-timing-parts-title").focus();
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
      case "parts":
        showReportParts();
        break;
      case "whole":
        if (disclosure) showFullJson(true);
        break;
      case "part-prev":
      case "part-next":
        if (disclosure?.parts && !button.disabled) {
          selectPart(disclosure.parts.index+(button.dataset.frameAction==="part-next"?1:-1),button);
        }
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
      disclosure=null;
      prepared=false;
    },
    routeArrived(from,to,mainFocused) {
      recorder.routeArrived(from,to,mainFocused);
    }
  };
}

