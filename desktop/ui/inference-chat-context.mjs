// The note is entered by the user. The original model only counts the two
// prepared inputs. It does not generate a summary or apply conversation changes.
import {terminalGraceMs} from "./inference-chat-wire.mjs";

export const previewPrompt="Continue.";
const fmt=new Intl.NumberFormat();

export const contextDialog=`
  <dialog id="inference-chat-compact-dialog" aria-labelledby="inference-chat-compact-title" aria-describedby="inference-chat-compact-help">
    <h2 id="inference-chat-compact-title">Compact conversation</h2>
    <p id="inference-chat-compact-help">Replace selected older exchanges with a note you write. The exchanges you keep stay word for word. Your draft and response settings do not change.</p>
    <form id="inference-chat-compact-form" novalidate>
      <div class="inference-chat-compact-fields">
        <label for="inference-chat-compact-keep">Recent exchanges to keep</label>
        <input id="inference-chat-compact-keep" type="number" min="0" step="1" aria-describedby="inference-chat-compact-scope">
        <p id="inference-chat-compact-scope" class="quiet"></p>
        <details id="inference-chat-compact-inspect">
          <summary>Review older exchanges before replacing them</summary>
          <label for="inference-chat-compact-original">Select an exchange to read</label>
          <select id="inference-chat-compact-original" disabled></select>
          <div id="inference-chat-compact-old-turns" hidden>
            <p><strong>You</strong></p><p id="inference-chat-compact-old-user"></p>
            <p><strong>Assistant</strong></p><p id="inference-chat-compact-old-reply"></p>
          </div>
        </details>
        <label for="inference-chat-compact-note">What should the model remember?</label>
        <textarea id="inference-chat-compact-note" rows="4" maxlength="1048576" autofocus aria-describedby="inference-chat-compact-note-help"></textarea>
        <p id="inference-chat-compact-note-help" class="quiet">Include decisions, constraints, names or open questions you still need. Only this note, not the replaced words, will be sent in future prompts.</p>
      </div>
      <p id="inference-chat-compact-input" class="quiet"></p>
      <p id="inference-chat-compact-result" role="status"></p>
      <p id="inference-chat-compact-error" role="alert"></p>
      <div class="actions">
        <button class="button ghost" type="button" id="inference-chat-compact-close">Keep conversation unchanged</button>
        <button class="button secondary" type="submit" id="inference-chat-compact-measure">Measure with local runtime</button>
        <button class="button ghost" type="button" id="inference-chat-compact-cancel" hidden>Stop measurement</button>
        <button class="button primary" type="button" id="inference-chat-compact-apply" hidden>Apply compaction</button>
      </div>
    </form>
    <p class="quiet">Review does not generate a reply. After applying, the original messages remain readable under Earlier messages. Undo is available until a new reply begins or you clear the conversation.</p>
  </dialog>`;

const integer=(n,min=1)=>Number.isSafeInteger(n)&&n>=min;
function readMeasurement(value,expectedTokens,noteBytes) {
  if (!value||!(value.inputBefore===null||integer(value.inputBefore))||
      !integer(value.inputAfter)||!integer(value.contextTokens,2)||!integer(value.bytesBefore)||
      !integer(value.bytesAfter)||value.bytesAfter>1048576||
      !integer(value.framedNoteBytes,noteBytes+1)||value.framedNoteBytes>=value.bytesAfter||
      value.responseTokens!==expectedTokens||
      value.fits!==(value.inputAfter+value.responseTokens<value.contextTokens))return null;
  return value;
}
const finiteText=(value,fallback)=>typeof value==="string"&&value.trim()?value.slice(0,600):fallback;
const unchanged="No messages were changed.";
const invalidStop="The stop receipt did not match the active measurement. "+unchanged;
const confirmedStop=Object.freeze({detail:"Measurement canceled. "+unchanged});
function describe(result) {
  const before=result.inputBefore===null ?
    "The original exceeds Desktop’s safe request limit, so its token count was not measured." :
    "Original: "+fmt.format(result.inputBefore)+" input tokens.";
  const after=" Compacted: "+fmt.format(result.inputAfter)+" input tokens. ";
  const limit="The selected service has "+fmt.format(result.contextTokens)+" context tokens. The current reply limit is "+
    fmt.format(result.responseTokens)+" tokens.";
  if (!result.fits)return before+after+limit+" This proposal does not fit. Shorten the note or keep fewer exchanges.";
  if(result.inputBefore!==null&&result.inputBefore<=result.inputAfter)return before+after+limit+
    " This note does not reduce tokens. Shorten the note or keep fewer exchanges.";
  if(result.inputBefore===null&&result.bytesAfter>=result.bytesBefore)return before+after+limit+
    " This note does not reduce input bytes. Shorten the note or keep fewer exchanges.";
  return before+after+limit+" This proposal fits, including the reply.";
}
const acceptable=r=>r.fits&&(r.inputBefore===null?r.bytesAfter<r.bytesBefore:r.inputAfter<r.inputBefore);

export function createChatContextReview({wire,bytes,current,adopt,changed,focusAfterInvalidation}) {
  let nodes=null, review=null, operation=null;
  const fresh=r=>review===r&&nodes?.dialog.open&&current(r.snapshot);
  const scoped=o=>operation===o;
  const visible=o=>scoped(o)&&fresh(o.review);
  function syncInspectionChoices() {
    const {history,minKeep}=review.snapshot;
    const keep=nodes.keep.valueAsNumber,total=history.length/2;
    const count=integer(keep,minKeep)&&keep<total?total-keep:0;
    if(count===nodes.inspectionRows)return;
    nodes.inspectionRows=count;
    nodes.inspectedIndex=null;
    const list=document.createDocumentFragment();
    // A details disclosure opens before its toggle event. Prepare only
    // bounded choice labels so the very first native selection can work.
    if(count){
      const option=(label,value)=>{
        const element=document.createElement("option");
        element.value=value;element.textContent=label;
        return element;
      };
      list.append(option("Choose an exchange",""));
      for(let index=0;index<count;index++)list.append(option("Exchange "+(index+1),String(index)));
    }
    nodes.original.replaceChildren(list);
    nodes.original.disabled=!count;
  }
  function paintInspection() {
    if(!nodes||!review)return;
    const selected=nodes.original.value;
    if(!nodes.inspect.open&&selected!=="")nodes.original.value="";
    const index=nodes.inspect.open&&selected!==""?Number(selected):-1;
    if(nodes.inspectedIndex===index)return;
    nodes.inspectedIndex=index;
    const valid=index>=0&&index<nodes.inspectionRows;
    const {history}=review.snapshot;
    // Never copy message text until an exchange in an open review is selected.
    nodes.olderTurns.hidden=!valid;
    nodes.olderUser.textContent=valid?history[index*2].content:"";
    nodes.olderReply.textContent=valid?history[index*2+1].content:"";
  }
  function paint() {
    if(!review||!nodes)return;
    const pending=operation?.review===review;
    const canEdit=!pending;
    nodes.keep.readOnly=!canEdit;
    nodes.note.readOnly=!canEdit;
    const keep=nodes.keep.valueAsNumber, total=review.snapshot.history.length/2;
    const min=review.snapshot.minKeep;
    const scope=integer(keep,min)&&keep<total?
      "Replace "+(total-keep===1?"the oldest exchange":"the oldest "+(total-keep)+" exchanges")+
        (keep===0?". Only the note will carry this earlier context.":". The selected recent exchanges stay.")+
        " Unfinished responses aren’t included.":
      "Choose from "+min+" to "+(total-1)+" recent exchanges.";
    if(nodes.scope.textContent!==scope)nodes.scope.textContent=scope;
    nodes.measure.setAttribute("aria-disabled",String(!canEdit));
    nodes.cancel.hidden=!pending;
    nodes.cancel.setAttribute("aria-disabled",String(!!(pending&&operation.cancelWanted)));
    nodes.cancel.textContent=pending&&operation.cancelWanted?"Stop requested…":"Stop measurement";
    nodes.apply.hidden=!review.result||!acceptable(review.result);
    nodes.apply.setAttribute("aria-disabled",String(!canEdit));
    if (nodes.result.textContent!==review.detail)nodes.result.textContent=review.detail;
    if (nodes.error.textContent!==review.error)nodes.error.textContent=review.error;
  }
  function restoreStopFocus() {
    if(document.activeElement===nodes?.cancel)nodes.measure.focus({preventScroll:true});
  }
  function release(o) {
    clearTimeout(o.timer);
    operation=null;
  }
  function retireDetachedTerminal(o) {
    // A native terminal proves the matching slot is already released. Only
    // a review that still owns its dialog needs the separate Invoke outcome.
    if(review===o.review||!o.nativeTerminal||o.stopConflict)return false;
    release(o);
    o.review=null;
    return true;
  }
  function finish(o, terminal) {
    if(!scoped(o))return;
    const display=visible(o);
    release(o);
    if(!display&&review===o.review){
      // The URL can retire this review before the queued route teardown.
      dismiss(false);
      return;
    }
    if(display){
      restoreStopFocus();
      o.review.result=o.stopIntent||o.stopConflict?null:terminal.result??null;
      if(o.stopConflict){
        // A later exact terminal on an explicit retry may resolve the stop,
        // but it cannot make a proposal from contradictory evidence usable.
        const resolved=terminal===confirmedStop;
        o.review.detail=resolved?"Measurement canceled after an inconsistent stop receipt. "+unchanged:"";
        o.review.error=resolved?"":invalidStop;
      }else{
        o.review.detail=o.review.result?describe(o.review.result):
          terminal.result?"Measurement finished before it could be stopped. "+unchanged:terminal.detail??"";
        o.review.error=terminal.error??"";
      }
      paint();
    }
    changed();
  }
  function event(o,value) {
    if (!scoped(o)||!value||value.requestId!==o.requestId)return;
    if(value.kind==="start"&&!o.started&&!o.terminal){
      o.started=true;
      return;
    }
    if(o.terminal) {
      o.nativeTerminal=false;
      o.terminal={error:"The local runtime sent more than one measurement outcome. "+unchanged};
    } else if(value.kind==="measured"&&o.started){
      const result=readMeasurement(value.measurement,o.responseTokens,o.noteBytes);
      o.nativeTerminal=result!==null;
      o.terminal=result?{result}:{error:"The local runtime returned an invalid token measurement. "+unchanged};
    } else if(value.kind==="cancelled"&&o.started) {
      o.nativeTerminal=true;
      o.terminal=confirmedStop;
    } else if(value.kind==="failed"&&o.started){
      o.nativeTerminal=typeof value.detail==="string"&&value.detail.length<=600&&Boolean(value.detail.trim());
      o.terminal={error:finiteText(value.detail,"The local runtime could not measure this conversation.")+" "+unchanged};
    } else {
      o.terminal={error:"The local runtime returned an unexpected measurement result. "+unchanged};
    }
    if(retireDetachedTerminal(o)){changed();return;}
    if(o.settled)finish(o,o.terminal);
    else if(o.deferredFailure)finish(o,o.terminal===confirmedStop?confirmedStop:o.deferredFailure);
  }
  function stop(o) {
    if(!scoped(o)||o.cancelWanted)return;
    o.stopIntent=true;
    o.cancelWanted=true;
    if(visible(o)){
      if(!o.stopConflict)o.review.error="";
      if(!o.dispatched)o.review.detail=o.requestId?
        "Stopping the measurement reservation. It has not started.":
        "Waiting for the reservation so it can be stopped before measurement.";
      paint();
    }
    if(o.requestId)void requestStop(o);
  }
  async function requestStop(o) {
    try{
      const outcome=await wire.cancel(o.requestId);
      if(!scoped(o))return;
      if(outcome==="releasedBeforeStream"){
        // IPC may have dispatched before the native worker claimed its
        // reservation. Only the owned native start/terminal can contradict
        // an exact release of an as-yet unclaimed reservation.
        if(!o.started&&!o.terminal)finish(o,confirmedStop);
        else {
          o.stopConflict=true;
          o.cancelWanted=false;
          if(visible(o)){o.review.error=invalidStop;paint();}
        }
      } else if(outcome==="notActive"){
        if(!o.dispatched)finish(o,{detail:"No active measurement reservation was found. "+unchanged});
        else if(visible(o)){
          o.cancelWanted=false;
          o.review.error="The local runtime did not confirm the stop. Wait for the result or try stopping again.";
          paint();
        }
      } else if(!o.dispatched){
        throw new Error("The runtime reported a measurement Desktop did not open. Its reservation was not confirmed as released.");
      }
    }catch(failure){
      if(visible(o)){
        o.cancelWanted=false;
        if(!o.dispatched)o.review.detail="Desktop has not started the measurement. Retry stopping its reservation.";
        o.review.error=finiteText(typeof failure==="string"?failure:failure?.message,"The local runtime did not confirm the stop.");
        paint();
      } else if(!o.dispatched)finish(o,{error:"The reserved measurement was not confirmed as stopped. "+unchanged});
    }
  }
  function clearPreview(r) {
    if(document.activeElement===nodes?.apply)nodes.measure.focus({preventScroll:true});
    r.result=null;r.detail="";r.error="";r.choice=null;
  }
  async function measure(r) {
    if(!fresh(r)||operation)return;
    clearPreview(r);
    const note=nodes.note.value,keep=nodes.keep.valueAsNumber;
    const {serviceId,history,priorNote,draft,settings,minKeep}=r.snapshot;
    if (!integer(keep,minKeep)||keep>=history.length/2||!note.trim()){
      r.error="Enter a note and choose how many recent exchanges to keep.";
      (!integer(keep,minKeep)||keep>=history.length/2?nodes.keep:nodes.note).focus();
      paint();return;
    }
    r.choice={keep,note};
    r.detail="Measuring on the selected local runtime. This does not generate a reply.";
    const o={review:r,requestId:null,terminal:null,nativeTerminal:false,cancelWanted:false,stopIntent:false,started:false,dispatched:false,
      stopConflict:false,deferredFailure:null,settled:false,timer:undefined,
      responseTokens:settings.maxTokens??512,noteBytes:bytes(note)};
    operation=o;
    paint();changed();
    try{
      const request={serviceId,messages:[...history.map(({role,content})=>({role,content})),
        {role:"user",content:draft.trim()?draft:previewPrompt}],settings};
      const context={kind:"measure",priorNote,replacementNote:note,keepExchanges:keep};
      o.requestId=await wire.reserve(request,context);
      if(!scoped(o))return;
      const ownsReview=visible(o);
      if(o.cancelWanted||!ownsReview){
        // A reservation may resolve before the queued route teardown.
        // Retire any remaining review, then release this ID exactly once.
        if(!ownsReview&&review===r)dismiss(false,false);
        await requestStop(o);
        return;
      }
      o.dispatched=true;
      // The stream reply may stay pending after native cleanup. Its
      // continuation owns only the operation, not this review or payload.
      void measureStream(o);
    }catch(failure){measurementFailure(o,failure);}
  }
  async function measureStream(o) {
    try{
      await wire.stream(o.requestId,value=>event(o,value));
      if(!scoped(o))return;
      o.settled=true;
      if(o.terminal)finish(o,o.terminal);
      else o.timer=setTimeout(()=>{
        finish(o,{error:"The local runtime ended without a measurement result. "+unchanged});
      },terminalGraceMs);
    }catch(failure){measurementFailure(o,failure);}
  }
  function measurementFailure(o,failure) {
    if(!scoped(o))return;
    const terminal={error:finiteText(typeof failure==="string"?failure:failure?.message,
      "The local runtime could not complete the measurement.")+" "+unchanged};
    if(o.terminal===confirmedStop)finish(o,confirmedStop);
    else if(o.stopIntent&&o.dispatched&&!o.terminal){
      // Exact cancellation and a failed Invoke can arrive in either
      // order. Wait only the usual terminal grace; a measurement after
      // transport failure cannot authorize Apply.
      o.deferredFailure=terminal;
      o.timer=setTimeout(()=>finish(o,terminal),terminalGraceMs);
    }else finish(o,terminal);
  }
  function dismiss(restore=true,stopPending=true) {
    if(!review)return;
    const old=review;
    review=null;
    if(nodes?.dialog.open)nodes.dialog.close();
    if(nodes){nodes.note.value="";nodes.inspect.open=false;nodes.olderTurns.hidden=true;
      nodes.olderUser.textContent="";nodes.olderReply.textContent="";nodes.original.replaceChildren();
      nodes.original.disabled=true;nodes.inspectionRows=0;nodes.inspectedIndex=null;}
    if(restore&&current(old.snapshot)){
      if(nodes?.trigger.hidden)focusAfterInvalidation();
      else nodes?.trigger.focus({preventScroll:true});
    }
    if(operation?.review===old&&!retireDetachedTerminal(operation)&&stopPending)void stop(operation);
    changed();
  }
  function open(snapshot) {
    if(!nodes||review||operation)return;
    const total=snapshot.history.length/2;
    if(total<1||!current(snapshot))return;
    review={snapshot,result:null,detail:"",error:"",choice:null};
    nodes.keep.min=String(snapshot.minKeep);
    nodes.keep.max=String(total-1);
    nodes.keep.value=String(Math.max(snapshot.minKeep,Math.min(3,total-1)));
    nodes.note.value=snapshot.priorNote??"";
    syncInspectionChoices();
    nodes.input.textContent=snapshot.draft.trim()?
      "The count includes your unsent draft and response limit. Your draft is not sent for generation.":
      'No draft is entered. The count uses “'+previewPrompt+'” as a sample prompt; your eventual prompt may differ.';
    paint();
    try {
      nodes.dialog.showModal();
      changed();
    } catch {
      review=null;
      changed();
    }
  }
  function mount(root,signal) {
    const get=id=>root.querySelector("#inference-chat-compact-"+id);
    nodes={dialog:get("dialog"),form:get("form"),keep:get("keep"),note:get("note"),input:get("input"),
      scope:get("scope"),result:get("result"),error:get("error"),measure:get("measure"),apply:get("apply"),
      close:get("close"),cancel:get("cancel"),trigger:get("trigger"),inspect:get("inspect"),original:get("original"),
      olderTurns:get("old-turns"),olderUser:get("old-user"),olderReply:get("old-reply"),inspectionRows:0,inspectedIndex:null};
    const on=(node,name,listener)=>node.addEventListener(name,listener,{signal});
    for(const field of [nodes.keep,nodes.note])on(field,"input",e=>{
      if(!e.isTrusted||!review||operation)return;
      if(field===nodes.keep){syncInspectionChoices();paintInspection();}
      clearPreview(review);paint();
    });
    on(nodes.inspect,"toggle",paintInspection);
    on(nodes.original,"change",e=>{if(e.isTrusted)paintInspection();});
    on(nodes.close,"click",e=>{if(e.isTrusted)dismiss();});
    on(nodes.dialog,"cancel",e=>{e.preventDefault();dismiss();});
    on(nodes.cancel,"click",e=>{if(e.isTrusted&&operation?.review===review)void stop(operation);});
    on(nodes.form,"submit",e=>{
      e.preventDefault();
      if(e.isTrusted&&review)void measure(review);
    });
    on(nodes.apply,"click",e=>{
      const shown=review;
      if(!e.isTrusted||!shown||!fresh(shown)||operation||!shown.result||!acceptable(shown.result)||
        shown.choice?.note!==nodes.note.value||shown.choice?.keep!==nodes.keep.valueAsNumber)return;
      dismiss(false);
      adopt(shown.snapshot,shown.choice,shown.result);
    });
  }
  return {
    mount,open,dismiss,
    busy:()=>review!==null||operation!==null,
    waitingOutside:()=>review===null&&operation!==null,
    clearStale:()=>{
      if(!review||fresh(review))return;
      const hadFocus=nodes?.dialog.contains(document.activeElement);
      dismiss(false);
      if(hadFocus)focusAfterInvalidation();
    },
    unmount:()=>{dismiss(false);nodes=null;}
  };
}
