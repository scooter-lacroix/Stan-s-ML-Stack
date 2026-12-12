import {chapter,firstAnswerPrompt,inferenceCleanupInstruction,inferenceRestartInstruction} from "./workbench.mjs";
import {decodePromptFormat,promptFormatLabel} from "./inference-prompt-format.mjs";
import {contextDialog,createChatContextReview} from "./inference-chat-context.mjs";
import {archiveMarkup,createChatArchive} from "./inference-chat-archive.mjs";
import {cancelUnconfirmed,chatWire,terminalGraceMs} from "./inference-chat-wire.mjs";

const INPUT_BUDGET=1024*1024;
const RESPONSE_BUDGET=2*1024*1024;
const TRANSCRIPT_BUDGET=6*1024*1024;
const HISTORY_ITEMS=128;
const CHUNKS_PER_SEGMENT=256;
const SERVICE_ID=/^[a-f0-9]{32}$/;
const ELIGIBLE_PHASES=["starting","ready","stopping","stopped","failed"];

export function utf8Length(value) {
  let bytes=0;
  for (let index=0;index<value.length;index++) {
    const char=value.charCodeAt(index);
    if (char<0x80) bytes++;
    else if (char<0x800) bytes+=2;
    else if (char>=0xd800&&char<=0xdbff&&index+1<value.length) {
      const next=value.charCodeAt(index+1);
      if (next>=0xdc00&&next<=0xdfff) {bytes+=4;index++;}
      else bytes+=3;
    } else bytes+=3;
  }
  return bytes;
}
const boundedString=(value,max)=>typeof value==="string"&&value.length<=max;
const shortError=(error,fallback)=>typeof error==="string"&&error.trim()?error.slice(0,600):
  typeof error?.message==="string"&&error.message.trim()?error.message.slice(0,600):fallback;

function serviceIdentity(value) {
  if (!value||typeof value.id!=="string"||!SERVICE_ID.test(value.id)||
    typeof value.modelId!=="string"||!/^gguf-[a-f0-9]{64}$/.test(value.modelId)||
    !ELIGIBLE_PHASES.includes(value.phase)||!boundedString(value.modelLabel,400)||!boundedString(value.backendLabel,80)) return null;
  const format=decodePromptFormat(value.promptFormat);
  return {id:value.id,modelId:value.modelId,modelLabel:value.modelLabel,backendLabel:value.backendLabel,
    phase:value.phase,backend:value.backend,format,serveManaged:value.serveManaged===true,usable:value.phase==="ready"&&value.usable!==false&&format!==null};
}

const markup=()=>chapter("07","Local inference","Playground",
  "Try prompts with a model served on this device. See the current service status below.")+
  `<div class="inference-playground">
    <section class="inference-chat-target" aria-labelledby="inference-chat-service-title">
      <div><p class="eyebrow">Execution target</p><h2 id="inference-chat-service-title"></h2>
        <p id="inference-chat-route-status" class="quiet"></p>
        <p id="inference-chat-template" class="quiet" hidden></p></div>
      <a href="#services" class="button ghost" id="inference-chat-service-link">Open Inference services</a>
    </section>
    <section class="inference-chat-workspace" aria-labelledby="inference-chat-title">
      <header><div><p class="eyebrow">This window only</p><h2 id="inference-chat-title">Local conversation</h2></div>
        <div class="actions"><button class="button ghost" type="button" id="inference-chat-jump" hidden>Jump to latest</button>
        <button class="button ghost" type="button" id="inference-chat-compact-trigger" hidden>Compact conversation</button>
        <button class="button ghost" type="button" id="inference-chat-undo-compact" hidden>Undo compaction</button>
        <button class="button ghost" type="button" id="inference-chat-clear">Clear conversation</button></div></header>
      <p class="quiet">Prompts and replies are not saved by Desktop. A different service or model starts a new conversation.</p>
      <details id="inference-chat-carried-note" hidden>
        <summary>Note sent with future prompts</summary>
        <p class="quiet" id="inference-chat-carried-text"></p>
      </details>
      ${archiveMarkup}
      <div id="inference-chat-feed" role="log" aria-label="Conversation history" aria-live="off" tabindex="0">
        <p id="inference-chat-empty">No messages yet. Try a short question to check your local setup.</p>
        <ol aria-label="Conversation messages" id="inference-chat-transcript" hidden></ol>
      </div>
      <div class="inference-chat-composer">
      <p id="inference-chat-status" role="status"></p><p id="inference-chat-error" role="alert"></p>
      <form id="inference-chat-form">
        <label for="inference-chat-prompt">Prompt</label>
        <textarea rows="2" id="inference-chat-prompt" maxlength="1048576" aria-describedby="inference-chat-prompt-help"></textarea>
        <div class="actions"><button class="button primary" type="submit" id="inference-chat-send">Send prompt</button>
          <button class="button ghost" type="button" id="inference-chat-cancel" hidden>Cancel response</button>
          <button class="button ghost" type="button" id="inference-chat-example">Use example prompt</button></div>
        <p class="quiet" id="inference-chat-prompt-help">Enter adds a new line. Choose Send prompt to run it locally.</p>
        <details id="inference-chat-settings">
          <summary>Response settings for this request</summary>
          <div class="inference-chat-options">
            <div><label for="inference-chat-max">Maximum response tokens</label>
              <input id="inference-chat-max" type="number" min="1" max="32768" step="1" aria-describedby="inference-chat-max-help">
              <p class="quiet" id="inference-chat-max-help">Tokens are pieces of text the model emits. Leave blank for the Desktop default of 512 tokens.</p></div>
            <div><label for="inference-chat-temperature">Temperature</label>
              <input id="inference-chat-temperature" type="number" min="0" max="2" step="any" aria-describedby="inference-chat-temperature-help">
              <p class="quiet" id="inference-chat-temperature-help">0–2: lower is more predictable. Leave blank for the runtime default.</p></div>
          </div>
        </details>
      </form>
      </div>
    </section>
    <dialog id="inference-chat-clear-dialog" aria-labelledby="inference-chat-clear-title" aria-describedby="inference-chat-clear-text">
      <h2 id="inference-chat-clear-title">Clear this conversation?</h2>
      <p id="inference-chat-clear-text"></p>
      <div class="actions"><button class="button ghost" type="button" id="inference-chat-keep" autofocus>Keep conversation</button>
        <button class="button primary" type="button" id="inference-chat-clear-messages" hidden>Clear messages only</button>
        <button class="button ghost" type="button" id="inference-chat-clear-archive" hidden>Clear earlier originals only</button>
        <button class="button primary" type="button" id="inference-chat-confirm-clear">Clear conversation</button></div>
    </dialog>
    ${contextDialog}
  </div>`;

// The process, endpoint and request IDs belong to the native service. The
// Playground never directly calls a network API or keeps a persistent log.
export function createInferencePlayground({invoke,announce=()=>{},createChannel,currentService,subscribeService,refreshStatus}) {
  let context={scope:null,targetLabel:"",enabled:false,unavailableReason:""};
  let service=null, job=null, releasing=0, status="", error="", draft="", settings={max:"",temperature:""};
  let transcript=[], history=[], historyBytes=0, transcriptBytes=0, carriedNote=null, undoCompact=null;
  let archiveEnd=0, archiveBytes=0;
  const archive=createChatArchive({records:()=>transcript,renderRow:record=>messageRow(record).row,
    restoreFocus:()=>{if(nodes)(connected()?nodes.prompt:nodes.services).focus({preventScroll:true});}});
  const wire=chatWire(invoke,createChannel);
  const ownsCompactionView=()=>root?.isConnected===true&&location.hash==="#playground";
  const compaction=createChatContextReview({wire,bytes:utf8Length,current:currentReview,
    adopt:applyReview,changed:statePaint,focusAfterInvalidation:()=>{
      if(nodes&&ownsCompactionView())(connected()&&!nodes.compact.hidden?nodes.compact:nodes.services).focus({preventScroll:true});
    }});
  let root=null, nodes=null, events=null, paintTimer=0, tailFrame=0, composerFrame=0, savedTop=null, disposeService=null;

  const nearTail=feed=>feed.scrollHeight-feed.clientHeight-feed.scrollTop<=24;
  function selectionIn(feed) {
    const selection=document.getSelection();
    return Boolean(selection&&!selection.isCollapsed&&
      (feed.contains(selection.anchorNode)||feed.contains(selection.focusNode)));
  }
  function syncJump() {
    if (!nodes||nodes.jump.hidden)return;
    const disabled=nearTail(nodes.feed);
    if(nodes.jump.disabled!==disabled)nodes.jump.disabled=disabled;
  }
  // Decide before changing the history, and do at most one scroll after that
  // change has laid out. If the reader moves or selects text, leave it alone.
  function appendWhileFollowing(write) {
    const feed=nodes?.feed,top=feed?.scrollTop;
    const near=feed&&!tailFrame&&nearTail(feed);
    const follow=near&&!selectionIn(feed);
    write();
    if(near)tailFrame=requestAnimationFrame(()=>{
      tailFrame=0;
      if (nodes?.feed!==feed)return;
      if (follow&&Math.abs(feed.scrollTop-top)<=1&&!selectionIn(feed))feed.scrollTop=feed.scrollHeight;
      syncJump();
    });
  }
  function stopFollowing() {
    if (!tailFrame)return;
    cancelAnimationFrame(tailFrame);tailFrame=0;
  }

  // Input focus or a resized visual viewport can leave Send just beyond a
  // virtual keyboard. Keep the controls and a strip of history in view where
  // they fit, without changing the history's own scroll or watching scroll events.
  function queueComposerReveal() {
    if(!nodes||composerFrame||![nodes.prompt,nodes.send,nodes.cancel].includes(document.activeElement))return;
    composerFrame=requestAnimationFrame(()=>{
      composerFrame=0;
      if(!nodes||![nodes.prompt,nodes.send,nodes.cancel].includes(document.activeElement))return;
      const pane=root.closest(".workbench-scroll"), internal=pane&&["auto","scroll"].includes(getComputedStyle(pane).overflowY);
      const frame=internal?pane.getBoundingClientRect():null;
      const viewport=window.visualViewport, start=viewport?.offsetTop??0,end=start+(viewport?.height??innerHeight);
      const top=Math.max(start,frame?.top??start)+4,bottom=Math.min(end,frame?.bottom??end)-4;
      const feed=nodes.feed.getBoundingClientRect(), control=document.activeElement.getBoundingClientRect();
      const first=Math.max(feed.top,feed.bottom-64);
      const last=Math.max(control.bottom,nodes.send.getBoundingClientRect().bottom);
      if(last-first>bottom-top)return; // Normal page scroll is the accessible fallback.
      const movement=last>bottom?last-bottom:first<top?first-top:0;
      if (Math.abs(movement)>1)(internal?pane:window).scrollBy({top:movement,behavior:"instant"});
    });
  }

  function connected() {return context.enabled&&!context.restartRequired&&!context.cleanupPending&&service?.usable===true;}
  function hasConversation() {return transcript.length>0||carriedNote!==null;}
  function wireRoom() {
    if (transcript.length-archiveEnd+2>HISTORY_ITEMS) return 0;
    return INPUT_BUDGET-historyBytes-(carriedNote?.bytes??0);
  }
  function windowRoom(){return TRANSCRIPT_BUDGET-RESPONSE_BUDGET-transcriptBytes;}
  function promptRoom(){return Math.min(wireRoom(),windowRoom());}
  function canSend(room) {
    return connected()&&!job&&!releasing&&!compaction.busy()&&draft.length>0&&room>0;
  }
  function setText(node,value) {if (node.textContent!==value) node.textContent=value;}
  function requestStatus(current) {
    if (current.cancelWanted) return current.requestId ? "Requesting cancellation…" : "Canceling as soon as the runtime assigns a request…";
    if (!current.dispatched&&current.requestId)
      return "Desktop has not sent the prompt. Retry canceling its reservation or stop the service.";
    if (current.terminalTimer!==undefined) return "Waiting for the final response result…";
    if (current.received) return "Receiving response…";
    return current.started ? "Preparing the local response…" : "Reserving a local request…";
  }
  function conversationStatus(room) {
    if (job) return requestStatus(job);
    if (releasing) return "Waiting for the previous request to be released…";
    if (compaction.waitingOutside()) return "Waiting for the local measurement to finish or stop. Your conversation has not changed.";
    if (room>0) return status;
    const readingFull=archiveEnd>0&&(archiveEnd>HISTORY_ITEMS-2||windowRoom()<=0);
    const clearMakesRoom=readingFull&&windowRoom()+archiveBytes>0&&wireRoom()>0;
    const capacity=clearMakesRoom?"The earlier reading history fills this window. Clear earlier originals only to free room while keeping your note.":
      readingFull?"Clear earlier originals only to free reading space for another compaction. That alone will not make the next prompt fit.":
      canReview()?"The conversation is full. Compact earlier exchanges or clear the messages.":
      "The conversation is full. Clear it to start another.";
    return status ? status+" "+capacity : capacity;
  }
  function statePaint() {
    if (!nodes) return;
    const available=connected(), room=promptRoom();
    setText(nodes.target,context.targetLabel||"No execution target selected");
    setText(nodes.routeStatus,context.restartRequired?inferenceRestartInstruction:context.cleanupPending?inferenceCleanupInstruction:!context.enabled?(context.unavailableReason||"The Playground is not available on this target."):
      !service?"No managed local service is ready. Start one from Inference services.":
      service.serveManaged?"This model is reserved for local serving. Check the Serve panel in Inference services.":
      available?service.modelLabel+" · "+service.backendLabel+" · Ready for prompts":
        service.phase==="starting"?"The managed runtime is starting. Wait for readiness before sending a prompt.":
          "This local service cannot accept prompts. Check Inference services.");
    nodes.template.hidden=!available||!service.format;
    if (!nodes.template.hidden) setText(nodes.template,"Prompt format: "+promptFormatLabel(service.format)+".");
    setText(nodes.status,conversationStatus(room));
    setText(nodes.error,error);
    const hadCancelFocus=document.activeElement===nodes.cancel;
    nodes.cancel.hidden=!job;
    nodes.cancel.setAttribute("aria-disabled",String(!!job?.cancelWanted));
    setText(nodes.cancel,job?.cancelWanted?"Cancel requested…":"Cancel response");
    if (hadCancelFocus&&nodes.cancel.hidden) (available?nodes.prompt:nodes.services).focus();
    nodes.prompt.readOnly=!available;
    setText(nodes.promptHelp,context.restartRequired?"Sending is unavailable until Rusty Stack is closed and reopened.":
      context.cleanupPending?"Sending is unavailable until Desktop confirms that the earlier inference work stopped.":
      service?.serveManaged?"Playground is paused until the local Serve session is settled.":
      !available?"Start a ready local service to send a prompt.":
      room>0?"Enter adds a new line. Choose Send prompt to run it locally.":
      canReview()?"Compact earlier exchanges or clear the messages to make room. You can keep your draft.":
      "Clear the messages before sending again. If you have an unsent draft, you can keep it.");
    nodes.max.disabled=!available;
    nodes.temperature.disabled=!available;
    nodes.send.setAttribute("aria-disabled",String(!canSend(room)));
    nodes.example.disabled=!available||!!job||draft.length!==0;
    nodes.clear.disabled=!!job||compaction.busy()||(!hasConversation()&&!draft);
    nodes.compact.hidden=!canReview();
    const waiting=compaction.waitingOutside();
    if(nodes.compactWaiting!==waiting){
      nodes.compactWaiting=waiting;
      nodes.compact.setAttribute("aria-disabled",String(waiting));
    }
    nodes.undoCompact.hidden=!undoCompact;
    nodes.undoCompact.disabled=!!job||compaction.busy();
    nodes.carriedNote.hidden=!carriedNote;
    if(carriedNote)setText(nodes.carriedText,carriedNote.text);
    else if(nodes.carriedText.textContent){
      nodes.carriedNote.open=false;
      setText(nodes.carriedText,"");
    }
    archive.update(archiveEnd);
    const hasRecent=transcript.length>archiveEnd;
    nodes.transcript.hidden=!hasRecent;
    nodes.empty.hidden=hasRecent;
    if(!hasRecent)setText(nodes.empty,carriedNote?"No uncompressed messages remain. The note carries earlier context.":
      "No messages yet. Try a short question to check your local setup.");
    nodes.jump.hidden=!hasRecent;
  }
  function messageRow(record) {
    const row=document.createElement("li");
    row.className="inference-chat-message";
    row.dataset.role=record.role;
    const label=document.createElement("h3");
    label.textContent=record.role==="user"?"You":"Assistant";
    const body=document.createElement("p");
    const output=document.createTextNode(record.content);
    body.append(output);
    const result=document.createElement("p");
    result.className="inference-chat-message-note";
    result.textContent=record.note;
    row.append(label,body,result);
    return {row,output,result};
  }
  function showItem(record) {
    const item=messageRow(record);
    nodes.itemNodes.set(record,item);
    nodes.transcript.append(item.row);
  }
  function paintTranscript() {
    if (!nodes) return;
    nodes.itemNodes.clear();
    nodes.transcript.replaceChildren();
    for (let i=archiveEnd;i<transcript.length;i++)showItem(transcript[i]);
    if (job&&nodes.itemNodes.has(job.reply)) {
      const output=nodes.itemNodes.get(job.reply).output;
      if (job.segments.length||job.chunks.length) output.appendData([...job.segments,...job.chunks].join(""));
      job.painted=job.chunks.length;
    }
    statePaint();
    nodes.feed.scrollTop=savedTop??nodes.feed.scrollHeight;
    syncJump();
  }
  function flush() {
    if (paintTimer) {cancelAnimationFrame(paintTimer);paintTimer=0;}
    if (!nodes||!job||job.painted===job.chunks.length) return;
    const out=nodes.itemNodes.get(job.reply)?.output;
    if (!out) return;
    const delta=job.chunks.slice(job.painted).join("");
    appendWhileFollowing(()=>out.appendData(delta));
    job.painted=job.chunks.length;
    if (job.painted>=CHUNKS_PER_SEGMENT) collapseChunks(job);
  }
  function collapseChunks(current) {
    current.segments.push(current.chunks.join(""));
    current.chunks=[];
    current.painted=0;
  }
  function queuePaint(current) {
    if (current.chunks.length>=CHUNKS_PER_SEGMENT) {
      if (nodes) flush(); else collapseChunks(current);
    } else if (nodes&&!paintTimer) paintTimer=requestAnimationFrame(flush);
  }
  function releaseAbandonedStream(ticket) {
    if(!ticket.pending)return;
    ticket.pending=false;
    --releasing;
    statePaint();
  }
  function stopAbandonedStream(ticket) {
    // The old Cancel Invoke has always gated the renderer, not native chat
    // admission. Keep that fallback without interpreting its reply as proof.
    // This continuation owns only the ticket, not the old prompt or reply.
    void wire.cancel(ticket.requestId).catch(()=>{}).finally(()=>releaseAbandonedStream(ticket));
  }
  function observeAbandonedStream(ticket,event) {
    if(!ticket?.pending||event.measurement!==undefined)return;
    const {kind,text,detail,finishReason}=event;
    if(kind==="start"&&text===undefined&&detail===undefined&&finishReason===undefined) {
      ticket.started=true;
      return;
    }
    if(!ticket.started)return;
    if(kind==="delta") {
      if(typeof text==="string"&&text.length>0)ticket.hadOutput=true;
      return;
    }
    if(text!==undefined)return;
    const done=kind==="done"&&detail===undefined&&["stop","length","content_filter"].includes(finishReason);
    const failed=finishReason===undefined&&boundedString(detail,600)&&detail.trim()&&
      (kind==="failed"||kind==="cancelled"||kind==="contextRefused"&&!ticket.hadOutput);
    if(done||failed)releaseAbandonedStream(ticket);
  }
  function abandon() {
    const old=job;
    job=null;
    if (!old) return;
    old.abandoned=true;
    clearTimeout(old.terminalTimer);
    if (old.requestId&&!old.cancelSent) {
      old.cancelSent=true;
      ++releasing;
      if(old.dispatched){
        const ticket={requestId:old.requestId,pending:true,started:old.started,hadOutput:old.received!==0};
        old.abandonedStream=ticket;
        stopAbandonedStream(ticket);
      }else{
        void wire.cancel(old.requestId).catch(()=>{}).finally(()=>{
          --releasing;
          statePaint();
        });
      }
    }
  }
  function clearMemory({keepComposer=false}={}) {
    if (paintTimer) {cancelAnimationFrame(paintTimer);paintTimer=0;}
    stopFollowing();savedTop=null;
    transcript=[];history=[];historyBytes=0;transcriptBytes=0;carriedNote=null;undoCompact=null;archiveEnd=0;archiveBytes=0;
    archive.reset(); // Also retire reader state when the service changes off-route.
    if (!keepComposer) {
      draft="";settings={max:"",temperature:""};
      if (nodes) {nodes.prompt.value="";nodes.max.value="";nodes.temperature.value="";}
    }
    status="";error="";
    paintTranscript();
  }
  function observeService(value) {
    const next=context.enabled&&value?.scope===context.scope?serviceIdentity(value):null;
    if (next?.id!==service?.id||next?.modelId!==service?.modelId) {
      abandon();
      service=next;
      compaction.clearStale();
      if (nodes?.dialog.open) nodes.dialog.close();
      clearMemory();
      return;
    }
    service=next;
    compaction.clearStale();
    statePaint();
  }
  function end(current,kind,detail) {
    if (job!==current) return;
    clearTimeout(current.terminalTimer);
    flush();
    const reply=current.reply;
    reply.content=[...current.segments,...current.chunks].join("");
    reply.bytes=current.received;
    transcriptBytes+=current.received;
    job=null;
    if (["stop","length"].includes(kind)&&reply.content.trim()) {
      history.push(current.user,reply);
      historyBytes+=current.promptBytes+current.received;
      reply.note="";
      status=kind==="length"?"Response reached its token limit.":"Response finished.";
      error="";
    } else {
      const hasPartial=reply.content.trim().length>0;
      const restoreDraft=!hasPartial&&!draft&&!current.draftEdited;
      const unclaimed=kind==="releasedBeforeStream"||kind==="reservationAbsent";
      const canceled=kind==="releasedBeforeStream"||kind==="cancelled";
      const reservationFailed=kind==="reservationFailed";
      reply.note=hasPartial?"Partial response. It will not be sent as conversation history.":
        unclaimed?"This prompt was not sent to the local runtime. It was kept here because you changed the draft.":
        reservationFailed?"Desktop did not send this prompt for generation. It was kept here because you changed the draft.":
        kind==="contextRefused"&&!restoreDraft?"Rejected prompt kept here, not used as conversation context.":
        "No response was added to conversation history.";
      status=canceled?"Response canceled.":unclaimed?"No active reservation was found. Desktop did not send this prompt.":"";
      if(canceled||unclaimed)error="";
      else if(kind==="contextRefused")error=detail+" Shorten the prompt or lower Maximum response tokens."+
        (canReview()?" You can also compact earlier exchanges.":"");
      else error=detail||"The local runtime did not return a complete response. Check the service and try again.";
      if (restoreDraft) draft=current.prompt;
      // Discard provisional rows only when the prompt is back in its
      // original editor. A newer or deliberately empty draft must stay,
      // leaving the rejected prompt readable (but out of model history).
      const removeProvisional=unclaimed||reservationFailed||kind==="contextRefused"||(current.keepUndo&&current.keepUndo===undoCompact);
      if(removeProvisional&&restoreDraft&&current.received===0&&
        transcript.at(-2)===current.user&&transcript.at(-1)===reply){
        transcript.length-=2;
        transcriptBytes-=current.promptBytes;
        for(const record of [current.user,reply]){
          nodes?.itemNodes.get(record)?.row.remove();
          nodes?.itemNodes.delete(record);
        }
      }
    }
    current.keepUndo=null;
    if (nodes) {
      if (nodes.prompt.value!==draft) nodes.prompt.value=draft;
      const row=nodes.itemNodes.get(reply);
      if (row&&row.result.textContent!==reply.note)appendWhileFollowing(()=>{row.result.textContent=reply.note;});
    }
    current.chunks=[];current.segments=[];
    statePaint();
  }
  function protocolFailure(current,detail) {
    if (!current.cancelSent&&current.requestId) {
      current.cancelSent=true;
      ++releasing;
      void wire.cancel(current.requestId).catch(()=>{}).finally(()=>{
        --releasing;
        statePaint();
      });
    }
    end(current,"failed",detail);
  }
  function waitForTerminal(current,missing) {
    if (job!==current) return;
    current.terminalTimer=setTimeout(()=>{
      if (job===current) missing();
    },terminalGraceMs);
    if (!current.cancelWanted) statePaint();
  }
  function receive(current,event) {
    if(event?.requestId!==current.requestId)return;
    if(job!==current){
      observeAbandonedStream(current.abandonedStream,event);
      return;
    }
    switch (event.kind) {
      case "start":
        if (current.started) {protocolFailure(current,"The local runtime returned duplicate stream headers.");break;}
        current.started=true;
        if (!current.cancelWanted) statePaint();
        break;
      case "delta": {
        if (!current.started||!boundedString(event.text,RESPONSE_BUDGET)) {
          protocolFailure(current,"The local runtime returned an unexpected response fragment.");
          break;
        }
        if (!event.text) break;
        const bytes=utf8Length(event.text);
        if (current.received+bytes>RESPONSE_BUDGET) {
          protocolFailure(current,"The response exceeded the supported size. The partial response was kept.");
          break;
        }
        const first=!current.received;
        current.received+=bytes;
        if(first&&current.keepUndo){
          // Release retained old records before appending the first new
          // fragment, not on a refused preflight or a canceled reservation.
          current.keepUndo=null;
          undoCompact=null;
          statePaint();
        } else if (first&&!current.cancelWanted) statePaint();
        current.chunks.push(event.text);
        queuePaint(current);
        break;
      }
      case "done":
        if (!current.started) protocolFailure(current,"The runtime ended the stream before acknowledging it.");
        else if (["stop","length"].includes(event.finishReason)) end(current,event.finishReason);
        else if (event.finishReason==="content_filter") end(current,"failed","The local runtime filtered the response.");
        else protocolFailure(current,"The local runtime returned an unrecognized response finish reason.");
        break;
      case "contextRefused":
        if(!current.started||current.received!==0||!boundedString(event.detail,600)||!event.detail.trim()){
          protocolFailure(current,"The runtime could not verify that it refused before generation.");
        } else end(current,"contextRefused",event.detail);
        break;
      case "failed":
        end(current,"failed",boundedString(event.detail,600)?event.detail:"");
        break;
      case "cancelled":
        end(current,"cancelled");
        break;
      default:
        protocolFailure(current,"The local runtime returned an unexpected stream event.");
    }
  }
  function cancel(current) {
    if (!current||job!==current||current.cancelWanted) return;
    current.cancelWanted=true;
    error="";
    statePaint();
    if (current.requestId) void requestCancellation(current);
  }
  async function requestCancellation(current) {
    const previousSend=current.cancelSent;
    current.cancelSent=true;
    try {
      const outcome=await wire.cancel(current.requestId);
      if (job!==current) return;
      if (outcome==="notActive") {
        // With no stream dispatched here, there is no reply to wait for.
        // Absence is not positively acknowledged cancellation.
        if (!current.dispatched) {end(current,"reservationAbsent");return;}
        current.cancelWanted=false;
        error=cancelUnconfirmed;
        // Native reported no matching request to cancel. This is neither a
        // lost reply nor a terminal result. Leave any further retry explicit.
        statePaint();
      } else if (outcome==="releasedBeforeStream") {
        if (current.started) throw new Error("The local runtime returned inconsistent cancellation evidence.");
        // There was no stream to emit a terminal event. The exact native
        // reservation was released; opening the stream may now reject.
        end(current,"releasedBeforeStream");
      } else if (!current.dispatched) {
        throw new Error("The runtime reported a stream Desktop did not open. Its reservation was not confirmed as released.");
      }
      // An already-streaming stop request still needs a terminal event.
    } catch (failure) {
      if (job===current) {
        current.cancelWanted=false;current.cancelSent=previousSend;
        error=shortError(failure,"Cancellation was not confirmed. Try again or stop the service.");
        statePaint();
      }
    }
  }
  function readSettings() {
    const result={};
    if (nodes.max.validity.badInput||nodes.temperature.validity.badInput) return null;
    if (nodes.max.value!=="") {
      const value=Number(nodes.max.value);
      if (!Number.isInteger(value)||value<1||value>32768) return null;
      result.maxTokens=value;
    }
    if (nodes.temperature.value!=="") {
      const value=Number(nodes.temperature.value);
      if (!Number.isFinite(value)||value<0||value>2) return null;
      result.temperature=value;
    }
    return result;
  }
  async function send() {
    const room=promptRoom();
    if (!nodes||!canSend(room)) return;
    const content=draft;
    if (!content.trim()) {error="Enter a prompt before sending.";statePaint();return;}
    const promptBytes=utf8Length(content);
    if (promptBytes>room) {
      error=promptBytes>INPUT_BUDGET?"That draft exceeded the local input limit. Shorten it to send.":
        canReview()?"That draft does not fit with the current conversation. Shorten it or review a compacted context.":
        "That draft did not fit with the current conversation. Shorten it or clear the messages while keeping your draft.";
      statePaint();
      return;
    }
    const params=readSettings();
    if (params===null) {error="Check the response settings before sending.";statePaint();return;}
    const user={role:"user",content,note:"",bytes:promptBytes}, reply={role:"assistant",content:"",note:"",bytes:0};
    const current={user,reply,prompt:content,promptBytes,requestId:null,chunks:[],segments:[],painted:0,received:0,
      started:false,dispatched:false,cancelWanted:false,cancelSent:false,abandoned:false,draftEdited:false,terminalTimer:undefined,
      keepUndo:undoCompact};
    job=current;
    transcript.push(user,reply);
    transcriptBytes+=promptBytes;
    appendWhileFollowing(()=>{
      showItem(user);showItem(reply);
      draft="";nodes.prompt.value="";
      error="";
      statePaint();
    });

    const request={serviceId:service.id,messages:[...history.map(({role,content})=>({role,content})),{role:"user",content}],settings:params};
    const action=carriedNote?{kind:"sendReviewed",note:carriedNote.text}:null;
    // Reserve synchronously before allowing this scope to abandon the request.
    ++releasing;
    try {current.requestId=await wire.reserve(request,action);}
    catch (failure) {
      // A lost reservation reply can leave an expiring native reservation,
      // but this controller has not invoked the response stream.
      if (job===current) end(current,"reservationFailed",shortError(failure,"The local service could not start the request."));
      return;
    } finally {--releasing;statePaint();}
    if (current.abandoned) {
      ++releasing;
      try {await wire.cancel(current.requestId);}
      catch { /* The old view no longer owns a retry control. */ }
      finally {--releasing;statePaint();}
      return;
    }
    if (current.cancelWanted) {
      // An uncertain release leaves this exact request available for an
      // explicit retry. Neither that retry nor this branch opens a stream.
      await requestCancellation(current);
      return;
    }
    current.dispatched=true;
    try {
      await wire.stream(current.requestId,event=>receive(current,event));
      // Invoke and the queued channel callback can arrive in either order.
      waitForTerminal(current,()=>protocolFailure(current,"The response stream ended without a final result. Any partial text was kept."));
    } catch(failure) {
      if (job!==current) return;
      const detail=shortError(failure,"The local response connection ended. Any partial text was kept.");
      // A Cancel may have released the reservation before the stream opened.
      // Wait for exact native evidence or the same bounded terminal delivery.
      if (current.cancelWanted) waitForTerminal(current,()=>protocolFailure(current,detail));
      else protocolFailure(current,detail);
    }
  }
  function canReview() {
    return connected()&&service.backend==="rustyLlama"&&history.length>=2&&archiveEnd<=HISTORY_ITEMS-2&&!job&&!releasing&&!undoCompact;
  }
  function currentReview(saved) {
    return !!nodes&&ownsCompactionView()&&canReview()&&saved.serviceId===service.id&&saved.modelId===service.modelId&&
      saved.format.format===service.format.format&&saved.format.provenance===service.format.provenance&&
      saved.history===history&&saved.archiveEnd===archiveEnd&&saved.priorNote===(carriedNote?.text??null)&&saved.draft===draft&&
      saved.max===nodes.max.value&&saved.temperature===nodes.temperature.value;
  }
  function openReview() {
    if(!nodes||!ownsCompactionView()||!canReview()||nodes.dialog.open)return;
    const params=readSettings();
    if(params===null){error="Check the response settings before reviewing context.";statePaint();return;}
    // Archive at most one additional existing-size transcript. Never drop
    // readable originals automatically to make a review fit.
    const replies=new Set(history.filter((_,index)=>index%2===1));
    let removable=0;
    for(let i=archiveEnd;i<Math.min(HISTORY_ITEMS,transcript.length);i++){
      if(replies.has(transcript[i]))removable++;
    }
    if(!removable){
      error="Clear earlier originals only to make room for another reading copy. Your current note and draft can stay.";
      statePaint();return;
    }
    compaction.open({serviceId:service.id,modelId:service.modelId,format:service.format,history,archiveEnd,
      minKeep:history.length/2-removable,priorNote:carriedNote?.text??null,
      draft,settings:params,max:nodes.max.value,temperature:nodes.temperature.value});
  }
  function applyReview(saved,{keep,note},result) {
    if(!currentReview(saved)||result.framedNoteBytes<utf8Length(note))return;
    const remove=history.length-keep*2;
    const end=transcript.indexOf(history[remove-1],archiveEnd)+1;
    if(end<=archiveEnd||end>HISTORY_ITEMS)return;
    let bytes=0;
    for(let i=0;i<remove;i++)bytes+=history[i].bytes;
    undoCompact={history,historyBytes,carriedNote,archiveEnd,archiveBytes,top:nearTail(nodes.feed)?null:nodes.feed.scrollTop};
    history=history.slice(remove);
    // Keep exact original chronological records (including visible failed
    // replies) in the reader, not in subsequent model requests.
    for(let i=archiveEnd;i<end;i++)archiveBytes+=transcript[i].bytes;
    archiveEnd=end;
    historyBytes-=bytes;
    carriedNote={text:note,bytes:result.framedNoteBytes};
    stopFollowing();savedTop=null;
    status="Conversation compacted. Draft and response settings kept.";
    error="";
    paintTranscript();
    nodes.prompt.focus();
  }
  function undoReview() {
    if(!nodes||!undoCompact||job||compaction.busy())return;
    ({history,historyBytes,carriedNote,archiveEnd,archiveBytes,top:savedTop}=undoCompact);
    undoCompact=null;
    stopFollowing();
    status="Original conversation restored. Draft and response settings kept.";
    error="";
    paintTranscript();
    (connected()?nodes.prompt:nodes.services).focus();
  }
  function openClearDialog() {
    if (job||compaction.busy()||(!hasConversation()&&!draft)) return;
    const keepComposer=Boolean(hasConversation()&&(draft||settings.max||settings.temperature));
    nodes.clearMessages.hidden=!keepComposer;
    nodes.clearArchive.hidden=!archiveEnd;
    setText(nodes.clearMessages,carriedNote?"Clear messages and note":"Clear messages only");
    const cleared=carriedNote?"messages and context note":"messages";
    const scope=keepComposer?
      "Clear the "+cleared+" to keep your draft and response settings, or clear everything in this conversation.":
      "Clear the "+cleared+", draft and response settings in this window.";
    const earlier=archiveEnd?" Clearing earlier originals only keeps your note, recent exchanges and draft, but ends Undo.":"";
    setText(nodes.clearDescription,scope+earlier+" The local service and model are not changed.");
    setText(nodes.confirm,keepComposer?"Clear everything":"Clear conversation");
    nodes.confirm.classList.toggle("primary",!keepComposer);
    nodes.confirm.classList.toggle("ghost",keepComposer);
    nodes.dialog.showModal();
  }
  function confirmClear(event,keepComposer=false) {
    if (!event.isTrusted||job||compaction.busy()||!nodes.dialog.open||(keepComposer&&nodes.clearMessages.hidden)) return;
    closeDialog(false);
    const hadNote=carriedNote!==null;
    clearMemory({keepComposer});
    (connected()?nodes.prompt:nodes.services).focus();
    announce(!keepComposer?"Conversation cleared.":hadNote?
      "Messages and note cleared. Draft and response settings kept.":"Messages cleared. Draft and response settings kept.");
  }
  function clearArchive(event){
    if(!event.isTrusted||job||compaction.busy()||!nodes?.dialog.open||!archiveEnd)return;
    closeDialog(false);
    transcript=transcript.slice(archiveEnd);
    transcriptBytes-=archiveBytes;
    archiveEnd=0;archiveBytes=0;undoCompact=null;
    stopFollowing();savedTop=null;
    status="Earlier reading copy cleared. The note, recent messages, and draft are unchanged.";
    error="";
    paintTranscript();
    (connected()?nodes.prompt:nodes.services).focus();
  }
  function closeDialog(restore=true) {
    if (nodes?.dialog.open) nodes.dialog.close();
    if (restore) nodes?.clear.focus();
  }
  function update(next={}) {
    const scope=next.scope??null;
    const enabled=next.enabled===true&&scope!==null;
    const changed=scope!==context.scope||enabled!==context.enabled;
    context={scope,enabled,restartRequired:next.restartRequired===true,cleanupPending:next.cleanupPending===true,targetLabel:boundedString(next.targetLabel,180)?next.targetLabel:"",
      unavailableReason:boundedString(next.unavailableReason,500)?next.unavailableReason:""};
    if (changed) {
      abandon();
      compaction.dismiss(false);
      closeDialog(false);
      clearMemory();
    }
    observeService(currentService());
    if (changed&&root&&enabled) void refreshStatus();
  }
  function mount(element,next) {
    unmount();
    root=element;
    root.innerHTML=markup();
    const get=id=>root.querySelector("#inference-chat-"+id);
    nodes={feed:get("feed"),jump:get("jump"),target:get("service-title"),routeStatus:get("route-status"),template:get("template"),transcript:get("transcript"),status:get("status"),
      error:get("error"),prompt:get("prompt"),promptHelp:get("prompt-help"),max:get("max"),temperature:get("temperature"),form:get("form"),
      send:get("send"),cancel:get("cancel"),clear:get("clear"),empty:get("empty"),example:get("example"),
      compact:get("compact-trigger"),undoCompact:get("undo-compact"),carriedNote:get("carried-note"),
      carriedText:get("carried-text"),
      dialog:get("clear-dialog"),keep:get("keep"),clearDescription:get("clear-text"),clearMessages:get("clear-messages"),
      clearArchive:get("clear-archive"),
      confirm:get("confirm-clear"),services:get("service-link"),itemNodes:new Map()};
    events=new AbortController();
    compaction.mount(root,events.signal);
    archive.mount(root,events.signal);
    const on=(node,event,listener)=>node.addEventListener(event,listener,{signal:events.signal});
    nodes.feed.addEventListener("scroll",syncJump,{passive:true,signal:events.signal});
    for(const control of [nodes.prompt,nodes.send,nodes.cancel])on(control,"focus",queueComposerReveal);
    (window.visualViewport??window).addEventListener("resize",queueComposerReveal,{passive:true,signal:events.signal});
    on(nodes.jump,"click",event=>{
      if(!event.isTrusted)return;
      nodes.feed.focus({preventScroll:true});
      nodes.feed.scrollTop=nodes.feed.scrollHeight;
      syncJump();
    });
    on(nodes.prompt,"input",event=>{
      if (!event.isTrusted) return;
      draft=nodes.prompt.value;
      // The failed request owns only the blank it created at Send, not a
      // subsequent draft the user intentionally erased.
      if (job) job.draftEdited=true;
      statePaint();
    });
    on(nodes.max,"input",event=>{if(event.isTrusted) settings.max=nodes.max.value;});
    on(nodes.temperature,"input",event=>{if(event.isTrusted) settings.temperature=nodes.temperature.value;});
    on(nodes.form,"submit",event=>{event.preventDefault();if(event.isTrusted) void send();});
    on(nodes.cancel,"click",event=>{if(event.isTrusted) void cancel(job);});
    on(nodes.example,"click",event=>{
      if (!event.isTrusted||!connected()||job||draft) return;
      draft=firstAnswerPrompt;nodes.prompt.value=firstAnswerPrompt;statePaint();nodes.prompt.focus();
    });
    on(nodes.compact,"click",event=>{if(event.isTrusted)openReview();});
    on(nodes.undoCompact,"click",event=>{if(event.isTrusted)undoReview();});
    on(nodes.clear,"click",event=>{if(event.isTrusted)openClearDialog();});
    on(nodes.keep,"click",event=>{if(event.isTrusted) closeDialog();});
    on(nodes.dialog,"cancel",event=>{event.preventDefault();closeDialog();});
    on(nodes.clearMessages,"click",event=>confirmClear(event,true));
    on(nodes.clearArchive,"click",clearArchive);
    on(nodes.confirm,"click",event=>confirmClear(event));
    if (!disposeService) disposeService=subscribeService(observeService);
    if(next) update(next);else observeService(currentService());
    nodes.prompt.value=draft;nodes.max.value=settings.max;nodes.temperature.value=settings.temperature;
    paintTranscript();
    if(context.enabled) void refreshStatus();
  }
  function unmount() {
    if (nodes)savedTop=nearTail(nodes.feed)?null:nodes.feed.scrollTop;
    stopFollowing();
    if (composerFrame){cancelAnimationFrame(composerFrame);composerFrame=0;}
    if (paintTimer) {cancelAnimationFrame(paintTimer);paintTimer=0;}
    closeDialog(false);
    compaction.unmount();
    archive.unmount();
    events?.abort();
    events=null;
    nodes=null;root=null;
  }
  function dispose() {
    unmount();
    disposeService?.();disposeService=null;
    abandon();clearMemory();service=null;
  }
  return {mount,update,unmount,dispose};
}
