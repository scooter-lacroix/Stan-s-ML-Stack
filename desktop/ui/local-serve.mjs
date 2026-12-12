const id=value=>typeof value==="string"&&/^[a-f0-9]{32}$/.test(value);
const validPort=value=>Number.isInteger(value)&&value>=1024&&value<=65535;
export function parseServePort(value) {
  return typeof value==="string"&&/^[1-9][0-9]{3,4}$/.test(value)&&validPort(Number(value))
    ? Number(value):null;
}
const baseAddress=port=>"http://127.0.0.1:"+port;
const messagesEndpoint=port=>baseAddress(port)+"/v1/messages";
const chatBase=port=>baseAddress(port)+"/v1";
const chatEndpoint=port=>chatBase(port)+"/chat/completions";
const responsesEndpoint=port=>chatBase(port)+"/responses";
const defaultProtocols="messagesAndChatCompletions";
const allProtocols="messagesChatCompletionsAndResponses";
const protocolNames=Object.freeze({
  messagesAndChatCompletions:"Anthropic Messages and OpenAI Chat Completions",
  messages:"Anthropic Messages only",
  chatCompletions:"OpenAI Chat Completions only",
  responses:"OpenAI Responses compatibility only",
  messagesChatCompletionsAndResponses:"All three APIs (includes Responses compatibility)",
});
const knownProtocols=value=>typeof value==="string"&&Object.hasOwn(protocolNames,value);
const includesMessages=value=>value==="messages"||value===defaultProtocols||value===allProtocols;
const includesChat=value=>value==="chatCompletions"||value===defaultProtocols||value===allProtocols;
const includesResponses=value=>value==="responses"||value===allProtocols;
const setText=(node,value)=>{if (node.textContent!==value) node.textContent=value;};
const eligibility=service=>service?.scope==="linux"&&service.backend==="rustyLlama"&&
  service.phase==="ready"&&service.usable===true&&id(service.id)&&
  typeof service.modelId==="string"&&/^gguf-[a-f0-9]{64}$/.test(service.modelId);
const matches=(value,scope)=>value?.sessionId===scope.sessionId&&value?.serviceId===scope.serviceId&&
  value?.port===scope.port&&value?.protocols===scope.protocols;
const phaseText=Object.freeze({
  starting:"Serve start requested. The local listener has not been confirmed.",
  listening:"Ready. Serve is listening on this computer for the reviewed client API.",
  stopping:"Stop requested. Waiting for the same listener and its work to settle.",
  settling:"The listener no longer accepts new connections. Earlier work is still settling.",
  cleanupUnconfirmed:"The listener is closed. The earlier worker has not been confirmed stopped. Request Stop again for this same session.",
  stopped:"Serving stopped. The runtime confirmed this listener and its pending work are closed.",
  unknown:"Serve status was not confirmed. Refresh or request Stop for this same session."
});
const declinedText=Object.freeze({
  unsupported:"This native package does not support local serving.",
  invalidPort:"The runtime refused this port. Review another port.",
  busy:"The native runtime could not take this review. Finish the current operation and try again.",
  notReady:"The exact running model was not ready for local serving.",
  bindFailed:"Desktop could not bind the reviewed local port.",
  portInUse:"That port is already in use. Review a different port.",
  staleSession:"The runtime could not match this request to the current Serve session.",
  keyUnavailable:"The key was not available. Stop and start a new session for another key.",
  unavailable:"The native serving runtime could not complete this request.",
  reviewRequired:"Open a fresh native review before trying to start."
});
// The native boundary guarantees these Start errors never admitted the
// exact submission. Unknown or transport errors cannot prove that.
const declinedStart=new Set(["invalidPort","unsupported","busy","notReady",
  "reviewRequired","portInUse","bindFailed"]);
const recoveryPhases=new Set(["stopping","settling","cleanupUnconfirmed"]);
const previousUnconfirmed="No recoverable previous Serve session was confirmed. This check does not prove cleanup finished. If Rusty Stack says restart is required, close and reopen the app.";
const addressNotice="Only this computer can reach the listener. Any local app with the key can send prompts.";
const apiNotice="Text only, without streaming, media, or tools. No cloud account is involved.";
const workerNotice="Serving pauses Playground for this model. Stop serving also stops the loaded model; start it again to use Playground.";

export const localServeMarkup=`
<section class="inference-service-live" id="local-serve" aria-labelledby="local-serve-title" hidden>
  <p class="eyebrow">Local API</p>
  <h2 id="local-serve-title" tabindex="-1">Serve to local apps</h2>
  <p class="quiet">${apiNotice}</p>
  <p class="quiet">${workerNotice}</p>
  <div id="local-serve-offer" hidden>
    <div class="inference-service-field">
      <label for="local-serve-port">Local port</label>
      <input id="local-serve-port" type="text" value="8080" inputmode="numeric" autocomplete="off"
        spellcheck="false" aria-describedby="local-serve-port-help">
      <p class="quiet" id="local-serve-port-help">Use port 1024–65535. The default is 8080.</p>
      <label for="local-serve-protocols">Client API</label>
      <select id="local-serve-protocols" aria-describedby="local-serve-protocols-help">
        <option value="messagesAndChatCompletions">Anthropic Messages and OpenAI Chat Completions</option>
        <option value="messages">Anthropic Messages only</option>
        <option value="chatCompletions">OpenAI Chat Completions only</option>
        <option value="responses">OpenAI Responses compatibility only</option>
        <option value="messagesChatCompletionsAndResponses">All three APIs (includes Responses compatibility)</option>
      </select>
      <p class="quiet" id="local-serve-protocols-help">Only the APIs you review and confirm will be available.</p>
    </div>
    <div class="actions"><button type="button" class="button secondary" id="local-serve-review">Review local serving</button></div>
  </div>
  <div class="actions" id="local-serve-recovery-offer">
    <button type="button" class="button ghost" id="local-serve-previous">Check previous Serve session</button>
  </div>
  <p class="quiet" id="local-serve-status" role="status" aria-atomic="true"></p>
  <p id="local-serve-error" role="alert"></p>
  <div id="local-serve-details" hidden>
    <dl class="inference-service-receipt">
      <div><dt>Model</dt><dd><span id="local-serve-model"></span> · <code>rusty-stack</code> in API requests</dd></div>
    </dl>
    <section id="local-serve-messages-docs" aria-labelledby="local-serve-messages-title" hidden>
      <h3 id="local-serve-messages-title">Anthropic Messages</h3>
      <dl class="inference-service-receipt">
        <div><dt>Base URL</dt><dd><code id="local-serve-base-url"></code>
          <p class="quiet">Use this if your client app adds the Messages path itself.</p></dd></div>
        <div><dt>Messages POST endpoint</dt><dd><code id="local-serve-endpoint"></code></dd></div>
        <div><dt>Request headers</dt><dd><code>x-api-key</code>, <code>anthropic-version: 2023-06-01</code>,
          and <code>content-type: application/json</code></dd></div>
      </dl>
    </section>
    <section id="local-serve-chat-docs" aria-labelledby="local-serve-chat-title" hidden>
      <h3 id="local-serve-chat-title">OpenAI Chat Completions</h3>
      <dl class="inference-service-receipt">
        <div><dt>SDK base URL</dt><dd><code id="local-serve-chat-base"></code>
          <p class="quiet">Use this if your client adds the Chat Completions path itself.</p></dd></div>
        <div><dt>Chat Completions POST endpoint</dt><dd><code id="local-serve-chat-endpoint"></code></dd></div>
        <div><dt>Request headers</dt><dd><code>Authorization: Bearer</code> followed by your API key,
          and <code>content-type: application/json</code></dd></div>
      </dl>
    </section>
    <section id="local-serve-responses-docs" aria-labelledby="local-serve-responses-title" hidden>
      <h3 id="local-serve-responses-title">OpenAI Responses compatibility</h3>
      <p class="quiet">Uses local Chat Completions to generate a Responses-format reply. No OpenAI cloud connection.</p>
      <dl class="inference-service-receipt">
        <div><dt>SDK base URL</dt><dd><code id="local-serve-responses-base"></code>
          <p class="quiet">Use this if your client app adds the Responses path itself.</p></dd></div>
        <div><dt>Responses POST endpoint</dt><dd><code id="local-serve-responses-endpoint"></code></dd></div>
        <div><dt>Request headers</dt><dd><code>Authorization: Bearer</code> followed by your API key,
          and <code>content-type: application/json</code></dd></div>
        <div><dt>Example request</dt><dd><code>{"model":"rusty-stack","input":"Hello","store":false}</code></dd></div>
      </dl>
      <p class="quiet">Use one non-empty text string for <code>input</code> and set <code>store: false</code>.
        No previous response IDs, conversations, tools, media, streaming, or usage details.</p>
    </section>
  </div>
  <div class="actions" id="local-serve-controls" hidden>
    <button type="button" class="button secondary" id="local-serve-reveal">Reveal API key once</button>
    <button type="button" class="button ghost" id="local-serve-hide" hidden>Hide API key</button>
    <button type="button" class="button ghost" id="local-serve-refresh">Refresh serving status</button>
    <button type="button" class="button ghost" id="local-serve-stop">Stop serving</button>
    <button type="button" class="button secondary" id="local-serve-done" hidden>Close serving receipt</button>
  </div>
  <p class="quiet" id="local-serve-key-help" hidden></p>
  <dl class="inference-service-receipt" id="local-serve-key-panel" hidden>
    <div><dt>API key</dt><dd class="inference-service-field"><input id="local-serve-key" type="text" readonly
      autocomplete="off" spellcheck="false" aria-label="Local API key" aria-describedby="local-serve-key-help"></dd></div>
  </dl>
  <dialog id="local-serve-dialog" aria-labelledby="local-serve-dialog-title" aria-describedby="local-serve-dialog-copy local-serve-dialog-worker">
    <h2 id="local-serve-dialog-title">Review local serving</h2>
    <p id="local-serve-dialog-copy">${addressNotice}</p>
    <p id="local-serve-dialog-worker" class="quiet">${workerNotice}</p>
    <dl class="inference-service-receipt">
      <div><dt>Client API</dt><dd id="local-serve-review-protocols"></dd></div>
      <div id="local-serve-review-messages-row" hidden><dt>Messages POST endpoint</dt>
        <dd><code id="local-serve-review-endpoint"></code></dd></div>
      <div id="local-serve-review-chat-row" hidden><dt>Chat Completions POST endpoint</dt>
        <dd><code id="local-serve-review-chat-endpoint"></code></dd></div>
      <div id="local-serve-review-responses-row" hidden><dt>Responses POST endpoint</dt>
        <dd><code id="local-serve-review-responses-endpoint"></code></dd></div>
      <div><dt>Running model</dt><dd id="local-serve-review-model"></dd></div>
      <div><dt>API key</dt><dd>Generated for this session. You can reveal it once. Desktop will not copy or save it.</dd></div>
    </dl>
    <p class="quiet">${apiNotice}</p>
    <p id="local-serve-review-responses-copy" class="quiet" hidden>Chat-backed Responses compatibility only.
      Requires a text string <code>input</code> and <code>store: false</code>. No saved responses,
      previous response IDs, conversations, or usage details.</p>
    <div class="actions">
      <button type="button" class="button ghost" id="local-serve-back" autofocus>Back</button>
      <button type="button" class="button primary" id="local-serve-confirm">Start serving</button>
    </div>
  </dialog>
</section>`;

// One renderer owner. Native review and all settlement actions are bound to
// the same admitted service ID; no loopback networking occurs in JavaScript.
export function createLocalServe({invoke, ownsView, canReview=()=>true, onOwnershipChange=()=>{}}) {
  let view=null,service=null,enabled=false,active=null,review=null,command=null;
  let issue="",notice="",draft="8080",draftProtocols=defaultProtocols,visit=0,revealEpoch=0,retiredService=null;
  const owns=()=>view!==null&&ownsView()&&view.box.isConnected&&enabled;
  const sameWorker=scope=>service?.scope==="linux"&&service.id===scope.serviceId&&
    service.modelId===scope.modelId;
  const readyFor=scope=>eligibility(service)&&sameWorker(scope);
  const request=scope=>({sessionId:scope.sessionId});
  const modelReady=()=>eligibility(service)&&service.id!==retiredService;
  const canStop=()=>active?.phase!=="stopped"&&Boolean(active)&&
    command?.kind!=="stop"&&command?.kind!=="review";
  const blocksHostActions=()=>Boolean(active&&active.phase!=="stopped");
  const blocksWorker=serviceId=>id(serviceId)&&(serviceId===retiredService||
    blocksHostActions()&&active.serviceId===serviceId);
  const mayReview=()=>owns()&&modelReady()&&!active&&!review&&!command&&canReview();
  function forgetKey() {
    revealEpoch++;
    if(!view)return;
    view.key.value="";
    view.keyPanel.hidden=true;
    view.hide.hidden=true;
  }
  function closeReview({focus=false,discard=true}={}) {
    const prior=review;
    review=null;
    if(view?.dialog.open)view.dialog.close();
    if(prior&&discard)discardReview(prior);
    if(focus&&owns()&&!view.offer.hidden)view.review.focus({preventScroll:true});
  }
  function discardReview(scope) {
    // Release only this exact unsubmitted review. Failures mean its native
    // expiry may settle it later; never discard a submitted occurrence.
    void Promise.resolve().then(()=>invoke("local_serve_discard",request(scope))).catch(()=>{});
  }
  function paint() {
    if(!view)return;
    const {box,baseUrl,controls,details,endpoint,error,help,model,offer,previous,
      recoveryOffer,refresh,reveal,status,stop,title}=view;
    const focused=box.contains(document.activeElement)?document.activeElement:null;
    box.hidden=!enabled;
    offer.hidden=Boolean(active)||!modelReady();
    controls.hidden=!active;
    recoveryOffer.hidden=Boolean(active);
    details.hidden=!active||active.recovered;
    const messages=active&&!active.recovered&&includesMessages(active.protocols);
    const chat=active&&!active.recovered&&includesChat(active.protocols);
    const responses=active&&!active.recovered&&includesResponses(active.protocols);
    view.messagesDocs.hidden=!messages;
    view.chatDocs.hidden=!chat;
    view.responsesDocs.hidden=!responses;
    if(active&&!active.recovered) {
      if(messages) {
        setText(baseUrl,baseAddress(active.port));
        setText(endpoint,messagesEndpoint(active.port));
      }
      if(chat) {
        setText(view.chatBase,chatBase(active.port));
        setText(view.chatEndpoint,chatEndpoint(active.port));
      }
      if(responses) {
        setText(view.responsesBase,chatBase(active.port));
        setText(view.responsesEndpoint,responsesEndpoint(active.port));
      }
      setText(model,active.modelLabel);
    }
    const phase=active?.phase;
    const live=phase==="listening"&&active?.fresh&&readyFor(active)&&owns();
    if(!live&&view.key.value)forgetKey();
    if(phase==="listening"&&!live) {
      setText(status,"Last reported listening. Refresh this same session to confirm whether it is ready.");
    } else setText(status,phase?(active.recovered?"Previous Serve session, port "+active.port+". ":"")+phaseText[phase]+
        (active.recovered&&(phase==="cleanupUnconfirmed"||phase==="unknown")?
          " If Rusty Stack still requires a restart, close and reopen the app.":""):
      command?.kind==="previous"?"Checking for an earlier session that still needs cleanup…":
      command?.kind==="review"?"Checking this exact worker, port, and client API…":
      notice||(modelReady()?"Review a port to make this running model available to apps on this computer.":
      "Start a managed Rusty llama.cpp service and wait for it to be ready."));
    setText(error,issue);
    const actionPending=Boolean(command);
    const ended=phase==="stopped";
    view.review.setAttribute("aria-disabled",String(actionPending||!canReview()));
    reveal.setAttribute("aria-disabled",String(!live||active?.spent!==false||actionPending));
    refresh.setAttribute("aria-disabled",String(!active||ended||actionPending));
    stop.setAttribute("aria-disabled",String(!canStop()));
    setText(stop,phase==="stopping"||phase==="settling"||phase==="cleanupUnconfirmed"||active?.stopRequested?"Request Stop again":"Stop serving");
    view.done.hidden=!ended;
    previous.setAttribute("aria-disabled",String(actionPending||Boolean(active)||Boolean(review)));
    reveal.hidden=ended||active?.recovered===true;
    refresh.hidden=ended;
    stop.hidden=ended;
    view.keyPanel.hidden=!view.key.value;
    view.hide.hidden=view.keyPanel.hidden;
    help.hidden=!active||active.recovered||active.spent===false;
    setText(help,help.hidden?"":view.key.value?
      "Copy the selected key into your local app before leaving this window. Rusty Stack does not copy it for you.":
      "The key is shown at most once. If you need a new key, stop this session and start another.");
    if (focused&&focused.closest("[hidden]")&&!box.hidden&&owns()) {
      (ended?view.done:active?.recovered?stop:!active&&!offer.hidden?view.review:title)
        .focus({preventScroll:true});
    }
  }
  async function beginReview() {
    if(!mayReview())return;
    const port=parseServePort(draft);
    if(port===null) {
      issue="Enter a whole port number from 1024 to 65535, without spaces or leading zeroes.";
      view.port.setAttribute("aria-invalid","true");
      view.port.focus();paint();return;
    }
    view.port.removeAttribute("aria-invalid");
    const origin=view, epoch=visit;
    const protocols=view.protocols.value;
    if(!knownProtocols(protocols)||protocols!==draftProtocols)return;
    const scope={serviceId:service.id,modelId:service.modelId,modelLabel:service.modelLabel,port,protocols};
    const pending=command={kind:"review"};
    issue="";notice="";paint();
    let known=null;
    const sameVisit=()=>owns()&&view===origin&&visit===epoch&&readyFor(scope)&&canReview();
    try {
      const value=await invoke("local_serve_review",{serviceId:scope.serviceId,port,protocols});
      if (!id(value?.sessionId)||value.modelId!==scope.modelId||!matches(value,{...scope,sessionId:value.sessionId})) {
        if(sameVisit())issue="The runtime did not confirm the exact worker, port, and client API. Nothing was started.";
        return;
      }
      known={...scope,sessionId:value.sessionId};
      if(!sameVisit()||origin.port.value!==String(port)||origin.protocols.value!==protocols) {
        discardReview(known);return;
      }
      review=known;
      setText(origin.reviewProtocols,protocolNames[protocols]);
      origin.reviewMessagesRow.hidden=!includesMessages(protocols);
      origin.reviewChatRow.hidden=!includesChat(protocols);
      if(includesMessages(protocols))setText(origin.reviewEndpoint,messagesEndpoint(port));
      if(includesChat(protocols))setText(origin.reviewChatEndpoint,chatEndpoint(port));
      const responses=includesResponses(protocols);
      origin.reviewResponsesRow.hidden=!responses;
      origin.reviewResponsesCopy.hidden=!responses;
      if(responses)setText(origin.reviewResponsesEndpoint,responsesEndpoint(port));
      setText(origin.reviewModel,scope.modelLabel);
      origin.dialog.showModal();
      origin.back.focus({preventScroll:true});
    } catch(error) {
      if(known&&review===known)closeReview();
      if(sameVisit())issue=typeof error==="string"&&Object.hasOwn(declinedText,error)?declinedText[error]:
        "The exact serving review could not be confirmed. Nothing was started.";
    } finally {
      if(command===pending){command=null;paint();}
    }
  }
  async function checkPrevious() {
    if(!owns()||active||review||command)return;
    const origin=view,epoch=visit;
    const pending=command={kind:"previous"};
    issue="";notice="";paint();
    const current=()=>owns()&&view===origin&&visit===epoch&&command===pending&&!active&&!review;
    try {
      const value=await invoke("local_serve_status",{});
      if(!current())return;
      if (!id(value?.sessionId)||!id(value?.serviceId)||!validPort(value?.port)||
          !recoveryPhases.has(value?.phase)||!knownProtocols(value.protocols)||value.canRevealKey!==false||value.key!=null) {
        notice=previousUnconfirmed;
        return;
      }
      // Adopt only authority to check/stop this prior cleanup occurrence. A
      // fresh view cannot recover a key or attach that session to its model.
      active={sessionId:value.sessionId,serviceId:value.serviceId,port:value.port,
        modelId:null,modelLabel:"",phase:value.phase,protocols:value.protocols,spent:true,fresh:false,
        stopRequested:true,observedAdmission:value.phase!=="stopping",recovered:true};
      onOwnershipChange();
    } catch {
      if(current())notice=previousUnconfirmed;
    } finally {
      if(command===pending){command=null;paint();}
    }
  }
  function releaseUnstarted(scope,{message="",error=""}) {
    if(active!==scope)return;
    active=null;
    issue=error;
    notice=message;
    onOwnershipChange();
  }
  function take(scope,value,kind,epoch) {
    if (!matches(value,scope)||typeof value.canRevealKey!=="boolean")return false;
    if (value.phase==="notStarted") {
      if(kind!=="status"||value.canRevealKey||scope.observedAdmission)return false;
      releaseUnstarted(scope,{message:"No active Serve session was retained. Review again when your model is ready."});
      return true;
    }
    const phase=value.phase==="serving"?"listening":value.phase;
    if(!["starting","listening","stopping","settling","stopped","cleanupUnconfirmed"].includes(phase)||
      value.canRevealKey&&phase!=="listening"||kind==="stop"&&phase==="listening"||
      scope.recovered&&(phase==="listening"||phase==="starting"||value.canRevealKey||value.key!=null))return false;
    // Stop is only an acknowledgement. Only the subsequent native Status
    // read may retire an exact stopped/reaped occurrence.
    if (["listening","settling","cleanupUnconfirmed","stopped"].includes(phase))
      scope.observedAdmission=true;
    scope.phase=kind!=="status"&&phase==="stopped"?"stopping":phase;
    scope.fresh=owns()&&visit===epoch&&sameWorker(scope)&&!scope.stopRequested;
    if(kind==="status"&&phase==="stopped"&&retiredService!==scope.serviceId){
      retiredService=scope.serviceId;
      onOwnershipChange();
    }
    if((phase==="listening"&&!value.canRevealKey)||scope.stopRequested)scope.spent=true;
    if(kind==="status"&&phase==="listening"&&scope.stopRequested)
      issue="The runtime still reports this session listening. Request Stop again; key disclosure stays closed.";
    return true;
  }
  async function settle(scope,kind,commandName) {
    const epoch=visit,pending=command={kind};
    issue="";paint();
    try {
      const args=kind==="start"?{...request(scope),confirmed:true}:kind==="status"?{}:request(scope);
      const value=await invoke(commandName,args);
      if(active!==scope||command!==pending)return;
      if(!take(scope,value,kind,epoch))throw new Error("unrecognized serve state");
    } catch(error) {
      if(active===scope&&command===pending) {
        if(kind==="stop"&&error==="canceledBeforeStart"&&!scope.observedAdmission){
          // The native owner discarded this exact unconsumed offer. No
          // listener/serve worker ever took control of the interactive model.
          releaseUnstarted(scope,{message:"Canceled before serving started. No listener was opened."});
        } else if(kind==="start"&&declinedStart.has(error)&&!scope.observedAdmission) {
          releaseUnstarted(scope,{error:declinedText[error]});
        } else {
          scope.phase="unknown";scope.fresh=false;
          issue=kind==="stop"?"Stop is not confirmed. Refresh status or request Stop again for this same session.":
            "Desktop did not confirm this exact session. Refresh status or request Stop.";
        }
      }
    } finally {
      if(command===pending){command=null;paint();}
    }
  }
  function confirm() {
    if (!owns()||!review||command||!view.dialog.open||!readyFor(review)||!canReview()||view.port.value!==String(review.port)||view.protocols.value!==review.protocols)return;
    const scope=active={...review,phase:"starting",spent:false,fresh:false,stopRequested:false,observedAdmission:false};
    closeReview({discard:false});
    onOwnershipChange();
    void settle(scope,"start","local_serve_start");
    if(owns()&&document.activeElement===document.body)view.title.focus({preventScroll:true});
  }
  async function revealKey() {
    const scope=active, origin=view, epoch=visit;
    if(!owns()||!scope||scope.phase!=="listening"||!scope.fresh||scope.spent||
        !readyFor(scope)||command||document.visibilityState==="hidden")return;
    const disclosure=revealEpoch;
    const pending=command={kind:"key"};
    scope.spent=true;
    issue="";paint();
    const current=()=>active===scope&&owns()&&view===origin&&visit===epoch&&disclosure===revealEpoch&&
      document.visibilityState!=="hidden"&&readyFor(scope)&&scope.phase==="listening";
    try {
      const value=await invoke("local_serve_reveal",request(scope));
      if(!current())return;
      if(typeof value!=="string"||!/^[-A-Za-z0-9_]{32,128}$/.test(value))
        throw new Error("unrecognized key disclosure");
      origin.key.value=value;
      origin.keyPanel.hidden=false;
      origin.hide.hidden=false;
      if(document.activeElement===origin.reveal) {
        origin.key.focus({preventScroll:true});
        origin.key.select();
      }
    } catch {
      if(current())issue="Key delivery was not confirmed. No key was retained. Stop and start a new session for another key.";
    } finally {
      if(command===pending){command=null;paint();}
    }
  }
  function hideKey() {
    const focused=view?.keyPanel.contains(document.activeElement)||document.activeElement===view?.hide;
    forgetKey();
    if(focused&&owns())view.reveal.focus({preventScroll:true});
  }
  function update(next,allowed) {
    const previous=enabled;
    enabled=allowed===true;service=next;
    if(review&&(!owns()||!readyFor(review)||!canReview()))closeReview();
    if(active&&(!owns()||!readyFor(active))){
      active.fresh=false;
      if(view?.key.value||command?.kind==="key")forgetKey();
    }
    if(previous&&!enabled)forgetKey();
    paint();
  }
  function mount(box) {
    unmount();
    const lookup=key=>box.querySelector("#local-serve-"+key);
    const nodes={box,abort:new AbortController()};
    for(const name of ["title","offer","port","protocols","review","status","error","details","base-url","endpoint","model","controls",
      "previous","recovery-offer","messages-docs","chat-docs","chat-base","chat-endpoint",
      "review-protocols","review-messages-row","review-chat-row","review-chat-endpoint",
      "responses-docs","responses-base","responses-endpoint","review-responses-row","review-responses-endpoint","review-responses-copy",
      "refresh","reveal","hide","stop","done","key","key-panel","key-help","dialog","review-endpoint","review-model","back","confirm"])
      nodes[name.replace(/-([a-z])/g,(_,c)=>c.toUpperCase())]=lookup(name);
    nodes.help=nodes.keyHelp;
    view=nodes;view.port.value=draft;view.protocols.value=draftProtocols;
    const on=(element,event,fn)=>element.addEventListener(event,fn,{signal:nodes.abort.signal});
    const action=(element,fn)=>on(element,"click",event=>{if(event.isTrusted&&owns())fn();});
    on(view.port,"input",event=>{
      if(!event.isTrusted||!owns())return;
      draft=view.port.value;issue="";view.port.removeAttribute("aria-invalid");paint();
    });
    on(view.protocols,"change",event=>{
      if(!event.isTrusted||!owns()||!knownProtocols(view.protocols.value))return;
      draftProtocols=view.protocols.value;issue="";paint();
    });
    on(view.port,"keydown",event=>{
      if(event.isTrusted&&event.key==="Enter"){event.preventDefault();void beginReview();}
    });
    action(view.review,()=>void beginReview());
    action(view.previous,()=>void checkPrevious());
    action(view.back,()=>closeReview({focus:true}));
    action(view.confirm,confirm);
    action(view.refresh,()=>{if(active&&active.phase!=="stopped"&&!command) {
      hideKey();void settle(active,"status","local_serve_status");
    }});
    action(view.stop,()=>{if(canStop()) {
      // Supersede the pending admission/status/disclosure for this exact
      // occurrence: its eventual reply can never restore Ready or reveal.
      hideKey();active.stopRequested=true;active.phase="stopping";active.fresh=false;active.spent=true;
      void settle(active,"stop","local_serve_stop");
    }});
    action(view.done,()=>{if(!command&&active?.phase==="stopped"){
      active=null;issue="";notice="";paint();if(!view.offer.hidden)view.review.focus({preventScroll:true});
    }});
    action(view.reveal,()=>void revealKey());
    action(view.hide,hideKey);
    on(view.dialog,"cancel",event=>{event.preventDefault();closeReview({focus:true});});
    on(document,"visibilitychange",()=>{if(document.visibilityState==="hidden")forgetKey();});
    on(window,"blur",forgetKey);
    paint();
  }
  function unmount() {
    visit++;
    if(command?.kind==="previous")command=null;
    closeReview();
    forgetKey();
    if(active)active.fresh=false;
    view?.abort.abort();
    view=null;
  }
  return {mount,update,unmount,blocksHostActions,blocksWorker};
}
