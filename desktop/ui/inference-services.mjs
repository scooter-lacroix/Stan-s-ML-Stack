import {inferenceCleanupInstruction,inferenceRestartInstruction,chapter,firstAnswerLink} from "./workbench.mjs";
import {esc} from "./text.mjs";
import {decodeContextHint,matchesContextModel,canAdoptContext,decodeOptimizationHint,matchesOptimizationModel} from "./model-context-handoff.mjs";
import {createLocalServe,localServeMarkup} from "./local-serve.mjs";
import {promptFormatFields,requestedPromptFormat,reviewPromptFormat,confirmedPromptFormat,
  decodePromptFormat,promptFormatLabel} from "./inference-prompt-format.mjs";
import {createPresetStorage,makePreset,presetCapacity,presetModelError,presetNameValid,presetRuntimeError,
  presetsSection,presetSaveFields,restoredPreset} from "./inference-presets.mjs";

const backendLabels=Object.freeze({rustyLlama:"Rusty llama.cpp",vllm:"vLLM"});
const backendStates=Object.freeze({detected:"Files found, not checked",available:"Verified on this target",missing:"Not found",unverified:"Not verified",unsupported:"Unavailable on this target"});
const canReviewRuntime=backend=>backend.state==="detected"||backend.state==="available";
const phaseLabels=Object.freeze({starting:"Starting",ready:"Ready for requests",stopping:"Stopping",stopped:"Stopped",failed:"Service failed"});
const phaseCopy=Object.freeze({
  starting:"Desktop is checking files or waiting for the local service. Prompts are not available yet.",
  ready:"The managed local server passed its readiness check.",
  stopping:"Desktop is waiting for the local check or owned process to finish.",
  stopped:"The managed process has stopped. You can review and start it again.",
  failed:"The service is not available. Check the details and logs before trying again."
});
const phaseTransitions=Object.freeze({
  starting:["starting","ready","stopping","stopped","failed"],ready:["ready","stopping","stopped","failed"],
  stopping:["stopping","stopped","failed"],stopped:["stopped"],failed:["failed"]
});
const settingsHelp=Object.freeze({
  contextSize:"Total tokens the runtime reserves for prompts and replies. Larger values can use more memory.",
  gpuLayers:"Layers to put on the GPU. For Rusty Llama, enter 0 to use only the CPU. Leave blank for the runtime default.",
  cpuThreads:"CPU threads used to evaluate requests."
});
const has=(object,key)=>typeof key==="string"&&Object.hasOwn(object,key);
const text=(value,max)=>typeof value==="string"&&value.length<=max&&!value.includes("\0");
const modelKey=value=>typeof value==="string"&&/^gguf-[a-f0-9]{64}$/.test(value);
const serviceKey=value=>typeof value==="string"&&/^[a-f0-9]{32}$/.test(value);
const scopes=["linux","flatpak","wsl2","windows-native"];
const EMPTY_MODELS=Object.freeze([]);
const activeSnapshot=snapshot=>snapshot!==null&&["starting","ready","stopping"].includes(snapshot.phase);
const activeBenchmark=snapshot=>snapshot?.purpose==="tuning"&&activeSnapshot(snapshot);
const runtimeCancelNoMatch="No active check matched this cancellation. Waiting for the original result.";
const discardedRuntimeRetry=Symbol("departed runtime retry");
const modelLabel=(id,models)=>{
  const model=models.find(item=>item.id===id);
  return model?model.label+" · "+model.variant:"Owned model "+id.slice(-12);
};
const modelUI=model=>model.label+" · "+model.variant+" · "+model.revision.slice(0,12)+" · "+model.id.slice(-8);
const setText=(node,value)=>{if (node.textContent!==value) node.textContent=value;};
const displayError=(value,fallback)=>typeof value==="string"&&value.trim()?value.slice(0,600):
  typeof value?.message==="string"&&value.message.trim()?value.message.slice(0,600):fallback;

export function decodeLaunchReview(value, options) {
  if (!serviceKey(value?.reviewId)||!value?.effectiveSettings||typeof value.effectiveSettings!=="object"||
      Array.isArray(value.effectiveSettings)||!value.memory) return null;
  const allowed=new Map(options.map(option=>[option.key,option]));
  const settings=value.effectiveSettings;
  for (const [key,number] of Object.entries(settings)) {
    const option=allowed.get(key);
    if(!option||!Number.isSafeInteger(number)||number<option.min||number>option.max) return null;
  }
  const {modelFileBytes,hostAvailableBytes,cgroupHeadroomBytes,cgroupState,requiresAcknowledgement}=value.memory;
  const byteCount=n=>Number.isSafeInteger(n)&&n>=0;
  if (!byteCount(modelFileBytes)||modelFileBytes===0||
      (hostAvailableBytes!==null&&!byteCount(hostAvailableBytes))||
      !["limited","noVisibleLimit","unavailable"].includes(cgroupState)||
      (cgroupState==="limited"?!byteCount(cgroupHeadroomBytes):cgroupHeadroomBytes!==null)) return null;
  const knownPressure=(hostAvailableBytes!==null&&modelFileBytes>hostAvailableBytes)||
    (cgroupState==="limited"&&modelFileBytes>cgroupHeadroomBytes);
  const unknown=hostAvailableBytes===null||cgroupState==="unavailable";
  if(requiresAcknowledgement!==(knownPressure||unknown))return null;
  return {reviewId:value.reviewId,settings,modelFileBytes,hostAvailableBytes,cgroupHeadroomBytes,cgroupState,
    requiresAcknowledgement,knownPressure,unknown};
}

function capacityText(bytes) {
  if (bytes===null) return "Not available";
  if (bytes>=1024**3) return (bytes/1024**3).toFixed(2)+" GiB";
  if (bytes>=1024**2) return (bytes/1024**2).toFixed(2)+" MiB";
  if (bytes>=1024) return (bytes/1024).toFixed(2)+" KiB";
  return String(bytes)+" bytes";
}

export function decodeServiceInventory(payload) {
  if (!Array.isArray(payload?.backends)||payload.backends.length>Object.keys(backendLabels).length) return null;
  const known=new Set();
  const backends=[];
  for (const value of payload.backends) {
    if (!value||!has(backendLabels,value.backend)||known.has(value.backend)||!has(backendStates,value.state)||
      !text(value.detail,1000)||!Array.isArray(value.options)||value.options.length>Object.keys(settingsHelp).length) return null;
    const provenance=value.provenance;
    if (provenance!==null&&(!text(provenance?.version,120)||!provenance.version.trim()||
      !text(provenance?.revision,120)||!["pinnedArtifact","managedEnvironment"].includes(provenance?.verification)||
      (provenance.artifactSha256!==undefined&&(typeof provenance.artifactSha256!=="string"||!/^[a-f0-9]{64}$/.test(provenance.artifactSha256))))) return null;
    if (value.state==="available"&&provenance===null) return null;
    if (value.state==="detected"&&(value.backend!=="rustyLlama"||provenance!==null)) return null;
    const keys=new Set(), options=[];
    for (const entry of value.options) {
      if (!entry||!has(settingsHelp,entry.key)||keys.has(entry.key)||!text(entry.label,80)||!entry.label.trim()||
        ![entry.min,entry.max].every(Number.isSafeInteger)||entry.min<0||entry.max<entry.min||
        (entry.defaultValue!==null&&(!Number.isSafeInteger(entry.defaultValue)||
          entry.defaultValue<entry.min||entry.defaultValue>entry.max))) return null;
      keys.add(entry.key);
      options.push({key:entry.key,label:entry.label,min:entry.min,max:entry.max,defaultValue:entry.defaultValue});
    }
    known.add(value.backend);
    backends.push({backend:value.backend,state:value.state,detail:value.detail,provenance,options});
  }
  return backends;
}

// Renderer code never uses a native endpoint to make a request or construct a URL.
// Only typed service IDs cross this boundary. Logs are plain text, not HTML.
export function decodeServiceSnapshot(value) {
  if (!value||!serviceKey(value.id)||!Number.isSafeInteger(value.revision)||value.revision<0||
    !has(backendLabels,value.backend)||!modelKey(value.modelId)||!has(phaseLabels,value.phase)||
    !["interactive","tuning"].includes(value.purpose)||!text(value.detail,1600)||
    !Array.isArray(value.logs)||value.logs.length>128||typeof value.logsTruncated!=="boolean") return null;
  let length=0;
  const logs=[];
  for (const log of value.logs) {
    if (!log||!["stdout","stderr"].includes(log.stream)||!text(log.text,16384)) return null;
    length+=log.text.length;
    if (length>65536) return null;
    logs.push({stream:log.stream,text:log.text});
  }
  const promptFormat=decodePromptFormat(value.promptFormat);
  if (value.promptFormat!=null&&!promptFormat || value.phase==="ready"&&!promptFormat) return null;
  return {promptFormat,id:value.id,revision:value.revision,backend:value.backend,modelId:value.modelId,phase:value.phase,
    purpose:value.purpose,detail:value.detail,logs,logsTruncated:value.logsTruncated};
}

function compatibleModels(models,backend) {
  // The current vLLM integration has not verified a local tokenizer/config
  // alongside its GGUF support; file format alone is not a launch contract.
  return backend?.backend==="rustyLlama"?models:EMPTY_MODELS;
}
function selectOptions(control,items,keyOf,labelOf,emptyText,intent,autoSelect=true) {
  const fragment=document.createDocumentFragment();
  const placeholder=document.createElement("option");
  placeholder.value="";
  placeholder.textContent=emptyText;
  fragment.append(placeholder);
  for (const item of items) {
    const option=document.createElement("option");
    option.value=keyOf(item);
    option.textContent=labelOf(item);
    fragment.append(option);
  }
  control.replaceChildren(fragment);
  control.value=items.some(item=>keyOf(item)===intent)?intent:autoSelect&&!intent&&items.length===1?keyOf(items[0]):"";
}
function decodeModels(candidate) {
  if (!Array.isArray(candidate)||candidate.length>512) return null;
  const models=[],known=new Set();
  for (const model of candidate) {
    if (!model||!modelKey(model.handle)||known.has(model.handle)||!text(model.repo,200)||!model.repo.trim()||
      !text(model.revision,40)||!/^[a-f0-9]{40}$/.test(model.revision)||model.variant?.format!=="gguf"||
      !["notChecked","verified"].includes(model.integrity)) return null;
    known.add(model.handle);
    const quantization=text(model.variant.quantization,70)?model.variant.quantization:"";
    const format=quantization?"GGUF "+quantization:"GGUF";
    const variant=text(model.variant.label,180)&&model.variant.label.trim()?model.variant.label:format;
    const variantId=typeof model.variant.id==="string"&&/^variant-[0-9a-f]{64}$/.test(model.variant.id)?model.variant.id:null;
    const modelFileBytes=Number.isSafeInteger(model.variant.bytes)&&model.variant.bytes>0?model.variant.bytes:null;
    models.push({id:model.handle,label:model.repo,revision:model.revision,format,variant,variantId,modelFileBytes,verified:model.integrity==="verified"});
  }
  return models;
}

function sameModels(before,after) {
  return before===after||before.length===after.length&&before.every((item,index)=>{
    const next=after[index];
    return item.id===next.id&&item.label===next.label&&item.revision===next.revision&&item.format===next.format&&
      item.variant===next.variant&&item.variantId===next.variantId&&item.modelFileBytes===next.modelFileBytes&&item.verified===next.verified;
  });
}

const base=()=>chapter("06","Local inference","Inference services",
  "Run a model you already have. Wait for Ready before sending prompts.")+
  `<div class="inference-services">
  <section class="inference-service-target" aria-labelledby="inference-service-target-title">
    <div><p class="eyebrow">Execution target</p><h2 id="inference-service-target-title"></h2></div>
    <p id="inference-service-target-state"></p>
  </section>
  <div class="inference-services-grid">
    <section class="inference-service-launch" aria-labelledby="inference-launch-title">
      <header class="inference-service-heading"><h2 id="inference-launch-title">Start a local service</h2>${firstAnswerLink}</header>
      <p class="quiet" id="inference-launch-intro">A service keeps the model in memory. Review and confirm before it starts.</p>
      <p class="inference-service-message" role="status" id="inference-inventory-status"></p>
      <p class="inference-service-message" role="status" id="inference-model-handoff"></p>
      <form id="inference-launch-form">
        <div class="inference-service-field"><label for="inference-backend">1. Runtime</label>
          <select id="inference-backend" aria-describedby="inference-backend-help"></select>
          <p class="quiet" id="inference-backend-help">Desktop checks the managed runtime before it starts a service.</p>
        </div>
        <div class="inference-service-field"><label for="inference-launch-model">2. Model on this target</label>
          <select id="inference-launch-model" aria-describedby="inference-model-help"></select>
          <p class="quiet" id="inference-model-help"></p>
          <div id="inference-model-pages" class="actions" hidden>
            <button type="button" id="inference-prev-models" class="button ghost">Previous model page</button>
            <button type="button" id="inference-next-models" class="button ghost">Next model page</button>
            <span id="inference-model-page-summary" class="quiet" role="status"></span>
          </div>
        ${promptFormatFields()}
        </div>
        <section id="inference-context-offer" aria-labelledby="inference-context-offer-title" hidden>
          <h3 id="inference-context-offer-title">Reviewed context choice</h3>
          <p class="quiet" id="inference-context-offer-copy"></p>
          <button type="button" class="button secondary" id="inference-context-adopt" aria-describedby="inference-context-offer-copy">Use this context</button>
        </section>
        <details class="inference-service-settings" id="inference-service-settings" hidden>
          <summary>Advanced service settings</summary>
          <p class="quiet">Leave a field blank to use the runtime’s default. These settings apply only to this launch.</p>
          <div class="inference-service-options" id="inference-service-options"></div>
        </details>
        <p role="alert" id="inference-launch-error"></p>
        <div class="actions">
          <button type="submit" class="button primary" id="inference-launch-review">Review service launch</button>
          <button type="button" class="button ghost" id="inference-launch-cpu-review" hidden>Review CPU-only launch</button>
        </div>
      </form>
      ${presetsSection}
      <nav class="inference-service-help" aria-label="Prepare local inference">
        <a href="#models">Open model library</a><a href="#components" id="inference-runtime-components">Review Rusty Llama setup</a>
      </nav>
    </section>
    <div class="inference-service-side">
    <section class="inference-service-live" aria-labelledby="inference-service-state-title">
      <p class="eyebrow">Service console</p><h2 id="inference-service-state-title" tabindex="-1">No service running</h2>
      <p class="quiet" id="inference-service-status"></p>
      <p class="quiet" id="inference-service-recovery" hidden></p>
      <p class="announcer" role="status" aria-atomic="true" id="inference-benchmark-announcement"></p>
      <dl id="inference-service-identity" class="inference-service-receipt" hidden>
        <div><dt>Runtime</dt><dd id="inference-service-runtime"></dd></div>
        <div><dt>Prompt format</dt><dd id="inference-service-format"></dd></div>
        <div><dt>Model</dt><dd id="inference-service-model"></dd></div>
      </dl>
      <p role="alert" id="inference-service-error"></p>
      <div class="actions">
        <button type="button" class="button ghost" id="inference-service-stop" hidden>Stop service</button>
        <button type="button" class="button ghost" id="inference-status-refresh" hidden>Refresh service status</button>
        <a class="button primary" href="#playground" id="inference-service-play" hidden>Open Playground</a>
        <button type="button" class="button primary" id="inference-optimization-return" hidden>Review stopped model in Benchmark &amp; Tune</button>
      </div>
      <details id="inference-service-logs" hidden>
        <summary>Recent process logs</summary>
        <p class="quiet" id="inference-service-log-note"></p>
        <pre tabindex="0" aria-label="Recent process log tail" id="inference-service-log-tail"></pre>
      </details>
    </section>
    ${localServeMarkup}
    <section class="inference-backend-panel" aria-labelledby="inference-backends-title">
      <header><div><p class="eyebrow">Read-only discovery</p><h2 id="inference-backends-title">Runtime inventory</h2></div>
      <button class="button ghost" type="button" id="inference-inventory-refresh">Refresh inventory</button></header>
      <ul id="inference-backend-list" aria-label="Runtime discovery results"></ul>
      <div id="inference-runtime-check" hidden>
        <div class="actions"><button class="button ghost" type="button" id="inference-runtime-check-action"
          aria-describedby="inference-runtime-check-help">Verify runtime files</button></div>
        <p class="quiet" id="inference-runtime-check-help">Optional. Checks the installed files without starting a service.</p>
        <p role="status" id="inference-runtime-check-status"></p>
      </div>
    </section>
    </div>
  </div>
  <dialog id="inference-launch-dialog" aria-labelledby="inference-review-title" aria-describedby="inference-review-copy">
    <h2 id="inference-review-title" tabindex="-1" autofocus>Review service launch</h2>
    <p id="inference-review-copy">This starts a local process on the shown target. Loading a model can reserve RAM or GPU memory until you stop the service.</p>
    <p class="quiet">Finish any install or update you already opened in a terminal before starting. Desktop cannot see when an external terminal finishes.</p>
    <dl class="inference-service-receipt" id="inference-review-facts"></dl>
    <details class="inference-launch-provenance" id="inference-launch-provenance">
      <summary>File identity and verification</summary>
      <dl class="inference-service-receipt" id="inference-review-provenance"></dl>
    </details>
    <label class="inference-format-acknowledgement" id="inference-format-acknowledgement" hidden>
      <input id="inference-format-ack" type="checkbox">
      I checked the publisher’s documented format for this model and choose this built-in.
    </label>
    <p class="quiet" id="inference-memory-advisory" aria-live="polite"></p>
    <label class="inference-format-acknowledgement" id="inference-memory-acknowledgement" hidden>
      <input id="inference-memory-ack" type="checkbox">
      I understand this launch may run short of memory.
    </label>
    ${presetSaveFields}
    <div class="actions"><button type="button" class="button ghost" id="inference-review-cancel">Cancel</button>
    <button type="button" class="button primary" id="inference-review-start">Start local service</button></div>
  </dialog>
  </div>`;

// No request is issued by constructing the factory. One read on route entry,
// plus user refreshes and backend channel events; no polling or URL fetch.
export function createInferenceServices({invoke,announce=()=>{},createChannel,onBusyChange=()=>{},presetStorage=createPresetStorage(),reviewStoppedOptimization}) {
  let context={scope:null,targetLabel:"",enabled:false,unavailableReason:"",models:EMPTY_MODELS,blocked:false};
  let scopeVersion=0;
  let root=null, nodes=null, listeners=null, inventory=null, inventoryPending=null, inventoryError="";
  let runtimeCheck=null, runtimeNote="",runtimeRetryVisit=null;
  let modelsPending=null, modelsLoaded=false, modelsError="", suppliedModels, pagerFocus=null;
  let modelIntent=null, modelSetupDraft=null, handoffNote="", requiresModelChoice=false,pin=null,lookupPending=null;
  let exactChoice=null, inventoryRead=0, modelsRead=0, contextOffer=null,optimizationReturn=null,optimizationRefused=false;
  let page={cursor:null,next:null,history:[]},pickerCache=null,observedModel=null,modelReceiptId=null;
  let nativeSupported=null,watchRegistered=false,watchPending=null;
  const retired=new Set();
  let statusRead=null, statusError="", statusReadFailure=false, statusKnown=false, snapshot=null, receiptChanges=0, stopping=null, launch=null;
  let launchIssue=null;
  const launchNeedsRecheck=()=>launchIssue!==null&&!launchIssue.reviewAgain;
  const awaitsAcknowledgedLaunch=()=>Boolean(launchIssue?.attempt.acknowledgedFormat&&snapshot?.id!==launchIssue.attempt.id);
  function setStatusError(message="",readFailure=false) {
    statusError=message;
    statusReadFailure=readFailure;
  }
  let desiredBackend="",desiredModel="",stopFailure=null;
  let review=null, selectionKey="", settingsKey="", rowsKey="", paintedModels=null, logReceipt=null;
  const subscribers=new Set();
  const safeDraft=new Map();
  let promptDraft=null,workbenchGate=null;
  const needsRestart=()=>workbenchGate==="restartRequired"||context.restartRequired===true;
  const awaitsCleanup=()=>!needsRestart()&&workbenchGate!=="settled"&&
    (workbenchGate==="cleanupPending"||context.cleanupPending===true);
  const ownsServiceView=()=>nodes!==null&&location.hash==="#services";
  const localServe=createLocalServe({
    invoke,ownsView:ownsServiceView,
    canReview:()=>!context.blocked&&!needsRestart()&&!awaitsCleanup(),
    onOwnershipChange:()=>{paint();notice();onBusyChange();}
  });
  const canKeepSetupDraft=next=>next.scope==="linux"&&next.enabled===true&&nativeSupported!==false&&
    !next.restartRequired&&!next.cleanupPending&&!needsRestart()&&!awaitsCleanup();
  function clearSetupDraft() {
    if(!modelSetupDraft)return;
    modelSetupDraft=null;
    handoffNote="";
  }
  function ownsLookup(binding) {
    return ownsServiceView()&&binding.visit===listeners?.signal&&!binding.visit.aborted&&
      binding.scope===scopeVersion&&binding.inventoryRead===inventoryRead&&binding.modelsRead===modelsRead;
  }
  function currentExactChoice() {
    return exactChoice&&modelsError&&!inventoryPending&&!modelsPending&&exactChoice.inventory===inventory&&
      context.scope==="linux"&&context.enabled&&nativeSupported===true&&!needsRestart()&&!awaitsCleanup()&&
      ownsLookup(exactChoice.binding)?exactChoice:null;
  }
  function closeStaleExactReview(approved) {
    if(!approved?.exact||review!==approved)return;
    const owned=ownsServiceView()&&nodes.dialog.open&&nodes.dialog.contains(document.activeElement)?nodes:null;
    closeReview(false);
    if(owned&&nodes===owned&&ownsServiceView())owned.serviceTitle.focus({preventScroll:true});
  }
  function retireExactChoice() {
    if(!exactChoice)return;
    const previous=exactChoice;
    exactChoice=null;desiredModel="";requiresModelChoice=true;handoffNote="";
    if(review?.exact===previous)closeStaleExactReview(review);
  }
  function retireModelHandoff() {
    clearContextHint();
    if(modelIntent?.optimizationHint||optimizationReturn){refuseOptimizationSetup();return;}
    if(!modelSetupDraft&&!modelIntent&&!exactChoice)return;
    retireExactChoice();
    modelSetupDraft=null;modelIntent=null;lookupPending=null;handoffNote="";
  }
  function sameSetupTarget(next) {
    return Boolean(modelSetupDraft&&canKeepSetupDraft(next)&&next.scope===modelSetupDraft.scope&&
      next.targetLabel===modelSetupDraft.targetLabel);
  }
  function rememberReviewedSetupVisit() {
    // A trusted explicit detour can carry only a non-authoritative form hint.
    // Never infer a missing runtime from a slow lookup or retain its result.
    if(modelSetupDraft||!ownsServiceView()||!canKeepSetupDraft(context)||!modelIntent||modelIntent.optimizationHint||
      modelIntent.scope!==context.scope||modelIntent.targetLabel!==context.targetLabel||!modelKey(modelIntent.handle))return;
    modelSetupDraft={handle:modelIntent.handle,scope:context.scope,targetLabel:context.targetLabel};
  }
  function allowSetupChecks(readContext) {
    if(!modelSetupDraft||location.hash!=="#components"||!sameSetupTarget(readContext()))return false;
    modelSetupDraft.checks=true;
    return true;
  }
  function setupChecksActive(readContext) {
    return modelSetupDraft?.checks===true&&location.hash==="#checks"&&sameSetupTarget(readContext());
  }
  function leaveForSetup(route,readContext) {
    const draft=modelSetupDraft;
    if(!draft)return;
    const hash=location.hash;
    if(route==="components"&&(hash==="#components"||hash==="#services")){
      // A trusted inspector link grants a single Checks visit. Returning to
      // Components may keep the draft, but does not re-arm a later rail visit.
      if(hash==="#components"&&draft.checks)draft.checks=false;
    } else if(!(route==="checks"&&draft.checks&&(hash==="#checks"||hash==="#services"||hash==="#components"))){
      clearSetupDraft();
      return;
    }
    if(!sameSetupTarget(readContext()))clearSetupDraft();
  }
  let observedBenchmarkActive=false;
  let presetData={records:[],error:""},presetChoice="",presetList=null,presetLoad=null,presetDelete=null,presetMessage="";
  const presetsAvailable=()=>context.scope==="linux"&&context.enabled&&nativeSupported===true;
  const presetModelPageReady=()=>modelsLoaded&&!modelsPending&&!modelsError;
  const notice=()=>{
    const publicSnapshot=currentService();
    for (const listener of subscribers) listener(publicSnapshot);
  };
  function selectedModels() {
    if (!pin) return context.models;
    if (pickerCache?.page===context.models&&pickerCache.pin===pin) return pickerCache.list;
    const already=context.models.some(item=>item.id===pin.id);
    const list=already?context.models.map(item=>item.id===pin.id?pin:item):[pin,...context.models];
    pickerCache={page:context.models,pin,list};
    return list;
  }
  function modelChoices() {
    return modelsError ? currentExactChoice()?.models??EMPTY_MODELS : selectedModels();
  }
  function refreshModelReceipt(service) {
    if (!context.lookupModel||observedModel?.id===service.modelId||modelReceiptId===service.modelId) return;
    if (selectedModels().some(item=>item.id===service.modelId)) return;
    const expectedScope=scopeVersion,id=service.modelId;
    modelReceiptId=id;
    void Promise.resolve().then(()=>context.lookupModel(id)).then(raw=>{
      if (scopeVersion!==expectedScope||snapshot?.modelId!==id||observedModel?.id===id) return;
      const [record]=decodeModels([raw])??[];
      if (record?.id!==id) return;
      observedModel=record;
      paintStatus();notice();
    },()=>{ /* Keep the typed model suffix if no exact metadata remains. */ });
  }
  function currentService() {return serviceView(false);}
  function serviceView(forServe) {
    if (!context.enabled||snapshot?.purpose!=="interactive") return null;
    const {id,revision,backend,modelId,phase,detail}=snapshot;
    const serveManaged=!forServe&&phase!=="stopped"&&phase!=="failed"&&localServe.blocksWorker(id);
    return {id,revision,backend,modelId,phase,detail,promptFormat:snapshot.promptFormat,scope:context.scope,
      ...(serveManaged?{serveManaged}:{}),usable:!serveManaged&&phase==="ready"&&!stopping&&!stopFailure&&!statusError&&!awaitsAcknowledgedLaunch()&&!needsRestart()&&!awaitsCleanup(),
      modelLabel:modelLabel(modelId,observedModel?.id===modelId?[observedModel]:selectedModels()),backendLabel:backendLabels[backend]};
  }
  function blocksHostActions() {return needsRestart()||awaitsCleanup()||localServe.blocksHostActions()||awaitsAcknowledgedLaunch()||launch?.pending===true||stopping!==null||activeSnapshot(snapshot);}
  const matchesLaunch=(next,attempt)=>next?.purpose==="interactive"&&next.backend===attempt.request.backend&&
    next.modelId===attempt.request.modelId&&next.id!==attempt.previousId&&(!attempt.id||next.id===attempt.id);
  const confirmsLaunch=(next,attempt)=>(!attempt.needsAck||attempt.id!==null)&&matchesLaunch(next,attempt);
  function retainReviewedModel(next,attempt) {
    // Reuse only display facts for the native-reported, exactly reviewed
    // model. The snapshot and existing launch gates still own all actions.
    const reviewed=attempt?.reviewedModel;
    if(!reviewed||observedModel?.id===next.modelId||reviewed.id!==next.modelId||!confirmsLaunch(next,attempt))return false;
    observedModel=reviewed;
    return true;
  }
  function take(value,attempt=null,watch=false) {
    return needsRestart()||takeSnapshot(decodeServiceSnapshot(value),attempt,true,watch);
  }
  function takeSnapshot(next,attempt=null,present=true,watch=false) {
    if (!next||retired.has(next.id)) return false;
    if (attempt&&(attempt!==launch||!matchesLaunch(next,attempt))) return false;
    if (snapshot?.id===next.id) {
      if (next.backend!==snapshot.backend||next.modelId!==snapshot.modelId||next.purpose!==snapshot.purpose||
          next.promptFormat?.format!==snapshot.promptFormat?.format||
          next.promptFormat?.provenance!==snapshot.promptFormat?.provenance) return false;
      if (next.revision<=snapshot.revision) {
        // The exact Start acknowledgement can follow its newer Watch update.
        if(attempt&&retainReviewedModel(snapshot,attempt)){paintStatus();notice();}
        return true;
      }
      if (!phaseTransitions[snapshot.phase].includes(next.phase)) return false;
    } else if (activeSnapshot(snapshot)) return false;
    const prior=snapshot;
    if (prior&&prior.id!==next.id) {
      retired.add(prior.id);
      if (retired.size>32) retired.delete(retired.values().next().value);
      if (nodes?.logs.open) nodes.logs.open=false;
      if(nodes)nodes.logTail.textContent="";
      logReceipt=null;
    }
    if(attempt)attempt.id=next.id;
    snapshot=next;
    ++receiptChanges;
    if (!present) return true;
    retainReviewedModel(next,launch??launchIssue?.attempt);
    // Only an accepted, advancing watch snapshot can restore a failed
    // status read; stale receipts and other errors don't get that authority.
    const recoveredRead=watch&&statusReadFailure;
    if(recoveredRead)setStatusError();
    const reconciledLaunch=launchIssue!==null&&confirmsLaunch(next,launchIssue.attempt);
    if(reconciledLaunch)launchIssue=null;
    const stopSettled=stopping?.id===next.id&&(next.phase==="stopped"||next.phase==="failed");
    if(stopSettled)stopping=null;
    if(stopFailure&&(stopFailure.id!==next.id||next.phase==="stopping"||next.phase==="stopped"||next.phase==="failed"))
      stopFailure=null;
    if (stopSettled||reconciledLaunch||activeSnapshot(next)!==activeSnapshot(prior)) {paintSelection();onBusyChange();}
    const phaseChanged=next.id!==prior?.id||next.phase!==prior?.phase;
    if(phaseChanged||recoveredRead||reconciledLaunch||next.detail!==prior?.detail)paintStatus();else logPaint();
    if (phaseChanged||recoveredRead||reconciledLaunch) {
      const interactive=next.purpose==="interactive";
      if(interactive&&phaseChanged)refreshModelReceipt(next);
      notice();
      // Tuning owns its progress and result announcements. This observer
      // still reports the worker but must not describe it as a chat service.
      if(interactive)announce(phaseChanged?phaseLabels[next.phase]+". "+phaseCopy[next.phase]:
        "Local service status confirmed again.");
    }
    return true;
  }
  function takeRecovery(value) {
    if(value?.kind==="cleanupPending"&&value.snapshot===null){
      if(workbenchGate===null){workbenchGate="cleanupPending";retireModelHandoff();paint();notice();onBusyChange();}
      return true;
    }
    if(value?.kind!=="restartRequired"||!Object.hasOwn(value,"snapshot"))return false;
    if(workbenchGate==="restartRequired")return true;
    const exact=value.snapshot===null?null:decodeServiceSnapshot(value.snapshot);
    if(value.snapshot!==null&&!exact)return false;
    // This reports the actual Workbench gate. A snapshot is historical while
    // restart is required; late ordinary status cannot unlock the workspace.
    workbenchGate="restartRequired";retireModelHandoff();stopping=null;stopFailure=null;launchIssue=null;
    setStatusError();statusKnown=true;
    if(exact) {
      const attempt=launch?.pending&&exact.id!==snapshot?.id&&exact.id!==launch.previousId?launch:null;
      takeSnapshot(exact,attempt,false);
    }
    const ownedReview=nodes?.dialog.open&&nodes.dialog.contains(document.activeElement)?nodes:null;
    closeReview(false);
    paint();notice();
    if(ownedReview&&nodes===ownedReview)nodes.serviceTitle.focus({preventScroll:true});
    onBusyChange();
    announce(inferenceRestartInstruction);
    return true;
  }
  function releasePreviousView() {
    if(!awaitsCleanup())return;
    workbenchGate="settled";paint();notice();onBusyChange();
  }
  function applyStatus(result,before,issueAtRead=null) {
    if(takeRecovery(result)||needsRestart())return currentService();
    if (before!==receiptChanges&&result?.id!==snapshot?.id) return currentService();
    if (result===null) {
      if (before===receiptChanges&&!launch&&!stopping&&!stopFailure&&snapshot!==null) {
        snapshot=null;++receiptChanges;onBusyChange();
      }
    } else {
      const next=decodeServiceSnapshot(result),attempt=launchIssue?.attempt,format=attempt?.acknowledgedFormat;
      if(next&&format&&activeSnapshot(snapshot)&&snapshot.id!==next.id&&!retired.has(next.id)&&
         confirmsLaunch(next,attempt)&&next.promptFormat?.format===format.format&&next.promptFormat.provenance===format.provenance&&
         (next.revision>0||next.phase==="starting")) {
        // A direct Status can see the exact acknowledged new service before
        // the ordered channel has delivered the previous owner's terminal.
        // The status read does not evict that still-presented owner.
        return currentService();
      }
      if(!takeSnapshot(next)) {
        setStatusError("The local runtime returned an unexpected service receipt.",true);
        return null;
      }
    }
    setStatusError();statusKnown=true;
    // An old or null receipt after a missing reply cannot prove that the
    // earlier launch ended: its owner may still be verifying files. This
    // explicit read only permits a fresh review, never clears the uncertainty.
    if(launchIssue&&launchIssue===issueAtRead&&!activeSnapshot(snapshot))launchIssue.reviewAgain=true;
    releasePreviousView();
    return currentService();
  }
  function ignoreWatchUpdate() {
    if(!statusReadFailure&&!launchIssue)setStatusError("An unexpected local service update was ignored.");
    paint();
  }
  function ensureWatch() {
    if (!context.enabled||nativeSupported===false) return Promise.resolve(null);
    if(watchRegistered)return Promise.resolve(currentService());
    if(watchPending)return watchPending;
    const expectedScope=scopeVersion,before=receiptChanges;
    const operation=Promise.resolve().then(()=>{
      const events=createChannel();
      events.onmessage=value=>{
        if(expectedScope!==scopeVersion||!context.enabled)return;
        if(takeRecovery(value)||needsRestart()||retired.has(value?.id))return;
        if(launch?.pending&&!launch.needsAck&&value?.id!==snapshot?.id) {
          if(value?.id===launch.previousId)return;
          if(!take(value,launch,true))ignoreWatchUpdate();
        } else if(value===null&&awaitsCleanup()) {
          applyStatus(null,receiptChanges);
        } else if(!take(value,null,true))ignoreWatchUpdate();
        else releasePreviousView();
      };
      return invoke("inference_service_watch",{events});
    }).then(result=>{
      if(expectedScope!==scopeVersion)return null;
      watchRegistered=true;
      return applyStatus(result,before);
    },error=>{
      if(expectedScope===scopeVersion)setStatusError(displayError(error,"Could not observe the owned service. Try refreshing."));
      return null;
    }).finally(()=>{
      if(watchPending===operation){watchPending=null;paint();notice();}
    });
    watchPending=operation;paint();
    return operation;
  }
  function refreshStatus() {
    if (!context.enabled) return Promise.resolve(null);
    if(!watchRegistered)return ensureWatch();
    if (statusRead) return statusRead;
    const expectedScope=scopeVersion,before=receiptChanges,issueAtRead=launchIssue;
    const operation=Promise.resolve().then(()=>invoke("inference_service_status")).then(result=>{
      return expectedScope===scopeVersion?applyStatus(result,before,issueAtRead):null;
    },error=>{
      if(expectedScope===scopeVersion&&before===receiptChanges&&!needsRestart())
        setStatusError(displayError(error,"The current service state could not be read."),true);
      return null;
    }).finally(()=>{
      if (statusRead===operation) {statusRead=null;paint();notice();}
    });
    statusRead=operation;paint();
    return operation;
  }
  function permitsRuntimeRetry() {
    // An exact model handoff binds its current runtime and model reads
    // together. Only an independent runtime recovery can bypass that read.
    return ownsServiceView()&&context.scope==="linux"&&context.enabled&&nativeSupported!==false&&
      !context.blocked&&!blocksHostActions()&&!review&&!runtimeCheck&&!presetLoad&&
      !lookupPending&&!modelIntent&&!modelSetupDraft&&!exactChoice&&!optimizationReturn;
  }
  function canRetryRuntimeAlone() {
    if(!modelsPending||inventoryPending||!permitsRuntimeRetry())return false;
    const state=inventory?.find(row=>row.backend==="rustyLlama")?.state;
    return Boolean(inventoryError)||state==="missing"||state==="unverified";
  }
  async function refreshInventory(retryVisit=null) {
    if (!context.enabled||inventoryPending||retryVisit&&!canRetryRuntimeAlone()) return;
    ++inventoryRead;
    const expectedScope=scopeVersion;
    if(!retryVisit)inventoryError="";
    const ownsRetry=()=>!retryVisit||(runtimeRetryVisit===retryVisit&&listeners?.signal===retryVisit&&
      !retryVisit.aborted&&permitsRuntimeRetry());
    const operation=Promise.resolve().then(()=>{
      if(retryVisit&&(expectedScope!==scopeVersion||!ownsRetry()))return discardedRuntimeRetry;
      return invoke("inference_service_inventory");
    }).then(payload=>{
      if (expectedScope!==scopeVersion||payload===discardedRuntimeRetry||!ownsRetry()) return;
      inventoryError="";
      const next=decodeServiceInventory(payload);
      if (!next) {inventory=null;inventoryError="The local runtime returned an unexpected inventory.";return;}
      inventory=next;
      if(typeof payload.nativeLocalSupported==="boolean"){
        nativeSupported=payload.nativeLocalSupported;
        if(!nativeSupported)retireModelHandoff();
      }
    },error=>{
      if (expectedScope===scopeVersion&&ownsRetry()) {inventory=null;inventoryError=displayError(error,"Runtime discovery could not finish.");}
    }).finally(()=>{
      if(inventoryPending!==operation)return;
      const focused=retryVisit&&listeners?.signal===retryVisit&&ownsServiceView()&&document.activeElement===nodes.refresh?nodes:null;
      inventoryPending=null;runtimeRetryVisit=null;
      if(retryVisit&&!ownsServiceView())return;
      paint();
      // A successful read can leave ordinary Refresh disabled by the model
      // page. Move from the owned retry only, not from another control/visit.
      if(focused&&focused===nodes&&focused.refresh.disabled&&listeners?.signal===retryVisit&&ownsServiceView()&&
          (document.activeElement===focused.refresh||document.activeElement===document.body)){
        const check=!focused.runtimeCheck.hidden&&focused.runtimeAction.getAttribute("aria-disabled")==="false";
        (check?focused.runtimeAction:focused.serviceTitle).focus({preventScroll:true});
      }
    });
    inventoryPending=operation;
    runtimeRetryVisit=retryVisit;
    paint();
    await operation;
  }
  function showRuntimeCancellation(check,message) {
    if(check!==runtimeCheck)return;
    if(check.kind==="preset-save"&&review?.presetSaving) review.presetMessage=message;
    else runtimeNote=message;
    paintSelection();
  }
  function cancelRuntime(check) {
    if(!check||check.settled)return;
    if(check.awaitingResult){
      // Closing a pending Save review moves the same exact check's feedback
      // to the inventory. It never retries a rejected cancellation.
      showRuntimeCancellation(check,runtimeCancelNoMatch);
      return;
    }
    check.cancelling=true;
    check.discard=true;
    showRuntimeCancellation(check,"Cancel requested. Waiting for the file check to finish.");
    if(!check.id||check.cancelSent)return;
    check.cancelSent=true;
    void Promise.resolve().then(()=>check.settled?null:invoke("inference_runtime_cancel",{id:check.id})).then(accepted=>{
      if(check!==runtimeCheck||accepted===true)return;
      if(accepted!==false)throw new Error("Unrecognized runtime cancellation reply");
      // No eligible active check matched the exact ID. Its original command
      // can still report success, failure, or cancellation; never retry it.
      check.awaitingResult=true;
      showRuntimeCancellation(check,runtimeCancelNoMatch);
    }).catch(()=>{
      if(check!==runtimeCheck)return;
      check.cancelling=false;check.cancelSent=false;
      showRuntimeCancellation(check,"The cancellation request could not be confirmed. Try Cancel again.");
    });
  }
  function abandonRuntime() {
    const previous=runtimeCheck;
    runtimeCheck=null;runtimeNote="";
    cancelRuntime(previous);
  }
  async function verifyRuntime() {
    if(!nodes||nodes.runtimeAction.getAttribute("aria-disabled")==="true")return;
    if(runtimeCheck) {cancelRuntime(runtimeCheck);return;}
    await readVerifiedRuntime("inventory-card");
  }
  async function readVerifiedRuntime(kind) {
    if(runtimeCheck)return {error:"A runtime file check is already in progress."};
    const check={kind,id:null,cancelling:false,cancelSent:false,discard:false,awaitingResult:false,settled:false};
    runtimeCheck=check;
    runtimeNote="Checking the exact installed files…";
    paintSelection();
    try {
      const events=createChannel();
      events.onmessage=value=>{
        if(check.settled||check.id||!serviceKey(value?.id))return;
        check.id=value.id;
        if(check.discard)cancelRuntime(check);
      };
      const raw=await invoke("inference_runtime_verify",{events});
      if(runtimeCheck!==check)return {};
      const [verified]=decodeServiceInventory({backends:[raw]})??[];
      // The result belongs to this Invoke. The independent channel only
      // supplies the exact ID for Cancel and may be delivered later.
      if(verified?.backend!=="rustyLlama"||verified.state!=="available"||
          verified.provenance?.verification!=="pinnedArtifact"||!verified.provenance.artifactSha256) {
        runtimeNote="The runtime did not return a verified file receipt.";
        return {error:runtimeNote};
      }
      if(check.discard){
        const matched="The files matched before cancellation took effect.";
        runtimeNote=matched+" No service was started.";
        return {error:kind==="preset-save"?matched+" No preset was saved.":
          kind==="preset-load"?matched+" No preset was loaded.":runtimeNote};
      }
      runtimeNote=verified.detail;
      return {verified};
    } catch(error) {
      if(runtimeCheck!==check)return {};
      runtimeNote=displayError(error,"Runtime file verification could not finish.");
      return {error:runtimeNote};
    } finally {
      check.settled=true;
      if(runtimeCheck===check){runtimeCheck=null;paintSelection();}
    }
  }
  function readPage(result,cursor) {
    const models=decodeModels(result?.items);
    if(!models||models.length>24||!models.every((item,index)=>item.id>(index===0?(cursor??""):models[index-1].id)))return null;
    const next=result.nextCursor;
    if(next!==null&&(!modelKey(next)||next!==models.at(-1)?.id||models.length!==24))return null;
    return {models,next};
  }
  function refreshModels(cursor=page.cursor,history=page.history,origin=null) {
    if (!context.enabled||nativeSupported===false||(!context.listModels&&!context.refreshModels)||modelsPending) return;
    if(origin&&!ownsServiceView())return;
    const expectedScope=scopeVersion;
    const pageLoader=context.listModels, arrayLoader=context.refreshModels;
    ++modelsRead;
    const operation=Promise.resolve().then(()=>pageLoader?pageLoader(cursor):arrayLoader()).then(result=>{
      if(scopeVersion!==expectedScope||result===undefined)return;
      const resultPage=pageLoader?readPage(result,cursor):{models:decodeModels(result),next:null};
      if(!resultPage?.models){modelsError="The local runtime returned an unexpected model inventory.";return;}
      modelsError="";
      if(!sameModels(context.models,resultPage.models))context.models=resultPage.models;
      page={cursor,next:resultPage.next,history};
      if(modelIntent&&!context.lookupModel)modelIntent.needsRefresh=false;
      modelsLoaded=true;
      notice();
    },error=>{
      if(scopeVersion===expectedScope)modelsError=displayError(error,"Model inventory could not be read.");
    }).finally(()=>{
      if(modelsPending!==operation)return;
      const visit=listeners?.signal;
      const owner=ownsServiceView()&&pagerFocus&&pagerFocus.visit===visit&&pagerFocus.origin===document.activeElement?
        pagerFocus.origin:null;
      pagerFocus=null;modelsPending=null;paintSelection();
      // Only this repaint can retire an owned focused pager. A body that
      // already had focus, a later visit, or a different control owns itself.
      if(owner&&scopeVersion===expectedScope&&listeners?.signal===visit&&ownsServiceView()&&
          (document.activeElement===owner||document.activeElement===document.body)){
        const next=[nodes.model,nodes.prevPage,nodes.nextPage,nodes.refresh,nodes.serviceTitle].find(control=>
          !control.disabled&&control.isConnected&&!control.closest("[hidden]"));
        next?.focus();
      }
    });
    pagerFocus=origin&&origin===document.activeElement?{origin,visit:listeners.signal}:null;
    modelsPending=operation;paintSelection();
    return operation;
  }
  function lookupSelection() {
    const intent=modelIntent, lookup=context.lookupModel;
    if(!intent||!lookup||!ownsServiceView()||!context.enabled||nativeSupported===false||intent.lookupStarted)return;
    intent.lookupStarted=true;
    const binding={scope:scopeVersion,visit:listeners.signal,inventoryRead,modelsRead};
    const current=()=>modelIntent===intent&&ownsLookup(binding);
    const operation=Promise.resolve().then(()=>current()?lookup(intent.handle):undefined).then(value=>{
      if(!current())return;
      const [record]=decodeModels([value])??[];
      if(record?.id===intent.handle){intent.record=record;intent.binding=binding;}
      else intent.unavailable=true;
    },()=>{
      if(current())intent.unavailable=true;
    }).finally(()=>{
      if(lookupPending===operation)lookupPending=null;
      if(current()){intent.needsRefresh=false;paintSelection();}
    });
    lookupPending=operation;
  }
  // Hint only: no service process starts from a model library selection.
  function selectModel(handle,setup=false,rawHint=null,optimizationHint=null) {
    if(!modelKey(handle)||!ownsServiceView())return false;
    const contextHint=rawHint===null?null:decodeContextHint(rawHint);
    if(rawHint!==null&&(!contextHint||contextHint.handle!==handle||context.scope!=="linux"||context.blocked))return false;
    clearContextHint();
    optimizationReturn=null;optimizationRefused=false;
    modelSetupDraft=null;
    retireExactChoice();
    closeReview(false);
    modelIntent={handle,scope:context.scope,targetLabel:context.targetLabel,setup,contextHint,optimizationHint,
      needsRefresh:!!(context.lookupModel||context.refreshModels)};
    handoffNote="Checking the Model library selection…";
    if(root&&context.enabled){
      if(context.lookupModel)lookupSelection();
      else if(modelIntent.needsRefresh)void refreshModels();
    }
    paintSelection();
    return true;
  }
  function refuseOptimizationSetup(){
    clearContextHint();optimizationReturn=null;optimizationRefused=true;
    modelIntent=null;modelSetupDraft=null;lookupPending=null;
    retireExactChoice();closeReview(false);
    pin=null;pickerCache=null;desiredModel="";requiresModelChoice=true;promptDraft=null;
    if(nodes)nodes.model.value="";
    handoffNote="The exact optimization model could not be rechecked for this target. Return to Model Library and verify it again. No settings were changed.";
  }
  function selectOptimizationModel(raw,retired){
    if(!ownsServiceView())return;
    const hint=decodeOptimizationHint(raw);
    if(!hint||retired!==false||context.scope!=="linux"||!context.enabled||context.blocked||
      nativeSupported===false||!context.lookupModel||blocksHostActions()){
      refuseOptimizationSetup();paintSelection();return;
    }
    selectModel(hint.handle,false,null,hint);
  }
  function resumeSetupModel() {
    // A settled recheck that hit a read error can be retried with fresh
    // metadata. A current exact lookup is not duplicated.
    if(!ownsServiceView()||lookupPending)return;
    const draft=modelSetupDraft??(modelIntent?.setup?modelIntent:null);
    if(!draft)return;
    clearSetupDraft();
    if(canKeepSetupDraft(context)&&draft.scope===context.scope&&draft.targetLabel===context.targetLabel)
      selectModel(draft.handle,true);
  }
  function applyModelIntent(chosen) {
    if(!modelIntent||!ownsServiceView())return false;
    if(needsRestart()||awaitsCleanup()){retireModelHandoff();return false;}
    if(context.blocked||blocksHostActions()||runtimeCheck||presetLoad||review){
      if(modelIntent.optimizationHint){refuseOptimizationSetup();return true;}
      clearContextHint();
    }
    if(inventoryPending||modelsPending||modelIntent.waitingForRecheck)return false;
    if(!context.enabled||nativeSupported===false) {
      if(!context.scope)return false;
      modelIntent=null;
      handoffNote="Local service control is unavailable for this Model library selection on the current target.";
      return false;
    }
    if(modelIntent.needsRefresh)return false;
    const {handle,record,unavailable,binding,contextHint,optimizationHint}=modelIntent;
    if(inventory===null||(!modelsLoaded&&!modelsError)){
      if(optimizationHint&&(inventoryError||modelsError)){refuseOptimizationSetup();return true;}
      if(contextHint&&inventoryError)clearContextHint();
      if(modelIntent.setup&&(modelsError||inventoryError))
        handoffNote="Could not recheck your setup choice. Select Refresh inventory to try again.";
      return false;
    }
    // A failed collection has no selectable rows. A direct lookup for this
    // visit's deliberate library choice is separate, exact metadata.
    if(contextHint&&(unavailable||!matchesContextModel(contextHint,record)||!binding||!ownsLookup(binding))){
      modelIntent=null;pin=null;pickerCache=null;desiredModel="";requiresModelChoice=true;promptDraft=null;
      handoffNote="The exact planned model could not be rechecked. Return to Model Library; no context was changed.";
      return true;
    }
    if(optimizationHint&&(unavailable||!matchesOptimizationModel(optimizationHint,record)||!binding||!ownsLookup(binding))){
      refuseOptimizationSetup();return true;
    }
    const collectionFailed=Boolean(modelsError);
    const exact=context.scope==="linux"&&nativeSupported===true&&record?.id===handle&&
      record.variantId==="variant-"+handle.slice(5)&&binding&&ownsLookup(binding);
    if(collectionFailed&&!exact){
      modelIntent=null;pin=null;pickerCache=null;desiredModel="";requiresModelChoice=true;promptDraft=null;
      handoffNote="Could not confirm that exact Model library choice. Recheck it in Model Library before reviewing a launch.";
      return true;
    }
    const rusty=inventory.find(row=>row.backend==="rustyLlama");
    if(!unavailable&&record?.id===handle&&canKeepSetupDraft(context)&&
        (rusty?.state==="missing"||rusty?.state==="unverified")){
      if(optimizationHint){
        refuseOptimizationSetup();
        handoffNote="This model needs the pinned Rusty Llama runtime before optimization. Review runtime setup, then verify this model again in Model Library.";
        return true;
      }
      pin=null;pickerCache=null;desiredModel="";requiresModelChoice=true;promptDraft=null;
      if(rusty.state==="missing"){
        // Only authoritative absence permits keeping the exact form hint
        // across Components. No verification receipt is retained.
        modelSetupDraft={handle,scope:context.scope,targetLabel:context.targetLabel};
        modelIntent=null;
        handoffNote="Rusty Llama is not installed on this target. Your model choice is kept while you visit Components. After installing the pinned runtime, return here or select Refresh inventory.";
      }else{
        // Busy/unverified is not absence. Retain only a same-view retry hint;
        // a fresh explicit Refresh must read both inventory and model metadata.
        modelIntent={handle,scope:context.scope,targetLabel:context.targetLabel,setup:true,lookupStarted:true,waitingForRecheck:true};
        handoffNote="Rusty Llama is not ready to review. Your model choice is kept in this view. Select Refresh inventory to check again.";
      }
      if(contextHint)handoffNote+=" The context choice was not retained; recheck the model after setup.";
      return true;
    }
    if(inventory.some(canReviewRuntime)&&!chosen){
      handoffNote="Choose the managed runtime to use the Model library selection.";
      return false;
    }
    const selected=unavailable?null:compatibleModels(record?[record]:context.models,chosen).find(item=>item.id===handle);
    modelIntent=null;
    if(collectionFailed&&selected)exactChoice={model:selected,models:[selected],binding,inventory};
    pin=!collectionFailed&&selected&&record?record:null;
    desiredModel=selected?.id??"";
    requiresModelChoice=!selected;
    if (!selected) promptDraft=null;
    handoffNote=selected?"Selected from Model library: "+selected.label+" · "+selected.variant+".":
      "That Model library selection is not available for the current runtime or target. Choose another model to continue.";
    if(optimizationHint&&selected&&matchesOptimizationModel(optimizationHint,selected)){
      optimizationReturn={hint:optimizationHint,attempt:null,readyId:null,requestedStop:null};
      handoffNote="Selected exact optimization model: "+selected.label+" · "+selected.variant+
        " · Revision "+selected.revision.slice(0,12)+". Choose explicit context size and CPU threads in Advanced service settings. Review and confirm the launch, wait for Ready, then Stop here to return to Benchmark & Tune.";
    }
    if(contextHint){
      if(canAdoptContext(contextHint,selected,chosen))contextOffer={hint:contextHint,binding,inventory};
      else handoffNote+=" The context choice is unavailable on this runtime. No settings were changed.";
    }
    return true;
  }
  function subscribeService(listener) {
    subscribers.add(listener);
    return ()=>subscribers.delete(listener);
  }
  function backend() {return inventory?.find(item=>item.backend===nodes?.backend.value&&canReviewRuntime(item))??null;}
  function model(chosen) {
    return compatibleModels(modelChoices(),chosen).find(item=>item.id===nodes?.model.value)??null;
  }
  function canChooseCpu(chosen) {
    return context.scope==="linux"&&chosen?.backend==="rustyLlama"&&
      chosen.options.some(option=>option.key==="gpuLayers"&&option.min===0);
  }
  function logPaint() {
    if (!nodes?.logs.open||snapshot?.purpose!=="interactive"||logReceipt===snapshot) return;
    logReceipt=snapshot;
    nodes.logTail.textContent=snapshot?.logs.map(log=>"["+log.stream+"] "+log.text).join("\n")||"No output has been reported.";
    nodes.logNote.textContent=snapshot?.logsTruncated?"Earlier output or long lines were omitted from this bounded tail.":"Recent process output only.";
  }
  function optionsPaint(chosen) {
    const nextKey=JSON.stringify([chosen?.backend,chosen?.options]);
    if (nextKey===settingsKey) return;
    settingsKey=nextKey;
    if(nodes.cpuInvalidOption){
      nodes.cpuInvalidOption=null;
      nodes.error.textContent="";
    }
    nodes.settings.hidden=!chosen?.options.length;
    if (nodes.settings.hidden) nodes.settings.open=false;
    nodes.options.innerHTML=(chosen?.options??[]).map(option=>{
      const id="inference-tune-"+option.key;
      const placeholder=option.defaultValue===null?"":' placeholder="'+option.defaultValue+'"';
      return '<div class="inference-service-field"><label for="'+id+'">'+esc(option.label)+'</label>'+
        '<input id="'+id+'" type="number" step="1" min="'+option.min+'" max="'+option.max+'"'+placeholder+' data-inference-option="'+option.key+'" aria-describedby="'+id+'-help">'+
        '<p class="quiet" id="'+id+'-help">'+esc(settingsHelp[option.key])+' Range '+option.min+'–'+option.max+
        (option.defaultValue===null?".":"; default "+option.defaultValue+".")+'</p></div>';
    }).join("");
    for (const control of nodes.options.querySelectorAll("[data-inference-option]")) {
      control.value=safeDraft.get(chosen.backend+":"+control.dataset.inferenceOption)??"";
    }
  }
  function clearContextHint() {
    contextOffer=null;
    if(modelIntent?.contextHint)modelIntent.contextHint=null;
  }
  function usableContextOffer(chosen,locked) {
    const offer=contextOffer;
    return offer&&ownsServiceView()&&context.scope==="linux"&&context.enabled&&!locked&&!review&&
      !inventoryPending&&!modelsPending&&!lookupPending&&!modelIntent&&offer.inventory===inventory&&
      ownsLookup(offer.binding)&&canAdoptContext(offer.hint,model(chosen),chosen)?offer:null;
  }
  function paintContextOffer(chosen,locked) {
    const offer=usableContextOffer(chosen,locked);
    if(!offer)contextOffer=null;
    const focused=!offer&&document.activeElement===nodes.contextAdopt&&ownsServiceView();
    nodes.contextOffer.hidden=!offer;
    if(!offer){if(focused)nodes.serviceTitle.focus({preventScroll:true});return;}
    const current=nodes.options.querySelector('[data-inference-option="contextSize"]')?.value??"";
    setText(nodes.contextOfferCopy,"From the verified GGUF planning: "+offer.hint.contextTokens+" requested tokens. "+
      "This is an illustrative choice, not measured fit or per-slot capacity. Current draft: "+(current||"runtime default")+
      ". "+(chosen.state==="detected"?"Runtime files have not been checked here. ":"")+
      "Ordinary launch review checks the exact model and runtime again.");
  }
  function adoptContext() {
    const chosen=backend(),locked=blocksHostActions()||context.blocked||!!runtimeCheck||!!presetLoad;
    const offer=usableContextOffer(chosen,locked);
    if(!offer||nodes.contextOffer.hidden)return;
    const field=nodes.options.querySelector('[data-inference-option="contextSize"]');
    if(!field||field.disabled)return;
    field.value=String(offer.hint.contextTokens);
    safeDraft.set(chosen.backend+":contextSize",field.value);
    clearContextHint();
    handoffNote="Requested context set to "+field.value+" tokens. No service was started. Review the ordinary launch when ready.";
    nodes.settings.open=true;field.focus();paintSelection();
  }
  function paintPresets() {
    if(!nodes)return;
    nodes.presets.hidden=!presetsAvailable();
    if(nodes.presets.hidden)return;
    if(presetData.records!==presetList){
      presetList=presetData.records;
      selectOptions(nodes.presetChoice,presetList,item=>item.name,item=>item.name,"Choose a preset",presetChoice,false);
      presetChoice=nodes.presetChoice.value;
    }
    setText(nodes.presetCapacity,presetData.error||presetList.length+" of "+presetCapacity+" presets saved on this device.");
    const unseen=!!presetData.error||!presetList.length;
    nodes.presetChoice.disabled=unseen||!!presetLoad||!!presetDelete;
    nodes.presetLoad.disabled=presetLoad?presetLoad.cancelled:unseen||!presetChoice||!!presetDelete||!!review||!!runtimeCheck||
      !!inventoryPending||!presetModelPageReady()||!!lookupPending||blocksHostActions()||context.blocked;
    const hideInventoryNotice=!modelsError||!!modelsPending;
    if(nodes.presetInventoryNotice.hidden!==hideInventoryNotice)nodes.presetInventoryNotice.hidden=hideInventoryNotice;
    setText(nodes.presetLoad,presetLoad?(presetLoad.cancelled?"Cancel requested…":"Cancel preset load"):"Load preset");
    nodes.presetDelete.disabled=unseen||!presetChoice||!!presetLoad||!!presetDelete;
    nodes.presetDeleteReview.hidden=!presetDelete;
    if(presetDelete)setText(nodes.presetDeleteCopy,"Delete “"+presetDelete.name+"” from this device? The model and runtime stay installed.");
    setText(nodes.presetMessage,presetLoad&&!presetLoad.cancelled?"Checking the exact saved runtime, model and settings…":presetMessage);
  }

  const presetStorageNeedsRecheck=()=>!!presetData.error||presetData.records.length>=presetCapacity;
  // Exact recovered models and one-shot CPU overrides authorize only a launch.
  // An ordinary review can still explicitly save a GPU layer count of zero.
  const presetReviewEligible=()=>presetsAvailable()&&!!review?.evidence&&!review.exact&&!review.cpuOnly&&
    review.presetBackend?.backend==="rustyLlama"&&!!review.selected.variantId;
  function paintPresetSave() {
    if(!nodes)return;
    nodes.presetSave.hidden=!presetReviewEligible();
    if(nodes.presetSave.hidden)return;
    const saving=review.presetSaving;
    nodes.presetName.disabled=!!saving;
    if(presetStorageNeedsRecheck())review.presetStorageRecheck=true;
    nodes.presetStorageRecheck.hidden=!review.presetStorageRecheck;
    nodes.presetStorageRecheck.setAttribute("aria-disabled",String(!!runtimeCheck||!!saving));
    const saveLocked=saving?runtimeCheck?.cancelling===true:!!runtimeCheck||presetStorageNeedsRecheck();
    nodes.presetSaveButton.setAttribute("aria-disabled",String(saveLocked));
    setText(nodes.presetSaveButton,saving?(runtimeCheck?.awaitingResult?"Waiting for result…":
      runtimeCheck?.cancelling?"Cancel requested…":"Cancel preset file check"):"Save preset");
    setText(nodes.presetSaveStatus,review.presetMessage||
      presetData.error||presetData.records.length+" of "+presetCapacity+" presets saved. "+
      (presetData.records.length>=presetCapacity?"Remove a preset before saving another.":"Use 1–40 letters, numbers, spaces, periods, underscores or hyphens."));
  }

  function recheckPresetStorage() {
    // Keep recovery on its own control, even after success. Repeated input
    // on it cannot accidentally start a file check or save the name.
    if(!presetReviewEligible()||!nodes||nodes.presetSave.hidden||!review.presetStorageRecheck||
        runtimeCheck||review.presetSaving)return;
    presetData=presetStorage.read();
    review.presetMessage=presetData.error||(presetStorageNeedsRecheck()?
      "Preset storage is still full. Remove a preset, then recheck.":
      "Preset storage is available. Choose Save preset to continue.");
    paintPresetSave();
  }

  async function savePreset() {
    if(!ownsServiceView()||!presetReviewEligible()||nodes.presetSave.hidden||nodes.presetSaveButton.getAttribute("aria-disabled")==="true")return;
    const pending=review;
    if(pending.presetSaving){
      if(runtimeCheck?.kind==="preset-save")cancelRuntime(runtimeCheck);
      return;
    }
    if(context.blocked||blocksHostActions()){
      pending.presetMessage="Finish the active managed operation before saving a preset. Nothing was saved.";
      paintPresetSave();
      return;
    }
    const name=nodes.presetName.value.trim();
    if(!presetNameValid(name)){
      pending.presetMessage="Enter a name that starts with a letter or number.";
      paintPresetSave();
      nodes.presetName.focus();
      return;
    }
    const {saved,error:ineligible}=presetStorage.checkSave(name);
    presetData=saved;
    if(ineligible){
      pending.presetMessage=ineligible;
      paintPresetSave();
      return;
    }
    pending.presetSaving=true;
    pending.presetMessage="Checking the exact runtime files before saving…";
    reviewReadiness();
    try {
      const {verified,error}=await readVerifiedRuntime("preset-save");
      if(review!==pending||!nodes)return;
      if(!ownsServiceView()){
        // The file check can settle before hashchange closes the review.
        // Retire the pending message without writing from that old view.
        pending.presetMessage="";
        return;
      }
      if(!verified){pending.presetMessage=error||"The runtime was not verified. No preset was saved.";return;}
      if(context.blocked||blocksHostActions()){
        pending.presetMessage="Another operation became active. No preset was saved.";
        return;
      }
      // Preserve only the ordinary review's explicitly requested settings.
      const entry=makePreset(name,verified,pending.selected,pending.request.settings);
      const checked=entry&&restoredPreset(entry,context.scope,[verified],pending.selected);
      if(!checked||checked.error){
        pending.presetMessage=checked?.error||"These choices do not identify a valid local launch preset.";
        return;
      }
      const writeError=presetStorage.save(entry);
      presetData=presetStorage.read();
      if(!writeError){
        presetChoice=name;
        presetMessage="Saved “"+name+"” on this device. Nothing was started.";
        nodes.presetName.value="";
      }
      pending.presetMessage=writeError||presetMessage;
    } finally {
      if(review===pending&&nodes){
        pending.presetSaving=false;
        reviewReadiness();
        paintPresetSave();
        paintPresets();
      }
    }
  }

  function confirmPresetDeletion() {
    if(!presetDelete||!presetsAvailable())return;
    const deleting=presetDelete;
    presetDelete=null;
    const error=presetStorage.remove(deleting);
    presetData=presetStorage.read();
    if(!error)presetChoice="";
    presetMessage=error||"Deleted “"+deleting.name+"”. The model and runtime were not changed.";
    paintPresets();
    (nodes.presetChoice.disabled?nodes.presets.querySelector("summary"):nodes.presetChoice).focus();
  }

  async function loadPreset() {
    if(!ownsServiceView()||nodes.presetLoad.disabled||!presetsAvailable())return;
    if(presetLoad){
      presetLoad.cancelled=true;
      presetMessage="Preset load canceled. No settings were changed.";
      if(runtimeCheck?.kind==="preset-load")cancelRuntime(runtimeCheck);
      paintPresets();
      return;
    }
    // An error in the ordinary page suppresses ordinary form choices. Do
    // not hash a runtime or stage a hidden draft for some future refresh.
    if(!presetModelPageReady())return;
    presetData=presetStorage.read();
    const preset=presetData.records.find(item=>item.name===presetChoice);
    if(!preset){
      presetMessage=presetData.error||"That preset is no longer saved.";
      paintPresets();
      return;
    }
    const attempt={scope:scopeVersion,nodes,modelRead:modelsRead};
    presetLoad=attempt;
    paintSelection();
    // The URL can leave Services before the queued route handler unmounts
    // it. A completed read may not apply a draft to that departing visit.
    const valid=()=>ownsServiceView()&&presetLoad===attempt&&!attempt.cancelled&&nodes===attempt.nodes&&
      scopeVersion===attempt.scope&&presetsAvailable();
    const sameModelPage=()=>attempt.modelRead===modelsRead&&presetModelPageReady();
    const changedPage="The model inventory changed during the check. No settings were loaded. Choose Load preset again when the inventory is available.";
    try {
      const {verified,error}=await readVerifiedRuntime("preset-load");
      if(!valid())return;
      if(!sameModelPage()){presetMessage=changedPage;return;}
      if(!verified){
        presetMessage=error||"The runtime was not verified. The preset was not loaded.";
        return;
      }
      if(context.blocked||blocksHostActions()){
        presetMessage="Another operation became active. The preset was not loaded.";
        return;
      }
      const runtimeError=presetRuntimeError(preset,context.scope,verified);
      if(runtimeError){presetMessage=runtimeError;return;}
      const receipt=await invoke("inference_preset_model_lookup",{request:preset.model}).catch(()=>null);
      if(!valid())return;
      if(!sameModelPage()){presetMessage=changedPage;return;}
      if(context.blocked||blocksHostActions()){
        presetMessage="Another operation became active. The preset was not loaded.";
        return;
      }
      const [model]=decodeModels([receipt])??[];
      const modelError=presetModelError(preset,model);
      if(modelError){presetMessage=modelError;return;}
      if(!inventory?.some(row=>row.backend===verified.backend&&canReviewRuntime(row))){
        presetMessage="The managed runtime is no longer listed on this target. The preset was not loaded.";
        return;
      }
      // Fresh numeric capabilities may differ from the passive inventory.
      // Never promote a discovered row or cache a verification receipt.
      inventory=inventory.map(row=>row.backend===verified.backend?{...row,options:verified.options}:row);
      retireExactChoice();
      optimizationReturn=null;optimizationRefused=false;
      desiredBackend=verified.backend;
      desiredModel=model.id;
      pin=model;
      modelIntent=null;modelSetupDraft=null;
      handoffNote="";
      requiresModelChoice=false;
      for(const key of Object.keys(settingsHelp))safeDraft.delete(verified.backend+":"+key);
      for(const [key,value] of Object.entries(preset.settings))safeDraft.set(verified.backend+":"+key,String(value));
      selectionKey="";settingsKey="";paintedModels=null;
      promptDraft=null;
      presetMessage="Loaded “"+preset.name+"” into the form. Choose a prompt format and review before starting.";
    } catch(error) {
      if(valid())presetMessage=displayError(error,"Could not check this preset. No settings were loaded.");
    } finally {
      if(presetLoad===attempt){
        presetLoad=null;
        if(ownsServiceView()){
          paintSelection();
          if(nodes===attempt.nodes&&document.activeElement===document.body&&!nodes.presetLoad.disabled) nodes.presetLoad.focus();
        }
      }
    }
  }

  function paintPagerControl(control,unavailable) {
    const pending=!!modelsPending,pendingOrigin=pending&&pagerFocus?.origin===control;
    // The initiating keyboard target stays focusable, not actionable,
    // even if an owned status update temporarily locks the same form.
    control.disabled=!pendingOrigin&&(unavailable||pending);
    const current=control.getAttribute("aria-disabled");
    if(pendingOrigin&&current!=="true")control.setAttribute("aria-disabled","true");
    else if(!pendingOrigin&&current!==null)control.removeAttribute("aria-disabled");
  }
  function paintSelection() {
    if (!nodes) return;
    const enabled=context.enabled&&nativeSupported!==false, locked=blocksHostActions()||!enabled||context.blocked||!!runtimeCheck||!!presetLoad;
    nodes.target.textContent=context.targetLabel||"No execution target selected";
    nodes.targetState.textContent=enabled?"Services use only this selected target.":
      context.unavailableReason||(nativeSupported===false?"This native package does not have a qualified managed inference runner.":"Local service control is not available on this target.");
    nodes.targetState.dataset.available=String(enabled);
    setText(nodes.launchTitle,enabled?"Start a local service":"Your model library");
    nodes.launchIntro.hidden=!enabled;
    nodes.runtimeComponents.hidden=!enabled;
    const retrying=runtimeRetryVisit!==null&&runtimeRetryVisit===listeners?.signal&&ownsServiceView();
    const retry=retrying||canRetryRuntimeAlone();
    nodes.inventoryStatus.textContent=!enabled||needsRestart()||awaitsCleanup()?"":
      context.blocked?"Finish the active managed workstation operation before starting a service.":
      retrying?"Looking for managed runtime files…":
      inventoryError|| (inventoryPending?"Looking for managed runtime files…":inventory===null?"Runtime inventory is not loaded.":
        inventory.some(canReviewRuntime)?"Choose a runtime to see compatible owned models.":"No verified runtimes were found on this target.");
    nodes.form.hidden=!enabled;
    nodes.backendPanel.hidden=!context.enabled;
    nodes.refresh.disabled=!retry&&(!enabled||!!inventoryPending||!!modelsPending||!!lookupPending||!!runtimeCheck||!!presetLoad);
    setText(nodes.refresh,retry?"Retry runtime discovery":"Refresh inventory");
    const refreshState=nodes.refresh.getAttribute("aria-disabled");
    if(retrying&&refreshState!=="true")nodes.refresh.setAttribute("aria-disabled","true");
    else if(!retrying&&refreshState!==null)nodes.refresh.removeAttribute("aria-disabled");
    const backends=inventory?.filter(canReviewRuntime)??[];
    nodes.runtimeCheck.hidden=!enabled||!backends.some(item=>item.backend==="rustyLlama");
    nodes.runtimeAction.setAttribute("aria-disabled",String(runtimeCheck?runtimeCheck.cancelling:locked||!!inventoryPending));
    setText(nodes.runtimeAction,runtimeCheck?(runtimeCheck.awaitingResult?"Waiting for result…":
      runtimeCheck.cancelling?"Cancel requested…":"Cancel runtime check"):"Verify runtime files");
    setText(nodes.runtimeStatus,runtimeNote);
    const nextSelection=JSON.stringify(backends.map(item=>item.backend));
    if (nextSelection!==selectionKey) {
      selectionKey=nextSelection;
      selectOptions(nodes.backend,backends,item=>item.backend,
        item=>item.backend==="rustyLlama"?"Rusty Llama":backendLabels[item.backend],"Select",desiredBackend);
    }
    desiredBackend=nodes.backend.value;
    const chosen=backend(), applied=applyModelIntent(chosen), compatible=compatibleModels(modelChoices(),chosen);
    const exact=currentExactChoice();
    setText(nodes.backendHelp,chosen?.state==="detected"?"Managed files found. Desktop checks them before launch.":
      chosen?"Selected verified build: "+backendLabels[chosen.backend]+".":"Choose a managed runtime on the selected target.");
    if (compatible!==paintedModels) {
      paintedModels=compatible;
      selectOptions(nodes.model,compatible,item=>item.id,modelUI,"Choose a model",desiredModel,!modelIntent&&!requiresModelChoice);
    }
    if (applied) nodes.model.value=desiredModel;
    else if (nodes.model.value) desiredModel=nodes.model.value;
    // A file check can temporarily leave no selectable runtime/model. Keep the
    // deliberate choice dormant; only the exact restored form can display it.
    const modelId=nodes.model.value;
    if (promptDraft&&chosen&&modelId&&(promptDraft.backend!==chosen.backend||promptDraft.modelId!==modelId)) promptDraft=null;
    const promptValue=chosen&&modelId?(promptDraft?.format??""):"";
    if (nodes.promptFormat.value!==promptValue) {
      nodes.promptFormat.value=promptValue;
      if (promptValue) nodes.promptFormatDetails.open=true;
    }
    nodes.promptFormat.disabled=locked||!modelId;
    setText(nodes.handoffNote,handoffNote);
    nodes.backend.disabled=locked||!backends.length;
    nodes.model.disabled=locked||!!modelsPending||!!lookupPending||!compatible.length;
    nodes.pages.hidden=!context.listModels||!!modelsError||(!page.history.length&&!page.next);
    const pagerLocked=locked||!!lookupPending||!!modelsError;
    paintPagerControl(nodes.prevPage,pagerLocked||!page.history.length);
    paintPagerControl(nodes.nextPage,pagerLocked||!page.next);
    if(!nodes.pages.hidden)setText(nodes.pageSummary,"Page "+(page.history.length+1)+" · "+context.models.length+" listed model receipts");
    nodes.modelHelp.textContent=modelsPending||lookupPending?"Reading owned model metadata…":modelsError?
      modelsError+(exact?" Only this selected model’s saved metadata was read. Desktop checks the files at launch.":""):!chosen?"Select a managed runtime first.":
      !modelsLoaded?"No owned model inventory has been read yet.":
      context.models.length===0?(page.history.length?"No model receipts are listed on this page. Return to the previous page or refresh the inventory.":
        "No owned local models are visible on this target. Use the model library before starting."):
      compatible.length===0?"No approved local model matches this runtime. Check the model library for compatible formats.":
      "Only owned local models approved for this runtime are listed.";
    if(modelsError&&!nodes.form.hidden){
      if(nodes.refresh.getAttribute("aria-describedby")!=="inference-model-help")
        nodes.refresh.setAttribute("aria-describedby","inference-model-help");
    }else if(nodes.refresh.hasAttribute("aria-describedby"))nodes.refresh.removeAttribute("aria-describedby");
    optionsPaint(chosen);
    for (const control of nodes.options.querySelectorAll("[data-inference-option]")) control.disabled=locked;
    paintContextOffer(chosen,locked);
    nodes.review.disabled=locked||!!inventoryPending||!watchRegistered||!statusKnown||!!statusError||launchNeedsRecheck()||
      !!modelsPending||!chosen||!nodes.model.value||!!modelIntent||(!!modelsError&&exact?.model.id!==nodes.model.value);
    const canCpu=canChooseCpu(chosen);
    nodes.cpuReview.hidden=!canCpu;
    nodes.cpuReview.disabled=!canCpu||nodes.review.disabled;
    paintPresets();
    paintPresetSave();
    paintOptimizationReturn();
    if (inventory!==rowsKey) {
      rowsKey=inventory;
      nodes.backendList.innerHTML=(inventory??[]).map(row=>'<li><div><strong>'+esc(backendLabels[row.backend])+
        '</strong><span class="inference-runtime-state" data-state="'+row.state+'">'+esc(backendStates[row.state])+'</span></div><p>'+
        esc(row.detail)+'</p>'+(row.provenance?'<p class="quiet">Source: '+esc(row.provenance.verification==="pinnedArtifact"?
          "verified release artifact":"verified managed environment")+' · '+esc(row.provenance.version)+
          (row.provenance.revision?' · '+esc(row.provenance.revision):"")+'</p>':"")+'</li>').join("");
    }
  }
  // The shortcut remains a draft only. The existing ordered service status
  // owns Ready and stopped states; a Stop acknowledgement cannot unlock it.
  function optimizationReturnHint(){
    const recovery=optimizationReturn;
    if(!recovery||!reviewStoppedOptimization||!ownsServiceView()||context.scope!=="linux"||
      !context.enabled||context.blocked||nativeSupported!==true||needsRestart()||awaitsCleanup()||
      !statusKnown||statusError||statusRead||watchPending||launchIssue||stopFailure||review||
      inventoryPending||modelsPending||lookupPending||modelIntent||runtimeCheck||presetLoad||
      !matchesOptimizationModel(recovery.hint,model(backend())))return null;
    if(recovery.attempt&&snapshot?.phase==="ready"&&confirmsLaunch(snapshot,recovery.attempt))
      recovery.readyId=snapshot.id;
    return snapshot?.purpose==="interactive"&&snapshot.backend==="rustyLlama"&&
      snapshot.modelId===recovery.hint.handle&&snapshot.id===recovery.readyId&&snapshot.id===recovery.requestedStop&&
      snapshot.phase==="stopped"&&!blocksHostActions()?recovery.hint:null;
  }
  function paintOptimizationReturn(){
    if(!nodes)return;
    const button=nodes.optimizationReturn,show=Boolean(optimizationReturnHint());
    if(!show&&!button.hidden&&document.activeElement===button)nodes.serviceTitle.focus({preventScroll:true});
    button.hidden=!show;
  }
  function paintStatus() {
    if (!nodes) return;
    const restart=needsRestart(),cleanup=awaitsCleanup(),tuning=!restart&&!cleanup&&activeBenchmark(snapshot);
    if(tuning!==observedBenchmarkActive){
      observedBenchmarkActive=tuning;
      setText(nodes.benchmarkAnnouncement,restart?"":tuning?"A benchmark worker is active. It does not accept Playground prompts.":
        "The benchmark worker is no longer active.");
    }
    const interactive=snapshot?.purpose==="interactive"?snapshot:null;
    const serveManaged=interactive?.phase!=="stopped"&&interactive?.phase!=="failed"&&localServe.blocksWorker(interactive?.id);
    const phase=interactive?.phase??"",waitingForStop=stopping!==null&&phase!=="stopping";
    const unobservedLaunch=launchIssue&&!activeSnapshot(interactive),handoff=awaitsAcknowledgedLaunch();
    setText(nodes.serviceTitle,restart?"Restart required":cleanup?"Confirming earlier inference cleanup":tuning?"Benchmark worker active":
      serveManaged?"Worker reserved for local serving":
      stopFailure?"Stop not confirmed":waitingForStop?"Stop requested":statusReadFailure?"Service status unavailable":
      handoff?"Waiting for the new service":unobservedLaunch?"Launch not confirmed":interactive?phaseLabels[phase]:launch?.pending?"Launch requested":
      statusRead||watchPending?"Checking service status…":statusError?"Service status unavailable":"No service running");
    const displayPhase=stopFailure||waitingForStop?"stopping":statusReadFailure||handoff||unobservedLaunch?"":phase;
    if (nodes.serviceTitle.dataset.phase!==displayPhase) nodes.serviceTitle.dataset.phase=displayPhase;
    setText(nodes.serviceStatus,restart?(phase==="failed"?interactive.detail:""):cleanup?"":
      tuning?"A separate tuning run owns this runtime. It does not accept Playground prompts.":
      serveManaged?"Check the Serve panel for the exact session and how to stop it.":
      stopFailure?"Request Stop again or wait for the native supervisor to confirm the result.":
      waitingForStop?"Stop requested. Waiting for the native supervisor to confirm the result.":
      statusReadFailure?"Refresh service status or wait for the local runtime to confirm it.":
      handoff?"Wait for the native supervisor to report the new service’s state.":
      unobservedLaunch?(launchIssue.reviewAgain?
        "No new service was confirmed. You can review again; Desktop checks for earlier work before starting.":
        "Refresh service status before reviewing another launch."):
      interactive?(interactive.detail||phaseCopy[phase]):launch?.pending?
        "Waiting for the local runtime to confirm the process.":"Only a ready service can be used from the Playground.");
    if(restart||cleanup)setText(nodes.serviceRecovery,restart?inferenceRestartInstruction:inferenceCleanupInstruction);
    nodes.serviceRecovery.hidden=!restart&&!cleanup;
    setText(nodes.serviceError,restart?"":statusError||launchIssue?.message||stopFailure?.message||"");
    nodes.identity.hidden=!interactive;
    if (interactive) {
      setText(nodes.serviceRuntime,backendLabels[interactive.backend]);
      setText(nodes.serviceFormat,promptFormatLabel(interactive.promptFormat));
      setText(nodes.serviceModel,currentService().modelLabel);
    }
    const hadStopFocus=document.activeElement===nodes.stop;
    nodes.stop.hidden=restart||cleanup||handoff||serveManaged||!activeSnapshot(interactive);
    nodes.stop.setAttribute("aria-disabled",String(stopping!==null||phase==="stopping"));
    setText(nodes.stop,stopping?"Stop requested…":"Stop service");
    if (hadStopFocus&&nodes.stop.hidden) nodes.serviceTitle.focus();
    nodes.statusRefresh.hidden=!context.enabled||(!snapshot&&!statusError&&!launchIssue&&!cleanup);
    nodes.statusRefresh.disabled=!!statusRead||!!watchPending;
    nodes.play.hidden=restart||cleanup||handoff||serveManaged||phase!=="ready"||stopping||!!stopFailure||!!statusError;
    nodes.logs.hidden=!interactive;
    logPaint();
    localServe.update(serviceView(true),context.enabled&&context.scope==="linux"&&nativeSupported===true);
    paintOptimizationReturn();
  }
  function paint() {paintSelection();paintStatus();}
  async function reviewLaunch(cpuOnly=false) {
    if (!ownsServiceView()||nodes.review.disabled||blocksHostActions()||review) return;
    const chosen=backend(), selected=chosen&&model(chosen);
    if(cpuOnly&&(nodes.cpuReview.disabled||!canChooseCpu(chosen)))return;
    const exact=currentExactChoice();
    if (!selected||(modelsError&&exact?.model!==selected)) return;
    const promptFormat=requestedPromptFormat(nodes.promptFormat.value);
    if(!promptFormat)return;
    const settings={}, facts=[
      ["Execution target",context.targetLabel],["Runtime",backendLabels[chosen.backend]],["Model",selected.label],
      ["Variant",selected.variant],["Prompt format",reviewPromptFormat(promptFormat)]
    ];
    const formOptions=nodes.options.querySelectorAll("[data-inference-option]");
    for (const [index,option] of chosen.options.entries()) {
      const input=formOptions[index];
      if(!input)return;
      // One deliberate review override. Never write the draft, preference,
      // preset or other settings; Cancel leaves the ordinary launch intact.
      if(cpuOnly&&option.key==="gpuLayers"){settings.gpuLayers=0;continue;}
      const value=input.value===""?undefined:Number(input.value);
      const {badInput,valid}=input.validity;
      if (badInput||(cpuOnly&&!valid)||(value!==undefined&&(!Number.isSafeInteger(value)||value<option.min||value>option.max))) {
        if(cpuOnly) {
          // This dedicated button does not submit the form. Apply the same
          // number constraints to the fields this review will actually use.
          nodes.settings.open=true;
          nodes.cpuInvalidOption=input;
          setText(nodes.error,option.label+": "+(input.validationMessage||
            "Enter a whole number from "+option.min+" to "+option.max+", or leave it blank."));
          input.focus();
        } else if(!badInput) input.reportValidity();
        return;
      }
      if(value!==undefined)settings[option.key]=value;
    }
    nodes.provenance.open=false;
    paintReviewFacts([["File format",selected.format],["Pinned revision",selected.revision],
      ["Local receipt",selected.id],["Integrity","All local bytes are checked again before launch"]],nodes.reviewProvenance);
    nodes.cpuInvalidOption=null;
    nodes.error.textContent="";
    const pending={context:scopeVersion,inventory,exact,cpuOnly,request:{backend:chosen.backend,modelId:selected.id,settings,promptFormat},selected,presetBackend:chosen};
    clearContextHint();paintContextOffer(chosen,true);
    review=pending;
    nodes.presetSave.open=false;
    nodes.presetName.value="";
    paintPresetSave();
    nodes.formatAck.checked=false;
    nodes.formatAcknowledgement.hidden=promptFormat.kind!=="explicitBuiltIn";
    nodes.memoryAck.checked=false;
    nodes.memoryAcknowledgement.hidden=true;
    reviewReadiness();
    paintReviewFacts(facts);
    nodes.memoryAdvisory.textContent="Reading local memory conditions…";
    nodes.dialog.showModal();
    nodes.dialog.scrollTop=0;
    try {
      const payload=await invoke("inference_service_review",{request:pending.request});
      if(review!==pending||!nodes)return;
      const evidence=decodeLaunchReview(payload,chosen.options);
      if(!evidence||(pending.cpuOnly&&evidence.settings.gpuLayers!==0))
        throw new Error("The runtime returned an unexpected launch review. Nothing was started.");
      if(optimizationReturn&&matchesOptimizationModel(optimizationReturn.hint,selected)&&
        evidence.modelFileBytes!==optimizationReturn.hint.modelFileBytes)
        throw new Error("The exact model file size changed. Recheck it in Model Library before starting.");
      pending.evidence=evidence;
      paintPresetSave();
      for(const option of chosen.options) {
        const value=evidence.settings[option.key];
        if(value===undefined)continue;
        const applied=option.key==="cpuThreads"&&value!==settings[option.key];
        facts.push([option.label+(applied?" (applied profile)":""),String(value)]);
      }
      if (chosen.backend==="rustyLlama"&&evidence.settings.gpuLayers===0)
        facts.push(["Compute devices","CPU only. This Rusty Llama build still needs its ROCm libraries to start."]);
      if (!Object.keys(evidence.settings).length) facts.push(["Advanced settings","Verified runtime defaults"]);
      facts.push(["Local model files",capacityText(evidence.modelFileBytes)],["Linux available RAM",capacityText(evidence.hostAvailableBytes)],
        ["App group RAM to its current limit",evidence.cgroupState==="noVisibleLimit"?"No visible limit":capacityText(evidence.cgroupHeadroomBytes)]);
      paintReviewFacts(facts);
      const notice=evidence.knownPressure?
        "The model files are larger than at least one of these readings. Consider a smaller model or context, or free up memory first.":
        evidence.unknown?"Some host limits could not be read. Consider a smaller model or context if memory is tight.":"";
      nodes.memoryAdvisory.textContent=[notice,"File size is not RAM usage. These readings can change. Peak use and GPU memory were not measured; context and offload affect memory usage."].filter(Boolean).join(" ");
      nodes.memoryAcknowledgement.hidden=!evidence.requiresAcknowledgement;
      reviewReadiness();
    } catch(error) {
      if(review!==pending||!nodes)return;
      closeReview();
      nodes.error.textContent=displayError(error,"Could not review this service launch. Nothing was started.");
    }
  }
  function paintReviewFacts(facts,scope=nodes.reviewFacts) {
    scope.innerHTML=facts.map(([name,value])=>'<div><dt>'+esc(name)+'</dt><dd>'+esc(value)+'</dd></div>').join("");
  }
  function reviewReadiness() {
    nodes.reviewStart.disabled=!review?.evidence||!!review.presetSaving||
      (!nodes.formatAcknowledgement.hidden&&!nodes.formatAck.checked)||
      (review.evidence.requiresAcknowledgement&&!nodes.memoryAck.checked);
  }
  function closeReview(restore=true) {
    if (!review) return;
    const saving=review.presetSaving&&runtimeCheck?.kind==="preset-save";
    const launcher=review.cpuOnly?nodes?.cpuReview:nodes?.review;
    review=null;
    if (nodes?.dialog.open) nodes.dialog.close();
    if(saving)cancelRuntime(runtimeCheck);
    paintPresets();
    if (restore&&nodes) {
      const target=[launcher,nodes.review,nodes.model,nodes.refresh].find(node=>node&&!node.disabled&&!node.closest("[hidden]"));
      (target??nodes.serviceTitle).focus();
    }
  }
  async function start() {
    if (!ownsServiceView()) return;
    const approved=review;
    if (!approved||nodes?.reviewStart.disabled) return;
    if(approved.exact&&currentExactChoice()!==approved.exact){closeStaleExactReview(approved);return;}
    const promptFormat=confirmedPromptFormat(approved.request.promptFormat,nodes.formatAck.checked);
    if (!promptFormat)return;
    if (!context.enabled||context.blocked||!watchRegistered||!statusKnown||statusError||launchNeedsRecheck()||blocksHostActions()||
      approved.context!==scopeVersion||approved.inventory!==inventory||modelsPending||modelIntent||
      (!!modelsError&&!approved.exact)||
      nodes?.model.value!==approved.request.modelId||!compatibleModels(modelChoices(),backend()).some(item=>item.id===approved.selected.id)) {
      closeReview();
      if (nodes) nodes.error.textContent="The verified runtime or model changed. Review the new selection before starting.";
      return;
    }
    closeReview(false);
    // A previously unresolved request may still publish the same model.
    // A current snapshot is real, but cannot identify this new retry alone.
    const attempt={request:{...approved.request,promptFormat},id:null,previousId:snapshot?.id,
      reviewedModel:approved.selected,pending:true,needsAck:launchIssue!==null};
    const {reviewId}=approved.evidence;
    const memoryAcknowledged=nodes.memoryAck.checked;
    if(optimizationReturn){
      if(matchesOptimizationModel(optimizationReturn.hint,approved.selected)){
        optimizationReturn.attempt=attempt;optimizationReturn.readyId=null;optimizationReturn.requestedStop=null;
      }else optimizationReturn=null;
    }
    launch=attempt;launchIssue=null;
    setStatusError();
    paint();
    nodes?.serviceTitle.focus();
    onBusyChange();
    const uncertain=message=>{
      // The command reply is not the lifetime of an admitted worker. Keep
      // an already accepted native snapshot, even if its reply was lost.
      if(launch===attempt&&!needsRestart()&&!confirmsLaunch(snapshot,attempt))launchIssue={attempt,message,reviewAgain:false};
    };
    try {
      const result=await invoke("inference_service_start",{request:attempt.request,consent:{confirmed:true,reviewId,memoryAcknowledged}});
      if(launch!==attempt||needsRestart())return;
      const initial=decodeServiceSnapshot(result);
      // Start returns only the immutable revision-zero admission. Readiness
      // and completion must come through the supervisor's watch or status.
      if(initial?.phase!=="starting"||initial.revision!==0||!initial.promptFormat||
         retired.has(initial.id)||!matchesLaunch(initial,attempt)) {
        uncertain("The local runtime returned an unexpected launch receipt.");
        return;
      }
      // Bind this command's exact ticket even if a prior service's ordered
      // terminal has not reached the renderer yet. It does not displace it.
      attempt.id=initial.id;
      attempt.acknowledgedFormat=initial.promptFormat;
      if(!takeSnapshot(initial,attempt))
        uncertain("Desktop is waiting for the native supervisor to report the acknowledged launch.");
    } catch(error) {
      uncertain(displayError(error,"The local runtime did not confirm this launch request."));
    } finally {
      if(launch===attempt){
        launch=null;paint();
        if(awaitsAcknowledgedLaunch())notice();
        onBusyChange();
      }
    }
  }
  async function stop() {
    if (needsRestart()||awaitsCleanup()||localServe.blocksWorker(snapshot?.id)||awaitsAcknowledgedLaunch()||!context.enabled||!activeSnapshot(snapshot)||snapshot.purpose!=="interactive"||stopping||snapshot.phase==="stopping") return;
    const {id,modelId,backend}=snapshot, expectedScope=scopeVersion;
    const request=stopping={id};
    if(optimizationReturn?.readyId===id)optimizationReturn.requestedStop=id;
    setStatusError();stopFailure=null;
    paintStatus();notice();onBusyChange();
    const pending=()=>scopeVersion===expectedScope&&stopping===request;
    try {
      const reply=decodeServiceSnapshot(await invoke("inference_service_stop",{id}));
      if (!pending())return;
      if(!reply||reply.id!==id||reply.modelId!==modelId||reply.backend!==backend||
         reply.purpose!=="interactive"||!["stopping","stopped","failed"].includes(reply.phase))
        throw new Error("The local runtime returned an unexpected stop receipt.");
      // Even a valid terminal signal from Stop is an acknowledgement only.
      // The ordered watch/status is the owner of cleanup and the native gate.
    } catch (error) {
      if (!pending()) return;
      // An accepted observation of this exact worker can outrun its reply.
      // Keep the pending owner until the native terminal, not the Invoke.
      if (snapshot?.id===id && snapshot.phase==="stopping") return;
      stopping=null;
      stopFailure={id,message:displayError(error,"Desktop could not confirm the stop request.")};
      paint();notice();onBusyChange();
    }
  }
  function update(next={}) {
    const scope=scopes.includes(next.scope)?next.scope:null;
    const enabled=scope!==null&&next.enabled===true;
    const targetLabel=text(next.targetLabel,180)?next.targetLabel:"";
    const unavailableReason=text(next.unavailableReason,500)?next.unavailableReason:"";
    const changed=scope!==context.scope||enabled!==context.enabled||targetLabel!==context.targetLabel;
    const blocked=next.blocked===true,alreadyLocked=next.restartRequired===true,waiting=next.cleanupPending===true;
    const reasonChanged=unavailableReason!==context.unavailableReason||blocked!==context.blocked||alreadyLocked!==context.restartRequired||waiting!==context.cleanupPending;
    const oldModels=context.models, oldError=modelsError, wasLoaded=modelsLoaded;
    if(changed||blocked||alreadyLocked||waiting){
      clearContextHint();
      if(modelIntent?.optimizationHint||optimizationReturn)refuseOptimizationSetup();
    }
    if(alreadyLocked||waiting||changed&&modelIntent?.setup)retireModelHandoff();
    else if(changed){clearSetupDraft();retireExactChoice();}
    if (changed) {
      ++scopeVersion;
      promptDraft=null;
      presetLoad=null;presetDelete=null;presetMessage="";
      closeReview(false);
      abandonRuntime();
      inventory=null;inventoryPending=null;runtimeRetryVisit=null;statusRead=null;snapshot=null;launch=null;launchIssue=null;stopping=null;stopFailure=null;
      logReceipt=null;
      pin=null;pickerCache=null;observedModel=null;modelReceiptId=null;lookupPending=null;retired.clear();
      page={cursor:null,next:null,history:[]};
      watchRegistered=false;watchPending=null;nativeSupported=null;
      if (nodes) {
        nodes.logTail.textContent="";
        nodes.logNote.textContent="";
        nodes.logs.open=false;
      }
      inventoryError="";setStatusError();statusKnown=false;safeDraft.clear();
      modelsPending=null;pagerFocus=null;modelsError="";modelsLoaded=false;desiredBackend="";desiredModel="";suppliedModels=undefined;
      requiresModelChoice=false;
      if (modelIntent?.scope&&(modelIntent.scope!==scope||modelIntent.targetLabel!==targetLabel)) {
        modelIntent=null;
        handoffNote="The target changed before the selected model could be reviewed.";
      } else if (modelIntent) {
        modelIntent.scope=scope;
        modelIntent.targetLabel=targetLabel;
        modelIntent.needsRefresh=typeof next.lookupModel==="function"||typeof next.refreshModels==="function";
        modelIntent.lookupStarted=false;
        modelIntent.record=null;
        modelIntent.binding=null;
        modelIntent.unavailable=false;
      } else if(optimizationRefused){
        requiresModelChoice=true;
        handoffNote="The target changed before the exact optimization model could be rechecked. Return to Model Library and verify it again.";
      } else handoffNote="";
    }
    let models=changed?EMPTY_MODELS:oldModels;
    if (Object.hasOwn(next,"models")&&(next.models!==suppliedModels||!modelsLoaded)) {
      suppliedModels=next.models;
      const decoded=decodeModels(next.models);
      if (decoded&&!sameModels(models,decoded)) models=decoded;
      modelsLoaded=true;
      modelsError=decoded===null?"The local runtime returned an unexpected model inventory.":"";
    }
    const modelChange=models!==oldModels;
    context={scope,enabled,targetLabel,models,unavailableReason,blocked,restartRequired:alreadyLocked,cleanupPending:waiting,
      listModels:typeof next.listModels==="function"?next.listModels:null,
      lookupModel:typeof next.lookupModel==="function"?next.lookupModel:null,
      refreshModels:typeof next.refreshModels==="function"?next.refreshModels:null};
    if (changed||reasonChanged||modelChange||oldError!==modelsError||wasLoaded!==modelsLoaded) paint();
    if (changed||modelChange) notice();
    if (changed&&root&&enabled) {void ensureWatch();void refreshInventory();void refreshModels();lookupSelection();}
  }
  function mount(element,next) {
    unmount();
    root=element;
    root.innerHTML=base();
    const get=id=>root.querySelector("#inference-"+id);
    nodes={
      target:get("service-target-title"),targetState:get("service-target-state"),inventoryStatus:get("inventory-status"),
      launchTitle:get("launch-title"),launchIntro:get("launch-intro"),runtimeComponents:get("runtime-components"),form:get("launch-form"),backend:get("backend"),backendHelp:get("backend-help"),model:get("launch-model"),modelHelp:get("model-help"),handoffNote:get("model-handoff"),pages:get("model-pages"),prevPage:get("prev-models"),
      nextPage:get("next-models"),pageSummary:get("model-page-summary"),
      presets:get("presets"),presetChoice:get("preset-choice"),presetCapacity:get("preset-capacity"),
      presetLoad:get("preset-load"),presetDelete:get("preset-delete"),presetDeleteReview:get("preset-delete-review"),
      presetDeleteCopy:get("preset-delete-copy"),presetDeleteCancel:get("preset-delete-cancel"),
      presetDeleteConfirm:get("preset-delete-confirm"),presetMessage:get("preset-message"),
      presetInventoryNotice:get("preset-inventory-notice"),
      presetSave:get("preset-save"),presetName:get("preset-name"),presetSaveButton:get("preset-save-button"),presetSaveStatus:get("preset-save-status"),
      presetStorageRecheck:get("preset-storage-recheck"),
      contextOffer:get("context-offer"),contextOfferCopy:get("context-offer-copy"),contextAdopt:get("context-adopt"),
      settings:get("service-settings"),options:get("service-options"),error:get("launch-error"),review:get("launch-review"),cpuReview:get("launch-cpu-review"),
      serviceTitle:get("service-state-title"),serviceStatus:get("service-status"),serviceRecovery:get("service-recovery"),
      identity:get("service-identity"),
      benchmarkAnnouncement:get("benchmark-announcement"),
      serviceRuntime:get("service-runtime"),serviceFormat:get("service-format"),serviceModel:get("service-model"),serviceError:get("service-error"),
      stop:get("service-stop"),statusRefresh:get("status-refresh"),play:get("service-play"),optimizationReturn:get("optimization-return"),
      logs:get("service-logs"),logNote:get("service-log-note"),
      logTail:get("service-log-tail"),refresh:get("inventory-refresh"),backendList:get("backend-list"),
      backendPanel:root.querySelector(".inference-backend-panel"),
      runtimeCheck:get("runtime-check"),runtimeAction:get("runtime-check-action"),runtimeStatus:get("runtime-check-status"),
      dialog:get("launch-dialog"),reviewFacts:get("review-facts"),provenance:get("launch-provenance"),reviewProvenance:get("review-provenance"),reviewCancel:get("review-cancel"),reviewStart:get("review-start"),
      promptFormat:get("prompt-format"),promptFormatDetails:get("prompt-format-details"),formatAck:get("format-ack"),formatAcknowledgement:get("format-acknowledgement"),
      memoryAck:get("memory-ack"),memoryAcknowledgement:get("memory-acknowledgement"),memoryAdvisory:get("memory-advisory")
    };
    selectionKey="";settingsKey="";rowsKey="";paintedModels=null;logReceipt=null;
    // The visible console describes an already-observed worker on arrival.
    // Announce only active/settled transitions seen while this view is mounted.
    observedBenchmarkActive=activeBenchmark(snapshot);
    presetData=presetStorage.read();
    presetList=null;
    listeners=new AbortController();
    localServe.mount(root.querySelector("#local-serve"));
    const on=(element,event,handler)=>element.addEventListener(event,handler,{signal:listeners.signal});
    on(nodes.presetChoice,"change",event=>{
      if(!event.isTrusted)return;
      presetChoice=nodes.presetChoice.value;presetMessage="";paintPresets();
    });
    on(nodes.presetLoad,"click",event=>{if(event.isTrusted)void loadPreset();});
    on(nodes.presetDelete,"click",event=>{
      if(!event.isTrusted||nodes.presetDelete.disabled)return;
      presetDelete=presetList.find(item=>item.name===presetChoice)??null;
      paintPresets();if(presetDelete)nodes.presetDeleteCancel.focus();
    });
    on(nodes.presetDeleteCancel,"click",event=>{
      if(!event.isTrusted||!presetDelete)return;
      presetDelete=null;paintPresets();nodes.presetDelete.focus();
    });
    on(nodes.presetDeleteConfirm,"click",event=>{if(event.isTrusted)confirmPresetDeletion();});
    on(nodes.presetSaveButton,"click",event=>{if(event.isTrusted)void savePreset();});
    on(nodes.presetStorageRecheck,"click",event=>{if(event.isTrusted)recheckPresetStorage();});
    on(nodes.presetName,"keydown",event=>{
      if(event.isTrusted&&event.key==="Enter"){event.preventDefault();void savePreset();}
    });
    on(nodes.contextAdopt,"click",event=>{if(event.isTrusted)adoptContext();});
    on(nodes.form,"submit",event=>{event.preventDefault();if (event.isTrusted) void reviewLaunch();});
    on(nodes.cpuReview,"click",event=>{if(event.isTrusted)void reviewLaunch(true);});
    on(nodes.backend,"change",event=>{
      if (!event.isTrusted) return;
      clearContextHint();optimizationReturn=null;
      if (promptDraft&&promptDraft.backend!==nodes.backend.value) promptDraft=null;
      paint();
    });
    on(nodes.model,"change",event=>{
      if (!event.isTrusted) return;
      if (promptDraft&&promptDraft.modelId!==nodes.model.value) promptDraft=null;
      const changedFromExact=exactChoice!==null,value=nodes.model.value;
      if(changedFromExact&&value!==exactChoice.model.id)retireExactChoice();
      clearContextHint();optimizationReturn=null;optimizationRefused=false;
      desiredModel=value;modelIntent=null;modelSetupDraft=null;
      if(!exactChoice)handoffNote="";
      requiresModelChoice=changedFromExact&&!value;paintSelection();
    });
    on(nodes.promptFormat,"change",event=>{
      if(!event.isTrusted||nodes.promptFormat.disabled)return;
      const choice=requestedPromptFormat(nodes.promptFormat.value),chosen=backend(),modelId=nodes.model.value;
      promptDraft=choice?.kind==="explicitBuiltIn"&&chosen&&modelId?{backend:chosen.backend,modelId,format:choice.format}:null;
    });
    on(nodes.options,"input",event=>{
      const chosen=backend(), option=event.target.dataset.inferenceOption;
      if(event.isTrusted&&chosen?.options.some(entry=>entry.key===option)) {
        const input=event.target;
        const dismissContext=option==="contextSize"&&!!(contextOffer||modelIntent?.contextHint);
        if(dismissContext)clearContextHint();
        safeDraft.set(chosen.backend+":"+option,input.value);
        if(dismissContext)paintContextOffer(chosen,false);
        if(nodes.cpuInvalidOption===input&&input.validity.valid) {
          nodes.cpuInvalidOption=null;
          nodes.error.textContent="";
        }
      }
    });
    on(nodes.prevPage,"click",event=>{
      if(event.isTrusted&&!nodes.prevPage.disabled)void refreshModels(page.history.at(-1),page.history.slice(0,-1),nodes.prevPage);
    });
    on(nodes.nextPage,"click",event=>{
      if(event.isTrusted&&!nodes.nextPage.disabled)void refreshModels(page.next,[...page.history,page.cursor],nodes.nextPage);
    });
    on(nodes.refresh,"click",event=>{
      if(!event.isTrusted||!ownsServiceView()||nodes.refresh.disabled||
          nodes.refresh.getAttribute("aria-disabled")==="true")return;
      if(canRetryRuntimeAlone()){
        runtimeNote="";
        void refreshInventory(listeners.signal);
        return;
      }
      const recheck=currentExactChoice()?.model.id,optimizationHint=optimizationReturn?.hint;
      retireExactChoice();
      runtimeNote="";
      void refreshInventory();void refreshModels();
      if(optimizationHint)selectOptimizationModel(optimizationHint,false);
      else if(recheck)selectModel(recheck,true);
      else resumeSetupModel();
    });
    on(nodes.runtimeAction,"click",event=>{if(event.isTrusted)void verifyRuntime();});
    on(nodes.statusRefresh,"click",event=>{if (event.isTrusted) void refreshStatus();});
    on(nodes.stop,"click",event=>{if (event.isTrusted) void stop();});
    on(nodes.optimizationReturn,"click",event=>{
      if(!event.isTrusted||nodes.optimizationReturn.hidden)return;
      const hint=optimizationReturnHint();
      if(hint)reviewStoppedOptimization(hint);
    });
    on(nodes.logs,"toggle",logPaint);
    on(nodes.formatAck,"change",event=>{if(event.isTrusted)reviewReadiness();});
    on(nodes.memoryAck,"change",event=>{if(event.isTrusted)reviewReadiness();});
    on(nodes.dialog,"cancel",event=>{event.preventDefault();closeReview();});
    on(nodes.reviewCancel,"click",event=>{if (event.isTrusted) closeReview();});
    on(nodes.reviewStart,"click",event=>{if (event.isTrusted) void start();});
    if (next) update(next);
    paint();
    if (context.enabled) {
      void ensureWatch();
      void refreshInventory();
      if (!modelsLoaded||(modelIntent?.needsRefresh&&!context.lookupModel)) void refreshModels();
      lookupSelection();
    }
  }
  function unmount() {
    // A capability remount at the same hash does not make a retired exact
    // selection a default model (including a second A→B→A scope change).
    if(location.hash==="#services"){
      if(modelIntent?.optimizationHint||optimizationReturn)refuseOptimizationSetup();
    }else {optimizationReturn=null;optimizationRefused=false;}
    clearContextHint();
    localServe.unmount();
    closeReview(false);
    abandonRuntime();
    // Discard only an unfinished library handoff for this view. The last
    // rendered model selection remains available, including off-page models.
    if(root&&modelIntent){modelIntent=null;lookupPending=null;handoffNote="";}
    if(optimizationRefused){requiresModelChoice=true;desiredModel="";}
    retireExactChoice();
    presetLoad=null;presetDelete=null;pagerFocus=null;
    listeners?.abort();
    listeners=null;runtimeRetryVisit=null;
    root=null;nodes=null;
  }
  return {mount,update,unmount,ensureWatch,refreshStatus,currentService,subscribeService,blocksHostActions,selectModel,selectOptimizationModel,
    leaveForSetup,rememberReviewedSetupVisit,allowSetupChecks,setupChecksActive,resumeSetupModel,needsRestart,awaitsCleanup};
}
