import {createModelRoutes} from "./model-routes.mjs";
import {scopeTarget,sameHost} from "./host-plan.mjs";
import {chapter,observedCheck,noInventory,updateInventoryEvidence,overviewActivityAction,guideSaveFailure,guideSaveRecovery,hostGuideStorage,overviewGuideStorage} from "./workbench.mjs";
import {createOperations} from "./operations-view.mjs";
import {createPreferences,scopeFor} from "./preferences.mjs";
import {createTerminalReview} from "./terminal-review.mjs";
import {createLibrary,libraryFacts,libraryMarkup} from "./library-view.mjs";
import {createChecksView} from "./checks-view.mjs";
import {parseCheckResult} from "./reports.mjs";
import {banner, canLaunch, canRunChecks, catalogBar, catalogNotice, checkList, esc, finalStep, guide, guideSteps, guideTitles, systemBenchmarksConnected, nativeCoreSetup, guidePlatformList, guideTerminalNote, icon, indexCatalog, needsWslReview, overview, overviewActivity, overviewInventory, overviewCatalogLabel, quickCheckProgress, refreshDisabled, refreshLabel, routes, runtimeBadgeClass, runtimeTitle, scopeName, windowsTargetPicker} from "./presentation.mjs";

const view = document.getElementById("view");
const workbenchScroll = document.querySelector(".workbench-scroll");
const fixedChrome = window.matchMedia("(min-width: 791px)");
const modal = document.getElementById("confirmation");
const announcement = document.getElementById("announcement");
const routeTitles = Object.freeze({
  overview:"Control room",components:"Component library",checks:"System checks",guide:"Guided setup","first-answer":"Your first local answer","core-setup":"Core environment setup","training-data":"Local model training",preferences:"Preferences",models:"Model library",
  marketplace:"Model marketplace",services:"Inference services",playground:"Playground",tuning:"Benchmark & Tune"
});
const oldGuideKey = "rusty-stack.guide.v1";
const sessionGuides = new Map();
const windowsTargetKey = "rusty-stack.windows-target.v1";
let windowsView=null, legacyProbeRevision=0, pendingWslDisconnect=null;
const wslReviewDetail = "Choose Review WSL connection to approve the default distribution before Rusty Stack starts a check.";
function readWindowsTarget() {
  try { return localStorage.getItem(windowsTargetKey)==="wsl2" ? "wsl2" : "native"; }
  catch { return "native"; }
}
function nativeSelected() { return state.platform==="windows" && state.windowsTarget==="native"; }
function targetPicker() {
  return windowsTargetPicker(state.windowsTarget,!canSwitchTarget());
}

const wslViewCommands=new Set(["wsl_request_connection","wsl_disconnect","probe_runtime","run_check","run_host_check",
  "cancel_check","preview_host_action","open_host_terminal"]);
const invoke = (command, args) => {
  const core = window.__TAURI__?.core;
  if (typeof core?.invoke !== "function") return Promise.reject("This page is not connected to the Rusty Stack Desktop runtime.");
  if (state.platform==="windows"&&wslViewCommands.has(command)) {
    if (!Number.isSafeInteger(state.wslView) || state.wslView<1)
      return Promise.reject("The Windows workbench could not identify this view. Reopen Rusty Stack.");
    args={...args,wslView:state.wslView};
  }
  const request=core.invoke(command,args);
  if ((command!=="preview_host_action"&&command!=="open_host_terminal") || activeScope()!=="wsl2") return request;
  const revision=state.evidenceRevision,wslView=state.wslView;
  return request.catch(error=>{
    if (error?.kind==="wslReview" && activeScope()==="wsl2" && revision===state.evidenceRevision && wslView===state.wslView) {
      adoptHost(null);++state.evidenceRevision;
      unknownConnection(displayError(error,wslReviewDetail));
      render();
    }
    throw error;
  });
};

const listInferenceModels=cursor=>invoke("model_list_owned",{request:{cursor}});
const lookupInferenceModel=modelId=>invoke("inference_model_lookup",{modelId});
function nativeOwnerSupported(){
  return state.startup==="ready"&&state.platform==="linux"&&state.sandbox==="native"&&state.nativeInferenceSupported===true;
}
function inferenceContext() {
  const {startup,platform,sandbox,windowsTarget}=state;
  let scope=null,targetLabel="",unavailableReason="";
  if(startup!=="ready") {
    unavailableReason=startup==="error"?"Desktop could not identify the local execution boundary. Reopen the app and try again.":
      "Identifying which execution boundary this desktop package can manage…";
  } else if(platform==="linux"&&sandbox==="native") {
    scope="linux";targetLabel="This native Linux app";
    if(state.nativeInferenceSupported===false)
      unavailableReason="This native package cannot start a managed inference service. Files in Model Library can still be verified.";
  } else if(sandbox==="flatpak") {
    scope="flatpak";targetLabel="This Flatpak app";
    unavailableReason="This Flatpak does not start inference services here or on the Linux host. You can still verify models in its private library.";
  } else if(platform==="windows"&&windowsTarget==="wsl2") {
    scope="wsl2";targetLabel="Existing WSL 2 target";
    unavailableReason="This Windows app does not start managed inference in WSL 2. Its model library is separate from the selected distribution.";
  } else if(platform==="windows") {
    scope="windows-native";targetLabel="This Windows app";
    unavailableReason="This Windows build does not start managed inference services. You can still store and verify models here.";
  }
  const enabled=scope==="linux"&&state.nativeInferenceSupported!==false;
  const restartRequired=state.inferenceActivity==="restartRequired",cleanupPending=state.inferenceActivity==="cleanupPending";
  const blocked=Boolean(restartRequired||cleanupPending||state.hostBusy||state.job||state.checkCancellationPending||state.handoff||state.launching||state.terminalReceipt||modal.open||modelRoutes.catalogBusy());
  return {scope,enabled,installSupported:nativeOwnerSupported(),targetLabel,unavailableReason,blocked,restartRequired,cleanupPending,
    listModels:enabled?listInferenceModels:null,lookupModel:enabled?lookupInferenceModel:null};
}
const modelRoutes=createModelRoutes({view,invoke,announce,navigate,launchContext:inferenceContext,
  channel:()=>new window.__TAURI__.core.Channel(),catalogActivitySettled:()=>{
    // The catalog already paints its own view. Elsewhere the same owned
    // operation can block workbench actions, including after navigating away.
    const route=state.view;
    if(route!=="models"&&route!=="marketplace"&&route===routeFromLocation())render();
  },changed:activity=>{
    if(state.inferenceActivity==="restartRequired"||state.inferenceActivity===activity)return;
    state.inferenceActivity=activity;state.inferenceBusy=activity!==null;render();
  }});
const inferenceNav=document.getElementById("inference-nav");
function dismissInference(restore=false){
  if(!inferenceNav.open)return;
  inferenceNav.open=false;
  if(restore)inferenceNav.querySelector("summary").focus({preventScroll:true});
}
function onWorkspaceInteraction(event) {
  // Never revive a pressed or previously focused in-view control on a later
  // visit. A fresh mount is deliberately required after interacting here.
  if (renderedRoute==="overview" && event.target!==view && view.contains(event.target)) overviewTouched=true;
  // A pressed control must not regain authority after departure and return.
  // Ordinary keyboard typing in the neutral filter fields may reuse the shell
  // only after both filters are empty; pressing anywhere discards it.
  if (renderedRoute==="components" && event.target!==view && view.contains(event.target) &&
      (event.type==="pointerdown" || !["catalog-search","catalog-category"].includes(event.target.id))) catalogTouched=true;
  if(!inferenceNav.contains(event.target)) dismissInference();
}
document.addEventListener("pointerdown",onWorkspaceInteraction);
document.addEventListener("focusin",onWorkspaceInteraction);
inferenceNav.addEventListener("keydown",event=>{if(event.key==="Escape"&&inferenceNav.open){event.preventDefault();dismissInference(true);}});
inferenceNav.addEventListener("click",event=>{const link=event.target.closest?.("[data-route]");if(link){dismissInference();if(link.dataset.route===state.view)view.focus({preventScroll:true});}});

const emptyGuide=()=>({step:0,skipped:false,finished:false});
const activeScope=()=>scopeFor(state.platform,state.sandbox,state.windowsTarget);
const hostGuideSaveFailed=()=>sessionGuides.get(activeScope())?.saved===false;
function validGuide(saved) {
  return saved && Number.isInteger(saved.step) && saved.step>=0 && saved.step<=finalStep
    && typeof saved.skipped==="boolean" && typeof saved.finished==="boolean";
}
function readGuide(scope) {
  if (!scope || scope==="windows-native") return emptyGuide();
  const session=sessionGuides.get(scope);
  if (session) return {...session.checkpoint};
  try {
    const scoped="rusty-stack.guide.v2."+scope;
    let raw=localStorage.getItem(scoped);
    if (raw===null) {
      const old=localStorage.getItem(oldGuideKey);
      if (old!==null && old.length<=150 && validGuide(JSON.parse(old))) {
        localStorage.setItem(scoped,old);
        localStorage.removeItem(oldGuideKey);
        raw=old;
      }
    }
    if (raw && raw.length<=150) {
      const saved=JSON.parse(raw);
      if (validGuide(saved)) return {step:saved.step,skipped:saved.skipped,finished:saved.finished};
    }
  } catch { /* A private session still works when local storage is unavailable. */ }
  return emptyGuide();
}
function saveGuide() {
  const scope=activeScope();
  if (!scope||scope==="windows-native") return false;
  const checkpoint={...state.guide};
  let saved=false;
  try { localStorage.setItem("rusty-stack.guide.v2."+scope,JSON.stringify(checkpoint)); saved=true; }
  catch { /* The session checkpoint remains usable. */ }
  sessionGuides.set(scope,{checkpoint,saved});
  return saved;
}

const state = {
  view: routeFromLocation(),
  startup: "loading",
  platform: null,
  windowsTarget:"native",
  wslSwitching:false,
  wslView:null,
  sandbox: null,
  version: "",
  runtime: {available:null, detail:"Waiting for the desktop runtime."},
  capabilities: {terminal:false, cargo:false},
  catalog: [],
  selected: new Set(),
  query: "",
  category: "",
  guide: emptyGuide(),
  hostBusy:false,inferenceBusy:false,inferenceActivity:null,nativeInferenceSupported:null,nativePythonWorkspaceSupported:false,nativeTrainingDataSupported:false,checkCancellationPending:false,hostCheckEvidence:null,evidenceRevision:0,
  workspaceInventory:null,workspaceActivity:null,observedTarget:null,
  probing: false,
  job: null,
  result: null,
  handoff: null,
  launching: false,
  terminalReceipt: null,
  notice: null
};

view.setAttribute("aria-label",routeTitles[state.view]);

function routeFromLocation() {
  const requested = location.hash.slice(1);
  return routes.includes(requested) ? requested : "overview";
}

function ownsCurrentControl(control,route) {
  // A hash change precedes unmounting this view and all of its actions.
  return state.view===route && view.contains(control) && routeFromLocation()===route;
}
const nativeControlRoute=control=>ownsCurrentControl(control,state.view)?state.view:null;

function focusIdentity(node = document.activeElement) {
  if (!view.contains(node) || node === view) return null;
  if (node.dataset.nativeAction && (node.dataset.nativeAction!=="step" || !node.dataset.nativeId)) {
    const id=node.dataset.nativeId;
    return {selector:'[data-native-action="'+CSS.escape(node.dataset.nativeAction)+'"]'
      +(id?'[data-native-id="'+CSS.escape(id)+'"]':'')};
  }
  if (node.id) return {selector:"#"+CSS.escape(node.id)};
  const key = Object.keys(node.dataset).find(k => ["action","check","step","terminal","component"].includes(k));
  if (key) return {selector:"[data-" + key + '="' + CSS.escape(node.dataset[key]) + '"]'};
  return null;
}

function refocus(saved) {
  if (!saved) return;
  const node = view.querySelector(saved.selector);
  const target = node && !node.disabled ? node : view;
  if (document.activeElement !== target) target.focus({preventScroll:true});
}

let renderedRoute = null, routeVisit = 0;
let parkedOverview=null,overviewTouched=false;
let parkedCatalog=null,catalogTouched=false;
let guideStep, guideScope, guideCheckpoint, guideLessonSaveFailed, firstAnswerPresentation, firstAnswerGuide, firstAnswerLoad, mountFirstAnswerDependencies, firstAnswerControls;
let guideRetry=null;
let catalogMount = null;
let ownerInstaller=null,ownerSlot=null,ownerLoading=null;
let rocmReview=null,rocmReviewLoad=null,rocmReviewSlot=null,rocmReviewBinding=null,rocmReviewLoadFailed=false;
const rocmRoutes=new Set(["first-answer","checks","components"]);
function ownsRocmReview(node){
  return node===rocmReviewSlot&&rocmReviewBinding?.visit===routeVisit&&
    nativeOwnerSupported()&&ownsCurrentControl(node,rocmReviewBinding.route);
}
function syncRocmReview(){
  const root=rocmRoutes.has(state.view)?view.querySelector("[data-rocm-plan]"):null;
  const next=root&&nativeOwnerSupported()&&ownsCurrentControl(root,state.view)?root:null;
  if(root&&root.hidden===Boolean(next))root.hidden=!next;
  if(next!==rocmReviewSlot||(next&&rocmReviewBinding?.visit!==routeVisit)){
    rocmReview?.attach(null);
    rocmReviewSlot=next;rocmReviewBinding=next?{route:state.view,visit:routeVisit}:null;
  }
  if(!next)return;
  if(rocmReview){rocmReview.attach(next);return;}
  if(rocmReviewLoadFailed){next.textContent="Dependency review controls could not load. Reopen Rusty Stack to try again.";return;}
  rocmReviewLoad??=import("./rocm-dependency-plan.mjs").then(module=>{
    rocmReview=module.createRocmDependencyReview({invoke,channel:()=>new window.__TAURI__.core.Channel(),
      owns:ownsRocmReview,interactive:()=>!modal.open});
    if(rocmReviewSlot&&ownsRocmReview(rocmReviewSlot))rocmReview.attach(rocmReviewSlot);
  },()=>{
    rocmReviewLoadFailed=true;
    if(rocmReviewSlot&&ownsRocmReview(rocmReviewSlot))syncRocmReview();
  });
}
let coreController=null,coreInventory=null,coreModule=null,coreLoadError=false,corePresentation=null,guideCoreMode=null;
function syncCoreSetup(){
  const supported=nativeCoreSetup(state),key=supported?"supported":state.startup==="loading"?"loading":"unavailable";
  if(renderedRoute!=="core-setup"||corePresentation!==key){
    coreController?.attach(null);coreInventory?.attach(null);
    corePresentation=key;
    view.innerHTML=chapter("04","Guided setup / optional","Core environment setup",
      "Prepare the part of the stack you need. Python, ROCm, and model execution have separate checks.")
      +(supported?'<section class="surface summary" id="core-inventory" aria-label="Native Core inventory"><p role="status">Opening Core inventory…</p></section>'
        +'<section class="surface summary" id="core-python-workspace" aria-label="Named Python workspace"><p role="status">Opening workspace controls…</p></section>'
        :'<section class="surface summary"><h2>Python workspace setup is unavailable here</h2><p>This in-app preparation is for the supported native Linux package. It does not run on Windows, WSL, or the Flatpak host.</p></section>')
      +'<div class="actions"><a href="#guide">Back to guided setup</a> · <a href="#components">Browse components</a> · <a href="#first-answer">First-answer walkthrough</a>'
      +(trainingDataSupported()?' · <a href="#training-data">Local model training</a>':'')+'</div>';
  }
  if(!supported)return;
  const slot=view.querySelector("#core-python-workspace"),inventory=view.querySelector("#core-inventory");
  if(coreController){coreController.attach(slot);coreInventory.attach(inventory);return;}
  if(coreLoadError){
    for(const control of [slot,inventory])if(control)control.textContent="Core setup controls could not load. Reopen the app to try again.";
    return;
  }
  coreModule??=Promise.all([import("./core-python-workspace.mjs"),import("./core-inventory.mjs")]).then(([workspace,discovery])=>{
    const setup={invoke,channel:()=>new window.__TAURI__.core.Channel(),
      owns:s=>nativeCoreSetup(state)&&ownsCurrentControl(s,"core-setup"),interactive:()=>!document.querySelector("dialog[open]")};
    coreController=workspace.createCoreWorkspace(setup);
    coreInventory=discovery.createCoreInventory({...setup,canReviewInference:nativeOwnerSupported});
    if(state.view==="core-setup"&&routeFromLocation()==="core-setup"&&nativeCoreSetup(state)){
      coreController.attach(view.querySelector("#core-python-workspace"));
      coreInventory.attach(view.querySelector("#core-inventory"));
    }
  },()=>{coreLoadError=true;if(state.view==="core-setup"&&routeFromLocation()==="core-setup")syncCoreSetup();});
}
let trainingDataController=null,trainingRunController=null,trainingDataModule=null,trainingDataKey=null,trainingDataLoadError=false;
function trainingDataSupported(){
  return state.startup==="ready"&&state.platform==="linux"&&state.sandbox==="native"&&state.nativeTrainingDataSupported;
}
function syncTrainingData(){
  const supported=trainingDataSupported(),key=supported?"supported":state.startup==="loading"?"loading":"unavailable";
  if(renderedRoute!=="training-data"||trainingDataKey!==key){
    trainingDataController?.attach(null);trainingRunController?.attach(null);trainingDataKey=key;
    view.innerHTML=chapter("05","Guided setup / training","Local model training",
      "Review local dataset bytes, verify the supported training recipe, and start or resume a native job.")
      +(supported?'<section class="surface summary" id="training-data" aria-label="Dataset preparation"><p role="status">Opening dataset controls…</p></section><section class="surface summary" id="training-run" aria-label="Native model training"><p role="status">Opening training controls…</p></section>'
      :'<section class="surface summary"><h2>Dataset preparation unavailable</h2><p>Dataset preparation and the supported native training recipe are available in the Linux x86-64 app. It does not run on Windows, WSL or Flatpak.</p></section>')
      +'<div class="actions"><a href="#core-setup">Back to Core setup</a></div>';
  }
  if(!supported)return;
  const slot=view.querySelector("#training-data");
  if(trainingDataController){trainingDataController.attach(slot);trainingRunController.attach(view.querySelector("#training-run"));return;}
  if(trainingDataLoadError){slot.textContent="Dataset controls could not load. Reopen the app to try again.";return;}
  trainingDataModule??=Promise.all([import("./training-data.mjs"),import("./training-run.mjs")]).then(([data,run])=>{
    const controls={invoke,channel:()=>new window.__TAURI__.core.Channel(),
      owns:node=>trainingDataSupported()&&ownsCurrentControl(node,"training-data"),interactive:()=>!modal.open};
    trainingRunController=run.createTrainingRun({...controls,consumeDataset:id=>trainingDataController.consume(id)});
    trainingDataController=data.createTrainingData({...controls,onReceipt:receipt=>trainingRunController.setDataset(receipt)});
    if(state.view==="training-data"&&routeFromLocation()==="training-data"&&trainingDataSupported()){
      trainingDataController.attach(view.querySelector("#training-data"));
      trainingRunController.attach(view.querySelector("#training-run"));
    }
  },()=>{trainingDataLoadError=true;if(state.view==="training-data"&&routeFromLocation()==="training-data")syncTrainingData();});
}
function attachOwner(slot) {
  ownerSlot=slot;
  if(ownerInstaller){ownerInstaller.attach(slot);return;}
  if(!slot)return;
  ownerLoading??=import("./runtime-owner.mjs").then(module=>{
    ownerInstaller=module.createOwnerInstaller({invoke,channel:()=>new window.__TAURI__.core.Channel(),
      owns:node=>nativeOwnerSupported()&&ownsCurrentControl(node,"components")&&node===ownerSlot,interactive:()=>!modal.open,
      openModelSetup:()=>navigate("marketplace")});
    ownerInstaller.attach(ownerSlot);
  }).catch(()=>{if(ownerSlot)ownerSlot.textContent="The install controls could not load. Reopen this component to retry.";ownerLoading=null;});
}
function disposeCatalog() {
  attachOwner(null);
  catalogMount?.library.dispose();
  catalogMount=null;
}
function canSwitchTarget() {
  return !(state.wslSwitching || state.platform==="windows"&&state.probing || modelRoutes.busy() || state.hostBusy || state.job || state.checkCancellationPending || state.handoff || state.launching || state.terminalReceipt || modal.open || windowsView?.blocksSwitch());
}
function setGuideCheckpoint(scope,next) {
  if (!scope || scope!==activeScope() || state.wslSwitching || !validGuide(next)) return "refused";
  if (scope==="windows-native") return windowsView?.setGuide(next)??"refused";
  state.guide={...next};
  return saveGuide()?"saved":"sessionOnly";
}
const preferences=createPreferences({
  announce,
  getContext:()=>({platform:state.platform,sandbox:state.sandbox,target:state.windowsTarget,
    canChangeTarget:canSwitchTarget(),cli:state.startup==="ready"?{verify:true,benchmark:true,install:true}:null}),
  setRuntimeTarget:next=>selectWindowsTarget(next),
  getGuide:scope=>!scope||scope!==activeScope()?null:scope==="windows-native"?(windowsView?.guideState()??null):{...state.guide},
  resetGuide:scope=>setGuideCheckpoint(scope,emptyGuide()),restoreGuide:setGuideCheckpoint,
  openGuide:scope=>{if (!scope||scope!==activeScope()) return false; navigate("guide");return true;}
});
const operations=createOperations({
  invoke,createReceipt:()=>new window.__TAURI__.core.Channel(),announce,defaultsFor:scope=>preferences.defaultsFor(scope),
  requestCancellation:requestCheckCancellation,
  ownsReceiptFocus:()=>state.view==="checks"&&routeFromLocation()==="checks",
  beginObservation:()=>state.evidenceRevision,
  onObservation:(ticket,label,outcome,mode,structured)=>rememberObservation(ticket,label,outcome,mode,structured),
  reviewHost,receiptCurrent:(target,ticket)=>sameHost(state.observedTarget,target)&&(target?.kind!=="wsl2"||ticket===state.evidenceRevision),
  onActivityChange:()=>{state.hostBusy=operations.blocksHostActions();state.hostCheckEvidence=operations.runningEvidence();render();}
});
const savedInstallTarget=()=>preferences.defaultsFor(activeScope()).installTarget;
const terminalReview=createTerminalReview({state,view,modal,invoke,announce,render,canLaunch,scopeName,
  reviewHost,receiptCurrent:(target,ticket)=>sameHost(state.observedTarget,target)&&(target?.kind!=="wsl2"||ticket===state.evidenceRevision),scope:activeScope,focusIdentity,refocus,channel:()=>new window.__TAURI__.core.Channel(),
  installTarget:savedInstallTarget,liveRoute:routeFromLocation});
for (const type of ["change","input","submit","keydown","click"]) view.addEventListener(type,event=>{
  if (state.view==="preferences" && event.isTrusted && routeFromLocation()==="preferences") preferences.handle(event);
});
const checksView = createChecksView(view,() => state.view);
const rail = {
  links:new Map(Array.from(document.querySelectorAll("[data-route]"),link => [link.dataset.route,link])),
  platform:document.getElementById("platform"),
  version:document.getElementById("desktop-version"),
  connection:document.getElementById("connection"),
  label:document.getElementById("connection-label"),
  applied:{},
  active:null
};
let noticeNode = null;
let renderedNotice = null;

function writeText(node,text) {
  if (node.textContent !== text) node.textContent = text;
}

// These fixed chrome nodes have one writer. Compare their last applied
// values while still computing live runtime information for every route.
function syncRailText(key,text) {
  if (rail.applied[key]===text) return;
  writeText(rail[key],text);
  rail.applied[key]=text;
}

function syncRail() {
  if (rail.active !== state.view) {
    rail.links.get(["first-answer","core-setup","training-data"].includes(rail.active)?"guide":rail.active)?.removeAttribute("aria-current");
    rail.links.get(["first-answer","core-setup","training-data"].includes(state.view)?"guide":state.view)?.setAttribute("aria-current",["first-answer","core-setup","training-data"].includes(state.view)?"location":"page");
    const wasInference=modelRoutes.includes(rail.active), inferenceCurrent=modelRoutes.includes(state.view);
    if (wasInference!==inferenceCurrent) inferenceNav.toggleAttribute("data-current",inferenceCurrent);
    if (wasInference||inferenceCurrent) {
      const disclosure=inferenceNav.querySelector("summary");
      if (inferenceCurrent) disclosure.setAttribute("aria-description","Current section: "+routeTitles[state.view]);
      else disclosure.removeAttribute("aria-description");
    }
    rail.active = state.view;
  }
  syncRailText("platform",state.platform === "windows" ? (nativeSelected()?"Windows (this PC)":"Windows / WSL")
    : state.platform === "linux" ? (state.sandbox === "flatpak" ? "Linux / Flatpak" : "Linux workstation") : "Workstation");
  syncRailText("version",state.version ? "Desktop " + state.version : "Rusty Stack");
  const native=nativeSelected()?windowsView?.checksButtonInfo(state.view):null;
  const connection = native ? (native.tone==="ok"?"available":native.tone==="gold"?"unavailable":"loading")
    : state.probing ? "loading" : state.runtime.available === true ? "available" : state.runtime.available === false ? "unavailable" : "loading";
  if (rail.applied.connection!==connection) {
    if (rail.connection.dataset.state !== connection) rail.connection.dataset.state = connection;
    rail.applied.connection=connection;
  }
  syncRailText("label",native?.title ?? runtimeTitle(state));
}

function syncNotice() {
  if (!state.notice) {
    noticeNode?.remove();
    noticeNode = renderedNotice = null;
  } else if (state.notice !== renderedNotice || !noticeNode?.isConnected) {
    noticeNode?.remove();
    noticeNode = document.createElement("div");
    noticeNode.className = "spaced-notice";
    noticeNode.innerHTML = banner(state.notice.title,state.notice.detail,
      '<button type="button" class="button ghost" data-action="dismiss">Dismiss notice</button>',state.notice.error,{alert:state.notice.alert!==false});
    view.prepend(noticeNode);
    renderedNotice = state.notice;
  }
}

function setDisabled(button,value) {
  if (button.disabled !== value) button.disabled = value;
}

function syncRefresh(button) {
  // The label is a text node after the decorative icon; do not replace either.
  writeText(button.lastChild,refreshLabel(state));
  setDisabled(button,refreshDisabled(state));
}

let renderedInventory=null, renderedOwnerSupported=null, renderedActivityRoute, renderedGuideSaveFailed, renderedWelcomeReady;
const overviewRoots=["control-room-head","signal-console","workspace-rack","orientation"];
function canReuseOverview() {
  return state.startup==="ready" && state.platform==="linux" && state.sandbox==="native"
    && state.observedTarget?.kind==="linux" && canRunChecks(state) && state.hostCheckEvidence===null
    && !modelRoutes.busy() && !state.workspaceInventory && !state.notice && !modal.open;
}
function parkOverview() {
  if (renderedRoute!=="overview" || overviewTouched || renderedInventory || noticeNode?.isConnected
      || !canReuseOverview() || view.childNodes.length!==overviewRoots.length) return null;
  const nodes=Array.from(view.childNodes);
  if (!nodes.every((node,index)=>node.classList?.contains(overviewRoots[index]))) return null;
  return {nodes,target:state.observedTarget,evidence:state.evidenceRevision};
}
function parkCatalog() {
  if (!canReuseOverview() || renderedRoute!=="components" || catalogTouched || ownerSlot ||
      state.selected.size || state.query || state.category || noticeNode?.isConnected ||
      catalogMount?.source!==state.catalog || view.childNodes.length!==1 ||
      !view.firstChild.classList?.contains("component-library")) return null;
  const retained=catalogMount.library.retentionSnapshot();
  if (!retained) return null;
  return {nodes:[view.firstChild],retained,source:state.catalog,target:state.observedTarget,
    evidence:state.evidenceRevision,notice:catalogMount.notice};
}
function syncOverview() {
  if (renderedRoute!=="overview" && parkedOverview) {
    const {nodes,target,evidence}=parkedOverview;
    parkedOverview=null; // A direct return consumes the only parked shell.
    if (target===state.observedTarget && evidence===state.evidenceRevision
        && canReuseOverview() && nodes.every(node=>node.parentNode===null)) {
      view.replaceChildren(...nodes);
      return;
    }
  }
  const activity=overviewActivity(state);
  const guideSaveFailed=hostGuideSaveFailed();
  const welcomeReady=guideCheckpointState()==="ready";
  if (renderedRoute !== "overview") {
    view.innerHTML = overview(state,state.platform==="windows"?targetPicker():"",activity,{
      guideStorageNotice:guideSaveFailed?guideSaveFailure:"",welcomeDismissDisabled:!welcomeReady
    });
    overviewTouched=false;
    renderedGuideSaveFailed=guideSaveFailed;
    renderedOwnerSupported=nativeOwnerSupported();
    renderedWelcomeReady=welcomeReady;
    renderedInventory=overviewInventory(state);
    renderedActivityRoute=activity.route;
    return;
  }
  if(renderedOwnerSupported!==nativeOwnerSupported()){
    renderedOwnerSupported=nativeOwnerSupported();
    const setupLink=view.querySelector("#overview-owner-runtime");if(setupLink)setupLink.hidden=!renderedOwnerSupported;
  }
  const target=scopeName(state);
  for (const node of view.querySelectorAll("[data-signal-target]")) writeText(node,target);
  const {step,skipped,finished}=state.guide;
  const row=view.querySelector("#overview-guide-row");
  writeText(row.querySelector("strong"),finished?"Reopen the guide":skipped||step?"Resume guided setup":"Open guided setup");
  writeText(row.querySelector(".task-detail"),finished?"Reopen":"Step "+(step+1)+" of "+guideSteps.length);
  writeText(view.querySelector("#overview-guide-title"),finished?"Verify what’s installed":guideTitles(state)[step]);
  const doneNote=view.querySelector("#completed-guide-note");if (doneNote.hidden===finished) doneNote.hidden=!finished;
  writeText(view.querySelector("#session-guide-position"),finished?"Guide complete":(step+1)+" of "+guideSteps.length+" steps");
  const welcome=view.querySelector(".orientation");
  if (welcome.hidden!==Boolean(finished||skipped||step)) welcome.hidden=Boolean(finished||skipped||step);
  if (renderedWelcomeReady!==welcomeReady) {
    welcome.querySelector('[data-action="pause-intro"]').disabled=!welcomeReady;
    renderedWelcomeReady=welcomeReady;
  }
  if (renderedGuideSaveFailed!==guideSaveFailed) {
    if (guideSaveFailed) row.insertAdjacentHTML("afterend",overviewGuideStorage(guideSaveFailure));
    else view.querySelector("#overview-guide-storage")?.remove();
    row.setAttribute("aria-describedby",guideSaveFailed?"session-guide-position overview-guide-storage":"session-guide-position");
    renderedGuideSaveFailed=guideSaveFailed;
  }
  const coreLink=view.querySelector("#overview-core-setup");
  if(coreLink&&coreLink.hidden===nativeCoreSetup(state))coreLink.hidden=!nativeCoreSetup(state);
  const visibleInventory=overviewInventory(state),inventory=visibleInventory??noInventory();
  let removedFocusedInventory=false;
  if (visibleInventory!==renderedInventory) {
    const panel=view.querySelector("#overview-inventory-items"),active=document.activeElement;
    const ownedSummary=panel.contains(active)&&active.matches(".inventory-details > summary");
    renderedInventory=visibleInventory;
    updateInventoryEvidence(panel,visibleInventory);
    removedFocusedInventory=ownedSummary&&!active.isConnected;
  }
  writeText(view.querySelector("#overview-inventory-reading"),inventory.label);
  writeText(view.querySelector("#overview-inventory-description"),inventory.detail);
  writeText(view.querySelector("#overview-activity-label"),activity.label);
  writeText(view.querySelector("#overview-activity-detail"),activity.detail);
  if (renderedActivityRoute!==activity.route) {
    const action=overviewActivityAction(activity.route), link=view.querySelector("#overview-activity-link");
    link.setAttribute("href",action.href);
    writeText(link,action.label);
    writeText(view.querySelector("#overview-activity-kicker"),action.kicker);
    renderedActivityRoute=activity.route;
  }
  setDisabled(view.querySelector('[data-check="verify"]'),!canRunChecks(state));
  const cancel=view.querySelector("#overview-cancel-check"), wasVisible=!cancel.hidden;
  const retireFocusedCancel=!state.job && wasVisible && document.activeElement===cancel;
  if (wasVisible!==Boolean(state.job)) cancel.hidden=!state.job;
  if (state.job) {
    const {pending,label}=quickCheckProgress(state.job), unavailable=String(pending);
    if (cancel.getAttribute("aria-disabled")!==unavailable) cancel.setAttribute("aria-disabled",unavailable);
    writeText(cancel,label);
  } else if (wasVisible) {
    cancel.removeAttribute("aria-disabled");
    writeText(cancel,"Cancel check");
  }

  const badge = document.getElementById("overview-runtime-state");
  const tone = runtimeBadgeClass(state);
  if (badge.className !== tone) badge.className = tone;
  writeText(badge,runtimeTitle(state));
  writeText(document.getElementById("overview-runtime-description"),state.runtime.detail);
  writeText(document.getElementById("overview-catalog-count"),overviewCatalogLabel(state));
  if (state.platform==="windows" && !view.querySelector("#windows-execution-target")) {
    const slot=view.querySelector("#session-target");
    slot.className="target-control";slot.innerHTML=targetPicker();
  }
  const picker=view.querySelector("#windows-execution-target");
  if (picker) setDisabled(picker,!canSwitchTarget());
  syncRefresh(view.querySelector('[data-action="refresh"]'));
  // Only a disappearing disclosure that actually held focus needs a new
  // target. A raw route change can arrive before its view is unmounted.
  if (removedFocusedInventory && document.activeElement===document.body && !modal.open &&
      state.view==="overview" && routeFromLocation()==="overview") view.focus({preventScroll:true});
  // A settled check retires this visit's Stop control. An acknowledgement
  // alone keeps it mounted, and focus elsewhere still belongs to the user.
  if (retireFocusedCancel && !modal.open && routeFromLocation()==="overview") return view;
}

const guideProgressButtons='[data-step],[data-action="skip"],[data-action="finish"]';
const guideRetrySelector='[data-action="guide-retry"]';
const guideRetryMessage="Retrying the desktop connection…";
const guideCheckpointMessages=Object.freeze({
  waiting:"Waiting for Rusty Stack to load your guide progress.",
  changing:"Waiting for the execution target to change. Guide progress stays with its target.",
  error:"The desktop connection did not open. Retry the connection to continue this guide.",
  unknown:"Rusty Stack could not identify this guide’s target. Reopen the app to try again."
});
function guideCheckpointState() {
  if (state.startup==="error") return "error";
  if (state.startup!=="ready") return "waiting";
  if (state.wslSwitching) return "changing";
  const scope=activeScope();
  if (scope==="flatpak-host" || (state.sandbox==="native" && (scope==="linux"||scope==="wsl2"))) return "ready";
  return "unknown";
}
function canChangeGuideCheckpoint() {
  // The acknowledged scope and the visible lesson must both have caught up.
  // In particular, the Windows controller may still be loading asynchronously.
  return guideCheckpoint==="ready" && guideCheckpointState()==="ready";
}

function syncGuide() {
  const step = state.guide.step;
  const scope = scopeName(state);
  const checkpoint=guideCheckpointState();
  const previousCheckpoint=guideCheckpoint;
  const saveFailed=hostGuideSaveFailed();
  // An asynchronously restored checkpoint can replace the focused pending
  // Continue. A matching data-step on the new sidebar is not that control.
  let restoreHeading=renderedRoute==="guide" && guideStep!==step &&
    guideCheckpoint!=="ready" && checkpoint==="ready" &&
    view.contains(document.activeElement) && document.activeElement.matches(guideProgressButtons);
  if (renderedRoute !== "guide" || guideStep !== step || guideCoreMode!==nativeCoreSetup(state)) {
    guideCoreMode=nativeCoreSetup(state);
    view.innerHTML = guide(state,step===finalStep&&checkpoint==="ready"?savedInstallTarget():null,saveFailed);
    guideStep = step;
    guideScope = scope;
    guideCheckpoint = null;
    guideLessonSaveFailed=saveFailed;
  } else if (guideLessonSaveFailed!==saveFailed) {
    if (saveFailed) view.querySelector("#guide-step-title").insertAdjacentHTML("afterend",hostGuideStorage());
    else view.querySelector("#host-guide-storage")?.remove();
    guideLessonSaveFailed=saveFailed;
  }
  if (guideCheckpoint!==checkpoint) {
    const ready=checkpoint==="ready";
    const status=view.querySelector("#guide-checkpoint-status");
    const box=view.querySelector("#guide-checkpoint");
    const retry=view.querySelector(guideRetrySelector);
    const retrying=checkpoint==="waiting" && retry===guideRetry;
    const message=ready?"":retrying?guideRetryMessage:guideCheckpointMessages[checkpoint];
    box.hidden=ready;
    writeText(status,message);
    // The checkpoint remains readable and described by its controls. Only
    // the shared region announces actual transitions in the current Guide.
    if (renderedRoute==="guide" && previousCheckpoint!==checkpoint &&
        (checkpoint==="changing"||checkpoint==="unknown") && routeFromLocation()==="guide") announce(message);
    retry.hidden=checkpoint!=="error"&&!retrying;
    if (retrying) {
      retry.setAttribute("aria-disabled","true");
      retry.setAttribute("aria-describedby",status.id);
    } else {
      retry.removeAttribute("aria-disabled");
      retry.removeAttribute("aria-describedby");
    }
    setDisabled(view.querySelector("#host-guide-step"),!ready);
    for (const button of view.querySelectorAll(guideProgressButtons)) {
      // Keep Continue and Pause keyboard-focusable while the same lesson
      // binds to its target. Only their availability changes, not their nodes.
      if (ready) {
        button.removeAttribute("aria-disabled");
        button.removeAttribute("aria-describedby");
      } else {
        button.setAttribute("aria-disabled","true");
        button.setAttribute("aria-describedby",status.id);
      }
    }
    guideCheckpoint=checkpoint;
  }
  if (!nativeCoreSetup(state) && step === 0 && guideScope !== scope) {
    const list=view.querySelector("#guide-platform-list");
    const tips=guidePlatformList(state);
    list.innerHTML=tips;
    if (list.hidden!==!tips) list.hidden=!tips;
    if (state.platform==="windows" && !view.querySelector("#windows-execution-target")) {
      list.insertAdjacentHTML("beforebegin",targetPicker());
    }
    guideScope = scope;
  }
  if (step === 0 && state.platform==="windows") {
    const selector=view.querySelector("#windows-execution-target");
    if (selector) setDisabled(selector,!canSwitchTarget());
  }
  if (step===finalStep) {
    const available=systemBenchmarksConnected(state);
    const benchmarkLink=view.querySelector("#guide-benchmark-next");
    const benchmarkUnavailable=view.querySelector("#guide-benchmark-unavailable");
    if (benchmarkLink.hidden===available) {
      if (!available&&benchmarkLink.contains(document.activeElement)&&routeFromLocation()==="guide")
        restoreHeading=true;
      benchmarkLink.hidden=!available;
    }
    if (benchmarkUnavailable.hidden!==available) benchmarkUnavailable.hidden=available;
  }
  if (nativeCoreSetup(state)||(step !== 1 && step !== finalStep)) return restoreHeading;
  const action = step === 1 ? "setup" : "install";
  const terminal = view.querySelector('[data-terminal="' + action + '"]');
  setDisabled(terminal,!canLaunch(state,action));
  if (step === 1) {
    const refresh = view.querySelector('[data-action="refresh"]');
    const banner = refresh.closest(".banner");
    writeText(banner.querySelector("strong"),runtimeTitle(state));
    writeText(banner.querySelector("p"),state.runtime.detail);
    syncRefresh(refresh);
  }
  const note = document.getElementById("guide-terminal-note");
  const text = guideTerminalNote(state,action);
  const hidden = !text;
  if (note.hidden !== hidden) note.hidden = hidden;
  writeText(note,text);
  return restoreHeading;
}

function syncFirstAnswer() {
  if(!firstAnswerGuide) {
    if(renderedRoute!=="first-answer") {
      view.innerHTML=chapter("04","Field guide / optional",routeTitles["first-answer"],"")
        +'<p id="first-answer-loading" role="status"></p>';
      writeText(view.querySelector("#first-answer-loading"),firstAnswerLoad==="failed"
        ?"The first-answer guide could not open. Reopen Rusty Stack to try again."
        :"Opening the optional walkthrough…");
    }
    firstAnswerLoad??=import("./first-answer.mjs").then(module=>{
      firstAnswerGuide=module.firstAnswerGuide;
      mountFirstAnswerDependencies=module.mountFirstAnswerDependencies;
      if(state.view==="first-answer") {
        // The loading placeholder has no target scope. Always paint the
        // first loaded lessons, using the CURRENT target at resolution.
        firstAnswerPresentation=null;
        render();
      }
    },()=>{
      firstAnswerLoad="failed";
      const loading=view.querySelector("#first-answer-loading");
      if(state.view==="first-answer"&&loading) writeText(loading,
        "The first-answer guide could not open. Reopen Rusty Stack to try again.");
    });
    return;
  }
  const context=inferenceContext();
  const {scope,enabled,unavailableReason,installSupported}=context;
  const previous=firstAnswerPresentation;
  const unsafeCleanup=context.restartRequired||context.cleanupPending;
  if(renderedRoute!=="first-answer"||!previous||previous.scope!==scope||
      previous.enabled!==enabled||previous.unavailableReason!==unavailableReason||
      previous.installSupported!==installSupported||previous.unsafeCleanup!==unsafeCleanup) {
    firstAnswerControls?.dispose();firstAnswerControls=null;
    view.innerHTML=firstAnswerGuide(context);
    const binding={scope,enabled,unavailableReason,installSupported,unsafeCleanup};
    firstAnswerPresentation=binding;
    const article=view.querySelector("article.first-answer");
    if(installSupported&&article?.querySelector("[data-dependency-check]")){
      const visit=routeVisit;
      const owns=root=>root===article&&root.isConnected&&view.contains(root)&&
        state.view==="first-answer"&&routeFromLocation()==="first-answer"&&routeVisit===visit;
      firstAnswerControls=mountFirstAnswerDependencies(article,{invoke,channel:()=>new window.__TAURI__.core.Channel(),
        owns,readBinding:()=>owns(article)&&nativeOwnerSupported()&&firstAnswerPresentation===binding?binding:null,
        interactive:()=>!modal.open,openModelSetup:()=>{if(owns(article)&&!modal.open)navigate("marketplace");}
      });
    }
  }
}

function guideRetrySuccessor(active) {
  if (!view.contains(active)) return null;
  const skip=':is([data-action="skip"],[data-native-action="skip"])';
  if (active.matches('[data-guide-controls] [data-action="skip"]')) return '[data-guide-controls] '+skip;
  if (active.matches('.guide-card > .actions [data-action="skip"]')) return '.guide-card > .actions '+skip;
  if (active.matches('.guide-steps [data-step]')) {
    // A sidebar step keeps its original meaning; never match the card action.
    return '.guide-steps [data-step="'+CSS.escape(active.dataset.step)+'"]';
  }
  if (active.matches('.guide-card > .actions [data-step]')) {
    // Back and Continue are relative to their lesson, not the sidebar index.
    const direction=Number(active.dataset.step)-guideStep;
    if (direction===-1||direction===1) return '.guide-card > .actions [data-step="'+(state.guide.step+direction)+'"]';
  }
  return null;
}

function render(quickCheckLauncher=null,navigating=false,landingAfterMount=false) {
  // Off-route evidence, Guide, catalog or activity updates must never
  // reveal a parked copy. Regular rendering retires it before any work.
  if (!navigating) parkedOverview=parkedCatalog=null;
  const active = document.activeElement;
  // Navigation explicitly lands on main; an identity from the departing
  // route is not a request to restore a control on the next page.
  const saved = landingAfterMount ? null : focusIdentity(active);
  let restoreGuideHeading=false, quickCheckFocus=null;
  // Retry belongs to the exact mounted button, never a later Guide visit.
  if (guideRetry && (state.view!=="guide" || routeFromLocation()!=="guide" || !view.contains(guideRetry))) guideRetry=null;
  const retryRecovered=guideRetry!==null && state.startup==="ready";
  const restoreRetryHeading=retryRecovered && active===guideRetry;
  const successor=retryRecovered && !restoreRetryHeading?guideRetrySuccessor(active):null;
  if (state.startup!=="loading") guideRetry=null;
  syncRail();
  if(state.view!=="core-setup"&&renderedRoute==="core-setup"){coreController?.attach(null);coreInventory?.attach(null);corePresentation=null;}
  if(state.view!=="training-data"&&renderedRoute==="training-data"){trainingDataController?.attach(null);trainingRunController?.attach(null);trainingDataKey=null;}
  if (state.view!=="first-answer"&&firstAnswerControls){firstAnswerControls.dispose();firstAnswerControls=null;}
  if (state.view !== "checks") checksView.reset();
  if (state.view!=="checks" || nativeSelected()) operations.unmount();
  if (state.view!=="preferences" && renderedRoute==="preferences") preferences.unmount();
  if (!modelRoutes.includes(state.view)) modelRoutes.leave(state.view);
  if (modelRoutes.includes(state.view)) {
    disposeCatalog();
    windowsView?.leaveRoute();
    modelRoutes.show(state.view,state.platform,state.sandbox,inferenceContext());
  } else if (state.view==="core-setup") {
    disposeCatalog();windowsView?.leaveRoute();syncCoreSetup();
  } else if (state.view==="training-data") {
    disposeCatalog();windowsView?.leaveRoute();syncTrainingData();
  } else if (state.view==="first-answer") {
    disposeCatalog();
    windowsView?.leaveRoute();
    syncFirstAnswer();
  } else if (state.view==="preferences") {
    disposeCatalog();
    windowsView?.leaveRoute();
    preferences.mount(view);
  } else if (nativeSelected()) {
    disposeCatalog();
    if (windowsView) {
      if (state.view==="checks") checksView.update(state,windowsView);
      else windowsView.mount(state.view);
    } else {
      view.innerHTML='<header class="page-head"><h1 id="page-title">'+routeTitles[state.view]+'</h1></header>'
        +'<section class="surface summary"><h2>Native setup unavailable</h2><p class="quiet">'
        +'The native Windows workspace could not load. Existing WSL 2 remains a separate target.</p>'+targetPicker()+'</section>';
    }
  } else if (state.view === "components") syncCatalog();
  else {
    disposeCatalog();
    if (state.view === "checks") {
      quickCheckFocus=checksView.update(state,null,modelRoutes.setupChecksActive());
      if (state.job&&quickCheckLauncher===active&&view.contains(quickCheckLauncher)) {
        quickCheckFocus=view.querySelector("#operation-title");
      }
      const slot=view.querySelector("#host-operations-slot");
      const scope=activeScope();
      if (slot && scope) {
        operations.update({scope,corePython:nativeCoreSetup(state),targetLabel:scopeName(state),ready:!state.probing&&state.runtime.available===true,
          terminal:state.capabilities.terminal===true,
          blocked:Boolean(state.wslSwitching || (scope==="wsl2"&&(state.probing||needsWslReview(state))) ||
            state.inferenceBusy||state.job||state.checkCancellationPending||state.handoff||state.launching||state.terminalReceipt),
          catalog:state.catalog});
        operations.mount(slot);
      }
    }
    else if (state.view === "overview") quickCheckFocus=syncOverview();
    else restoreGuideHeading=syncGuide();
  }
  renderedRoute = state.view;
  syncRocmReview();
  syncNotice();
  // A mounted Continue/Back can share a data-step with the guide sidebar.
  // Resolve by selector only if the original can no longer retain focus.
  const replacement=successor && !active.isConnected?view.querySelector(successor):null;
  // A longer restored lesson can put the equivalent control below the fold.
  if (replacement) replacement.focus();
  if (!replacement || document.activeElement!==replacement) {
    if (restoreGuideHeading||restoreRetryHeading) (view.querySelector("#guide-step-title")??view).focus();
    // A completion can run between changing the hash and handling hashchange.
    // Neither a Quick Checks result nor fallback focus belongs to the departing route.
    else if (state.view!=="checks"||routeFromLocation()==="checks") {
      if (quickCheckFocus===view) view.focus({preventScroll:true});
      else if (quickCheckFocus) quickCheckFocus.focus();
      else if (saved && (active !== document.activeElement || active.disabled)) refocus(saved);
    }
  }
}

function announce(text) {
  announcement.textContent = text;
}

function navigate(target) {
  if (state.view === target) {
    view.focus({preventScroll:true});
  } else {
    location.hash = target;
  }
}
function syncRoute(guideInstall=null) {
  const next = routeFromLocation();
  if (next === state.view) return;
  const from = state.view;
  terminalReview.leaveRoute();
  windowsView?.leaveNativeReview();
  if (from==="overview" && next==="components") parkedOverview=parkOverview();
  else if (from!=="components" || next!=="overview") parkedOverview=null;
  if (from==="components" && next==="overview") parkedCatalog=parkCatalog();
  else if (from!=="overview" || next!=="components") parkedCatalog=null;
  state.view = next;
  ++routeVisit;
  view.setAttribute("aria-label",routeTitles[next]);
  const desktop = fixedChrome.matches;
  // On the native Linux workbench, do not ask the engine to scroll or
  // focus the departing catalog (or Workspace) immediately before removing
  // it. The catalog may still have a pending layout after revealing rows.
  // Commit the destination synchronously first; never defer user input.
  const landAfterMount=desktop && state.platform==="linux" && state.sandbox==="native" && !modal.open
    && ((from==="components" && next==="overview") || (from==="overview" && next==="components"));
  if (!landAfterMount) {
    if (desktop) workbenchScroll.scrollTop = 0;
    view.focus({preventScroll:true});
  }
  render(null,true,landAfterMount);
  if (landAfterMount) workbenchScroll.scrollTop = 0;
  else if (!desktop) window.scrollTo(0,0);
  // An already focused main still has a new destination name. Reaffirm it
  // after commit on this path, just as the ordinary pre-render path does.
  if (!guideInstall && (landAfterMount || document.activeElement!==view) && !modal.open) view.focus({preventScroll:true});
  checksView.routeArrived(from,next,document.activeElement===view);
  if (guideInstall && from==="guide" && next==="checks" && !modal.open && document.activeElement===view &&
      routeFromLocation()===next && activeScope()===guideInstall.scope && state.evidenceRevision===guideInstall.evidence) {
    const destination=view.querySelector("#host-op-environment");
    if (destination && !destination.disabled && !destination.closest("[hidden]")) destination.focus();
  }
}
window.addEventListener("hashchange", () => syncRoute());

function displayError(err, fallback) {
  const text = typeof err === "string" ? err : typeof err?.message === "string" ? err.message : "";
  return text.trim() || fallback;
}

function acceptWslView(view) {
  if (!Number.isSafeInteger(view) || view<=state.wslView) return false;
  state.wslView=view;
  return true;
}
function disconnectWsl() {
  if (pendingWslDisconnect) return pendingWslDisconnect;
  const pending = invoke("wsl_disconnect").then(acceptWslView,()=>false);
  pendingWslDisconnect=pending;
  void pending.then(()=>{ if (pendingWslDisconnect===pending) pendingWslDisconnect=null; });
  return pending;
}
function adoptHost(raw) {
  const target=scopeTarget(raw,activeScope()),changed=!sameHost(state.observedTarget,target);
  if (!target && activeScope()==="wsl2") void disconnectWsl();
  if (changed||!target) {
    state.workspaceInventory=null;state.workspaceActivity=null;state.result=null;state.notice=null;
    operations.clearHostEvidence();
  }
  state.observedTarget=target;
  return {target,changed};
}
function reviewHost(target,ticket) {
  if (activeScope()!=="wsl2") return;
  if (state.probing||ticket!==state.evidenceRevision) throw new Error("The execution target was rechecked. Close this review, refresh the connection and review again.");
  if (target && !sameHost(state.observedTarget,target)) {
    adoptHost(target);++state.evidenceRevision;
    unknownConnection("The default WSL distribution changed. Refresh the connection for the new target.");
    render();throw new Error("The default WSL distribution changed to "+target.distribution+". Nothing was launched. Close this review, refresh the connection and review again.");
  }
}
function unknownConnection(detail) {
  state.runtime={available:null,detail};
  state.capabilities={terminal:false,cargo:false};
}
function useProbe(result) {
  const {target}=adoptHost(result?.target);
  if (!target) {
    state.runtime={available:false,detail:result?.runtime?.available===false?result.runtime.detail:"The current execution target could not be identified. Refresh the connection before relying on results."};
    state.capabilities={terminal:false,cargo:false};
    return;
  }
  if (typeof result.runtime?.available!=="boolean"||typeof result.runtime.detail!=="string"||
      typeof result.capabilities?.terminal!=="boolean"||typeof result.capabilities.cargo!=="boolean") {
    unknownConnection("The host returned an incomplete availability check. Refresh the connection.");return;
  }
  state.runtime=result.runtime;
  state.capabilities=result.capabilities;
}

async function connect() {
  let guideWait="";
  if (state.view==="guide" && routeFromLocation()==="guide") {
    if (renderedRoute===null) guideWait=guideCheckpointMessages.waiting;
    else if (guideRetry && view.contains(guideRetry)) guideWait=guideRetryMessage;
  }
  state.startup = "loading";
  state.runtime = {available:null, detail:"Waiting for the desktop runtime."};
  render();
  let waitingReceipt=null;
  if (guideWait) {
    announce(guideWait);
    waitingReceipt=announcement.firstChild;
  }
  try {
    const context = await invoke("startup");
    state.startup = "ready";
    state.platform = context.platform;
    state.sandbox = context.sandbox;
    state.version = context.version;
    state.nativePythonWorkspaceSupported=context.nativePythonWorkspaceSupported===true;
    state.nativeTrainingDataSupported=context.nativeTrainingDataSupported===true;
    state.nativeInferenceSupported=typeof context.nativeInferenceSupported==="boolean"?context.nativeInferenceSupported:null;
    if(context.inferenceRestartRequired===true){
      state.inferenceActivity="restartRequired";state.inferenceBusy=true;
    } else if(context.inferenceCleanupPending===true&&state.inferenceActivity!=="restartRequired"){
      state.inferenceActivity="cleanupPending";state.inferenceBusy=true;
    }
    if (state.platform==="windows") {
      state.windowsTarget=readWindowsTarget();
      state.wslView=context.wslView;
    }
    if (!nativeSelected()) state.guide=readGuide(activeScope());
    state.catalog = context.catalog;
    state.runtime = context.runtime;
    state.capabilities = {...state.capabilities, ...context.capabilities};
    if (needsWslReview(state)) unknownConnection(wslReviewDetail);
    if (state.platform==="windows") {
      try {
        const {createWindowsNativeView}=await import("./windows-native.mjs");
        windowsView=createWindowsNativeView({startup:context.windowsNative,invoke,
          channel:()=>new window.__TAURI__.core.Channel(),view,modal,active:nativeSelected,
          render,announce,navigate,targetPicker,canSwitchTarget,currentRoute:routeFromLocation});
      } catch (error) {
        windowsView=null;
        console.error(displayError(error,"The native Windows workspace could not load."));
      }
    }
    // A remembered Windows target is a view preference, never consent to
    // start or reconnect to a guest. Linux and Flatpak retain automatic probe.
    const probing = state.platform==="windows" ? undefined : refresh();
    if (state.platform==="windows") render();
    // A normal cold Workspace still loads no inference code or channel.
    // Only a replaced renderer with remaining owned work needs this observer.
    if(state.inferenceActivity==="cleanupPending")void modelRoutes.observePreviousInference();
    // Retire only this startup's pending text. A newer scope/probe/action
    // may already own the shared live region, even if its copy is similar.
    if (waitingReceipt?.parentNode===announcement) waitingReceipt.remove();
    if (context.smokeRequired === true) {
      await new Promise(resolve => requestAnimationFrame(resolve));
      const componentCount = new Set(state.catalog.map(item => item.id)).size;
      try { await invoke("ui_ready",{componentCount}); }
      catch (err) { console.error(displayError(err,"Could not signal native desktop readiness.")); }
    }
    await probing;
  } catch (err) {
    state.startup = "error";
    state.runtime = {available:false,detail:displayError(err,"Could not open a desktop connection.")};
    render();
    announce(routeFromLocation()==="guide"?guideCheckpointMessages.error:"Desktop connection unavailable.");
  }
}

async function refresh(allowWslReview=false) {
  if (nativeSelected()) { windowsView?.handle("discover"); return; }
  if (state.probing||state.wslSwitching) return;
  if (state.startup !== "ready") {
    if (state.startup === "error") await connect();
    return;
  }
  const review=needsWslReview(state);
  if (review&&!allowWslReview) return;
  // Startup binds the Guide once; its subsequent probe cannot restore an
  // earlier Retry or another control after the user moves focus.
  const origin = {route:state.view, focus:guideRetry?null:focusIdentity()};
  const request=++legacyProbeRevision;
  if (activeScope()==="wsl2") {
    // A new resolution supersedes in-flight checks even across A → B → A. Fixed Linux hosts need no such barrier.
    ++state.evidenceRevision;state.result=null;operations.clearHostEvidence();
  }
  state.probing = true;
  state.runtime = {available:null,detail:review
    ? "Use the local Windows confirmation to review which WSL 2 distribution Rusty Stack may start."
    : "Looking for Cargo, a supported terminal and Rusty Stack in the target environment."};
  render();
  try {
    if (review) {
      if (pendingWslDisconnect && !await pendingWslDisconnect) throw new Error("The earlier WSL connection could not close. Reopen Rusty Stack and try again.");
      const outcome=await invoke("wsl_request_connection");
      if (request!==legacyProbeRevision) return;
      if (!acceptWslView(outcome?.view)) throw new Error("The WSL review was not returned to this view. Reopen Rusty Stack.");
      if (outcome.approved!==true) {
        unknownConnection(displayError(outcome.reason,"The WSL connection was not approved. Nothing was started."));
        return;
      }
    }
    const found=await invoke("probe_runtime");
    if (request!==legacyProbeRevision) return;
    useProbe(found);
  } catch (err) {
    if (request!==legacyProbeRevision) return;
    adoptHost(err?.target);
    state.runtime = {available:false,detail:displayError(err,"Runtime detection failed. Try refreshing.")};
    state.capabilities = {terminal:false,cargo:false};
  } finally {
    if (request!==legacyProbeRevision) return;
    state.probing = false;
    render();
    if (state.view === origin.route && document.activeElement === view) refocus(origin.focus);
    announce(runtimeTitle(state) + ".");
  }
}

function renderHiddenSelection({hiddenSelected,rows}) {
  let hidden=0;
  for (const id of state.selected) if (rows.get(id)?.visible===false) hidden++;
  if (hiddenSelected.hidden!==(hidden===0)) hiddenSelected.hidden=hidden===0;
  if (hidden) writeText(hiddenSelected,hidden+(hidden===1?" selection is":" selections are")+" hidden by filters.");
}

function renderSelection() {
  const mount=catalogMount;
  if (!mount) return;
  const {count,clear,review,conflicted} = mount;
  const selected = state.selected.size;
  const label = selected + " selected" + (selected ? " across all filters" : "");
  writeText(count,label);
  renderHiddenSelection(mount);
  setDisabled(clear,!selected);
  setDisabled(review,!selected || conflicted || !canLaunch(state,"update"));
}

function validateCatalogSelection() {
  const mount = catalogMount;
  if (!mount) return;
  const groups = new Map();
  for (const id of state.selected) {
    const row = mount.rows.get(id);
    const group = row?.item.exclusiveGroup;
    if (!group) continue;
    const names = groups.get(group);
    if (names) names.push(row.title);
    else groups.set(group,[row.title]);
  }
  const conflicts = [...groups.values()].filter(names => names.length > 1);
  const ownsPinned=nativeOwnerSupported()&&state.selected.has("llama-cpp");
  const message = (ownsPinned?". Rusty Llama is managed in its component inspector. Deselect it to review other updates; your other selections are kept.":"")+(conflicts.length ? ". Deselect all but one option " + (conflicts.length === 1 ? "from this group: " : "from each group: ")
    + conflicts.map(names => names.join(", ")).join("; ") + "." : "");
  if (mount.conflict.textContent !== message) {
    mount.conflict.textContent = message;
    if (message) mount.review.setAttribute("aria-describedby","selection-conflict");
    else mount.review.removeAttribute("aria-describedby");
  }
  mount.conflicted = conflicts.length > 0;
}

function legacyComponentDetails(entry) {
  const dependencies=entry.dependencies.map(id=>catalogMount.rows.get(id)?.title||id);
  return '<p class="library-detail-summary">Recorded by the bundled manifest. This is not a report of the current installation.</p>'
    +libraryFacts([["Component ID",entry.id],["Catalog version",entry.version||"Not reported"],
      ["Category",entry.label],["Validation tier",entry.validationTier||"Not reported"],
      ["Dependencies",dependencies.length?dependencies.join(", "):"None listed"],
      ["Minimum ROCm",entry.minRocmVersion?entry.minRocmVersion+" or later":"Not specified in the manifest"],
      ["Exclusive group",entry.exclusiveGroup],["Source","Bundled Rusty Stack manifest"]])
    +(entry.id==="llama-cpp"&&nativeOwnerSupported()?'<section id="runtime-owner-setup" aria-label="Rusty Llama setup"><p>Loading the local install controls…</p></section><section class="surface summary" data-rocm-plan aria-label="Matching ROCm dependency review"><p role="status">Opening dependency review controls…</p></section>':'')
    +'<p class="library-detail-summary">'+(entry.id==="llama-cpp"&&nativeOwnerSupported()
      ?"Use the reviewed installer above for this pinned release, not the legacy bulk updater."
      :"Use the row checkbox to add this component to Review updates. See Checks for workstation observations.")+'</p>'
    +'<div class="actions"><a class="button ghost" href="#checks"'
      +(entry.id==="llama-cpp"&&activeScope()==="linux"?' id="runtime-setup-checks"':'')
      +'>Open workstation checks</a></div>';
}

function syncCatalog() {
  if (!catalogMount) {
    const parked=parkedCatalog;
    parkedCatalog=null;
    const reused=parked && canReuseOverview() && parked.target===state.observedTarget &&
      parked.evidence===state.evidenceRevision && parked.source===state.catalog &&
      !state.query && !state.category && !state.selected.size && !ownerSlot &&
      parked.nodes.every(node=>node.parentNode===null);
    if (reused) view.replaceChildren(...parked.nodes);
    else view.innerHTML=libraryMarkup({
      description:"Find components in the bundled manifest, inspect requirements, and select updates to review.",
      searchLabel:"Search components",query:state.query,
      selection:'<div class="catalog-bar" id="catalog-bar">'+catalogBar(state)+'</div>',
      context:'<div class="spaced-banner" id="catalog-status" hidden></div>',
    });
    const library=createLibrary(view,legacyComponentDetails,(inspector,item)=>{
      attachOwner(item?.id==="llama-cpp"?inspector.querySelector("#runtime-owner-setup"):null);
      syncRocmReview();
    },reused?parked.retained:null);
    catalogTouched=false;
    catalogMount={
      library,rows:library.rows,source:reused?parked.source:null,notice:reused?parked.notice:"",conflicted:false,
      status:view.querySelector("#catalog-status"),count:view.querySelector("#selection-count"),
      conflict:view.querySelector("#selection-conflict"),hiddenSelected:view.querySelector("#library-hidden-selected"),
      clear:view.querySelector('[data-action="clear"]'),review:view.querySelector('[data-terminal="update"]'),
    };
  }
  const mount=catalogMount;
  if (mount.source!==state.catalog) {
    const items=indexCatalog(state.catalog);
    mount.library.replace(items,state.selected);
    if (state.startup==="ready") {
      for (const id of state.selected) if (!mount.rows.has(id)) state.selected.delete(id);
    }
    if (state.category&&!items.some(item=>item.category===state.category)) state.category="";
    mount.source=state.catalog;
    validateCatalogSelection();
  }
  const notice=catalogNotice(state);
  if (notice!==mount.notice) {
    mount.status.innerHTML=notice;
    mount.status.hidden=!notice;
    mount.notice=notice;
  }
  // Legacy details read only the mounted manifest. Row selection, replace
  // and filter already refresh or dismiss them when that input changes.
  filterCatalog(mount);
  renderSelection();
}

function filterCatalog(mount) {
  const empty=mount.rows.size?"No components match this search or category."
    :state.startup==="loading"?"Loading the local component catalog…"
    :state.startup==="error"?"The runtime did not load the component library. Select Refresh connection to try again."
    :"No catalog received from the desktop runtime.";
  mount.library.filter(state.query,state.category,empty);
}

function updateCatalogFilters() {
  const mount=catalogMount;
  if (!mount) return;
  filterCatalog(mount);
  // Filtering can hide checked rows but does not change selection or host access.
  renderHiddenSelection(mount);
}

function rememberObservation(ticket,label,outcome,mode,structured) {
  if (ticket!==state.evidenceRevision) return "stale";
  // The native check returns a typed, targetless cancellation if the stop
  // signal wins before resolving a target. It did not observe or lose a host.
  if (outcome.target===null && outcome.error?.kind==="canceled") {
    state.workspaceActivity={label,detail:"Cancelled before running on an execution target."};
    return "cancelled-before-target";
  }
  const {target,changed}=adoptHost(outcome.target);
  if (!target) {
    const reason=needsWslReview(state) ? wslReviewDetail : "The check could not identify its execution target. Refresh the connection.";
    unknownConnection(reason);
    state.workspaceActivity={label:"Execution target not identified",detail:"No installation status was recorded. "+reason};
    return "unknown";
  }
  if (changed) {
    ++state.evidenceRevision;
    unknownConnection("The execution target changed. Refresh the connection to check tools for this target.");
  }
  const record=observedCheck(label,outcome,mode,structured);
  state.workspaceActivity=record.activity;
  if (record.inventory) state.workspaceInventory=record.inventory;
  return "observed";
}

async function runCheck(kind,control) {
  const route=state.view;
  if ((route!=="overview" && route!=="checks") || !ownsCurrentControl(control,route) ||
      !Object.hasOwn(checkList,kind) || !canRunChecks(state)) return;
  // Only focus belongs to this visit. The check's host evidence may outlive it.
  const visit=routeVisit;
  const focus=route==="overview" && control===document.activeElement ? focusIdentity(control) : null;
  const job = {kind,evidence:state.evidenceRevision,cancelPending:false,cancelRequested:false,cancelError:""};
  state.job = job;
  state.result = null;
  render(route==="checks"?control:null);
  announce(checkList[kind].short + " started.");
  let result;
  try {
    const response = await invoke("run_check",{kind});
    result = {target:response.target,ok:typeof response.ok==="boolean"?response.ok:null, output:String(response.output ?? ""), diagnostics:String(response.diagnostics ?? ""),
      outputTruncated:response.outputTruncated === true, diagnosticsTruncated:response.diagnosticsTruncated === true,
      exitCode:response.exitCode};
  } catch (err) {
    result = {target:err?.target,error:err,ok:false, cancelled:err?.kind === "canceled", output:"", diagnostics:displayError(err,"The CLI did not run successfully."), exitCode:null};
  }
  state.job = null;
  const report=parseCheckResult(kind,result);
  const disposition=rememberObservation(job.evidence,checkList[kind].short,result,kind==="verify"?"core":null,report);
  if (disposition==="stale") {
    render();announce("The execution target was rechecked. The earlier check result was discarded.");return;
  }
  state.result=disposition==="observed"||disposition==="cancelled-before-target"?{kind,...result,report}
    :{kind,ok:false,report:null,output:"",diagnostics:"The execution target could not be identified. Refresh the connection.",exitCode:null};
  render();
  if (focus && visit===routeVisit && state.view===route && routeFromLocation()===route &&
      document.activeElement===view) refocus(focus);
  announce(checkList[kind].short + (state.result.cancelled ? " cancelled." : state.result.report || state.result.ok ? " finished." : " failed."));
}

// The backend cancellation request targets the current workstation slot.
// Until its reply settles, even a finished check cannot admit a successor.
async function requestCheckCancellation() {
  if (state.checkCancellationPending) return false;
  state.checkCancellationPending=true;
  try { return await invoke("cancel_check"); }
  finally { state.checkCancellationPending=false; }
}

function cancelCheck(control) {
  const route=state.view;
  if ((route!=="overview" && route!=="checks") || !ownsCurrentControl(control,route) ||
      control.closest("[hidden]")) return;
  // A trusted activation still belongs to the currently mounted Stop.
  const current=view.querySelector(route==="overview"?"#overview-cancel-check":'#operation [data-action="cancel"]');
  if (control!==current) return;
  const job = state.job;
  if (!job || job.cancelPending || job.cancelRequested) return;
  job.cancelPending = true;
  job.cancelError = "";
  const reply=requestCheckCancellation();
  render();
  void reply.then(accepted => {
    job.cancelRequested = accepted === true;
    if (job.cancelRequested && state.job===job) announce("Cancellation requested. Waiting for the check to stop.");
    if (!job.cancelRequested) job.cancelError = "The check may already be finishing.";
  }, err => {
    job.cancelError = displayError(err,"The check could not be cancelled.");
  }).finally(() => {
    job.cancelPending = false;
    render();
    if (state.job === job && job.cancelError) announce(job.cancelError);
  });
}

function selectWindowsTarget(next,control) {
  if (state.platform!=="windows" || (next!=="native" && next!=="wsl2")) return false;
  if (next===state.windowsTarget) return true;
  if (!canSwitchTarget()) {
    if (control) control.value=state.windowsTarget;
    announce("Finish or cancel the active operation before changing the target.");
    return false;
  }
  if (next==="native") {
    // A completed receipt is not the permission. Even a failed first probe
    // could have followed an accepted native dialog. Acknowledge revocation
    // before presenting Windows as the active destination.
    if (control) control.value=state.windowsTarget;
    state.wslSwitching=true;
    render();
    void disconnectWsl().then(revoked=>{
      state.wslSwitching=false;
      if (!revoked) {
        render();
        announce("The WSL connection did not close. Still in Existing WSL 2. Retry switching or reopen Rusty Stack.");
        return;
      }
      applyWindowsTarget(next);
    });
    return true;
  }
  applyWindowsTarget(next);
  return true;
}

function applyWindowsTarget(next) {
  if (nativeSelected()) windowsView?.deactivate();
  state.windowsTarget=next;
  operations.update({scope:activeScope(),targetLabel:scopeName(state),ready:false,terminal:false,blocked:false,catalog:[]});
  if (!nativeSelected()) state.guide=readGuide(activeScope());
  try { localStorage.setItem(windowsTargetKey,next); } catch { /* This session still has a valid target. */ }
  legacyProbeRevision++;state.evidenceRevision++;state.observedTarget=null;
  state.probing=false;
  state.result=null;
  // Terminal outcomes belong to the host that produced them, not the new target.
  state.notice=null;
  state.workspaceInventory=null;state.workspaceActivity=null;
  state.runtime={available:null,detail:next==="wsl2"?wslReviewDetail:"The selected runtime has not been checked."};
  state.capabilities={terminal:false,cargo:false};
  renderedRoute=null;
  disposeCatalog();
  checksView.reset();
  render();
  announce(next==="native" ? "Windows (this PC) selected." : "Existing WSL 2 selected. Review the connection before starting a check.");
}

function handleAction(action,trusted,control) {
  if (action === "refresh") void refresh(trusted);
  if (action === "guide-retry" && trusted && state.view==="guide" && routeFromLocation()==="guide"
      && guideCheckpointState()==="error" && !state.probing && !state.wslSwitching
      && control===view.querySelector(guideRetrySelector)) {
    guideRetry=control;
    void refresh();
  }
  if (action === "cancel" && trusted) cancelCheck(control);
  if (action === "dismiss") {
    state.notice = null;
    render();
  }
  if (action === "clear") {
    for (const id of state.selected) {
      const row = catalogMount?.rows.get(id);
      if (row) row.checkbox.checked = false;
    }
    state.selected.clear();
    validateCatalogSelection();
    renderSelection();
    document.getElementById("catalog-search")?.focus();
  }
  if (action==="pause-intro" && trusted && ownsCurrentControl(control,"overview") &&
      !control.closest("[hidden]") && guideCheckpointState()==="ready") {
    state.guide.skipped=true;
    const saved=saveGuide();
    render();
    view.focus({preventScroll:true});
    const outcome="Welcome dismissed. Guided setup is always in navigation.";
    announce(saved?outcome:outcome+" "+guideSaveFailure);
  }
  if (state.view === "guide" && (action === "finish" || action === "skip")) {
    if (!trusted || !ownsCurrentControl(control,"guide") || !canChangeGuideCheckpoint() || (action==="finish" && state.guide.step!==finalStep)) return;
    state.guide.finished = action === "finish" || state.guide.finished;
    state.guide.skipped = action === "skip";
    const saved=saveGuide();
    navigate("overview");
    if (!saved) announce((action==="finish"?"Guide finished.":"Guide paused.")+" "+guideSaveFailure);
    else announce(action === "finish" ? "Guide finished. You can reopen it anytime." : "Guide paused. Your place is saved on this device.");
  }
}

function selectGuideStep(value,control) {
  const step=Number(value);
  if (!ownsCurrentControl(control,"guide") || !canChangeGuideCheckpoint() || !/^[0-9]+$/.test(value) || step>finalStep) return;
  const saveFailed=hostGuideSaveFailed();
  state.guide.step=step;
  state.guide.skipped=false;
  const saved=saveGuide();
  render();
  view.querySelector("#guide-step-title").focus();
  if (saved&&saveFailed) announce(guideSaveRecovery);
  else if (!saved&&!saveFailed) announce(guideSaveFailure);
}

document.addEventListener("click", event => {
  const runtimeTargets={"first-answer-dependency-install":"first-answer","first-answer-install-runtime":"first-answer","inference-runtime-components":"services","overview-owner-runtime":"overview","catalog-owner-runtime":"components"};
  const runtimeLink=event.target.closest("#first-answer-dependency-install,#first-answer-install-runtime,#inference-runtime-components,#overview-owner-runtime,#catalog-owner-runtime");
  if(runtimeLink&&event.isTrusted&&event.button===0&&!event.ctrlKey&&!event.metaKey&&!event.shiftKey&&!event.altKey&&
    !event.defaultPrevented&&!modal.open&&nativeOwnerSupported()&&
    !runtimeLink.closest("[hidden]")&&runtimeLink.hash==="#components"&&ownsCurrentControl(runtimeLink,runtimeTargets[runtimeLink.id])){
    event.preventDefault();if(state.view==="services")modelRoutes.rememberReviewedSetupVisit();
    if(state.view!=="components"){navigate("components");syncRoute();}
    const mount=catalogMount,row=mount?.rows.get("llama-cpp");
    if(row){
      if(!row.visible){
        if(state.query&&!row.search.includes(state.query.trim().toLowerCase())){state.query="";view.querySelector("#catalog-search").value="";}
        if(state.category&&row.category!==state.category){state.category="";view.querySelector("#catalog-category").value="";}
        updateCatalogFilters();
      }
      mount.library.open("llama-cpp");
    }
    return;
  }
  if ((state.view==="guide"||state.view==="components")&&event.isTrusted&&
      event.button===0&&!event.ctrlKey&&!event.metaKey&&!event.shiftKey&&!event.altKey&&
      !event.defaultPrevented&&!modal.open) {
    if(state.view==="components"){
      const link=event.target.closest("#runtime-setup-checks");
      if(link&&ownsCurrentControl(link,"components")&&link.hash==="#checks"&&!link.closest("[hidden]")&&
          catalogMount?.rows.get("llama-cpp")?.button.getAttribute("aria-expanded")==="true"&&modelRoutes.allowSetupChecks()){
        // Bind the draft to this in-app inspector link, never a copied hash,
        // a different component, or the ordinary Checks navigation.
        event.preventDefault();
        navigate("checks");
        syncRoute();
        return;
      }
    }else if(state.guide.step===finalStep&&routeFromLocation()==="guide"&&canChangeGuideCheckpoint()){
      const link=event.target.closest("a[data-guide-install-target]");
      if (link && view.contains(link) && link.hash==="#checks") {
        // Commit this explicit in-app visit now. The ordinary queued hashchange
        // sees the same route, and Back/Forward cannot replay special focus.
        const visit={scope:activeScope(),evidence:state.evidenceRevision};
        event.preventDefault();
        navigate("checks");
        syncRoute(visit);
        return;
      }
    }
  }
  const control = event.target.closest("button,.skip-link");
  if (!control || control.disabled) return;
  if (control.matches(".skip-link")) {
    event.preventDefault();
    if (fixedChrome.matches) workbenchScroll.scrollTop = 0;
    else view.scrollIntoView({block:"start"});
    view.focus({preventScroll:true});
    return;
  }
  const {go, action, check, terminal, step, dialog, nativeAction, nativeId} = control.dataset;
  if (nativeAction) {
    if (event.isTrusted && nativeSelected()) windowsView?.handle(nativeAction,nativeId,control,nativeControlRoute(control));
    return;
  }
  if (go && routes.includes(go)) navigate(go);
  if (action) handleAction(action,event.isTrusted,control);
  if (check && event.isTrusted && !nativeSelected()) void runCheck(check,control);
  if (terminal && !nativeSelected() && event.isTrusted) {
    const ids=terminal==="update"?state.catalog.map(item=>item.id).filter(id=>state.selected.has(id)):[];
    if (terminal!=="update" || (ids.length && !catalogMount?.conflicted)) void terminalReview.open(terminal,ids,control);
  }
  if (event.isTrusted && step !== undefined) selectGuideStep(step,control);
  if (event.isTrusted && dialog === "close") terminalReview.close();
  if (event.isTrusted && dialog === "launch") void terminalReview.launch();
});

view.addEventListener("input", event => {
  const target = event.target;
  if (target.id === "catalog-search" && state.platform==="linux" && state.sandbox==="native" &&
      !ownsCurrentControl(target,"components")) {
    if (catalogMount && target===view.querySelector("#catalog-search")) target.value=state.query;
    return;
  }
  if (target.id === "catalog-search" && nativeSelected()) { windowsView?.input(target.value); return; }
  if (target.id === "catalog-search") {
    state.query = target.value.slice(0,100);
    updateCatalogFilters();
  }
});
view.addEventListener("change", event => {
  const target = event.target;
  if (target.id === "host-guide-step") { if (event.isTrusted) selectGuideStep(target.value,target); return; }
  if (target.id === "native-guide-step") {
    if (event.isTrusted && nativeSelected()) windowsView?.handle("step",target.value,target,nativeControlRoute(target));
    return;
  }
  if (target.id === "windows-execution-target") {
    if (target!==view.querySelector("#windows-execution-target")) return;
    if (!ownsCurrentControl(target,state.view) || target.disabled || target.closest("[hidden]")) {
      // A departing select may already contain the browser's new value.
      // Keep it truthful even if the navigation hashes then coalesce.
      if (target.value!==state.windowsTarget) target.value=state.windowsTarget;
      return;
    }
    selectWindowsTarget(target.value,target);
    return;
  }
  if (target.id === "catalog-category") {
    if (state.platform==="linux" && state.sandbox==="native" && !ownsCurrentControl(target,"components")) {
      if (catalogMount && target===view.querySelector("#catalog-category")) target.value=state.category;
      return;
    }
    if (nativeSelected()) { windowsView?.category(target.value); return; }
    state.category = target.value;
    updateCatalogFilters();
  }
  const id = target.dataset.component;
  if (catalogMount?.rows.get(id)?.checkbox === target) {
    if (state.platform==="linux" && state.sandbox==="native" && !ownsCurrentControl(target,"components")) {
      target.checked=state.selected.has(id);
      return;
    }
    if (target.checked) state.selected.add(id);
    else state.selected.delete(id);
    validateCatalogSelection();
    renderSelection();
  }
});

document.querySelectorAll("[data-icon]").forEach(node => {node.innerHTML = icon(node.dataset.icon);});
void connect();
