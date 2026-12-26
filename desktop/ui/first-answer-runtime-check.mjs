// Guide-only state. The adapter maps native results to these fixed display
// states; its IPC command, input authority, and result schema belong elsewhere.
import {knownRocmLibrary} from "./runtime-dependency-probe.mjs";
const states=new Set(["filesMissing","filesMismatch","abiRejected","abiUnknown","unsupported","busy","resolved","stopped"]);
function outcome(value){
  if(!value||typeof value!=="object")return {kind:"unconfirmed"};
  if(value.kind==="missingRocm"){
    if(value.soname==null)return {kind:"missingRocm",soname:""};
    return knownRocmLibrary(value.soname)
      ?{kind:"missingRocm",soname:value.soname}:{kind:"abiUnknown"};
  }
  return states.has(value.kind)?{kind:value.kind}:{kind:"unconfirmed"};
}

const text={
  idle:"Runtime dependencies haven’t been checked in this guide. Verifying the runtime files alone does not check whether they can load here.",
  checking:"Checking whether the installed Rusty Llama build can load its local dependencies. No download or model run is started.",
  stopping:"Stop requested. Waiting for the dependency check to finish.",
  filesMissing:"Desktop did not find the pinned Rusty Llama files on this target. Check again after the matching files are installed.",
  filesMismatch:"Desktop could not verify these files as the pinned Rusty Llama build. Review the existing installation before continuing; nothing was replaced.",
  abiRejected:"The loader found an incompatible dependency version for this Rusty Llama build. Review matching ROCm packages below, then check the runtime again.",
  unsupported:"Desktop cannot run this dependency check for the selected setup. You can still browse models separately.",
  abiUnknown:"Desktop could not confirm that the installed runtime can load on this target. This may be a missing or incompatible dependency. No model was loaded.",
  busy:"The dependency check couldn’t start while another local operation is active. Finish that operation, then check again.",
  resolved:"The loader resolved this runtime’s dependencies during this check. No model or GPU was tested. A completed model reply is the proof of inference.",
  stopped:"The dependency check stopped. No result was accepted; check again to continue.",
  unconfirmed:"Desktop could not confirm the dependency-check result. Check again before continuing this guide.",
  stopUnconfirmed:"No dependency result was accepted after Stop. Check again to continue."
};

export const runtimeCheckMarkup=
  '<div class="actions" data-first-dependency-controls>'
  +'<button class="button secondary" type="button" data-dependency-check aria-describedby="first-dependency-status">Check runtime dependencies</button>'
  +'<button class="button ghost" type="button" data-dependency-stop aria-describedby="first-dependency-status" hidden>Stop checking</button>'
  +'<a class="button ghost" id="first-answer-dependency-install" data-dependency-setup href="#components" hidden>Open Rusty Llama setup</a>'
  +'</div><p id="first-dependency-status" role="status" aria-atomic="true">'+text.idle+'</p>';

export const modelSetupMarkup=
  '<button class="button ghost" type="button" data-dependency-model aria-disabled="true" aria-describedby="first-dependency-status">Continue with checked runtime</button>';

/**
 * Bind after the First Answer article is mounted. Retire before replacement,
 * target-generation changes or close. readBinding supplies an app-owned view
 * identity; the renderer must not choose a native path or runtime. The probe
 * can only query the fixed pinned runtime on that target. The UI never
 * supplies a build identifier or restores a result into another visit.
 * The probe may support cancellation but return "stopped" only if confirmed.
 */
export function mountRuntimeCheck(root,{probe,openModelSetup,owns,readBinding,interactive=()=>true,canCancel=false,canOpenOwnerSetup=false}){
  const elements={
    check:root.querySelector("[data-dependency-check]"),
    stop:root.querySelector("[data-dependency-stop]"),
    status:root.querySelector("#first-dependency-status"),
    model:root.querySelector("[data-dependency-model]"),
    setup:root.querySelector("[data-dependency-setup]")
  };
  const binding=readBinding();
  const listeners=new AbortController();
  let phase="idle",job=null,soname="",disposed=false;
  const current=()=>binding!=null&&!disposed&&owns(root)&&Object.is(binding,readBinding());
  const canAct=()=>current()&&interactive();
  const write=(node,value)=>{if(node.textContent!==value)node.textContent=value;};
  const availability=(node,blocked)=>{
    const value=String(blocked);
    if(node.getAttribute("aria-disabled")!==value)node.setAttribute("aria-disabled",value);
  };
  function paint(){
    if(!current())return;
    const retained=root.ownerDocument.activeElement===elements.stop;
    availability(elements.check,job!==null);
    availability(elements.model,phase!=="resolved");
    availability(elements.stop,job?.stopRequested===true);
    const showStop=canCancel&&job!==null;
    elements.stop.hidden=!showStop;
    elements.setup.hidden=phase!=="filesMissing"||!canOpenOwnerSetup;
    write(elements.stop,job?.stopRequested?"Stop requested":"Stop checking");
    write(elements.check,phase==="idle"?"Check runtime dependencies":
      job?"Checking runtime dependencies…":"Check runtime dependencies again");
    const message=phase==="missingRocm"
      ?"The loader could not find "+(soname||"a matching ROCm dependency")+" for this Rusty Llama build. Use the matching ROCm package review below to confirm the required setup. It does not install packages; check the runtime again after the matching libraries are present."
      :text[phase];
    write(elements.status,message);
    if(retained&&!showStop&&interactive())elements.check.focus({preventScroll:true});
  }
  async function check(){
    if(!canAct()||job)return;
    const running={cancel:new AbortController(),stopRequested:false};
    job=running;phase="checking";soname="";paint();
    let result;
    try{result=outcome(await probe(running.cancel.signal));}
    catch{result={kind:"unconfirmed"};}
    if(job!==running||!current())return;
    job=null;
    phase=running.stopRequested&&result.kind!=="stopped"?"stopUnconfirmed":result.kind;
    soname=phase==="missingRocm"?result.soname:"";
    paint();
  }
  function stop(){
    if(!canAct()||!canCancel||!job||job.stopRequested)return;
    job.stopRequested=true;phase="stopping";paint();
    job.cancel.abort();
  }
  function go(){
    if(canAct()&&job===null&&phase==="resolved")openModelSetup();
  }
  for(const [node,action] of [[elements.check,check],[elements.stop,stop],[elements.model,go]]){
    node.addEventListener("click",event=>{
      if(event.isTrusted&&!node.hidden&&node.getAttribute("aria-disabled")!=="true")void action();
    },{signal:listeners.signal});
  }
  elements.setup.addEventListener("click",event=>{
    if(!event.isTrusted||!canAct()||elements.setup.hidden)event.preventDefault();
  },{signal:listeners.signal});
  paint();
  return {dispose(){
    if(disposed)return;
    disposed=true;
    listeners.abort();
    job?.cancel.abort();
    job=null;
    availability(elements.check,true);
    availability(elements.model,true);
    elements.stop.hidden=true;
    elements.setup.hidden=true;
  }};
}
