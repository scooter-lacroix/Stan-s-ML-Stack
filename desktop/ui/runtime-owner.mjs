// The view never accepts a path, transport URL or program as input. It can
// confirm only the native offer just shown in the exact mounted inspector.
import {runtimeCheckMarkup,modelSetupMarkup,mountRuntimeCheck} from "./first-answer-runtime-check.mjs";
import {makeDependencyProbe} from "./runtime-dependency-probe.mjs";
const states=new Set(["ready","existing","readOnly","noExec","lowSpace"]);
const number=value=>Number.isSafeInteger(value)&&value>=0;
const mib=value=>(value/(1024*1024)).toLocaleString(undefined,{maximumFractionDigits:1})+" MiB";
export function validOffer(x){
  return x&&states.has(x.state)&&typeof x.destination==="string"&&x.destination.startsWith("/")&&
    [x.archiveBytes,x.installedBytes,x.requiredBytes,x.availableBytes].every(number)&&
    x.archiveBytes>0&&x.installedBytes>0&&x.requiredBytes>=x.archiveBytes+x.installedBytes&&
    typeof x.sourceRevision==="string"&&/^[0-9a-f]{40}$/.test(x.sourceRevision)&&
    (x.state==="ready"?x.availableBytes>=x.requiredBytes&&typeof x.id==="string"&&/^[0-9a-f]{32}$/.test(x.id):x.id===null);
}
const directions={
  existing:"There are already files at this location. Nothing will be replaced. Open Inference services to verify whether they are the pinned Rusty Llama build.",
  readOnly:"This volume is read-only. Nothing was downloaded. Review again after the component location is writable.",
  noExec:"This volume cannot run executables. Nothing was downloaded. Use an executable component volume before trying again.",
  lowSpace:"There is not enough free space to download and stage the release. Free some disk space, then check again.",
  ready:"Review this per-user installation below. Nothing has been downloaded yet."
};
const content='<h3>Install Rusty Llama</h3><p>Set up the pinned Rusty Stack runtime for local inference. It shares your normal per-user component folder with the CLI; you don’t need to open a terminal.</p>'
  +'<p>The release includes llama-server, the CLI and the benchmark tool. It does not install ROCm system libraries, change global settings, download a model or start a service.</p>'
  +'<div role="status" aria-live="polite" aria-atomic="true" data-owner-status></div>'
  +'<dl data-owner-facts hidden><dt>Install location</dt><dd data-owner-location></dd><dt>Owner release revision</dt><dd data-owner-revision></dd>'
  +'<dt>Download / installed files</dt><dd data-owner-size></dd><dt>Peak space needed / available</dt><dd data-owner-space></dd></dl>'
  +'<p data-owner-meter-wrap hidden><label>Installation progress <progress data-owner-meter></progress></label> <span data-owner-amount></span></p>'
  +'<div class="actions"><button class="button secondary" type="button" data-owner-check>Check this computer</button>'
  +'<button class="button primary" type="button" data-owner-apply hidden>Install reviewed release</button>'
  +'<button class="button ghost" type="button" data-owner-cancel hidden>Stop installation</button>'
  +'<a href="#services" class="button secondary" data-owner-verify hidden>Open Inference services to verify files</a></div>'
  +'<section data-owner-dependencies hidden aria-label="Runtime dependency check"><h4>Check the installed runtime</h4>'
  +'<p>Check whether the pinned build can load on this computer. No model is downloaded and no service starts.</p>'
  +runtimeCheckMarkup+'<div class="actions">'+modelSetupMarkup+'</div></section>';

export function createOwnerInstaller({invoke,channel,owns,interactive=()=>true,openModelSetup}){
  let mount=null,view=null,plan=null,job=null,checking=false,sequence=0;
  let note="",last=null,dependencyBinding=null,dependencyControls=null,dependencyPending=null;
  const current=()=>mount&&owns(mount);
  const probeDependencies=makeDependencyProbe({invoke,channel});
  function retireDependencies(){
    dependencyBinding=null;
    dependencyControls?.dispose();dependencyControls=null;
  }
  function syncDependencies(){
    const slot=view.dependencies;
    // An incomplete publication must be rescanned before the workflow can
    // continue. A previously observed folder is not a dependency receipt.
    const offered=!job&&!checking&&(plan?.state==="existing"||last?.checkDependencies===true);
    slot.hidden=!offered;
    if(!offered){retireDependencies();return;}
    if(dependencyControls)return;
    const binding=dependencyBinding={slot,owner:mount};
    const ownsPanel=root=>root===slot&&current()&&mount===binding.owner&&
      dependencyBinding===binding&&slot.isConnected&&!slot.hidden;
    dependencyControls=mountRuntimeCheck(slot,{
      owns:ownsPanel,readBinding:()=>ownsPanel(slot)?binding:null,interactive,canCancel:true,
      openModelSetup:()=>{if(ownsPanel(slot)&&interactive())openModelSetup();},
      async probe(signal){
        if(dependencyPending)return {kind:"busy"};
        dependencyPending=binding;paint();
        try{return await probeDependencies(signal);}
        finally{if(dependencyPending===binding){dependencyPending=null;paint();}}
      }
    });
  }
  function discard(id){if(typeof id==="string"&&/^[0-9a-f]{32}$/.test(id))
    void invoke("inference_owner_install_discard",{id}).catch(()=>{});}
  const ariaDisabled=(n,value)=>{const v=String(value);if(n.getAttribute("aria-disabled")!==v)n.setAttribute("aria-disabled",v);};
  const label=(element,value)=>{if(element.textContent!==value)element.textContent=value;};
  function paint(){
    if(!current())return;
    const n=view,focused=mount.ownerDocument.activeElement;
    const nodes={check:n.check,apply:n.apply,cancel:n.cancel};
    n.check.hidden=Boolean(job);ariaDisabled(n.check,checking||dependencyPending!==null);
    label(n.check,checking?"Checking this computer…":plan||last?"Check again":"Check this computer");
    n.apply.hidden=Boolean(job)||plan?.state!=="ready";n.cancel.hidden=!job;
    // A lost Stop acknowledgment must permit a deliberate retry of just this job.
    ariaDisabled(n.cancel,!!(job?.stopping||job?.accepted));
    label(n.cancel,job?.accepted?"Stop requested":job?.stopping?"Requesting stop…":"Stop installation");
    n.verify.hidden=Boolean(job)||(!last?.verify&&plan?.state!=="existing");
    n.facts.hidden=!plan;
    if(plan){label(n.location,plan.destination);label(n.revision,plan.sourceRevision);label(n.size,mib(plan.archiveBytes)+" / "+mib(plan.installedBytes));
      label(n.space,mib(plan.requiredBytes)+" / "+mib(plan.availableBytes));}
    label(n.status,note);
    n.wrap.hidden=!job;
    if(job?.progress){
      const p=job.progress;n.meter.max=p.total;n.meter.value=p.bytes;
      label(n.amount,(p.phase==="downloading"?"Downloading ":"Verifying and staging ")+mib(p.bytes)+" of "+mib(p.total));
    }else if(job){n.meter.removeAttribute("value");label(n.amount,"Waiting for the first measured bytes.");}
    syncDependencies();
    if(interactive()&&Object.values(nodes).includes(focused)&&focused.hidden){
      const target=job?n.cancel:!n.apply.hidden?n.apply:n.check;
      if(!target.disabled)target.focus({preventScroll:true});
    }
  }
  async function check(){
    if(!current()||job||checking||dependencyPending)return;
    const at=++sequence;
    discard(plan?.id);plan=null;last=null;checking=true;note="Checking the install location and free space. Nothing will be downloaded.";paint();
    try{
      const response=await invoke("inference_owner_install_review");
      if(at!==sequence||!current()){discard(response?.id);return;}
      if(!validOffer(response))throw new Error("The native review was incomplete. No install was offered.");
      plan=response;note=directions[plan.state];
    }catch(e){if(at===sequence&&current())note=typeof e==="string"?e:e?.message||"Could not check the install location.";}
    finally{if(at===sequence){checking=false;paint();}}
  }
  async function apply(){
    if(!current()||job||checking||dependencyPending||plan?.state!=="ready")return;
    const reviewed=plan.id;
    const run={id:reviewed,downloads:plan.archiveBytes,staged:plan.installedBytes,progress:null,accepted:false,stopping:false};job=run;
    plan=null;last=null;note="Starting the installation you reviewed.";paint();
    try{
      const updates=channel();
      updates.onmessage=p=>{
        if(job!==run||!p||!["downloading","staging"].includes(p.phase)||!number(p.bytes)||
            !number(p.total)||p.total!==(p.phase==="downloading"?run.downloads:run.staged)||p.bytes>p.total)return;
        if(run.progress&&(run.progress.phase==="staging"&&p.phase!=="staging"||
            run.progress.phase===p.phase&&(p.bytes<run.progress.bytes||p.total!==run.progress.total)))return;
        run.progress=p;paint();
      };
      const result=await invoke("inference_owner_install",{id:reviewed,progress:updates});
      if(result?.outcome==="installed")last={verify:true,checkDependencies:true,note:"Installed. Check whether the runtime can load before choosing a model. You can also verify the files in Inference services."};
      else if(result?.outcome==="rescan")last={verify:true,note:"The files are visible, but Desktop could not confirm the final folder sync. Check again and verify the files; do not reinstall automatically."};
      else if(result?.outcome==="stopped")last={verify:false,note:"Installation stopped before the files were published. Check again if you want to retry."};
      else last={verify:false,note:"Desktop could not confirm the install outcome. Check this computer before retrying."};
    }catch(e){last={verify:false,note:typeof e==="string"?e:"Desktop could not confirm the install outcome. Check this computer before retrying."};}
    finally{if(job===run){job=null;note=last.note;paint();}}
  }
  async function stop(){
    if(!current()||!job||job.stopping||job.accepted)return;
    const run=job;run.stopping=true;note="Asking the active installation to stop.";paint();
    try{const ok=await invoke("inference_owner_install_cancel",{id:run.id});
      if(job!==run)return;run.accepted=ok===true;
      note=run.accepted?"Stop requested. Waiting for the actual install outcome.":"Stop was not confirmed. You can retry while this installation is active.";
    }catch{if(job===run)note="Stop was not confirmed. You can retry while this installation is active.";}
    finally{if(job===run){run.stopping=false;paint();}}
  }
  function attach(slot){
    if(mount===slot)return;
    retireDependencies();
    ++sequence;checking=false;discard(plan?.id);plan=null;mount=slot;view=null;
    if(!job)note=last?.note||"Start with a read-only check. Nothing is installed until you confirm.";
    if(!slot)return;
    slot.innerHTML=content;
    const get=key=>slot.querySelector("[data-owner-"+key+"]");
    view=Object.fromEntries(["check","apply","cancel","verify","facts","location","revision","size","space","status","meter","amount","dependencies"].map(k=>[k,get(k)]));
    view.wrap=get("meter-wrap");
    for(const [key,action] of [["check",check],["apply",apply],["cancel",stop]]){
      const button=view[key];button.onclick=e=>{if(e.isTrusted&&slot===mount&&current()&&interactive()&&!button.hidden&&button.getAttribute("aria-disabled")!=="true")void action();};
    }
    paint();
  }
  return {attach};
}
