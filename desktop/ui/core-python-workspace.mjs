// A prepared Python environment is not a ROCm installation, model or proof of Core.
const DEST="~/.mlstack/envs/desktop-workspace";
const validId=value=>typeof value==="string"&&/^[0-9a-f]{32}$/.test(value);
const outcomes=new Map([
  ["previouslyPrepared","A matching Desktop preparation record was found. This check did not run Python or pip inside the existing workspace."],
  ["existingUnmanaged","Something is already at this name. Desktop won’t run, adopt, overwrite, or remove it. Your existing environment stays in place."],
  ["interrupted","An incomplete workspace was found. Desktop won’t run its Python or overwrite it. Check the named location before making changes."],
  ["pythonUnavailable","A supported local system Python with the offline venv and pip seed was not found. No environment was created. Other setup paths remain available."],
  ["destinationUnavailable","This workspace volume is unavailable for creating or running Python. No environment was prepared. Other setup paths remain available."],
  ["unverified","Desktop could not verify the local Python or destination. Nothing was prepared by this check."]]);
const stages=new Map([["creatingEnvironment","Creating the isolated Python environment…"],["seedingPip","Preparing pip from the local offline seed…"],["verifying","Checking the workspace’s Python and pip…"],["publishing","Making the verified workspace available under its named path…"]]);
export function validWorkspaceOffer(value){
  if(!value||typeof value!=="object"||Array.isArray(value)||value.destination!==DEST)return false;
  const ver=value.pythonVersion;
  if(ver!=null&&(typeof ver!=="string"||!/^3\.(?:12|13)(?:\.\d{1,3})?$/.test(ver)))return false;
  return value.state==="canPrepare"?validId(value.id)&&ver!=null:value.id===null&&outcomes.has(value.state);
}
const initial="Check this computer before deciding. A check does not create an environment.";
const shell='<p class="instrument-label">Linux · named environment</p><h2>Prepare a Python workspace</h2>'
  +'<p>Give Python-based stack components their own environment. Desktop uses a supported local Python and its offline pip seed. No terminal or internet connection is needed for this step.</p>'
  +'<p>Workspace: <code>~/.mlstack/envs/desktop-workspace</code>. This does not switch your default environment, edit shell settings, install ROCm or Python packages for ML, or run a model.</p>'
  +'<div class="actions"><button type="button" class="button secondary" data-workspace-check>Check this computer</button>'
  +'<button type="button" class="button ghost" data-workspace-stop hidden>Stop preparation</button></div>'
  +'<p role="status" aria-live="polite" aria-atomic="true" data-workspace-status></p>'
  +'<section data-workspace-plan hidden aria-label="Review Python workspace"><h3>Review Python workspace</h3>'
  +'<p data-workspace-version></p><p>Only a new named workspace will be prepared. Existing files will not be replaced. After creation, Desktop runs the new environment’s Python and checks its local pip.</p>'
  +'<div class="actions"><button class="button ghost" type="button" data-workspace-back>Cancel review</button>'
  +'<button class="button primary" type="button" data-workspace-prepare>Prepare reviewed workspace</button></div></section>';
export function createCoreWorkspace({invoke,channel,owns,interactive=()=>true}){
  let slot=null,n=null,seq=0,offer=null,checking=false,job=null,done="",status=initial;
  const current=()=>Boolean(slot&&slot.isConnected&&owns(slot));
  const say=(node,s)=>{if(node.textContent!==s)node.textContent=s;};
  const disabled=(node,value)=>{const v=String(value);if(node.getAttribute("aria-disabled")!==v)node.setAttribute("aria-disabled",v);};
  function discard(id){if(validId(id))void Promise.resolve().then(()=>invoke("core_python_workspace_discard",{id})).catch(()=>{});}
  function paint(){
    if(!current())return;
    const focused=slot.ownerDocument.activeElement;
    n.check.hidden=Boolean(job);disabled(n.check,checking);
    say(n.check,checking?"Checking this computer…":offer||done?"Check again":"Check this computer");
    n.plan.hidden=offer?.state!=="canPrepare"||Boolean(job);
    if(!n.plan.hidden)say(n.version,"Local CPython "+offer.pythonVersion+" → "+DEST);
    n.stop.hidden=!job;disabled(n.stop,Boolean(job?.stopping||job?.accepted));
    say(n.stop,job?.stopping||job?.accepted?"Stop requested":"Stop preparation");
    say(n.status,status);
    if(interactive()&&[n.check,n.prepare,n.back,n.stop].includes(focused)&&focused.closest("[hidden]")){
      const target=job?n.stop:n.check;if(!target.hidden)target.focus({preventScroll:true});
    }
  }
  async function check(){
    if(!current()||checking||job)return;
    const visit=seq;checking=true;discard(offer?.id);offer=null;done="";status="Checking the fixed workspace and local offline Python tools…";paint();
    try{
      const raw=await invoke("core_python_workspace_review");
      if(visit!==seq||!current()){discard(raw?.id);return;}
      if(!validWorkspaceOffer(raw)){discard(raw?.id);status="The check returned an unverified result. Nothing was prepared.";return;}
      offer=raw;status=raw.state==="canPrepare"?"The named location is available. Review this plan before preparing it.":outcomes.get(raw.state);
    }catch(e){
      if(visit===seq&&current())status=e==="workspaceRestartRequired"?"Desktop could not confirm an earlier process stopped. Close and reopen Rusty Stack before checking again.":e==="workspaceBusy"?"Finish the current workstation operation, then check again.":"Desktop couldn’t complete this check. No preparation was started.";
    }finally{if(visit===seq){checking=false;paint();}}
  }
  function back(){if(!current()||!offer||job)return;discard(offer.id);offer=null;done="Review canceled. Nothing was prepared.";status=done;paint();}
  async function prepare(){
    if(!current()||checking||job||offer?.state!=="canPrepare")return;
    const active={id:offer.id,stopping:false,accepted:false};job=active;offer=null;done="";status="Starting the reviewed workspace preparation…";paint();
    try{
      const progress=channel();
      progress.onmessage=msg=>{if(job===active&&!active.stopping&&!active.accepted&&stages.has(msg?.stage)){status=stages.get(msg.stage);paint();}};
      const result=await invoke("core_python_workspace_prepare",{id:active.id,progress});
      done=result?.state==="prepared"?"Prepared desktop-workspace. Its Python and pip ran successfully. Your default is unchanged. Check again to read the preparation record.":
        result?.state==="stopped"?"Preparation stopped before publication. Check again before retrying.":
        "Desktop could not verify the final workspace state. Check again before taking another action; don’t assume the workspace is absent.";
    }catch(e){done=e==="workspaceRestartRequired"?"Desktop could not confirm that its local process stopped. Close and reopen Rusty Stack before starting another operation.":
        e==="workspaceStageRetained"?"Desktop could not confirm removal of its temporary workspace. No completed workspace was confirmed. Check before taking another action.":
        e==="workspaceBusy"?"Another workstation operation is active. Nothing was started by this request. Check again when it finishes.":
        e==="workspaceStale"?"This review expired or changed. Check again before preparing the workspace.":
        "Desktop could not confirm what was prepared. Check again before taking another action.";}
    finally{if(job===active){job=null;status=done;paint();}}
  }
  async function stop(){
    if(!current()||!job||job.stopping||job.accepted)return;
    const active=job;active.stopping=true;status="Asking this preparation to stop…";paint();
    try{const ack=await invoke("core_python_workspace_cancel",{id:active.id});
      if(job===active){active.accepted=ack===true;status=active.accepted?"Stop requested. Waiting for the actual outcome.":"Stop was not confirmed. You can retry while this preparation is active.";}}
    catch{if(job===active)status="Stop was not confirmed. You can retry while this preparation is active.";}
    finally{if(job===active){active.stopping=false;paint();}}
  }
  function attach(next){
    if(next===slot)return;
    seq++;discard(offer?.id);offer=null;checking=false;slot=next;n=null;
    if(!job)status=done||initial;if(!next)return;
    next.innerHTML=shell;const el=k=>next.querySelector("[data-workspace-"+k+"]");
    n=Object.fromEntries(["check","plan","version","prepare","back","stop","status"].map(k=>[k,el(k)]));
    for(const [node,fn] of [[n.check,check],[n.prepare,prepare],[n.back,back],[n.stop,stop]])
      node.onclick=e=>{if(e.isTrusted&&current()&&slot===next&&interactive()&&!node.closest("[hidden]")&&node.getAttribute("aria-disabled")!=="true")void fn();};
    paint();
  }
  return {attach};
}
