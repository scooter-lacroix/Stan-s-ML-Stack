// Reviewed, isolated named environments. Package presence is not GPU readiness.
const DEST="~/.mlstack/envs/desktop-workspace", MPI_DEST="~/.mlstack/envs/desktop-mpi4py";
const pins=new Map([
  ["3.12",[1358844,"00f4cce8999d19f35243c3442ea22debbe3336f69c309cd5d3176df4e51c717a","https://files.pythonhosted.org/packages/9f/2b/1e48c4c5f9acbdca8dd28beeba9123dde140cd2ca520f8e3a3cf22faeeaa/mpi4py-4.1.2-cp312-cp312-manylinux1_x86_64.manylinux_2_5_x86_64.whl"]],
  ["3.13",[1358571,"085e0cb05427398fe2281856f27a87984b9f234cd6d98a2a384a6fbfe679a56f","https://files.pythonhosted.org/packages/0d/5e/493415cdb0da0c1c0b6ec9a1fb65ab57a174e8111b25c87f7507f663d0b4/mpi4py-4.1.2-cp313-cp313-manylinux1_x86_64.manylinux_2_5_x86_64.whl"]]
]);
const validId=value=>typeof value==="string"&&/^[0-9a-f]{32}$/.test(value);
const outcomes=new Map([
  ["previouslyPrepared","A matching Desktop preparation record was found. This check did not run Python or pip inside the existing workspace."],
  ["existingUnmanaged","Something is already at this name. Desktop won’t run, adopt, overwrite, or remove it. Your existing environment stays in place."],
  ["interrupted","An incomplete workspace was found. Desktop won’t run its Python or overwrite it. Check the named location before making changes."],
  ["pythonUnavailable","A supported local system Python with the offline venv and pip seed was not found. No environment was created. Other setup paths remain available."],
  ["mpiUnavailable","The supported Linux CPython ABI or a unique trusted system Open MPI / MPICH library could not be confirmed. This recipe does not install system MPI. Nothing was created."],
  ["destinationUnavailable","This workspace volume is unavailable for creating or running Python. No environment was prepared. Other setup paths remain available."],
  ["unverified","Desktop could not verify the local Python or destination. Nothing was prepared by this check."]]);
const stages=new Map([["creatingEnvironment","Creating the isolated Python environment…"],["seedingPip","Preparing pip from the local offline seed…"],["verifying","Checking the workspace’s Python and pip…"],["downloadingComponent","Fetching the reviewed 1.3 MiB MPI4Py wheel and checking its SHA-256…"],["installingComponent","Installing only the pinned binary wheel, offline…"],["verifyingComponent","Checking installed files and the existing native MPI ABI without starting a workload…"],["publishing","Making the verified workspace available under its named path…"]]);
const mpiRecipe=recipe=>recipe==="mpi4py", destination=recipe=>mpiRecipe(recipe)?MPI_DEST:DEST;
export function validWorkspaceOffer(value,recipe="workspace"){
  if(!value||typeof value!=="object"||Array.isArray(value)||value.destination!==destination(recipe))return false;
  const ver=value.pythonVersion;
  if(ver!=null&&(typeof ver!=="string"||!/^3\.(?:12|13)(?:\.\d{1,3})?$/.test(ver)))return false;
  if(value.state!=="canPrepare")return value.id===null&&outcomes.has(value.state)&&value.mpi==null;
  if(!validId(value.id)||ver==null)return false;
  if(!mpiRecipe(recipe))return value.mpi==null;
  const pin=pins.get(ver),m=value.mpi;
  return !!pin&&m?.version==="4.1.2"&&m.bytes===pin[0]&&m.sha256===pin[1]&&m.source===pin[2]&&
    typeof m.library==="string"&&/^\/usr\/lib(?:64)?\/[a-zA-Z0-9._\/-]+$/.test(m.library)&&
    ["Open MPI","MPICH"].includes(m.implementation);
}
const initial="Check this computer before deciding. A check does not create an environment.";
const shell='<p class="instrument-label">Linux · named environment</p><h2>Prepare a Python workspace</h2>'
  +'<label for="core-recipe">Choose setup</label><select id="core-recipe" data-workspace-recipe><option value="workspace">Python workspace only</option><option value="mpi4py">MPI4Py 4.1.2 · isolated binding</option></select>'
  +'<p data-workspace-description></p><p data-workspace-destination></p>'
  +'<div class="actions"><button type="button" class="button secondary" data-workspace-check>Check this computer</button>'
  +'<button type="button" class="button ghost" data-workspace-stop hidden>Stop preparation</button></div>'
  +'<p role="status" aria-live="polite" aria-atomic="true" data-workspace-status></p>'
  +'<section data-workspace-plan hidden aria-label="Review Python workspace"><h3 data-workspace-title>Review Python workspace</h3>'
  +'<p data-workspace-version></p><p data-workspace-effects></p><details data-workspace-mpi hidden><summary>Exact package and system library</summary><p data-workspace-pin class="small-copy"></p></details>'
  +'<div class="actions"><button class="button ghost" type="button" data-workspace-back>Cancel review</button>'
  +'<button class="button primary" type="button" data-workspace-prepare>Prepare reviewed workspace</button></div></section>';
export function createCoreWorkspace({invoke,channel,owns,interactive=()=>true}){
  let slot=null,n=null,seq=0,offer=null,checking=false,job=null,done="",status=initial,recipe="workspace";
  const current=()=>Boolean(slot&&slot.isConnected&&owns(slot));
  const say=(node,s)=>{if(node.textContent!==s)node.textContent=s;};
  const disabled=(node,value)=>{const v=String(value);if(node.getAttribute("aria-disabled")!==v)node.setAttribute("aria-disabled",v);};
  function discard(id){if(validId(id))void Promise.resolve().then(()=>invoke("core_python_workspace_discard",{id})).catch(()=>{});}
  function paint(){
    if(!current())return;
    const focused=slot.ownerDocument.activeElement,isMpi=mpiRecipe(recipe);
    n.recipe.value=recipe;n.recipe.disabled=checking||Boolean(job);
    say(n.description,isMpi?"Install a pinned MPI4Py binding in a new named environment. The host must already have a compatible system MPI. No system or GPU runtime will be installed. This Desktop 4.1.2 recipe is separate from the legacy 3.1.6 catalog entry.":"Give Python-based stack components their own environment. Desktop uses a supported local Python and its offline pip seed. No terminal or internet connection is needed for this step.");
    say(n.destination,"Environment: "+destination(recipe)+". Your default and existing environments stay unchanged.");
    n.check.hidden=Boolean(job);disabled(n.check,checking);
    say(n.check,checking?"Checking this computer…":offer||done?"Check again":"Check this computer");
    n.plan.hidden=offer?.state!=="canPrepare"||Boolean(job);
    if(!n.plan.hidden){
      const title=isMpi?"Review MPI4Py installation":"Review Python workspace";
      say(n.title,title);n.plan.setAttribute("aria-label",title);
      say(n.version,"Local CPython "+offer.pythonVersion+" → "+destination(recipe));
      say(n.effects,isMpi?"Downloads one pinned PyPI wheel. Installs only that binding and checks its files and native MPI ABI before publishing the new environment. No MPI job, system package, model or GPU workload runs.":"Only a new named workspace will be prepared. Existing files will not be replaced. After creation, Desktop runs the new environment’s Python and checks its local pip.");
      n.mpi.hidden=!isMpi;
      if(isMpi)say(n.pin,"MPI4Py "+offer.mpi.version+" · "+offer.mpi.bytes+" bytes · "+offer.mpi.source+" · SHA-256 "+offer.mpi.sha256+" · "+offer.mpi.implementation+" at "+offer.mpi.library);
      say(n.prepare,isMpi?"Install reviewed MPI4Py":"Prepare reviewed workspace");
    }
    n.stop.hidden=!job;disabled(n.stop,Boolean(job?.stopping||job?.accepted));
    say(n.stop,job?.stopping||job?.accepted?"Stop requested":"Stop preparation");
    say(n.status,status);
    if(interactive()&&[n.check,n.prepare,n.back,n.stop].includes(focused)&&focused.closest("[hidden]")){
      const target=job?n.stop:n.check;if(!target.hidden)target.focus({preventScroll:true});
    }
  }
  function choose(value){
    if(!current()||checking||job||!["workspace","mpi4py"].includes(value)||recipe===value)return;
    discard(offer?.id);offer=null;recipe=value;++seq;done="";status=initial;paint();
  }
  async function check(){
    if(!current()||checking||job)return;
    const visit=seq,selected=recipe;checking=true;discard(offer?.id);offer=null;done="";
    status=mpiRecipe(selected)?"Checking the dedicated destination, local Python ABI and existing system MPI…":"Checking the fixed workspace and local offline Python tools…";paint();
    try{
      const raw=await (mpiRecipe(selected)?invoke("core_python_workspace_review",{recipe:selected}):invoke("core_python_workspace_review"));
      if(visit!==seq||!current()){discard(raw?.id);return;}
      if(!validWorkspaceOffer(raw,selected)){discard(raw?.id);status="The check returned an unverified result. Nothing was prepared.";return;}
      offer=raw;status=raw.state==="canPrepare"?"The named location is available. Review this plan before preparing it.":outcomes.get(raw.state);
      if(mpiRecipe(selected)&&raw.state==="previouslyPrepared")status="A prior MPI4Py installation and ABI-check record was found. Current MPI usability was not retested. See Core inventory for package records.";
    }catch(e){
      if(visit===seq&&current())status=e==="workspaceRestartRequired"?"Desktop could not confirm an earlier process stopped. Close and reopen Rusty Stack before checking again.":e==="workspaceBusy"?"Finish the current workstation operation, then check again.":"Desktop couldn’t complete this check. No preparation was started.";
    }finally{if(visit===seq){checking=false;paint();}}
  }
  function back(){if(!current()||!offer||job)return;discard(offer.id);offer=null;done="Review canceled. Nothing was prepared.";status=done;paint();}
  async function prepare(){
    if(!current()||checking||job||offer?.state!=="canPrepare")return;
    const active={id:offer.id,recipe,stopping:false,accepted:false};job=active;offer=null;done="";status="Starting the reviewed workspace preparation…";paint();
    try{
      const progress=channel();
      progress.onmessage=msg=>{if(job===active&&!active.stopping&&!active.accepted&&stages.has(msg?.stage)){status=stages.get(msg.stage);paint();}};
      const result=await invoke("core_python_workspace_prepare",{id:active.id,progress});
      const isMpi=mpiRecipe(active.recipe);
      done=isMpi&&["prepared","preparedWithDiagnostics"].includes(result?.state)?
        "Installed MPI4Py 4.1.2 in desktop-mpi4py. Pinned files and selected native MPI ABI query passed. Your default is unchanged. No MPI workload ran."+ (result.state==="preparedWithDiagnostics"?" The MPI library also emitted diagnostics; a working distributed or GPU workload is not established.":""):
        !isMpi&&result?.state==="prepared"?"Prepared desktop-workspace. Its Python and pip ran successfully. Your default is unchanged. Check again to read the preparation record.":
        result?.state==="stopped"?"Preparation stopped before publication. Check again before retrying.":
        "Desktop could not verify the final workspace state. Check again before taking another action; don’t assume the workspace is absent.";
    }catch(e){done=e==="workspaceRestartRequired"?"Desktop could not confirm that its local process stopped. Close and reopen Rusty Stack before starting another operation.":
        e==="workspaceStageRetained"?"Desktop could not confirm removal of its temporary workspace. No completed workspace was confirmed. Check before taking another action.":
        e==="workspaceBusy"?"Another workstation operation is active. Nothing was started by this request. Check again when it finishes.":
        e==="workspaceStale"?"This review expired or changed. Check again before preparing the workspace.":
        e==="workspacePackageUnavailable"?"The pinned public wheel could not be obtained. No completed MPI4Py environment was published. Check again before retrying.":
        e==="workspacePackageIntegrity"?"The reviewed package or its destination changed. No completed MPI4Py environment was confirmed. Check again.":
        e==="workspaceMpiUnverified"?"The installed binding could not confirm the reviewed system MPI ABI. No completed MPI4Py environment was published. Check the existing system MPI before retrying.":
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
    n=Object.fromEntries(["check","plan","version","prepare","back","stop","status","recipe","description","destination","effects","title","mpi","pin"].map(k=>[k,el(k)]));
    n.recipe.onchange=e=>{if(e.isTrusted&&current()&&interactive())choose(n.recipe.value);};
    for(const [node,fn] of [[n.check,check],[n.prepare,prepare],[n.back,back],[n.stop,stop]])
      node.onclick=e=>{if(e.isTrusted&&current()&&slot===next&&interactive()&&!node.closest("[hidden]")&&node.getAttribute("aria-disabled")!=="true")void fn();};
    paint();
  }
  return {attach};
}
