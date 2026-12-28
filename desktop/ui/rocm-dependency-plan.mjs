// Fixed native review and optional acquisition-only preparation. Native input
// is a native-owned single-use receipt ID, never package, path, command or URL.
const scope="localUbuntuNobleAmd64OsNamespaceOwnerRocm721DependenciesOnly";
const identity="1a02bc5960a8074d77e2037e76888682ded942a83b801c60bdf2e67f7b921138";
const broker="exactTransactionBrokerUnavailable";
const available="exactArchivePreparationAvailable";
// Exact display-side projection of owner-cpu-manifest.json; native remains authoritative.
// The receipt tests pin the manifest digest, compare every package field and test budget boundaries.
const minimumFreeBytes=10737418240;
const pins=new Map([
  ["hipblaslt","1.2.2",1613836012,4872664,"334e6b2c2c779517740a31b884efb0f86db7dc0d781a0fce688da26d1ff2f458"],
  ["rocsolver","3.32.0",767998096,1694806,"a59fe733f0b5953d2b2704feb21520c55f329fef7f4a368f1cdc2e9f9efa53b2"],
  ["rocblas","5.2.0",164793360,763928,"b02c03d59cadb428e20142d1765664dda4c852720d158d40e9d2781781b196ef"],
  ["comgr","3.0.0",40334664,469139,"237aa75c2bd9f1c23532b5c0681e0ef01c45bff607fdf314b05bc0cca44e5087"],
  ["hip-runtime-amd","7.2.53211",9959856,83859,"e94b1466208e91ddee85db475658113c71db565fee6f3f39e973ab2b6c1552d8"],
  ["hsa-rocr","1.18.0",912124,13901,"3485899502a1ca8b058a4ae35890f8c7713625aebe0fb6938ff7fe3921d64b30"],
  ["roctracer","4.1.70201",294240,1705,"4f99f047ee429a591b40a6c41909cadc28d22eedf5066a98cc29336d3a15bfbf"],
  ["rocprofiler-register","0.6.0",194264,1809,"4c1d580f4dbe456b98c1965fc0c575a113f463a10055186d2bb5c5a92e6eaefd"],
  ["hipblas","3.2.0",118160,1780,"117363fb1cd6a5885e2ff81ee8816c2aaed5c226c72cb962cb45ac11cac2f6d8"],
  ["rocm-core","7.2.1",29140,303,"d25ef0c49da9af08fb5b3d9c05ea16369a62ddb54428cdc3518c078474d45d1a"],
  ["rocminfo","1.0.0",22708,107,"fecfd9b9f113c85b8bbf9c71fa7169fac1819a5004f03ccd883f4c969a540346"],
].map(([base,v,downloadBytes,installedKib,sha256])=>{
  const name=base+"-rpath7.2.1",version=v+".70201-81~24.04";
  return [name,Object.freeze({name,version,architecture:"amd64",downloadBytes,installedKib,sha256,
    filename:"pool/main/"+base[0]+"/"+name+"/"+name+"_"+version+"_amd64.deb"})];
}));
const names=new Set(pins.keys());
const legacyNames=new Set([...names].map(n=>n.replace(/-rpath7\.2\.1$/,"")));
const status=Object.freeze({
  unsupportedHost:"This package review requires Ubuntu 24.04 x86-64 in the local OS environment, outside recognized container or WSL boundaries. Other setup checks remain available.",
  hostEvidenceUnavailable:"Desktop could not establish the local package database or target disk facts.",
  canceled:"The review stopped. No result was retained.",
  catalogUnavailable:"The pinned AMD catalog could not be reached or its verifier is unavailable. No packages were downloaded or installed.",
  catalogRejected:"The catalog did not match the signed AMD package recipe. No installation is authorized.",
  inventoryUnavailable:"Desktop could not confirm the local system package database. It will not assume the packages are absent.",
  existingConflict:"Installed package records need a separate review before this exact ROCm release could be prepared.",
  existingTreeNeedsReview:"A ROCm 7.2.1 directory already exists, but the exact package records are incomplete. Desktop will not replace it.",
  snapshotChanged:"The system package database changed during review. Check matching packages again.",
  insufficientDisk:"The reviewed AMD packages need more available space on the target or package cache.",
  resolverUnavailable:"The system package manager could not confirm an exact transaction from its configured sources. The signed AMD list alone is not a complete installation plan.",
  localCatalogMismatch:"The local package manager proposed metadata or packages that did not match the reviewed recipe.",
  additionalPackagesNeedReview:"The package manager dry run includes additional dependencies. Their sources and complete installation transaction still need review.",
  transactionObserved:"The dry run matched the reviewed AMD additions. This is a read-only observation, not an authorized installation.",
  presentNeedsLoaderCheck:"The expected package records are present. Use the runtime dependency check to see whether the pinned Rusty Llama can actually load these libraries."
});
const shape=(v,fields)=>!!v&&typeof v==="object"&&!Array.isArray(v)&&Object.keys(v).length===fields.length&&fields.every(k=>Object.hasOwn(v,k));
const positive=n=>Number.isSafeInteger(n)&&n>=0;
const amount=n=>n===null||positive(n);
const name=n=>typeof n==="string"&&/^[a-z0-9][a-z0-9+.-]{0,127}$/.test(n);
const version=n=>typeof n==="string"&&/^[a-zA-Z0-9.+~:\-]{1,128}$/.test(n);
function observed(p,expected){
  return shape(p,["name","architecture","version","configured"])&&p.name===expected&&name(p.architecture)&&
    version(p.version)&&typeof p.configured==="boolean";
}
function pinned(p){
  if(!shape(p,["name","version","architecture","downloadBytes","installedKib","sha256","filename"]))return false;
  const expected=pins.get(p.name);
  return !!expected&&Object.keys(expected).every(k=>p[k]===expected[k]);
}
function packageRow(row){
  if(!shape(row,["pin","existing","observed"])||!pinned(row.pin)||!Array.isArray(row.observed)||
    row.observed.length>8||!row.observed.every(o=>observed(o,row.pin.name)))return false;
  const exact=row.observed.length===1&&row.observed[0].configured&&
    row.observed[0].architecture==="amd64"&&row.observed[0].version===row.pin.version;
  return row.existing===(row.observed.length===0?"missing":exact?"exactPackage":"conflict");
}
export function readRocmReview(raw){
  const ready=raw?.installation===available;
  if(ready){if(!shape(raw,["dependencies","installation","preparationId"])||!idOk(raw.preparationId))return null;}
  else if(!shape(raw,["dependencies","installation"])||raw.installation!==broker)return null;
  const d=raw.dependencies;
  if(!shape(d,["state","scope","ownerManifestSha256","requiredLibraryRoot","signedCatalogVerified","nativeResolverObserved","installationAuthorized",
    "packages","legacyPackagesNeedingReview","proposedAmdDownloadBytes","proposedAmdInstalledKib","additionalPackagesNeedingReview",
    "targetFreeBytes","packageCacheFreeBytes","sharedVolume"])||typeof d.state!=="string"||!Object.hasOwn(status,d.state)||d.scope!==scope||
    d.ownerManifestSha256!==identity||d.requiredLibraryRoot!=="/opt/rocm-7.2.1/lib"||
    typeof d.signedCatalogVerified!=="boolean"||typeof d.nativeResolverObserved!=="boolean"||d.installationAuthorized!==false||
    !positive(d.proposedAmdDownloadBytes)||d.proposedAmdDownloadBytes>2598492624||!positive(d.proposedAmdInstalledKib)||d.proposedAmdInstalledKib>7904001||
    !amount(d.targetFreeBytes)||!amount(d.packageCacheFreeBytes)||(d.sharedVolume!==null&&typeof d.sharedVolume!=="boolean"))return null;
  if(!Array.isArray(d.packages)||![0,names.size].includes(d.packages.length)||!d.packages.every(packageRow)||
    new Set(d.packages.map(p=>p.pin.name)).size!==d.packages.length||
    !Array.isArray(d.legacyPackagesNeedingReview)||d.legacyPackagesNeedingReview.length>88||
    !d.legacyPackagesNeedingReview.every(o=>legacyNames.has(o?.name)&&observed(o,o.name))||
    !Array.isArray(d.additionalPackagesNeedingReview)||d.additionalPackagesNeedingReview.length>256||
    !d.additionalPackagesNeedingReview.every(p=>shape(p,["name","version","architecture"])&&name(p.name)&&
      version(p.version)&&["all","amd64"].includes(p.architecture)&&!names.has(p.name)))return null;
  const missing=d.packages.filter(p=>p.existing==="missing");
  if(missing.reduce((sum,p)=>sum+p.pin.downloadBytes,0)!==d.proposedAmdDownloadBytes||
    missing.reduce((sum,p)=>sum+p.pin.installedKib,0)!==d.proposedAmdInstalledKib||
    (d.packages.length>0&&!d.signedCatalogVerified))return null;
  const planned=["transactionObserved","additionalPackagesNeedReview"].includes(d.state);
  const fullRows=d.packages.length===names.size;
  const conflicting=d.legacyPackagesNeedingReview.length>0||d.packages.some(p=>p.existing==="conflict");
  const diskFields=[d.targetFreeBytes,d.packageCacheFreeBytes,d.sharedVolume];
  const hasDisk=diskFields.every(v=>v!==null);
  if(!hasDisk&&!diskFields.every(v=>v===null))return null;
  const enoughDisk=hasDisk&&(d.sharedVolume?
    Math.min(d.targetFreeBytes,d.packageCacheFreeBytes)>=Math.max(minimumFreeBytes,d.proposedAmdInstalledKib*1024+d.proposedAmdDownloadBytes):
    d.targetFreeBytes>=d.proposedAmdInstalledKib*1024&&d.packageCacheFreeBytes>=d.proposedAmdDownloadBytes);
  if(planned!==d.nativeResolverObserved||
    (hasDisk&&(!fullRows||!missing.length||conflicting))||
    (hasDisk&&!enoughDisk&&d.state!=="insufficientDisk")||
    (d.state==="insufficientDisk"&&(!hasDisk||enoughDisk))||
    (planned&&(!fullRows||!missing.length||conflicting||!enoughDisk))||
    ((d.state==="additionalPackagesNeedReview")!==(d.additionalPackagesNeedingReview.length>0))||
    (conflicting&&d.state!=="existingConflict")||
    (d.state==="existingConflict"&&(!fullRows||(!conflicting&&!enoughDisk)))||
    (fullRows&&!conflicting&&!missing.length&&d.state!=="presentNeedsLoaderCheck")||
    (d.state==="presentNeedsLoaderCheck"&&(!fullRows||conflicting||missing.length||hasDisk))||
    (d.state==="existingTreeNeedsReview"&&(!fullRows||conflicting||!missing.length||hasDisk))||
    (["resolverUnavailable","localCatalogMismatch"].includes(d.state)&&!enoughDisk)||
    (["unsupportedHost","canceled","catalogUnavailable"].includes(d.state)&&(d.signedCatalogVerified||fullRows||hasDisk)))return null;
  if(ready&&d.state!=="transactionObserved")return null;
  return d;
}

const idOk=id=>typeof id==="string"&&/^[a-f0-9]{32}$/.test(id);
export function makeRocmReviewProbe({invoke,channel}){
  return async signal=>{
    if(signal.aborted)return {kind:"unconfirmed"};
    let id=null,finished=false,sent=false;
    const stop=()=>{
      if(finished||!signal.aborted||!id||sent)return;
      sent=true;
      void Promise.resolve().then(()=>finished?null:invoke("inference_rocm_dependency_review_cancel",{id})).catch(()=>{});
    };
    const events=channel();
    events.onmessage=notice=>{
      if(finished||id!==null||!shape(notice,["id"])||!idOk(notice.id))return;
      id=notice.id;stop();
    };
    signal.addEventListener("abort",stop,{once:true});
    try{
      const raw=await invoke("inference_rocm_dependency_review",{events});
      const receipt=readRocmReview(raw);
      if(signal.aborted){
        if(receipt&&raw.installation===available)void Promise.resolve().then(()=>invoke("inference_rocm_dependency_prepare_discard",{id:raw.preparationId})).catch(()=>{});
        return {kind:"unconfirmed"};
      }
      return receipt?{kind:"receipt",receipt,...(raw.installation===available?{preparationId:raw.preparationId}:{})}:{kind:"unconfirmed"};
    }catch(e){
      if(e==="rocmReviewCanceled")return {kind:"stopped"};
      if(!signal.aborted&&e==="rocmReviewBusy")return {kind:"busy"};
      if(!signal.aborted&&e==="rocmReviewUnsupported")return {kind:"unsupported"};
      return {kind:"unconfirmed"};
    }finally{finished=true;signal.removeEventListener("abort",stop);}
  };
}

const acquisitionCopy=Object.freeze({
  brokerUnavailable:"The independently qualified system helper is unavailable. Recheck matching packages.",
  authorizationUnavailable:"Administrator authorization was not available or did not finish. No preparation was confirmed.",
  reviewMalformed:"The reviewed transaction could not be submitted. Recheck matching packages.",
  reviewMalformedOrStopped:"The helper did not accept a complete review; no preparation was confirmed. Recheck matching packages.",
  nativeOwnerUnavailable:"The helper could not start its owned acquisition supervisor. Recheck matching packages.",
  acquisitionStoppedNotInstalled:"Preparation stopped. Nothing was installed.",
  exactNativeMethodUnavailable:"The exact native transfer method is unavailable. Nothing was installed.",
  publisherOrHostUnverified:"The helper could not reverify the signed catalog or supported host. Nothing was installed.",
  exactNativeTransactionUnavailable:"The helper could not confirm the lock-bound transaction. Nothing was installed.",
  freshReviewRequired:"The package state or signed plan changed. Check matching packages again. Nothing was installed.",
  exactArchiveAcquisitionFailed:"The exact reviewed archives could not be acquired and verified. Nothing was installed.",
  archiveStageCapacityUnavailable:"The private archive stage does not have the required capacity. Nothing was installed.",
  nativeOwnerOrStageCleanupUncertain:"The helper did not confirm process or archive-stage cleanup. Close and reopen Desktop before starting another workstation operation.",
  archiveStageCleanupUncertain:"The helper did not confirm private archive-stage cleanup. Close and reopen Desktop before starting another workstation operation.",
  exactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled:"All exact reviewed archive bytes were verified and the private stage was removed. Nothing was installed or retained for later installation.",
  completedBeforeStop:"Verification finished and the private stage was removed before Stop took effect. Nothing was installed or retained."
});
export function readRocmPreparation(raw){
  return shape(raw,["result","installed"])&&raw.installed===false&&typeof raw.result==="string"&&Object.hasOwn(acquisitionCopy,raw.result)?raw.result:null;
}
export function makeRocmPreparationProbe({invoke}){
  return async(id,signal)=>{
    if(!idOk(id))return {kind:"unconfirmed"};
    // The native slot recognizes Stop even before its reviewed operation
    // takes ownership of the receipt. The promise settles only after join.
    const stop=()=>{void Promise.resolve().then(()=>invoke("inference_rocm_dependency_prepare_cancel",{id})).catch(()=>{});};
    signal.addEventListener("abort",stop,{once:true});
    try{
      if(signal.aborted){stop();return {kind:"stopUnconfirmed"};}
      const raw=await invoke("inference_rocm_dependency_prepare",{id});
      const result=readRocmPreparation(raw);
      if(!result)return {kind:signal.aborted?"stopUnconfirmed":"unconfirmed"};
      // Preserve the cleanup receipt even after Stop. A result never grants
      // install authority. A success racing Stop must not say it was stopped.
      return {kind:"preparation",result:signal.aborted&&result==="exactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled"?"completedBeforeStop":result};
    }catch(e){
      if(e==="rocmPreparationReviewRequired")return {kind:"reviewRequired"};
      if(e==="rocmReviewBusy")return {kind:"busy"};
      return {kind:signal.aborted?"stopUnconfirmed":"unconfirmed"};
    }finally{signal.removeEventListener("abort",stop);}
  };
}
const idle="Check the exact publisher catalog, package records and read-only system package-manager plan. Only small signed metadata is fetched; no software is installed.";
const copy={
  checking:"Checking the signed package metadata and local package manager…",
  stopping:"Stop requested. Waiting for the owned review to finish.",
  stopped:"The review stopped. No result was retained.",
  busy:"Another workstation operation is active. Finish it before reviewing matching packages.",
  unsupported:status.unsupportedHost,
  unconfirmed:"Desktop did not confirm a dependency plan. Check again.",
  stopUnconfirmed:"No result was accepted after Stop. Check again before another attempt.",
  preparing:"Preparing only the reviewed archives. Administrator authorization may open separately; nothing will be installed.",
  preparationStopping:"Stop requested. Waiting for the exact helper to exit and confirm cleanup. Dismiss any still-open authorization dialog.",
  reviewRequired:"This exact review expired or changed. Check matching packages again."
};
// Checks is a top-level section below h1; First Answer and the component
// inspector already own an h2. Keep the nested result one level below either.
const markup=topLevel=>(topLevel?'<h2>Matching ROCm dependencies</h2>':'<h3>Matching ROCm dependencies</h3>')
  +'<p>Rusty Llama’s exact ROCm 7.2.1 libraries are needed even for CPU-only inference.</p>'
  +'<div class="actions"><button type="button" class="button secondary" data-rocm-review aria-describedby="rocm-plan-status">Check matching ROCm packages</button>'
  +'<button type="button" class="button secondary" data-rocm-prepare aria-describedby="rocm-prepare-note rocm-plan-status" hidden>Download and verify reviewed packages</button>'
  +'<button type="button" class="button ghost" data-rocm-stop aria-describedby="rocm-plan-status" hidden>Stop dependency review</button></div>'
  +'<p role="status" aria-atomic="true" id="rocm-plan-status">'+idle+'</p>'
  +'<div data-rocm-result hidden><p data-rocm-facts></p><details data-rocm-details><summary data-rocm-count></summary><ul data-rocm-packages></ul></details>'
  +'<div data-rocm-extra hidden>'+(topLevel?'<h3>Additional packages needing review</h3>':'<h4>Additional packages needing review</h4>')+'<ul data-rocm-additions></ul></div></div>'
  +'<p class="quiet" data-rocm-prepare-note id="rocm-prepare-note" hidden>This optional step downloads the displayed missing packages and checks their exact bytes in a private temporary stage. It needs administrator authorization, removes the stage afterward, and does not install anything.</p>'
  +'<p class="quiet" data-rocm-install-boundary>Installation is not available in this build: the exact transaction is not yet qualified for package installation. This check does not install packages or start inference.</p>';
const size=n=>n===0?"0 bytes":n<1024**2?(n/1024).toFixed(1)+" KiB":
  n<1024**3?(n/1024**2).toFixed(1)+" MiB":(n/1024**3).toFixed(2)+" GiB";
const existingText={missing:"Not installed",exactPackage:"Exact package recorded",conflict:"Needs review"};

export function createRocmDependencyReview({invoke,channel,owns,interactive=()=>true}){
  const probe=makeRocmReviewProbe({invoke,channel});
  const prepareProbe=makeRocmPreparationProbe({invoke});
  let mount=null;
  const current=m=>mount===m&&m.root.isConnected&&owns(m.root);
  const canAct=m=>current(m)&&interactive();
  function paint(m){
    if(!current(m))return;
    const active=m.root.ownerDocument.activeElement;
    const focused=active===m.stop||active===m.prepare;
    const showStop=!!m.job;
    const acquisition=m.job?.type==="prepare";
    const ready=idOk(m.preparationId)&&m.phase==="receipt";
    m.prepare.hidden=!ready;
    m.prepareNote.hidden=!ready;
    m.prepare.setAttribute("aria-disabled",String(showStop));
    m.boundary.textContent=ready||acquisition||m.phase==="preparation"?"Installation remains unavailable; this optional step verifies archives only.":m.receipt?.state==="transactionObserved"?"Installation is not available in this build. No independently qualified archive preparation helper is available for this review, or a fresh review is required.":"Installation is not available in this build. This review does not install packages or start inference.";
    m.check.setAttribute("aria-disabled",String(showStop));
    m.stop.setAttribute("aria-disabled",String(m.job?.stopRequested===true));
    m.stop.hidden=!showStop;
    m.stop.textContent=m.job?.stopRequested?"Stop requested":acquisition?"Stop archive preparation":"Stop dependency review";
    m.check.textContent=m.job?(acquisition?"Preparing reviewed packages…":"Checking matching ROCm packages…"):m.phase==="idle"?"Check matching ROCm packages":"Recheck matching ROCm packages";
    m.status.textContent=m.phase==="idle"?idle:m.phase==="receipt"?status[m.receipt.state]:m.phase==="preparation"?acquisitionCopy[m.preparationResult]:copy[m.phase];
    if(focused&&interactive()&&active===m.prepare&&m.prepare.hidden&&showStop)m.stop.focus({preventScroll:true});
    else if(focused&&!showStop&&interactive()&&(active===m.stop||m.prepare.hidden))m.check.focus({preventScroll:true});
  }
  function result(m,d){
    if(!current(m))return;
    m.results.hidden=!d;
    m.details.hidden=true;m.details.open=false;m.packages.replaceChildren();m.extra.hidden=true;m.additions.replaceChildren();
    if(!d)return;
    const facts=[d.signedCatalogVerified?"Signed AMD catalog verified.":"Signed catalog not confirmed."];
    if(d.packages.length){
      facts.push("Missing AMD package download: "+size(d.proposedAmdDownloadBytes)+". Installed space: "+size(d.proposedAmdInstalledKib*1024)+".");
      if(d.targetFreeBytes!==null&&d.packageCacheFreeBytes!==null)
        facts.push("Available target space: "+size(d.targetFreeBytes)+". Package cache: "+size(d.packageCacheFreeBytes)+".");
      m.details.hidden=false;
      m.count.textContent="Exact AMD package records ("+d.packages.length+")";
      for(const row of d.packages){
        const li=m.root.ownerDocument.createElement("li");
        const versions=row.observed.map(p=>p.version+" ("+p.architecture+")"+(p.configured?"":" not configured"));
        li.textContent=row.pin.name+" · "+row.pin.version+" · "+existingText[row.existing]+(versions.length?" — Found: "+versions.join(", "):"");
        m.packages.append(li);
      }
      for(const item of d.legacyPackagesNeedingReview){
        const li=m.root.ownerDocument.createElement("li");li.textContent="Existing legacy package: "+item.name+" "+item.version;m.packages.append(li);
      }
    }
    if(d.additionalPackagesNeedingReview.length){
      m.extra.hidden=false;
      for(const item of d.additionalPackagesNeedingReview){const li=m.root.ownerDocument.createElement("li");
        li.textContent=item.name+" · "+item.version+" ("+item.architecture+") — source not qualified";m.additions.append(li);}
    }
    m.facts.textContent=facts.join(" ");
  }
  function discard(m){
    const id=m.preparationId;m.preparationId=null;
    if(idOk(id))void Promise.resolve().then(()=>invoke("inference_rocm_dependency_prepare_discard",{id})).catch(()=>{});
  }
  async function review(m){
    if(!canAct(m)||m.job)return;
    discard(m);
    const job={type:"review",cancel:new AbortController(),stopRequested:false};
    m.job=job;m.phase="checking";m.receipt=null;result(m,null);paint(m);
    let reply;
    try{reply=await probe(job.cancel.signal);}catch{reply={kind:"unconfirmed"};}
    if(m.job!==job||!current(m)){
      if(idOk(reply.preparationId))void Promise.resolve().then(()=>invoke("inference_rocm_dependency_prepare_discard",{id:reply.preparationId})).catch(()=>{});
      return;
    }
    m.job=null;
    m.phase=job.stopRequested&&reply.kind!=="stopped"?"stopUnconfirmed":reply.kind;
    m.receipt=m.phase==="receipt"?reply.receipt:null;
    m.preparationId=m.phase==="receipt"?reply.preparationId:null;
    if(m.phase!=="receipt"&&idOk(reply.preparationId))void Promise.resolve().then(()=>invoke("inference_rocm_dependency_prepare_discard",{id:reply.preparationId})).catch(()=>{});
    result(m,m.receipt);paint(m);
  }
  async function prepare(m){
    if(!canAct(m)||m.job||m.phase!=="receipt"||!idOk(m.preparationId))return;
    const id=m.preparationId;m.preparationId=null;
    const job={type:"prepare",cancel:new AbortController(),stopRequested:false};
    m.job=job;m.phase="preparing";paint(m);
    let reply;
    try{reply=await prepareProbe(id,job.cancel.signal);}catch{reply={kind:"unconfirmed"};}
    // A busy or interrupted attempt may leave an unconsumed native review;
    // explicit recheck is always required after preparation is attempted.
    void Promise.resolve().then(()=>invoke("inference_rocm_dependency_prepare_discard",{id})).catch(()=>{});
    if(m.job!==job||!current(m))return;
    m.job=null;m.phase=reply.kind;m.preparationResult=reply.result;paint(m);
  }
  function stop(m){
    if(!canAct(m)||!m.job||m.job.stopRequested)return;
    m.job.stopRequested=true;m.phase=m.job.type==="prepare"?"preparationStopping":"stopping";paint(m);m.job.cancel.abort();
  }
  function retire(){
    const old=mount;mount=null;
    if(!old)return;
    old.listeners.abort();old.job?.cancel.abort();old.job=null;discard(old);
    old.check.setAttribute("aria-disabled","true");old.stop.hidden=true;
  }
  return {attach(root){
    if(mount?.root===root&&current(mount))return;
    retire();
    if(!root||!root.isConnected||!owns(root))return;
    root.innerHTML=markup(root.hasAttribute("data-rocm-top-level"));
    const q=s=>root.querySelector(s),m={root,listeners:new AbortController(),job:null,phase:"idle",receipt:null,preparationId:null,preparationResult:null,
      check:q("[data-rocm-review]"),prepare:q("[data-rocm-prepare]"),prepareNote:q("[data-rocm-prepare-note]"),boundary:q("[data-rocm-install-boundary]"),stop:q("[data-rocm-stop]"),status:q("#rocm-plan-status"),results:q("[data-rocm-result]"),
      details:q("[data-rocm-details]"),count:q("[data-rocm-count]"),facts:q("[data-rocm-facts]"),packages:q("[data-rocm-packages]"),
      extra:q("[data-rocm-extra]"),additions:q("[data-rocm-additions]")};
    mount=m;
    for(const [node,action] of [[m.check,()=>review(m)],[m.prepare,()=>prepare(m)],[m.stop,()=>stop(m)]])
      node.addEventListener("click",event=>{if(event.isTrusted&&!node.hidden&&node.getAttribute("aria-disabled")!=="true")void action();},{signal:m.listeners.signal});
    paint(m);
  }};
}
