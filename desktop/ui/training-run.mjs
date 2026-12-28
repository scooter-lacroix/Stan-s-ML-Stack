// Native, reviewed training surface. Renderer has no path, process, model
// download URL, checkpoint directory or arbitrary command authority.
const idOk=x=>typeof x==="string"&&/^[a-f0-9]{32}$/.test(x);
const hashOk=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
const uint=(x,max)=>Number.isSafeInteger(x)&&x>=0&&x<=max;
const phases=new Set(["preparing","installingRuntime","loading","training","publishing","pausing","stopping","paused","completed","stopped","failed","interrupted"]);
const activePhase=p=>["preparing","installingRuntime","loading","training","publishing","pausing","stopping"].includes(p);
const availability=new Map([
  ["readyForReview","The pinned CPU training input roster is present. Start will still verify every byte before loading anything."],
  ["pythonUnavailable","The supported native CPython 3.12 interpreter or isolation launcher is unavailable. No training process can start."],
  ["isolationUnavailable","Desktop could not verify native CPython 3.12 and the required isolated worker environment. No download or training can start."],
  ["isolationCleanupUncertain","Desktop could not confirm cleanup of the isolated readiness check. Restart Desktop before training."],
  ["spaceUnavailable","The managed training filesystem has insufficient free space for the pinned assets and private attempt estimate. Free space and refresh."],
  ["storageUnavailable","Desktop could not verify the managed training filesystem. No download or training can start."],
  ["cacheUnavailable","The pinned training wheels and model assets are not available in Desktop's managed cache. No training process can start."],
  ["checking","Desktop is checking training readiness. Refresh after that check finishes."], ["unsupported","This native training recipe is not supported by this package or host."], ["busy","Another Desktop instance owns the training job. Refresh after it releases the job."], ["recheckRequired","A durable training outcome needs verification. No further job can start until the exact receipt is recovered."]
]);
const desc={preparing:"Preparing and independently verifying the reviewed dataset and runtime…",
  installingRuntime:"Installing the exact verified runtime in the private job environment…",
  loading:"Loading the verified CPU model…",training:"Training the selected local dataset.",
  publishing:"Verifying and publishing the exact output…",pausing:"Pause requested. Waiting for the worker to publish a verified checkpoint.",
  stopping:"Stop requested. Waiting for the owned worker to exit.",paused:"Paused at a verified checkpoint.",
  completed:"Training completed with a verified result.",stopped:"The owned training worker stopped.",
  failed:"The training attempt ended without a verified result.",interrupted:"The earlier job did not finish normally. No active worker or resumable state is claimed."};
const dataKeys=["bytes","longestLineBytes","records","schema","sha256"];
const hasKeys=(obj,keys)=>!!obj&&typeof obj==="object"&&!Array.isArray(obj)&&Object.keys(obj).sort().join(",")===keys.slice().sort().join(",");
function validFacts(x){return hasKeys(x,dataKeys)&&x.schema==="rusty-training-text-jsonl/v1"&&
  uint(x.bytes,64*1024*1024)&&x.bytes>0&&uint(x.records,100000)&&x.records>0&&
  uint(x.longestLineBytes,256*1024)&&x.longestLineBytes>0&&x.records<=x.bytes&&x.longestLineBytes<=x.bytes&&hashOk(x.sha256);}
const sameFacts=(a,b)=>Boolean(a&&b&&dataKeys.every(k=>a[k]===b[k]));
const jobKeys=["adapterSha256","attemptId","checkpointReceiptSha256","dataset","error","jobId","loss","phase","resultReceiptSha256","revision","stateSha256","step","steps","tokens","priorPause"];
export function validTrainingJob(x){
  if(!hasKeys(x,jobKeys)||!idOk(x.jobId)||!idOk(x.attemptId)||!uint(x.revision,Number.MAX_SAFE_INTEGER)||
     !phases.has(x.phase)||!uint(x.steps,64)||x.steps===0||!uint(x.step,x.steps)||!validFacts(x.dataset)||
     !(x.loss===null||Number.isFinite(x.loss)&&x.loss>=0)||!(x.tokens===null||uint(x.tokens,Number.MAX_SAFE_INTEGER))||
     ![x.adapterSha256,x.resultReceiptSha256,x.checkpointReceiptSha256,x.stateSha256].every(v=>v===null||hashOk(v))||
     !(x.error===null||["unavailable","changed","canceled","failed","cleanupUncertain","recordUnavailable","publicationUncertain"].includes(x.error)))return false;
  if(x.priorPause!==null&&(!hasKeys(x.priorPause,["producerAttemptId","step","receiptSha256","stateSha256"])||!idOk(x.priorPause.producerAttemptId)||x.priorPause.producerAttemptId===x.attemptId||!uint(x.priorPause.step,x.steps-1)||x.priorPause.step===0||!hashOk(x.priorPause.receiptSha256)||!hashOk(x.priorPause.stateSha256)||["paused","completed","stopped"].includes(x.phase)))return false;
  if(x.phase==="failed"&&x.error==="recordUnavailable")return (x.checkpointReceiptSha256===null&&x.stateSha256===null&&x.resultReceiptSha256===null&&x.adapterSha256===null)||(hashOk(x.checkpointReceiptSha256)&&hashOk(x.stateSha256)&&x.resultReceiptSha256===null&&x.adapterSha256===null)||(hashOk(x.resultReceiptSha256)&&hashOk(x.adapterSha256)&&hashOk(x.stateSha256)&&x.checkpointReceiptSha256===null);
  if(x.phase==="paused")return x.step>0&&x.step<x.steps&&hashOk(x.checkpointReceiptSha256)&&hashOk(x.stateSha256)&&x.resultReceiptSha256===null&&x.adapterSha256===null;
  if(x.phase==="completed")return x.step===x.steps&&hashOk(x.resultReceiptSha256)&&hashOk(x.adapterSha256)&&x.checkpointReceiptSha256===null&&hashOk(x.stateSha256);
  return x.checkpointReceiptSha256===null&&x.stateSha256===null&&x.resultReceiptSha256===null&&x.adapterSha256===null;
}
const planKeys=["attemptId","dataset","datasetId","id","jobId","recipe","resumeStep","steps"];
function validPlan(x,d,steps,paused){return hasKeys(x,planKeys)&&idOk(x.id)&&idOk(x.jobId)&&idOk(x.attemptId)&&x.datasetId===d.id&&
  sameFacts(x.dataset,d)&&validFacts(x.dataset)&&x.steps===steps&&x.recipe==="smollm2-cpu-v1"&&
  x.resumeStep===(paused?.step??0)&&(!paused||x.jobId===paused.jobId&&x.attemptId!==paused.attemptId);}
const shell='<h2>Train a local model</h2><p>First supported recipe: pinned SmolLM2-135M CPU FP32 LoRA (rank 8, alpha 16, q/v projections, AdamW 0.0001, seed 9012). One pass over the selected prefix, no shuffle or repeat. Dataset maximum 4 MiB / 64 rows; selected rows must fit 128 tokens without truncation.</p>'
 +'<p data-run-availability role="status" aria-live="polite">Checking native training availability…</p>'
 +'<div class="actions"><button type="button" class="button ghost" data-run-refresh>Refresh training status</button><button type="button" class="button secondary" data-run-setup-review>Review runtime and base-model setup</button></div>'
 +'<section data-run-setup-plan hidden aria-label="Managed training setup review"><h3>Confirm local runtime and model download</h3><p data-run-setup-facts></p><p class="quiet">Desktop downloads the pinned assets only, verifies every hash, and publishes a private cache without replacing existing files. No training starts.</p><div class="actions"><button type="button" class="button primary" data-run-setup-start>Download reviewed assets</button><button type="button" class="button ghost" data-run-setup-discard>Cancel setup review</button></div></section>'
 +'<section data-run-setup-progress hidden aria-label="Managed training setup status"><progress data-run-setup-meter aria-label="Downloaded verified assets" max="1" value="0"></progress><p data-run-setup-detail></p><button type="button" class="button ghost" data-run-setup-cancel>Cancel download</button></section>'
 +'<section data-run-config aria-label="Training recipe"><h3>Review training</h3><label>Training steps <input type="number" min="1" max="64" step="1" value="1" data-run-steps></label>'
 +'<p class="quiet">Training copies verified dataset bytes into a private sealed stage and creates local job files. It may consume CPU, RAM and disk space. No dataset text is sent to the renderer. No job starts without a fresh review.</p>'
 +'<div class="actions"><button type="button" class="button primary" data-run-review>Review training</button><button type="button" class="button secondary" data-run-resume hidden>Review checkpoint resume</button></div></section>'
 +'<section data-run-plan hidden aria-label="Training start review"><h3>Confirm native training</h3><p data-run-plan-facts></p>'
 +'<p class="quiet">Start will verify the dataset digest again and verify the pinned runtime and model bytes. The sealed input is kept only for this owned attempt; it is not a durable dataset copy.</p>'
 +'<div class="actions"><button type="button" class="button primary" data-run-start>Start reviewed training</button><button type="button" class="button ghost" data-run-discard>Cancel review</button></div></section>'
 +'<section data-run-job hidden aria-label="Training job status"><h3>Training job</h3><p data-run-phase></p>'
 +'<details><summary>Job and dataset identity</summary><p class="small-copy training-data-digest" data-run-job-identity></p><p class="small-copy training-data-digest" data-run-job-dataset></p></details>'
 +'<progress data-run-progress aria-label="Verified training steps" max="1" value="0"></progress><p class="training-data-digest" data-run-metrics></p>'
 +'<p class="training-data-digest" data-run-samples-summary></p><details data-run-samples hidden><summary>Step-by-step observed metrics</summary>'
 +'<table class="training-data-digest"><caption>Metrics observed in this app session for this attempt</caption><thead><tr><th scope="col">Step</th><th scope="col">Loss</th><th scope="col">Tokens in row</th></tr></thead><tbody data-run-sample-rows></tbody></table></details>'
 +'<p class="training-data-digest" data-run-result></p><p class="training-data-digest" data-run-resume-note></p><p data-run-resume-match></p><div class="actions"><button type="button" class="button secondary" data-run-pause>Pause at checkpoint</button><button type="button" class="button ghost" data-run-stop>Stop training</button></div></section>'
 +'<p role="status" aria-live="polite" aria-atomic="true" data-run-status></p>';
export function createTrainingRun({invoke,channel,owns,interactive=()=>true,consumeDataset=()=>{}}){
  let slot=null,n=null,dataset=null,plan=null,job=null,available=null,status="",pending=null,epoch=0,request=0,streamAttempt=null,setupOffer=null,setupActive=null,setupRecheck=false;
  // Only retain bounded metrics from accepted receipts for the current attempt.
  // This is an in-session view, not a durable history or a recovered curve.
  const samples=new Map();
  let samplesChanged=true;
  function adoptJob(raw){
    // A durable-record recheck can confirm a lower revision of the same
    // attempt. Keep observations at the unchanged step, not after a rewind.
    if(!raw||!job||raw.jobId!==job.jobId||raw.attemptId!==job.attemptId||
      !sameFacts(raw.dataset,job.dataset)||raw.steps!==job.steps||raw.step<job.step){
      samplesChanged=samplesChanged||samples.size>0;samples.clear();
    }
    if(raw&&raw.step>0&&(raw.loss!==null||raw.tokens!==null)){
      const previous=samples.get(raw.step);
      if(!previous||previous.loss!==raw.loss||previous.tokens!==raw.tokens){
        samples.set(raw.step,{step:raw.step,loss:raw.loss,tokens:raw.tokens});samplesChanged=true;
      }
    }
    job=raw;
  }
  const shownMetric=value=>value===null?"Not reported":String(value);
  function renderMetrics(){
    const rows=[...samples.values()].sort((a,b)=>a.step-b.step),last=rows.at(-1);
    n["samples-summary"].textContent=!job?"":rows.length?
      "Metrics observed for "+rows.length+" of "+job.steps+" training steps in this app session for this attempt. Latest observed step "+last.step+
        " · Loss: "+shownMetric(last.loss)+" · Tokens in row: "+shownMetric(last.tokens)+". Not a saved history.":
      "No measured step metrics were observed in this app session for this attempt. Previous metrics cannot be recovered from this status.";
    n.samples.hidden=!rows.length;
    // These rows contain only validated finite nonnegative numbers or the
    // fixed Not reported label. No data, paths, receipt text or markup enters.
    if(samplesChanged){
      n["sample-rows"].innerHTML=rows.map(r=>"<tr><th scope=\"row\">"+r.step+"</th><td>"+shownMetric(r.loss)+"</td><td>"+shownMetric(r.tokens)+"</td></tr>").join("");
      samplesChanged=false;
    }
  }
  function resultSummary(value){
    if(!value)return "";
    const prefix=value.error==="recordUnavailable"?"Observed receipt hashes; durable outcome not confirmed. ":"";
    if(value.resultReceiptSha256!==null)
      return prefix+"Result SHA-256 "+value.resultReceiptSha256+" · Adapter SHA-256 "+value.adapterSha256+" · State SHA-256 "+value.stateSha256;
    if(value.checkpointReceiptSha256!==null)
      return prefix+"Checkpoint SHA-256 "+value.checkpointReceiptSha256+" · State SHA-256 "+value.stateSha256;
    return "";
  }
  const current=()=>Boolean(slot?.isConnected&&owns(slot));
  const preflightReasons=["checking","pythonUnavailable","isolationUnavailable","isolationCleanupUncertain","spaceUnavailable","storageUnavailable"];
  function preflightFailure(error){
    if(!preflightReasons.includes(error))return false;
    available=error;status=availability.get(error);return true;
  }
  const disable=(node,value)=>node.setAttribute("aria-disabled",String(value));
  const eligible=()=>Boolean(dataset&&dataset.bytes<=4*1024*1024&&dataset.records<=64);
  const requiresRecheck=()=>Boolean(job&&!activePhase(job.phase)&&(job.priorPause||["recordUnavailable","publicationUncertain","cleanupUncertain"].includes(job.error)));
  const canReview=()=>Boolean(!requiresRecheck()&&available==="readyForReview"&&eligible()&&!pending&&!plan&&!setupOffer&&!setupRecheck&&!activePhase(job?.phase));
  const validSteps=()=>uint(Number(n.steps.value),64)&&Number(n.steps.value)>0&&Number(n.steps.value)<=dataset?.records;
  function paint(){
    if(!current())return;
    const focused=slot.ownerDocument.activeElement;
    n.availability.textContent=availability.get(available)??"Training availability has not been verified. Refresh status before starting.";
    n.status.textContent=status||(!eligible()&&dataset?"This recipe accepts at most 4 MiB and 64 rows. Choose a smaller dataset to train.":"");
    disable(n.refresh,Boolean(pending));
    disable(n["setup-review"],Boolean(pending||setupOffer||plan||activePhase(job?.phase)||["unsupported","busy","recheckRequired",...preflightReasons].includes(available)));
    n["setup-plan"].hidden=!setupOffer;
    n["setup-facts"].textContent=setupOffer?setupOffer.facts.base+" · "+setupOffer.facts.fileCount+" assets · "+setupOffer.facts.transferBytes.toLocaleString()+" bytes download · "+setupOffer.facts.expandedWheelBytes.toLocaleString()+" bytes expanded wheel content · Estimated free disk for cache and private attempt: "+(2*setupOffer.facts.transferBytes+setupOffer.facts.expandedWheelBytes+(3*32+4+128)*1024*1024).toLocaleString()+" bytes (roster, private copies, and overhead; not a guarantee) · Runtime lock SHA-256 "+setupOffer.facts.runtimeLockSha256:"";
    disable(n["setup-start"],Boolean(pending||!setupOffer));disable(n["setup-discard"],Boolean(pending||!setupOffer));
    n["setup-progress"].hidden=!setupActive;
    n["setup-meter"].max=setupActive?.total_bytes??1;n["setup-meter"].value=setupActive?.transferred_bytes??0;
    n["setup-detail"].textContent=setupActive?(setupActive.phase==="verifying"?"Verifying downloaded files: ":setupActive.phase==="publishing"?"Publishing verified cache: ":"Downloading: ")+(setupActive.completed_files??0)+" of "+(setupActive.total_files??setupActive.offer.facts.fileCount)+" verified files · "+(setupActive.transferred_bytes??0).toLocaleString()+" bytes transferred":"";
    disable(n["setup-cancel"],Boolean(setupActive?.cancelSending||setupActive?.cancelAccepted||!setupActive));disable(n.review,!canReview()||!validSteps()||job?.phase==="paused");
    n.resume.hidden=job?.phase!=="paused";
    disable(n.resume,!canReview()||!sameFacts(dataset,job?.dataset));
    disable(n.steps,Boolean(pending||plan||activePhase(job?.phase)||job?.phase==="paused"));
    n.plan.hidden=!plan;
    n["plan-facts"].textContent=plan?plan.dataset.records+" records · "+plan.dataset.bytes+" bytes · SHA-256 "+plan.dataset.sha256+" · "+plan.steps+" total steps"+(plan.resumeStep?" · resume at step "+plan.resumeStep:""):"";
    disable(n.start,Boolean(pending||!plan));disable(n.discard,Boolean(pending||!plan));
    n.job.hidden=!job;
    n.phase.textContent=job?((available===null?"Last observed: ":"")+(job.error==="recordUnavailable"?"The result receipt could not be durably confirmed. Refresh to recheck the exact record.":job.error==="publicationUncertain"?"Native publication is unverified. Existing artifacts and prior checkpoint are retained.":desc[job.phase])):"";
    n["job-identity"].textContent=job?"Job "+job.jobId+" · Attempt "+job.attemptId:"";
    n["job-dataset"].textContent=job?"Dataset "+job.dataset.records.toLocaleString()+" records · "+job.dataset.bytes.toLocaleString()+" bytes · Longest row "+job.dataset.longestLineBytes.toLocaleString()+" bytes · SHA-256 "+job.dataset.sha256:"";
    n.progress.max=job?.steps??1;n.progress.value=job?.step??0;
    n.metrics.textContent=job?"Step "+job.step+" of "+job.steps+" · Loss: "+shownMetric(job.loss)+" · Tokens in row: "+shownMetric(job.tokens):"";
    renderMetrics();
    n.result.textContent=resultSummary(job);
    n["resume-note"].textContent=job?[
      job.error==="cleanupUncertain"?"Worker cleanup could not be verified; any verified receipt is retained. No further job can start.":"",
      job.phase==="paused"?"To resume, choose and validate the original dataset again. Its exact SHA-256, byte and row counts must match; no remembered file path is reused.":"",
      job.priorPause?"Prior checkpoint SHA-256 "+job.priorPause.receiptSha256+" · State SHA-256 "+job.priorPause.stateSha256+" · Step "+job.priorPause.step+" · Producer attempt "+job.priorPause.producerAttemptId:""
    ].filter(Boolean).join(" "):"";
    n["resume-match"].textContent=job?.phase!=="paused"?"":!dataset?"No dataset is currently selected for resume. Use dataset validation above.":
      sameFacts(dataset,job.dataset)?"The selected dataset matches the checkpoint facts. Native review and Start will still verify it.":"The selected dataset does not match the checkpoint facts. Select and validate the original bytes before reviewing resume.";
    n.pause.hidden=!activePhase(job?.phase);n.stop.hidden=n.pause.hidden&&job?.phase!=="paused";n.stop.textContent=job?.phase==="paused"?"End paused job":"Stop training";
    disable(n.pause,Boolean(pending||["busy","recheckRequired"].includes(available)||!["loading","training"].includes(job?.phase)));
    disable(n.stop,Boolean(pending||["busy","recheckRequired"].includes(available)||job?.phase==="stopping"||!activePhase(job?.phase)&&job?.phase!=="paused"));
    if(interactive()&&[n.review,n.resume,n.start,n.discard,n.pause,n.stop,n.refresh,n.steps,n["setup-review"],n["setup-start"],n["setup-discard"],n["setup-cancel"]].includes(focused)&&
       (focused.closest("[hidden]")||focused.getAttribute("aria-disabled")==="true")){
      const target=[n["setup-cancel"],n["setup-start"],n.stop,n.start,n.resume,n.review,n.refresh].find(x=>!x.closest("[hidden]")&&x.getAttribute("aria-disabled")!=="true");
      target?.focus({preventScroll:true});
    }
  }
  function acceptJob(raw,expected=null,replace=false){
    if(!validTrainingJob(raw)||expected&&(raw.jobId!==expected.jobId||raw.attemptId!==expected.attemptId))return false;
    if(job&&job.jobId===raw.jobId&&job.attemptId===raw.attemptId){
      if(raw.revision<job.revision)return false;
      if(raw.revision===job.revision)return jobKeys.every(k=>k==="dataset"?sameFacts(raw.dataset,job.dataset):k==="priorPause"?JSON.stringify(raw[k])===JSON.stringify(job[k]):raw[k]===job[k]);
    }
    if(!replace&&job&&activePhase(job.phase)&&(job.jobId!==raw.jobId||job.attemptId!==raw.attemptId))return false;
    adoptJob(raw);if(requiresRecheck())available="recheckRequired";return true;
  }
  async function refresh(message=""){
    if(pending)return;const token=++request;pending="refresh";status="Checking training status…";paint();
    try{
      const raw=await invoke("training_run_status",{});
      if(token!==request)return;
      if(!hasKeys(raw,["availability","job"])||!availability.has(raw.availability)||raw.job!==null&&!validTrainingJob(raw.job)){
        available=null;status="Desktop returned an unverified training status.";return;
      }
      available=raw.availability;
      // A native status recheck can reveal a different durable attempt from
      // another Desktop process. Retire the old channel before adopting it.
      if(raw.job===null||streamAttempt&&raw.job.attemptId!==streamAttempt)streamAttempt=null;
      if(plan&&(raw.job?.jobId!==job?.jobId||raw.job?.attemptId!==job?.attemptId||raw.job?.revision!==job?.revision||raw.availability!=="readyForReview"))discardPlan();
      if(raw.job!==null){if(job?.error==="recordUnavailable"&&raw.job.jobId===job.jobId&&raw.job.attemptId===job.attemptId&&raw.job.error!=="recordUnavailable")adoptJob(raw.job);else acceptJob(raw.job,null,true);}
      else adoptJob(null);
      status=message;
    }catch{if(token===request){available=null;status="Training status unavailable. Refresh to retry."}}
    finally{if(token===request){pending=null;paint();}}
  }
  function discardPlan(){const old=plan;plan=null;if(old)void Promise.resolve().then(()=>invoke("training_run_discard",{id:old.id})).catch(()=>{});}
  function setDataset(receipt){
    if(dataset?.id!==receipt?.id||!sameFacts(dataset,receipt)){discardPlan();dataset=receipt??null;}
    paint();
  }
  async function review(resume){
    if(!current()||!canReview())return;
    const d=dataset,p=resume?job:null,visit=epoch;
    if(resume&&(!p||p.phase!=="paused"||!sameFacts(d,p.dataset)))return;
    const steps=p?.steps??Number(n.steps.value);
    if(!p&&!validSteps())return;
    pending="review";status="Preparing a native review…";paint();
    try{
      const raw=await invoke("training_run_review",{datasetId:d.id,steps,resumeJobId:p?.jobId??null});
      if(!validPlan(raw,d,steps,p)||visit!==epoch||!current()||dataset?.id!==d.id){
        if(idOk(raw?.id))void invoke("training_run_discard",{id:raw.id}).catch(()=>{});
        status="The training review was not retained. Review again.";return;
      }
      plan=raw;status="Review prepared. Nothing has started.";
    }catch(error){if(!preflightFailure(error))status="Training review unavailable or changed. Refresh status and review again.";}
    finally{pending=null;paint();}
  }
  async function start(){
    if(!current()||pending||!plan||dataset?.id!==plan.datasetId)return;
    const p=plan;streamAttempt=p.attemptId;pending="start";status="Requesting reviewed training…";paint();
    try{
      const events=channel();
      events.onmessage=raw=>{
        if(streamAttempt!==p.attemptId||!acceptJob(raw,p,true))return;
        if(plan?.id===p.id){plan=null;consumeDataset(p.datasetId);}
        status="";paint();
      };
      const raw=await invoke("training_run_start",{id:p.id,events});
      if(acceptJob(raw,p,true)){
        if(plan?.id===p.id){plan=null;consumeDataset(p.datasetId);}
        status="";
      }else if(!job||job.jobId!==p.jobId||job.attemptId!==p.attemptId){available=null;status="Start was not verified. Refresh training status before retrying.";}
    }catch(error){discardPlan();if(!preflightFailure(error)){available=null;status="Start was not confirmed. Refresh status before reviewing again.";}}
    finally{pending=null;paint();}
  }
  async function control(kind){
    if(!current()||pending||!job||!activePhase(job.phase)&&!(kind==="stop"&&job.phase==="paused"))return;
    const target=job;pending=kind;status="Requesting "+kind+"…";paint();
    try{
      const raw=await invoke("training_run_"+kind,{jobId:target.jobId,attemptId:target.attemptId});
      if(!acceptJob(raw,target))status="The "+kind+" request was not confirmed. Refresh status.";
      else status="";
    }catch(error){status=(error==="trainingStopNotAccepted"||error==="trainingPauseNotAccepted")?"The "+kind+" request was not accepted. Waiting for the actual worker outcome or refresh.":"The "+kind+" request was not confirmed. Refresh status.";}
    finally{pending=null;paint();}
  }

  const setupKeys=["base","expandedWheelBytes","fileCount","recipe","runtimeLockSha256","state","transferBytes"];
  function validSetup(raw){
    const x=raw?.facts;
    return hasKeys(raw,["facts","id"])&&hasKeys(x,setupKeys)&&["canPrepare","verifiedCache","existingInvalid"].includes(x.state)&&
      (x.state==="canPrepare"?idOk(raw.id):raw.id===null)&&typeof x.base==="string"&&x.base.length>0&&x.base.length<=200&&
      typeof x.recipe==="string"&&x.recipe.length>0&&x.recipe.length<=100&&hashOk(x.runtimeLockSha256)&&
      uint(x.transferBytes,Number.MAX_SAFE_INTEGER)&&x.transferBytes>0&&uint(x.expandedWheelBytes,Number.MAX_SAFE_INTEGER)&&
      uint(x.fileCount,1000)&&x.fileCount>0;
  }
  function discardSetup(){
    const old=setupOffer;setupOffer=null;
    if(old)void Promise.resolve().then(()=>invoke("training_setup_discard",{id:old.id})).catch(()=>{});
  }
  async function setupReview(){
    if(!current()||pending||setupOffer||plan||activePhase(job?.phase))return;
    const visit=epoch;pending="setup-review";status="Reviewing the pinned training cache…";paint();
    try{
      const raw=await invoke("training_setup_review",{});
      if(!validSetup(raw)||visit!==epoch||!current()){
        if(idOk(raw?.id))void Promise.resolve().then(()=>invoke("training_setup_discard",{id:raw.id})).catch(()=>{});
        status="The runtime review was not retained. Review again.";return;
      }
      if(raw.facts.state==="canPrepare"){setupOffer=raw;status="Download reviewed. Nothing has been fetched yet.";}
      else if(raw.facts.state==="verifiedCache"){setupRecheck=false;status="The managed cache matches all pinned asset hashes. Refresh training availability.";}
      else {setupRecheck=true;available=null;status="The existing cache is not verified. Desktop will not overwrite it.";}
    }catch(error){if(!preflightFailure(error))status="Training setup review unavailable.";}
    finally{pending=null;paint();}
  }
  async function setupStart(){
    if(!current()||pending||!setupOffer)return;
    const offer=setupOffer;setupOffer=null;let prepared=false;const active={offer,cancelSending:false,cancelAccepted:false};
    setupActive=active;pending="setup-prepare";status="Preparing the reviewed local download…";paint();
    try{
      const events=channel();
      events.onmessage=x=>{
        if(setupActive!==active||!hasKeys(x,["phase","transferredBytes","totalBytes","completedFiles","totalFiles"])||!["downloading","verifying","publishing"].includes(x.phase)||
          !uint(x.transferredBytes,offer.facts.transferBytes)||x.totalBytes!==offer.facts.transferBytes||
          !uint(x.completedFiles,offer.facts.fileCount)||x.totalFiles!==offer.facts.fileCount||
          x.transferredBytes<(active.transferred_bytes??0)||x.completedFiles<(active.completed_files??0))return;
        active.phase=x.phase;active.transferred_bytes=x.transferredBytes;active.total_bytes=x.totalBytes;
        active.completed_files=x.completedFiles;active.total_files=x.totalFiles;paint();
      };
      const result=await invoke("training_setup_prepare",{id:offer.id,events});
      prepared=result==="prepared";
      if(result==="publishedUnverified"){setupRecheck=true;available=null;status="The cache publication was not fully verified. Review runtime setup to recheck it; nothing will be replaced.";}else status=result==="prepared"?"The pinned assets were verified and published. Refreshing training availability…":
        result==="stopped"?"Setup stopped. No new cache was published.":"Setup outcome unverified. Refresh before retrying.";
    }catch(error){if(!preflightFailure(error))status="The download did not produce a verified cache. Refresh before retrying.";}
    finally{
      if(setupActive===active){setupActive=null;pending=null;paint();if(current()&&prepared&&!setupRecheck)void refresh("The pinned assets were verified and published.");}
    }
  }
  async function setupCancel(){
    const active=setupActive;if(!current()||!active||active.cancelSending||active.cancelAccepted)return;
    active.cancelSending=true;status="Requesting download cancellation…";paint();
    try{
      const accepted=await invoke("training_setup_cancel",{id:active.offer.id});
      if(setupActive===active){active.cancelAccepted=accepted===true;status=active.cancelAccepted?"Cancel requested. Waiting for download cleanup.":"Cancellation not confirmed. You can retry.";}
    }catch{if(setupActive===active)status="Cancellation not confirmed. You can retry.";}
    finally{if(setupActive===active){active.cancelSending=false;paint();}}
  }

  function attach(next){
    if(next===slot)return;
    epoch++;discardPlan();discardSetup();slot=next;n=null;samplesChanged=true;
    if(!next)return;
    next.innerHTML=shell;
    n=Object.fromEntries(["availability","refresh","setup-review","setup-plan","setup-facts","setup-start","setup-discard","setup-progress","setup-meter","setup-detail","setup-cancel","config","steps","review","resume","plan","plan-facts","start","discard","job","phase","job-identity","job-dataset","progress","metrics","samples-summary","samples","sample-rows","result","resume-note","resume-match","pause","stop","status"].map(k=>[k,next.querySelector("[data-run-"+k+"]")]));
    for(const [node,fn] of [[n.refresh,refresh],[n["setup-review"],setupReview],[n["setup-start"],setupStart],[n["setup-discard"],()=>{discardSetup();status="Setup review canceled.";paint();}],[n["setup-cancel"],setupCancel],[n.review,()=>review(false)],[n.resume,()=>review(true)],[n.start,start],[n.discard,()=>{discardPlan();status="Review canceled.";paint();}],[n.pause,()=>control("pause")],[n.stop,()=>control("stop")]]){
      node.onclick=e=>{if(e.isTrusted&&current()&&slot===next&&interactive()&&!node.closest("[hidden]")&&node.getAttribute("aria-disabled")!=="true")void fn();};
    }
    n.steps.oninput=e=>{if(e.isTrusted&&current()&&slot===next)paint();};
    paint();if(!pending)void refresh();
  }
  return {attach,setDataset};
}

