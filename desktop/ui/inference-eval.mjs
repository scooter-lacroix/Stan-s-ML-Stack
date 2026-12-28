import {esc} from "./text.mjs";

const states=Object.freeze({completed:"Completed",incomplete:"Incomplete",canceled:"Canceled",failed:"Failed",
  cleanupUnconfirmed:"Cleanup unconfirmed"});
const stages=Object.freeze({starting:"Rechecking reviewed local files and scope…",warmup:"Running one unscored warm-up…",
  running:"Running fixed tasks locally…",stopping:"Waiting for the owned worker to stop…",recording:"Saving the local receipt…"});
const issues=Object.freeze({context:"The exact input, output allowance and final reserved token did not fit the verified context",
  contextChanged:"The worker’s live context differed from the reviewed request; no task was submitted",
  deadline:"The request reached its time limit",transport:"The owned runtime transport failed",protocol:"The runtime report could not be verified",
  truncated:"Output did not complete before the token limit",canceled:"Canceled"});
const storage=Object.freeze({saved:"Saved in desktop history.",
  notSaved:"Not saved in desktop history. You can read the result on this visit.",
  publicationUnconfirmed:"The app could not confirm durable publication. Refresh history before treating it as saved."});
const comparisonIssues=Object.freeze({anchorUnavailable:"The selected comparison receipt could not be verified. No ranking was made.",
  anchorNotComparable:"The selected receipt is not eligible for a comparable ranking."});
const exclusion=(count,scope)=>count===1?"1 receipt"+scope+" was excluded because it could not be verified.":
  count+" receipts"+scope+" were excluded because they could not be verified.";
const formats=Object.freeze({code:"Code behavior",planning:"Planning",html:"Static HTML structure",
  geometry:"3D geometry",motion:"Motion keyframes",data:"Structured data",agentic:"Agentic planning"});
// Closed native schemas used for validation, not sources of task text.
const legacyVersion="rusty-local-eval/1",priorVersion="rusty-local-eval/2",liveVersion="rusty-local-eval/3",liveSchema="objTenV3";
const legacyTasks=[
  ["sum-positive","code",8],["negative-magnitude","code",8],["garden-plan","planning",4],
  ["dashboard-markup","html",3],["landing-markup","html",3],["gallery-markup","html",3],
  ["watertight-box","geometry",4],["arrival-motion","motion",5],["market-data","data",4]
];
const priorTasks=[...legacyTasks,["preview-recovery","agentic",6]];
const liveTasks=priorTasks.map((task,index)=>index===6?["watertight-obj","geometry",4]:task);
const roundChoices=[2,3],outputBudget=512;
const framing=Object.freeze({recognizedChatMl:"Verified ChatML with the model’s fixed system preamble",
  reviewedChatMl:"Reviewed ChatML without a system preamble",reviewedLlama3:"Reviewed Llama 3 without a system preamble"});
const int=(n,lower,upper)=>Number.isSafeInteger(n)&&n>=lower&&n<=upper;
const hash=n=>typeof n==="string"&&/^[a-f0-9]{64}$/.test(n);
const modelRevision=n=>typeof n==="string"&&/^[a-f0-9]{40}$/.test(n);
const repo=n=>typeof n==="string"&&/^[a-zA-Z0-9_.-]{1,96}\/[a-zA-Z0-9_.-]{1,96}$/.test(n);
const entryFile=n=>typeof n==="string"&&/^[a-zA-Z0-9_.-]{1,123}\.gguf$/.test(n);
function validVariant(value) {
  return value&&repo(value.repository)&&modelRevision(value.revision)&&entryFile(value.entryFile)&&
    int(value.fileCount,1,64)&&(value.filenameQuantization===null||
      typeof value.filenameQuantization==="string"&&/^[A-Z0-9_]{1,8}$/.test(value.filenameQuantization));
}
function sameVariant(a,b) {
  return validVariant(a)&&validVariant(b)&&a.repository===b.repository&&a.revision===b.revision&&
    a.entryFile===b.entryFile&&a.fileCount===b.fileCount&&a.filenameQuantization===b.filenameQuantization;
}
function variantCaption(model,variant,manifest) {
  const title=variant?variant.repository+" · "+variant.entryFile+
    (variant.fileCount>1?" (first of "+variant.fileCount+" files)":"")+
    (variant.filenameQuantization?" · "+variant.filenameQuantization+" (filename label)":""):
    model+" · variant not recorded";
  return title+" · receipt "+manifest.slice(0,12);
}
const historyId=n=>typeof n==="string"&&/^[0-9]{20}-[a-f0-9]{32}$/.test(n);
const reviewId=n=>typeof n==="string"&&/^eval-[a-f0-9]{32}$/.test(n);
const errorText=n=>typeof n==="string"?n:typeof n?.message==="string"?n.message:"The local evaluation did not return a usable response.";
const fmt=new Intl.NumberFormat(undefined,{maximumFractionDigits:1});
const historyPart=key=>key?' data-eval-history-part="'+esc(key)+'"':"";
const button=(kind,text,klass="ghost",part=null)=>
  '<button type="button" class="button '+klass+'" data-eval="'+kind+'"'+historyPart(part)+'>'+text+'</button>';

function captureHistory(panel,origin) {
  const active=panel.ownerDocument.activeElement;
  const owned=panel.contains(active);
  const focus=owned||active===origin?active:null;
  const part=owned&&active!==origin&&
    (active.localName==="summary"?active.parentElement:active).dataset.evalHistoryPart;
  return {focus,part,open:new Set(Array.from(panel.querySelectorAll("details[open][data-eval-history-part]"),
    node=>node.dataset.evalHistoryPart))};
}
function restoreHistory(panel,view,canFocus) {
  let same=null;
  if(view.open.size||view.part){
    for(const node of panel.querySelectorAll("[data-eval-history-part]")){
      const key=node.dataset.evalHistoryPart;
      const disclosure=node.localName==="details";
      if(disclosure&&view.open.has(key))node.open=true;
      if(view.part===key)same=disclosure?node.firstElementChild:node;
    }
  }
  if(!view.focus||!canFocus||!panel.isConnected)return;
  const doc=panel.ownerDocument;
  // Retain a legitimate focus change that occurred while the request was pending
  // or synchronously when the previous focused node was retired.
  if(doc.activeElement!==view.focus&&doc.activeElement!==doc.body)return;
  for(let part=same;part&&part!==panel;part=part.parentElement){
    const parent=part.parentElement;
    if(part.hidden||parent?.localName==="details"&&!parent.open&&part!==parent.firstElementChild){same=null;break;}
  }
  (same??panel.querySelector("#eval-history-title"))?.focus();
}

function matchRoster(tasks,policy,withInputs) {
  if(!Array.isArray(tasks)||tasks.length!==policy.length)return false;
  const seen=new Set();
  return policy.every(([id,category,checks],index)=>{
    const task=tasks[index];
    if(task?.id!==id||task.category!==category||task.checks!==checks||typeof task.label!=="string"||
      !task.label.trim()||task.label.length>96||/[\u0000-\u001f\u007f]/.test(task.label))return false;
    if(!withInputs)return true;
    if(!hash(task.inputSha256)||seen.has(task.inputSha256))return false;
    seen.add(task.inputSha256);return true;
  });
}
function fixedPolicy(identity) {
  const workload=identity.fixedWorkload;
  if(workload===undefined)return legacyTasks;
  const inputs=workload?.inputSha256;
  const policy=workload?.schema===liveSchema?liveTasks:workload?.schema==="agenticTenV2"?priorTasks:null;
  return policy&&Array.isArray(inputs)&&inputs.length===policy.length&&
    new Set(inputs).size===inputs.length&&inputs.every(hash)?policy:null;
}
function matchInputs(identity,tasks,schema=liveSchema) {
  const actual=identity.fixedWorkload?.inputSha256;
  return identity.fixedWorkload?.schema===schema&&actual?.length===tasks.length&&
    tasks.every((task,index)=>task.inputSha256===actual[index]);
}
function listTasks(tasks) {
  return '<ul class="evaluation-evidence">'+tasks.map(task=>'<li>'+esc(formats[task.category])+': '+esc(task.label)
    +' ('+task.checks+' checks)</li>').join("")+'</ul>';
}
function inputDigestDetails(digests,roster,receipt=null,policy=liveTasks) {
  if(!digests)return '<p class="quiet">Per-task input SHA-256 digests were not recorded for this legacy run.</p>';
  return '<details'+historyPart(receipt&&"inputs:"+receipt)+'><summary>Per-task input SHA-256 digests</summary>'
    +'<p class="quiet">These identify the exact fixed task text in execution order, not the runtime’s system wrapper or any model answer.'
    +(roster?'':' This receipt uses the recorded task IDs.')+'</p><dl class="tuning-fingerprint">'
    +digests.map((digest,index)=>'<div><dt>'+esc(roster?.[index]?.label??policy[index][0])
      +'</dt><dd><code>'+esc(digest)+'</code></dd></div>').join("")+'</dl></details>';
}
function reportScore(report) {
  if(report.state!=="completed"||report.identity.origin!=="ownedRustyLlama"||!report.cases.length||
    report.identity.effectiveContextTokens!==report.identity.requestedContextTokens||report.refusedContextTokens!==null)return null;
  return report.cases.reduce((result,c)=>c.reading&&result
    ?[result[0]+c.reading.score.passed,result[1]+c.reading.score.checks]:null,[0,0]);
}
export function validArtifact(identity,taskId,reading) {
  const required=identity.fixedWorkload?.schema===liveSchema&&taskId==="watertight-obj"&&reading.score?.passed===4;
  if(!required)return reading.artifact===undefined;
  const a=reading.artifact;
  // Native history validates the geometry and exact SHA-256. The renderer
  // accepts bounded printable data and escapes the body as text.
  if(a?.format!=="wavefrontObj"||!hash(a.sha256)||!int(a.bytes,1,1024)||typeof a.content!=="string"||
    a.content.length!==a.bytes||!/^[\x20-\x7e\r\n\t]+$/.test(a.content)||/\r(?!\n)/.test(a.content))return false;
  const lines=a.content.split(/\r?\n/);
  if(lines.at(-1)==="")lines.pop();
  const body=lines.map(line=>line.trim()).filter(Boolean);
  return lines.length<=32&&body.length===14&&body.every((line,index)=>index<8?
    /^v[ \t]+[+-]?\d+[ \t]+[+-]?\d+[ \t]+[+-]?\d+$/.test(line):
    /^f[ \t]+\d+[ \t]+\d+[ \t]+\d+[ \t]+\d+$/.test(line));
}
function validReport(report) {
  const id=report?.identity,policy=id&&fixedPolicy(id);
  if(!historyId(report?.id)||!int(report.startedMs,0,8640000000000000)||
    typeof report.model!=="string"||report.model.length>160||
    (report.modelVariant!=null&&!validVariant(report.modelVariant))||!Object.hasOwn(states,report.state)||!policy||
    !["ownedRustyLlama","fixture"].includes(id.origin)||!hash(id.suiteSha256)||!Object.hasOwn(framing,id.framing)||
    !hash(id.modelSha256)||!hash(id.runtimeSha256)||!hash(id.tuningHardwareSha256)||
    !hash(id.environmentSha256)||(id.hostScopeSha256!==null&&!hash(id.hostScopeSha256))||
    !int(id.requestedContextTokens,outputBudget+2,0xFFFFFFFF)||
    (id.effectiveContextTokens!==null&&id.effectiveContextTokens!==id.requestedContextTokens)||
    (report.refusedContextTokens!==null&&(!int(report.refusedContextTokens,2,0xFFFFFFFF)||
      report.refusedContextTokens===id.requestedContextTokens))||!roundChoices.includes(id.repeats)||
    !modelRevision(id.sourceRevision)||
    typeof id.protocol!=="string"||id.protocol.length>256||typeof id.configuration!=="string"||id.configuration.length>512||
    (report.cause!==null&&(typeof report.cause!=="string"||report.cause.length>320))||
    (report.workerPeakRssBytes!==null&&!int(report.workerPeakRssBytes,1,Number.MAX_SAFE_INTEGER))||
    !Array.isArray(report.cases)||report.cases.length>policy.length*id.repeats)return false;
  const complete=report.state==="completed";
  if(complete&&(report.cases.length!==policy.length*id.repeats||
    id.effectiveContextTokens===null||report.refusedContextTokens!==null))return false;
  return report.cases.every((c,index)=>{
    const [taskId,,checks]=policy[index%policy.length];
    if(c?.taskId!==taskId||c.repeat!==Math.floor(index/policy.length)+1)return false;
    const n=c.reading;if(n===null)return !complete&&Object.hasOwn(issues,c.unavailable);
    return c.unavailable===null&&n?.score?.checks===checks&&int(n?.score?.passed,0,checks)&&validArtifact(id,taskId,n)&&
      id.effectiveContextTokens!==null&&int(n.inputTokens,1,id.effectiveContextTokens-outputBudget-1)&&int(n.outputTokens,1,outputBudget-1)&&
      int(n.firstTextUs,1,45000000)&&int(n.elapsedUs,n.firstTextUs,45000000);
  });
}

function exactReview(plan,target,repeats) {
  const fp=target.fingerprint,seen=plan?.target?.fingerprint;
  return reviewId(plan?.id)&&validVariant(plan.modelVariant)&&plan.target.id===target.id&&plan.target.backend==="llamaCpp"&&
    plan.target.maxContextTokens===target.maxContextTokens&&plan.target.model===target.model&&
    Object.keys(fp).every(key=>hash(fp[key])&&fp[key]===seen?.[key])&&hash(plan.suiteSha256)&&
    plan.suiteVersion===liveVersion&&plan.tasksPerRound===liveTasks.length&&matchRoster(plan.tasks,liveTasks,true)&&
    Object.hasOwn(framing,plan.framing)&&roundChoices.includes(repeats)&&plan.repeats===repeats&&
    plan.requests===plan.tasksPerRound*repeats&&plan.outputTokenBudgetPerRequest===outputBudget&&
    int(plan.maxOperationSeconds,1,2000)&&plan.memory?.modelFileBytes===target.modelFileBytes&&
    validMemory(plan.memory)&&typeof plan.comparableHostAvailable==="boolean";
}
function validMemory(memory){
  const {hostAvailableBytes,cgroupHeadroomBytes,cgroupState,modelFileBytes,requiresAcknowledgement}=memory;
  const count=n=>int(n,0,Number.MAX_SAFE_INTEGER);
  if(!(hostAvailableBytes===null||count(hostAvailableBytes))||
    !["limited","noVisibleLimit","unavailable"].includes(cgroupState)||
    (cgroupState==="limited"?!count(cgroupHeadroomBytes):cgroupHeadroomBytes!==null))return false;
  const acknowledge=hostAvailableBytes===null||hostAvailableBytes<modelFileBytes||
    cgroupState==="unavailable"||cgroupState==="limited"&&cgroupHeadroomBytes<modelFileBytes;
  return requiresAcknowledgement===acknowledge;
}
function exactResult(value,plan) {
  const report=value?.report,id=report?.identity,fp=plan.target.fingerprint;
  return value?.reviewId===plan.id&&Object.hasOwn(storage,value.storage)&&validReport(report)&&
    sameVariant(report.modelVariant,plan.modelVariant)&&
    id.origin==="ownedRustyLlama"&&id.suiteSha256===plan.suiteSha256&&matchInputs(id,plan.tasks)&&
    id.framing===plan.framing&&id.repeats===plan.repeats&&id.requestedContextTokens===plan.target.maxContextTokens&&
    id.modelSha256===fp.modelReceiptSha256&&id.runtimeSha256===fp.runtimeSha256&&
    id.tuningHardwareSha256===fp.hardwareSha256&&id.environmentSha256===fp.environmentSha256&&
    report.model===plan.target.model&&(report.state!=="completed"||report.cases.length===plan.requests&&!!reportScore(report));
}

function summarize(values) {
  if(!values.length)return "Not observed";
  const sorted=values.sort((a,b)=>a-b),mid=Math.floor(values.length/2);
  const median=values.length%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2;
  const f=n=>fmt.format(n/1000)+" ms";
  return f(median)+" median · "+f(sorted[0])+" to "+f(sorted.at(-1))+" · "+values.length+" samples";
}
function rankEntry(run,anchor) {
  const variant=run.modelVariant;
  return '<li><details'+historyPart("rank:"+anchor+":"+run.id)+'><summary class="evaluation-model-proof">'+
    esc(variantCaption(run.model,variant,run.modelSha256))+
    ' · '+run.passed+' of '+run.checks+' checks</summary><dl class="tuning-fingerprint evaluation-identity">'+
    '<div><dt>Model repository revision</dt><dd>'+esc(variant?.revision??"Not recorded in this receipt")+
    '</dd></div><div><dt>Model receipt SHA-256</dt><dd>'+esc(run.modelSha256)+'</dd></div></dl></details></li>';
}
export function artifactDetails(artifact,receipt,round) {
  if(!artifact)return "";
  return '<details'+historyPart(receipt&&"artifact:"+receipt+":"+round)+'><summary>Verified OBJ body · '+artifact.bytes+' ASCII bytes</summary>'+
    '<p class="quiet">Structural box checks only. This body is retained inside the local receipt, not rendered or exported as a separate file.</p>'+
    '<dl class="tuning-fingerprint"><div><dt>Body SHA-256</dt><dd><code>'+esc(artifact.sha256)+
    '</code></dd></div></dl><pre class="output">'+esc(artifact.content)+'</pre></details>';
}
function detail(report,description,receipt=null,roster=null) {
  const score=reportScore(report);
  const ids=Array.from(new Set(report.cases.map(row=>row.taskId)));
  return '<p class="evaluation-model-proof">'+esc(variantCaption(report.model,report.modelVariant,report.identity.modelSha256))+
    '</p><p><strong>'+esc(states[report.state])+'</strong> · '+esc(report.identity.origin==="fixture"?"Fixture evidence only. "+description:description)
    +(score?" · "+score[0]+" of "+score[1]+" rubric checks passed."+(report.identity.hostScopeSha256?"":" Not ranked: no matching host scope was verified."):" · Not ranked.")
    +'</p>'+(report.cause?'<p>'+esc(report.cause)+'</p>':"")
    +(report.refusedContextTokens===null?"":'<p>Context requested: '+report.identity.requestedContextTokens+
      ' tokens. Worker reported '+report.refusedContextTokens+' tokens. No task was submitted on that connection.</p>')
    +'<p class="quiet">Worker peak RSS: '+(report.workerPeakRssBytes===null?"not observed":fmt.format(report.workerPeakRssBytes/1048576)+" MiB")
    +'. Timing is descriptive for the observed worker, not a device comparison. The executing GPU, GPU memory and device utilization are not independently measured. Two or three repeats do not establish latency percentiles.</p>'
    +(ids.length?'<details'+historyPart(receipt&&"cases:"+receipt)+'><summary>Per-task evidence</summary><ul class="evaluation-evidence">'+ids.map(id=>{
      const rows=report.cases.filter(c=>c.taskId===id),samples=rows.map(c=>c.reading).filter(Boolean);
      const label=roster?.find(task=>task.id===id)?.label??id.replaceAll("-"," ");
      return '<li><strong>'+esc(label)+'</strong><br>Request time: '+esc(summarize(samples.map(s=>s.elapsedUs)))+
      '<br>First text: '+esc(summarize(samples.map(s=>s.firstTextUs)))+'<ul>'+rows.map(c=>'<li>Round '+c.repeat+': '+
        (c.reading?c.reading.score.passed+" / "+c.reading.score.checks+" checks; "+c.reading.inputTokens+" input and "+c.reading.outputTokens+" output tokens":
          esc(issues[c.unavailable]??"No usable reading"))+artifactDetails(c.reading?.artifact,receipt,c.repeat)+'</li>').join("")+'</ul></li>';
    }).join("")+'</ul></details>':"")
    +'<details'+historyPart(receipt&&"identity:"+receipt)+'><summary>Reproducibility identity</summary><dl class="tuning-fingerprint evaluation-identity">'+[
      ["Recorded workload",report.identity.fixedWorkload?.schema===liveSchema?"10-task suite with restricted OBJ and simulated preview recovery":report.identity.fixedWorkload?"Prior 10-task suite with JSON box and simulated preview recovery":"Legacy nine-task suite"],
      ["Suite SHA-256",report.identity.suiteSha256],["Pinned runtime source revision",report.identity.sourceRevision],
      ["Runtime SHA-256",report.identity.runtimeSha256],["Model receipt SHA-256",report.identity.modelSha256],
      ["Model repository revision",report.modelVariant?.revision??"Not recorded in this receipt"],
      ["Quantization hint",report.modelVariant?.filenameQuantization?
        report.modelVariant.filenameQuantization+" (filename label, not a tensor inspection)":"Not established from the filename"],
      ["Observed boot scope",report.identity.hostScopeSha256??"Unavailable; not ranked"],["Observed hardware scope",report.identity.tuningHardwareSha256],
      ["Launch environment",report.identity.environmentSha256],["Backend launch options",report.identity.configuration],
      ["Prompt framing",framing[report.identity.framing]],
      ["Protocol",report.identity.protocol],["Requested context (tokens)",String(report.identity.requestedContextTokens)],
      ["Matching live context (tokens)",report.identity.effectiveContextTokens===null?"Not verified":String(report.identity.effectiveContextTokens)],
      ["Refused live context (tokens)",report.refusedContextTokens===null?"No capacity mismatch reported":String(report.refusedContextTokens)]
    ].map(([key,value])=>'<div><dt>'+key+'</dt><dd>'+esc(value)+'</dd></div>').join("")+'</dl>'
    +inputDigestDetails(report.identity.fixedWorkload?.inputSha256,roster,receipt,fixedPolicy(report.identity))+'</details>';
}

function shell() {
  return '<div class="evaluation-inner"><p>Compare how a verified, installed model follows a fixed set of instructions. No account, downloads or external model is used. This is separate from the speed and memory tuning above.</p>'+
    '<p id="eval-model"></p><div id="eval-input"><label for="eval-rounds">Measured rounds <select id="eval-rounds"><option value="2">Two rounds</option><option value="3">Three rounds</option></select></label>'+
    '<div class="actions">'+button("preview","Review evaluation","primary")+button("history","Show local history")+'</div></div>'+
    '<p id="eval-status" class="quiet" role="status" tabindex="-1"></p><p id="eval-error" role="alert" hidden tabindex="-1"></p>'+
    '<section id="eval-review" aria-labelledby="eval-review-title" hidden></section>'+
    '<section id="eval-progress" aria-labelledby="eval-progress-title" hidden><h3 id="eval-progress-title" tabindex="-1">Local model evaluation</h3>'+
      '<p id="eval-progress-label"></p><progress id="eval-progress-meter" aria-label="Recorded task attempts"></progress><div class="actions">'+button("cancel","Cancel evaluation","secondary")+'</div></section>'+
    '<section id="eval-result" aria-labelledby="eval-result-title" hidden></section>'+
    '<section id="eval-history" aria-labelledby="eval-history-title" hidden></section></div>';
}

export function createModelEvaluation({invoke,channel,announce=()=>{},changed=()=>{}}) {
  let visit=null,context={},review=null,pending=null,active=null,last=null,page=null,cursor=null,anchor=null,rounds=2,expanded=false;
  let historyFlight=null,historyPublication=null;
  const historyStale=()=>Boolean(page&&page.publication!==historyPublication);
  const root=()=>visit?.root;
  const get=key=>root()?.querySelector("#eval-"+key);
  const act=kind=>root()?.querySelector('[data-eval="'+kind+'"]');
  const current=v=>v&&visit===v&&v.hash===location.hash&&root()?.isConnected;
  const write=(key,value)=>{const node=get(key);if(node&&node.textContent!==value)node.textContent=value;};
  const field=(node,value)=>{if(node&&node.disabled!==value)node.disabled=value;};
  const fail=(reason,focus=false)=>{
    const node=get("error");if(!node)return;
    write("error",reason);node.hidden=!reason;
    if(focus&&!node.hidden)node.focus();
  };
  const exceedsTraining=t=>t?.modelTrainingContextTokens!=null&&t.maxContextTokens>t.modelTrainingContextTokens;
  const validTarget=t=>t?.backend==="llamaCpp"&&int(t.maxContextTokens,outputBudget+2,0xFFFFFFFF)&&!exceedsTraining(t);
  const ready=()=>validTarget(context.target)&&!context.blocked;
  function controls(){
    if(!root())return;
    const target=context.target;
    write("model",target?target.model+" · "+target.maxContextTokens+" reviewed context tokens"+
      (validTarget(target)?(context.evaluationOnly?". Speed tuning is unavailable. This evaluation checks its own live context.":"."):
        exceedsTraining(target)?". Choose a context within the verified model training limit in Services and establish a new stopped baseline.":". Choose a larger context in Services and establish a new stopped baseline for evaluation."):
      "Start the verified local runtime with an explicit context in Inference services, then stop it cleanly and refresh eligible models.");
    field(act("preview"),Boolean(!ready()||active||review||pending&&pending.kind!=="preview"));
    const preview=act("preview");if(preview){
      // A pending review can retain focus, but click admission is guarded.
      preview.setAttribute("aria-disabled",String(!!pending));
    }
    field(get("rounds"),Boolean(active||review||pending));
    field(act("history"),Boolean(active||review||pending&&pending.kind!=="history"));
    const refresh=act("history-refresh");
    if(refresh){
      const disabled=String(Boolean(active||pending));
      if(refresh.getAttribute("aria-disabled")!==disabled)refresh.setAttribute("aria-disabled",disabled);
    }
    field(act("start"),Boolean(!ready()||!review||review.plan.memory.requiresAcknowledgement&&!get("ack")?.checked));
    const panel=get("progress");panel.hidden=!active;
    if(active){
      const total=active.plan.requests,recorded=active.progress?.recorded??0;
      const meter=get("progress-meter");meter.max=total;meter.value=recorded;
      write("progress-label",(stages[active.progress?.stage]??stages.starting)+" "+recorded+" / "+total+" task attempts.");
      const cancel=act("cancel");
      const blocked=active.cancelState||active.progress?.stage==="recording";
      cancel.setAttribute("aria-disabled",String(Boolean(blocked)));
      cancel.textContent=active.cancelState==="waiting"?"Requesting stop…":active.cancelState==="accepted"?"Stop requested":
        active.progress?.stage==="recording"?"Recording finished work":"Cancel evaluation";
    }
  }
  function drawReview(){
    const panel=get("review");if(!panel)return;
    if(!review){panel.hidden=true;panel.replaceChildren();return;}
    const {plan}=review;
    const memory=n=>n===null?"not observed":fmt.format(n/1048576)+" MiB";
    panel.innerHTML='<h3 id="eval-review-title" tabindex="-1">Review this model evaluation</h3>'+
      '<p class="evaluation-model-proof">'+esc(variantCaption(plan.target.model,plan.modelVariant,plan.target.fingerprint.modelReceiptSha256))+'</p>'+
      '<p class="quiet evaluation-model-proof">Model repository revision: '+esc(plan.modelVariant.revision)+
      '</p><p>'+esc(plan.target.runtime)+" · "+esc(framing[plan.framing])+'</p><p>'+plan.requests+' measured requests: '+
      plan.tasksPerRound+' tasks × '+plan.repeats+' rounds, plus one unscored warm-up. Reserve '+plan.outputTokenBudgetPerRequest+
      ' output tokens per request, plus the runtime’s final reserved context token. The app checks the effective context after starting the reviewed worker. Allow about '+Math.ceil(plan.maxOperationSeconds/60)+' minutes for the reviewed request budget; local verification or cleanup may take longer. Starting it may use significant memory. Fully validated bounded OBJ text is retained with its digest in the local receipt; rejected OBJ responses and all other model answers are not kept. The app never renders or executes the generated body.</p>'+
      '<p class="quiet">The Agentic task scores a text plan for recovering a simulated artifact preview. No tools are called, no preview is opened, and model-generated HTML and code are not rendered or run.</p>'+
      '<details><summary>Review the '+plan.tasksPerRound+' fixed tasks and checks</summary>'+listTasks(plan.tasks)
      +inputDigestDetails(plan.tasks.map(task=>task.inputSha256),plan.tasks)+'</details>'+
      '<p class="quiet">Local model files: '+esc(memory(plan.memory.modelFileBytes))+'; observed available RAM: '+esc(memory(plan.memory.hostAvailableBytes))+
      '; app group headroom: '+esc(plan.memory.cgroupState==="noVisibleLimit"?"no visible limit":memory(plan.memory.cgroupHeadroomBytes))+
      '. This is not a fit or VRAM guarantee. '+(plan.comparableHostAvailable?"Run comparisons are scoped to a matching observed local boot and configuration.":
        "Host identity is unavailable. This run will not join a leaderboard.")+'</p>'+
      (plan.memory.requiresAcknowledgement?'<label><input id="eval-ack" type="checkbox"> I understand the memory advisory and want to continue.</label>':"")+
      '<div class="actions">'+button("start","Start reviewed evaluation","primary")+button("dismiss","Back to setup")+'</div>';
    // Backend values are exact echoes and all human strings are escaped.
    panel.hidden=false;controls();
  }
  function drawResult(){
    const slot=get("result");if(!slot)return;
    slot.hidden=!last;
    slot.innerHTML=last?'<h3 id="eval-result-title" tabindex="-1">Latest evaluation result</h3>'+detail(last.report,storage[last.storage],null,last.tasks):"";
  }
  function friendlyDate(date){return new Date(date).toLocaleString();}
  function drawHistoryFreshness(){
    const actions=get("history-refresh-actions");
    if(!actions)return;
    const stale=historyStale();
    if(actions.hidden===stale)actions.hidden=!stale;
    write("history-freshness",!stale?"":
      historyPublication.storage==="saved"?
        "An evaluation was saved after this history was read. The receipts and any ranking below reflect the previous read.":
        "A newer evaluation’s publication was not confirmed. The receipts and any ranking below may be out of date.");
  }
  function drawHistory(origin=null){
    const panel=get("history");if(!panel)return;
    panel.hidden=!page;
    if(!page){panel.replaceChildren();return;}
    const view=origin?captureHistory(panel,origin):null;
    const rank=page.ranking;
    const entries=rank?.entries??[];
    const pageWarning=page.excludedReceipts?exclusion(page.excludedReceipts," on this page"):"";
    const rankWarning=rank?.excludedReceipts?exclusion(rank.excludedReceipts,"")+
      " Their comparison scope is unknown.":"";
    panel.innerHTML='<h3 id="eval-history-title" tabindex="-1">Local evaluation history</h3><p class="quiet">The receipt stores exact run identity, rubric checks, timings and observed worker memory. Only fully verified bounded OBJ bodies are retained; other raw answers and recipes are not.</p>'+
      '<p id="eval-history-freshness" role="status" class="quiet"></p><div id="eval-history-refresh-actions" class="actions" hidden>'+
      button("history-refresh","Refresh this history view")+'</div>'+
      (pageWarning?'<p>'+esc(pageWarning)+'</p>':"")+
      (page.comparisonIssue?'<p>'+esc(comparisonIssues[page.comparisonIssue])+'</p>':"")+
      '<details'+historyPart("suite:"+page.suite.sha256)+'><summary>Current fixed suite: '+esc(page.suite.version)+'</summary><p>These tasks verify only observable constraints, not visual quality, accessibility, general intelligence or game performance. Saved results retain the checks for their own recorded suite.</p>'+
      listTasks(page.suite.tasks)+'</details>'+
      (page.reports.length?'<ol class="evaluation-evidence">'+page.reports.map(report=>'<li><details'+historyPart("receipt:"+report.id)+'><summary>'+
        esc(variantCaption(report.model,report.modelVariant,report.identity.modelSha256))+
        ' · '+esc(friendlyDate(report.startedMs))+' · '+esc(states[report.state])+'</summary>'+
        detail(report,report.identity.fixedWorkload?"Saved on this device.":"Saved on this device with the legacy nine-task suite.",
          report.id,report.identity.suiteSha256===page.suite.sha256?page.suite.tasks:null)+
        (reportScore(report)&&report.identity.hostScopeSha256?'<button class="button ghost" type="button" data-eval="rank" data-id="'+report.id+'"'+
          historyPart("compare:"+report.id)+'>Compare against this run’s scope</button>':"")+
        '</details></li>').join("")+'</ol>':page.excludedReceipts?
          '<p>No receipts on this page could be verified.</p>':'<p>No saved evaluations are on this page.</p>')+
      '<div class="actions">'+(cursor?button("newest","Newest results","ghost","newest:"+(anchor??"")):"")+
      (page.before?button("older","Older results","ghost","older:"+page.before+":"+(anchor??"")):"")+'</div>'+
      (rank?'<section aria-labelledby="eval-rank-title"><h4 id="eval-rank-title">Comparable run leaderboard</h4><p class="quiet">'+rank.matchingCompleteRuns+
        ' verified matching complete runs. '+(rankWarning?
          "Showing the best verified runs; local history is incomplete. ":
          "Showing the highest verified rubric scores for this recorded scope. ")+'This is not a speed or general-quality ranking. Equal scores are ties.</p>'+(rankWarning?'<p>'+esc(rankWarning)+'</p>':"")+'<ul>'+
        entries.map(run=>rankEntry(run,rank.cohortAnchor)).join("")+'</ul></section>':"");
    drawHistoryFreshness();
    if(view)restoreHistory(panel,view,root()?.open);
  }
  function closeReview(invalidated=false){
    if(!review)return;
    const owned=get("review")?.contains(document.activeElement);
    review=null;controls();
    if(invalidated)write("status","This review is no longer valid. Review the current setup when it is available.");
    // Move focus before retiring the old review and only when it owned
    // focus. The Preview action may itself have become unavailable.
    if(owned)(invalidated?get("status"):act("preview"))?.focus({preventScroll:true});
    drawReview();changed();
  }
  function load(before=null,nextAnchor=null,origin=null,refresh=false){
    if(pending||active)return;
    const existing=historyFlight;
    fail(null);
    if(existing&&(existing.before!==before||existing.compareTo!==nextAnchor||
      existing.publication!==historyPublication)){
      write("status","A previous evaluation history read is still finishing. Try again shortly.");
      return;
    }
    const flight=existing??{before,compareTo:nextAnchor,publication:historyPublication,attachment:null};
    const request={kind:"history"};
    // One attachment owns delivery to the current mount; replacing it
    // does not add another promise reaction or retain a departed view.
    flight.attachment={visit,request,origin,refresh};
    pending=request;controls();write("status","Reading local receipts…");
    if(!existing){
      historyFlight=flight;
      void completeHistory(flight);
    }
  }
  async function completeHistory(flight){
    const {before,compareTo:nextAnchor}=flight;
    let value,failure;
    try{
      value=await invoke("inference_eval_history",{request:{before,compareTo:nextAnchor}});
    }catch(cause){failure={cause};}
    const attached=flight.attachment;
    flight.attachment=null;
    if(historyFlight!==flight)return;
    historyFlight=null;
    if(!attached||!current(attached.visit)||pending!==attached.request)return;
    const {visit:v,request,origin,refresh}=attached;
    try{
      if(failure)throw failure.cause;
      const s=value?.suite,p=value?.page;
      const live=s?.version===liveVersion,prior=s?.version===priorVersion,policy=live?liveTasks:prior?priorTasks:s?.version===legacyVersion?legacyTasks:null;
      if(!policy||!hash(s.sha256)||!matchRoster(s.tasks,policy,live||prior)||
        !Array.isArray(p?.reports)||p.reports.length>12||!p.reports.every(report=>validReport(report)&&
          (report.identity.suiteSha256!==s.sha256||
           (live||prior?matchInputs(report.identity,s.tasks,live?liveSchema:"agenticTenV2"):report.identity.fixedWorkload===undefined)))||
        !int(p.excludedReceipts,0,12-p.reports.length)||
        !(p.before===null||historyId(p.before))||
        !(p.comparisonIssue===null||Object.hasOwn(comparisonIssues,p.comparisonIssue)))throw new Error("The local history did not return verified receipts.");
      const r=p.ranking;
      if((nextAnchor?(r===null)===(p.comparisonIssue===null):r!==null||p.comparisonIssue!==null)||
        r!==null&&(r?.cohortAnchor!==nextAnchor||!int(r.matchingCompleteRuns,1,Number.MAX_SAFE_INTEGER)||
        !int(r.excludedReceipts,0,Number.MAX_SAFE_INTEGER)||!Array.isArray(r.entries)||
        r.entries.length!==Math.min(12,r.matchingCompleteRuns)||!r.entries.every(row=>historyId(row.id)&&typeof row.model==="string"&&
          row.model.length<=160&&(row.modelVariant==null||validVariant(row.modelVariant))&&hash(row.modelSha256)&&int(row.checks,1,1000)&&int(row.passed,0,row.checks))))throw new Error("The comparable run receipt could not be verified.");
      // An overlapping read can finish after a new save but cannot make
      // its pre-publication snapshot current. Keep its exact cursor/anchor.
      page={...p,suite:s,publication:flight.publication};cursor=before;anchor=r?nextAnchor:null;
      drawHistory(origin);
      if(historyStale()){
        if(get("status")?.textContent==="Reading local receipts…")write("status","");
      }else write("status",p.comparisonIssue?comparisonIssues[p.comparisonIssue]:
        r?(r.excludedReceipts?"Comparable runs shown. Unverifiable receipts were excluded.":"Comparable runs shown."):
        p.excludedReceipts?"Local history loaded. Unverifiable receipts were excluded.":"Local history loaded.");
    }catch(cause){
      if(current(v)&&pending===request){
        // A failed freshness retry keeps the explicitly stale snapshot and
        // the same retry control. Ordinary reads never vouch for an old board.
        const keep=refresh&&historyStale();
        fail(errorText(cause),!keep&&get("history")?.contains(document.activeElement));write("status","");
        if(!keep){page=null;cursor=null;anchor=null;drawHistory();}
      }
    }finally{if(pending===request)pending=null;if(current(v))controls();}
  }
  async function preview(origin){
    // A hash change can precede the old pane's teardown.
    if(!current(visit)||!ready()||pending||review||active)return;
    const v=visit,target=context.target,selected=rounds,request={kind:"preview"};pending=request;
    fail(null);write("status","Reviewing the selected local model…");controls();changed();
    try{
      const p=await invoke("inference_eval_preview",{request:{targetId:target.id,repeats:selected}});
      if(!current(v)||pending!==request)return;
      if(!ready()||context.target.id!==target.id){
        write("status","The run setup changed during review. Review the current selection again.");
        if(request.adoptStatusFocus&&document.activeElement===root()?.ownerDocument.body)get("status")?.focus();
        return;
      }
      if(!exactReview(p,target,selected))throw new Error("The local evaluator did not confirm this review.");
      const focused=origin===document.activeElement;
      review={plan:p};drawReview();changed();
      if(focused)get("review-title")?.focus();
      write("status","");
    }catch(cause){if(current(v)&&pending===request){fail(errorText(cause));write("status","");}}
    finally{if(pending===request)pending=null;if(current(v))controls();changed();}
  }
  async function start(origin){
    const plan=review?.plan;
    if(!current(visit)||!plan||!ready()||active||context.target.id!==plan.target.id)return;
    const memoryAcknowledged=get("ack")?.checked===true;
    if(plan.memory.requiresAcknowledgement&&!memoryAcknowledged)return;
    const focused=origin===document.activeElement;
    review=null;
    const worker=active={plan,cancelState:null,progress:null};
    fail(null);controls();
    if(focused)get("progress-title")?.focus();
    drawReview();changed();
    let error=null;
    try{
      const events=channel();
      events.onmessage=progress=>{
        if(active!==worker||progress?.id!==plan.id||progress.total!==plan.requests||
          !int(progress.recorded,0,plan.requests)||!Object.hasOwn(stages,progress.stage)||
          progress.recorded<(worker.progress?.recorded??0))return;
        worker.progress=progress;controls();
      };
      const receipt=await invoke("inference_eval_run",{reviewId:plan.id,confirmed:true,memoryAcknowledged,events});
      if(!exactResult(receipt,plan))throw new Error("No result was verified for the reviewed model and suite.");
      last={...receipt,tasks:plan.tasks};
      if(receipt.storage!=="notSaved"){
        historyPublication={storage:receipt.storage};
        drawHistoryFreshness();
      }
      if(!current(visit)||!root()?.open)announce(states[receipt.report.state]+" model evaluation. "+storage[receipt.storage]);
    }catch(cause){error=errorText(cause);if(!current(visit)||!root()?.open)announce(error);}
    finally{
      const focus=current(visit)&&get("progress")?.contains(document.activeElement);
      active=null;drawResult();
      if(error)fail(error,focus);
      else if(focus)get("result-title")?.focus();
      controls();write("status",error?"":"Evaluation finished. See the result for the outcome and save state.");changed();
    }
  }
  async function cancel(){
    const worker=active;
    if(!worker||worker.cancelState||worker.progress?.stage==="recording")return;
    worker.cancelState="waiting";controls();fail(null);
    try{
      const requested=await invoke("inference_eval_cancel",{reviewId:worker.plan.id});
      if(active!==worker)return;
      if(requested!==true)throw new Error("Stop was not confirmed. The operation may already be finishing; wait for its result.");
      worker.cancelState="accepted";
      write("status","Stop requested. The app is still waiting for the worker and final receipt.");
    }catch(cause){if(active===worker){worker.cancelState=null;fail(errorText(cause));}}
    finally{if(active===worker)controls();}
  }
  return {
    activity:()=>!!active,
    locksTuning:()=>!!(active||review||pending?.kind==="preview"),
    mount(node,settings){
      context=settings;
      const events=new AbortController();
      node.open=expanded||!!active;
      node.insertAdjacentHTML("beforeend",shell());
      visit={root:node,events,hash:location.hash};
      get("rounds").value=String(rounds);
      node.addEventListener("toggle",()=>{expanded=node.open;},{signal:events.signal});
      node.addEventListener("click",event=>{
        if(!event.isTrusted)return;
        const origin=event.target.closest("button[data-eval]");if(!origin||origin.disabled)return;
        switch(origin.dataset.eval){
          case "preview":return void preview(origin);
          case "dismiss":return closeReview();
          case "start":return void start(origin);
          case "cancel":return void cancel();
          case "history":return void load(null,null,origin);
          case "history-refresh":if(historyStale())return void load(cursor,anchor,origin,true);break;
          case "newest":return void load(null,anchor,origin);
          case "older":return void load(page?.before,anchor,origin);
          case "rank":if(historyId(origin.dataset.id))return void load(cursor,origin.dataset.id,origin);
        }
      },{signal:events.signal});
      node.addEventListener("input",event=>{
        if(!event.isTrusted)return;
        if(event.target===get("rounds"))rounds=Number(event.target.value);
        if(event.target===get("ack"))controls();
      },{signal:events.signal});
      node.addEventListener("keydown",event=>{
        if(event.isTrusted&&event.key==="Escape"&&get("review").contains(event.target)){
          event.preventDefault();closeReview();
        }
      },{signal:events.signal});
      drawReview();drawResult();drawHistory();controls();
    },
    update(settings){
      const previous=context.target;
      if(pending?.kind==="preview"&&settings.blocked&&!context.blocked&&act("preview")===document.activeElement)
        pending.adoptStatusFocus=true;
      context=settings;
      if(review&&(!ready()||previous?.id!==settings.target?.id))closeReview(true);
      controls();
    },
    unmount(){
      if(historyFlight?.attachment?.visit===visit)historyFlight.attachment=null;
      visit?.events.abort();visit=null;
      review=null;pending=null;
    },
  };
}
