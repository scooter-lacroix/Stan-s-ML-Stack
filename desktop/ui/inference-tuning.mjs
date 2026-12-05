import {esc} from "./text.mjs";
import {createModelEvaluation} from "./inference-eval.mjs";

const limit = {promptTokens:[16,8192],generateTokens:[1,512],repeats:[2,5]};
const standardWorkload = Object.freeze({pattern:"prose",promptTokens:128,generateTokens:64,repeats:3});
const workstationBusy="Finish the active managed host operation or stop the local service before reviewing another benchmark.";
const standardContext = standardWorkload.promptTokens + standardWorkload.generateTokens;
const minimumContext = limit.promptTokens[0] + limit.generateTokens[0] + 1;
const overflowMessage = "Prompt and output must leave one unused token in the benchmark context.";
const inRange = (value,[min,max])=>Number.isInteger(value)&&value>=min&&value<=max;
const fitsContext = (prompt,output,contextTokens)=>prompt+output<contextTokens;
function quickWorkload(contextTokens) {
  // The owner runtime reserves the final slot. Only the preset adapts:
  // preserve the usual split where possible without shortening manual edits.
  const budget=contextTokens-1;
  if(budget>=standardContext)return standardWorkload;
  const promptTokens=Math.max(limit.promptTokens[0],Math.floor(budget*2/3));
  return {...standardWorkload,promptTokens,generateTokens:budget-promptTokens};
}
const parameters = Object.freeze({cpuThreads:"CPU threads",gpuLayers:"GPU layers",batchTokens:"Batch tokens",
  microBatchTokens:"Micro-batch tokens",schedulerTokens:"Scheduler batch tokens",schedulerSequences:"Scheduler sequences"});
const backendName = Object.freeze({llamaCpp:"llama.cpp",vllm:"vLLM"});
const cases = Object.freeze({baseline:"Baseline",candidate:"Candidate",baselineRepeat:"Baseline repeat"});
const statuses = Object.freeze({completed:"Completed",failed:"Failed",cancelled:"Canceled",skipped:"Skipped"});
const stages = Object.freeze({starting:"Starting the isolated worker",warmingUp:"Checking the worker and running one unmeasured warmup",
  measuring:"Measuring the requested workload",stopping:"Finishing cleanup before another run"});
const reasons = Object.freeze({
  noVerifiedTarget:"No verified runtime and model can start an isolated benchmark yet.",
  readyBaselineRequired:"Start a managed Rusty Llama service with an installed model and an explicit context size. After it is ready, stop it to establish a baseline.",
  explicitContextRequired:"In the inference workspace choose an explicit context size of "+minimumContext+" tokens or more, then start and stop that service before benchmarking.",
  effectiveContextUnverified:"The isolated worker did not prove its live context capacity. No comparison is available.",
  effectiveContextTooSmall:"The workload does not fit the worker’s live context with one token left free. Review a shorter workload to try again.",
  effectiveContextChanged:"The worker reported a different live context during this benchmark. The cases cannot be compared.",
  activeService:"An app-owned inference service is active. Stop it yourself before trying again.",
  memoryReviewChanged:"Memory conditions changed since review. Review the current readings before another run.",
  unsupportedBackend:"This runtime has not proved the required benchmark protocol or options.",
  identityChanged:"The model, runtime, or device has changed. Refresh and review a new plan.",
  workerUnavailable:"The owned worker could not start, complete, or be confirmed stopped.",
  deadline:"The safety time limit ended this operation.",
  invalidEvidence:"The worker did not return complete and consistent measurements.",
  cancelled:"The benchmark was canceled."
});
// These reasons end the native sweep, so a later comparable case cannot belong to it.
const cohortStops = new Set(["activeService","memoryReviewChanged","identityChanged","workerUnavailable","deadline","cancelled",
  "effectiveContextUnverified","effectiveContextTooSmall","effectiveContextChanged"]);
const formatter = new Intl.NumberFormat(undefined,{maximumFractionDigits:2});
const number = value => formatter.format(value);
const metrics = Object.freeze([
  ["elapsedMs","Total request time","ms"],["firstTokenMs","Time to first observed token","ms"],
  ["firstOutputMs","Time to first streamed text","ms"],["requestTokensPerSecond","End-to-end output","tok/s"],
  ["prefillTokensPerSecond","Backend prefill","tok/s"],["decodeTokensPerSecond","Backend decode","tok/s"]
]);
const id = value => typeof value==="string" && /^[A-Za-z0-9._-]{1,80}$/.test(value);
const digest = value => typeof value==="string" && /^[a-f0-9]{64}$/.test(value);
const fingerprintLabels = Object.freeze({
  modelReceiptSha256:"Model receipt SHA-256",runtimeSha256:"Runtime archive SHA-256",
  hardwareSha256:"Hardware scope SHA-256",environmentSha256:"GPU launch environment SHA-256"
});
const fingerprints = Object.keys(fingerprintLabels);
const same = (a,b) => Boolean(a&&b&&fingerprints.every(key=>digest(a[key])&&a[key]===b[key]));
function sameProfile(actual,expected) {
  if(actual===null||expected===null)return actual===expected;
  const received=actual?.settings,reviewed=expected?.settings;
  if(!Array.isArray(received)||!Array.isArray(reviewed)||received.length!==reviewed.length||
      received.length>Object.keys(parameters).length)return false;
  const seen=new Set();
  return received.every(row=>{
    const key=row?.parameter;
    if(!Object.hasOwn(parameters,key)||!Number.isSafeInteger(row.value)||seen.has(key)||
        !reviewed.some(item=>item?.parameter===key&&item.value===row.value))return false;
    seen.add(key);return true;
  });
}
const text = error => typeof error==="string"?error.slice(0,480):typeof error?.message==="string"?error.message.slice(0,480):"The benchmark runtime did not return a usable response.";
const option = (value,name,current) => '<option value="'+esc(String(value))+'"'+(value===current?' selected':'')+'>'+esc(String(name))+'</option>';
const action = (name,label,style="ghost",data="") => '<button type="button" class="button '+style+'" data-tuning-action="'+name+'"'+(data!==""?' data-index="'+data+'"':'')+'>'+label+'</button>';

function settings(profile) {
  if (!profile?.settings?.length) return "Unmodified backend template";
  return profile.settings.filter(s=>Object.hasOwn(parameters,s.parameter)&&Number.isSafeInteger(s.value))
    .map(s=>parameters[s.parameter]+": "+s.value).join(" · ") || "Unmodified backend template";
}

function usableTarget(target) {
  return target && id(target.id) && Object.hasOwn(backendName,target.backend) &&
    ["model","runtime","device"].every(key=>typeof target[key]==="string"&&target[key].length>0&&target[key].length<=160) &&
    same(target.fingerprint,target.fingerprint) && Number.isSafeInteger(target.maxContextTokens) && target.maxContextTokens>=minimumContext &&
    Number.isSafeInteger(target.modelFileBytes)&&target.modelFileBytes>0 &&
    Array.isArray(target.parameters) && target.parameters.length<=6 &&
    target.parameters.every(entry=>Object.hasOwn(parameters,entry.parameter)&&Array.isArray(entry.values)&&
      entry.values.length<=8&&entry.values.every(Number.isSafeInteger)) && Array.isArray(target.baseline?.settings);
}

function memoryFacts(memory,fileBytes) {
  if(!memory||memory.modelFileBytes!==fileBytes)return null;
  const {hostAvailableBytes,cgroupHeadroomBytes,cgroupState,requiresAcknowledgement}=memory;
  const validBytes=value=>Number.isSafeInteger(value)&&value>=0;
  if((hostAvailableBytes!==null&&!validBytes(hostAvailableBytes))||
    !["limited","noVisibleLimit","unavailable"].includes(cgroupState)||
    (cgroupState==="limited"?!validBytes(cgroupHeadroomBytes):cgroupHeadroomBytes!==null))return null;
  const pressure=(hostAvailableBytes!==null&&hostAvailableBytes<fileBytes)||
    (cgroupState==="limited"&&cgroupHeadroomBytes<fileBytes);
  const unknown=hostAvailableBytes===null||cgroupState==="unavailable";
  if(requiresAcknowledgement!==(pressure||unknown))return null;
  return {...memory,pressure,unknown};
}

function renderMemoryReview(facts) {
  const measured=bytes=>bytes===null?"Unknown":bytes<1048576?number(bytes)+" bytes":valueOf(bytes,"MiB");
  const group=facts.cgroupState==="noVisibleLimit"?"No visible limit":measured(facts.cgroupHeadroomBytes);
  const notice=facts.pressure?
    "The model files are larger than at least one current RAM reading. Free memory or change the setup before testing if possible.":
    facts.unknown?"At least one memory reading is unavailable. Desktop cannot estimate the pressure from that source.":"";
  return '<dl class="tuning-metrics"><div><dt>Local model files</dt><dd>'+esc(measured(facts.modelFileBytes))
    +'</dd></div><div><dt>Linux available RAM</dt><dd>'+esc(measured(facts.hostAvailableBytes))
    +'</dd></div><div><dt>App group RAM headroom</dt><dd>'+esc(group)+'</dd></div></dl>'
    +'<p class="quiet">File size is not resident RAM. The runtime may map files or offload some work. These readings do not measure VRAM, reserve memory, or predict model fit.</p>'
    +(facts.requiresAcknowledgement?'<p id="tuning-memory-warning">'+notice+'</p><label>'
      +'<input type="checkbox" id="tuning-memory-ack" aria-describedby="tuning-memory-warning"> I understand this benchmark may use significant memory or fail.</label>':"");
}

function workloadMatches(actual,expected) {
  return actual?.pattern===expected.pattern && Object.keys(limit).every(key=>Number.isSafeInteger(actual?.[key])&&actual[key]===expected[key]);
}

function valueOf(value,unit) { return number(unit==="MiB"?value/1048576:value)+" "+unit; }

function metricMarkup(entry) {
  return '<dl class="tuning-metrics">'+metrics.map(([key,label,unit])=>{
    const reading=entry.summary?.[key];
    if (!reading || ![reading.median,reading.min,reading.max].every(Number.isFinite) ||
        !Number.isSafeInteger(reading.count) || reading.count<1) {
      return '<div><dt>'+label+'</dt><dd>Not available</dd></div>';
    }
    return '<div><dt>'+label+'</dt><dd>'+valueOf(reading.median,unit)
      +' <small>'+valueOf(reading.min,unit)+' to '+valueOf(reading.max,unit)+' · '+reading.count+' samples</small></dd></div>';
  }).join("")+'<div><dt>Owned process RAM peak</dt><dd>'
    +(peakRss(entry)?valueOf(entry.workerPeakRssBytes,"MiB")+' <small>Worker RSS through the last request, including load and warmup. May include shared pages.</small>':"Not measured")
    +'</dd></div><div><dt>Attributed VRAM peak</dt><dd>Not measured</dd></div></dl>';
}

function peakRss(entry) {
  return Number.isSafeInteger(entry?.workerPeakRssBytes)&&entry.workerPeakRssBytes>0;
}

function evidenceSamples(entry) {
  if (!entry.samples?.length) return "";
  return '<details class="tuning-samples"><summary>Observed prompt and output lengths</summary><ol>'
    +entry.samples.map(sample=>'<li>'+esc(String(sample.promptTokens))+' prompt tokens · '+esc(String(sample.generatedTokens))+' output tokens</li>').join("")+'</ol></details>';
}

function capacityReceiptConsistent(report) {
  const {cases:entries,workload,cancelled}=report;
  const first=entries[0],last=entries.at(-1);
  const canCompare=!cancelled&&completeCase(first,workload)&&completeCase(last,workload)&&
    !entries.some(entry=>cohortStops.has(entry.reason));
  return entries.every(entry=>{
    const observed=entry.effectiveContextTokens,status=entry.status;
    const fits=Number.isInteger(observed)&&observed<=0xffffffff&&
      fitsContext(workload.promptTokens,workload.generateTokens,observed);
    if(observed===null?status==="completed"||entry.samples.length:!fits)return false;
    return !entry.comparable||(canCompare&&completeCase(entry,workload)&&fits&&
      observed===first.effectiveContextTokens&&observed===last.effectiveContextTokens);
  });
}

function completeCase(entry,workload) {
  return entry?.status==="completed"&&entry.reason===null&&entry.comparable&&entry.samples.length===workload.repeats&&
    entry.samples.every(sample=>sample.promptTokens===workload.promptTokens&&sample.generatedTokens===workload.generateTokens);
}

const isProfileCandidate=(entry,workload)=>entry.kind==="candidate"&&completeCase(entry,workload);

function caseEvidence(report) {
  const readings=report.cases.map(entry=>{
    const complete=!report.cancelled&&completeCase(entry,report.workload);
    const rate=entry.summary?.requestTokensPerSecond;
    const usable=complete&&rate?.count===entry.samples.length&&
      [rate.min,rate.median,rate.max].every(value=>Number.isFinite(value)&&value>0)&&rate.min<=rate.median&&rate.median<=rate.max;
    return {entry,complete,rate:usable?rate:null,warning:""};
  });
  const baseline=readings[0]?.rate,repeat=readings.find(item=>item.entry.kind==="baselineRepeat")?.rate;
  const overlaps=(a,b)=>a.min<=b.max&&b.min<=a.max;
  for(const reading of readings){
    const {entry,complete,rate}=reading;
    if(!complete)reading.warning="Incomplete or mismatched samples; do not compare this case.";
    else if(entry.kind==="candidate")reading.warning=!rate||!baseline||!repeat?"Not enough comparable speed samples.":
      !overlaps(baseline,repeat)?"The starting and repeat baseline ranges do not overlap.":
        overlaps(rate,baseline)||overlaps(rate,repeat)?"Observed speed ranges overlap; no speed difference is established.":"";
  }
  return readings;
}

function tradeoffs(readings) {
  const rows=readings.map(({entry,complete,rate,warning})=>
    '<li><h4>'+esc(cases[entry.kind]??"Case")+'</h4><p>'+esc(settings(entry.profile))+'</p><dl>'
    +'<div><dt>Median output rate</dt><dd>'+(complete?(rate?valueOf(rate.median,"tok/s"):"Not available"):"Not comparable")+'</dd></div>'
    +'<div><dt>Observed output range</dt><dd>'+(rate?valueOf(rate.min,"tok/s")+" to "+
      valueOf(rate.max,"tok/s")+' <small>'+rate.count+' samples</small>':"No comparable range")+'</dd></div>'
    +'<div><dt>Worker peak RSS</dt><dd>'+(peakRss(entry)?valueOf(entry.workerPeakRssBytes,"MiB"):"Not measured")+'</dd></div>'
    +'<div><dt>Attributed VRAM</dt><dd>Not measured</dd></div></dl>'
    +(warning?'<p class="quiet tuning-tradeoff-note">'+warning+'</p>':"")+'</li>').join("");
  return '<section class="tuning-tradeoffs" aria-labelledby="tuning-tradeoffs-title"><h3 id="tuning-tradeoffs-title">Measured tradeoffs</h3>'
    +'<p class="quiet">Compare sampled speed and worker RAM for each case. No profile is chosen for you.</p>'
    +'<ul aria-label="Benchmark case comparison">'+rows+'</ul></section>';
}

function comparison(reading,baseline) {
  if (!reading.complete||!baseline?.complete) return "";
  const {entry,rate,warning}=reading, parts=[];
  if(entry.kind==="candidate"&&baseline.rate&&rate&&!warning){
    const delta=100*(rate.median-baseline.rate.median)/baseline.rate.median;
    parts.push('<li>Median end-to-end output '+(delta>=0?"+":"")+number(delta)+'%</li>');
  }
  if(peakRss(entry)&&peakRss(baseline.entry)){
    const delta=entry.workerPeakRssBytes-baseline.entry.workerPeakRssBytes;
    parts.push('<li>Worker peak RSS '+(delta>=0?"+":"")+valueOf(delta,"MiB")+'</li>');
  }
  return parts.length?'<p class="quiet">Change from the starting baseline. Compare the sample ranges and final baseline before deciding.</p><ul>'+parts.join("")+'</ul>':"";
}

function initial() {
  return '<section class="tuning" aria-labelledby="page-title">'
    +'<header class="page-head"><p class="eyebrow">Inference performance</p><h1 id="page-title" tabindex="-1">Benchmark &amp; Tune</h1>'
    +'<p>Measure one verified local model on your workstation. Compare actual results before choosing a profile.</p></header>'
    +'<p id="tuning-target-scope" class="quiet"></p><p id="tuning-workstation-busy" class="quiet" tabindex="-1" hidden>'+workstationBusy+'</p>'
    +'<p id="tuning-status" class="quiet" role="status"></p><p id="tuning-error" tabindex="-1" class="quiet" role="alert" hidden></p>'
    +'<div id="tuning-form-slot"></div><p id="tuning-profile-result" class="quiet" role="status" tabindex="-1"></p>'
    +'<section id="tuning-review" class="surface tuning-panel" aria-labelledby="tuning-review-title" hidden></section>'
    +'<section id="tuning-progress" class="surface tuning-panel" aria-labelledby="tuning-progress-title" hidden>'
    +'<h2 id="tuning-progress-title" tabindex="-1">Benchmark in progress</h2><p id="tuning-progress-text" role="status"></p>'
    +'<progress id="tuning-progress-count" aria-label="Recorded measurement samples"></progress><div class="actions">'
    +action("cancel","Cancel benchmark")+'</div></section>'
    +'<section id="tuning-results" class="surface tuning-panel" aria-labelledby="tuning-results-title" hidden></section>'
    +'<details class="surface tuning-panel" id="tuning-evaluation"><summary>Model evaluation and local leaderboard</summary></details></section>';
}

export function createInferenceTuning({invoke,channel,announce=()=>{},view,changed=()=>{}}) {
  // A null draft follows the selected target's quick preset. The first
  // workload edit keeps the whole draft until the user explicitly resets it.
  let mount=null,inventory=[],profiles=[],selected="",draft=null,mode="baseline",param="",values=new Set();
  let loaded=false,pending=null,run=null,report=null,review=null,unavailable=null,errorMessage="",contextCorrection=false,context={};
  // Undefined means we have no current authority receipt; null means
  // native explicitly has no eligible report. An ID binds one report only.
  let latestProfileRunId;
  const target=()=>inventory.find(entry=>entry.id===selected);
  const busy=()=>pending!==null||run!==null;
  const evaluationContext=()=>({target:target(),blocked:context.blocked||busy()||review!==null});
  const evaluation=createModelEvaluation({invoke,channel,announce,changed:()=>{sync();changed();}});
  const activity=()=>run||evaluation.activity()?"benchmark":pending?.kind==="apply"?"profile":null;
  const refresh=()=>action("refresh","Refresh eligible models");
  const get = name=>mount?.root.querySelector("#tuning-"+name);
  const sameVisit=visit=>visit!==null&&mount===visit&&visit.hash===location.hash;
  const equalTarget=(current,expected)=>current?.id===expected.id&&same(current?.fingerprint,expected.fingerprint);
  const sameTarget=expected=>equalTarget(target(),expected);
  const matchesReportTarget=(current,expected)=>equalTarget(current,expected)&&current.backend===expected.backend&&
    current.modelFileBytes===expected.modelFileBytes&&current.maxContextTokens===expected.maxContextTokens;
  const ownsReviewFocus=()=>get("review")?.contains(document.activeElement)===true;
  function syncError(){
    const box=get("error");if (!box) return;
    const hidden=!errorMessage;
    if(box.hidden!==hidden)box.hidden=hidden;
    if(box.textContent!==errorMessage)box.textContent=errorMessage;
  }
  const error = (message,fromContext=false)=>{
    contextCorrection=fromContext;errorMessage=message??"";syncError();
  };
  function reconcileContextCorrection(){
    if(!contextCorrection)return;
    const current=target(),prompt=get("promptTokens")?.valueAsNumber,output=get("generateTokens")?.valueAsNumber;
    // Missing or invalid fields belong to native validation. Resume the
    // known correction when the displayed workload can be compared again.
    if(!current||!inRange(prompt,limit.promptTokens)||!inRange(output,limit.generateTokens))error(null,true);
    else if(!fitsContext(prompt,output,current.maxContextTokens))error(overflowMessage,true);
    else error(null);
  }
  function write(name,value){
    const box=get(name);if(box&&box.textContent!==value)box.textContent=value;
  }
  const status=message=>write("status",message);
  function presentProfile(target,message){
    if(!sameVisit(mount)||!sameTarget(target))return false;
    mount.profileResult=target;
    write("profile-result",message);
    return true;
  }
  function reconcileProfileResult(){
    if(!mount.profileResult||sameTarget(mount.profileResult))return;
    mount.profileResult=null;
    write("profile-result",document.activeElement===get("profile-result")
      ?"The verified benchmark setup changed. Review the current target before changing a profile.":"");
  }
  const disabled=(node,value)=>{if(node && node.disabled!==value)node.disabled=value;};
  function supported() {return target()?.parameters.find(entry=>entry.parameter===param);}
  function updateForm() {
    const node=get("form-slot");
    if (!node) return;
    reconcileProfileResult();
    const current=target();
    const place=document.activeElement;
    const focusKey=node.contains(place)?place.id:null;
    if(!current) {
      node.innerHTML='<section class="surface tuning-panel"><h2>No eligible local benchmark</h2><p>'
        +esc(loaded?(reasons[unavailable]??reasons.noVerifiedTarget):"Looking for a verified local runtime and model…")+'</p>'
        +'<p class="quiet">An installed runtime alone is not enough. Tuning never attaches to a running chat service or downloads model files.</p>'
        +'<div class="actions">'+refresh()+'</div></section>';
      sync();return;
    }
    const quick=quickWorkload(current.maxContextTokens),workload=draft??quick;
    const declaration=supported();
    const listed=s=>current.baseline.settings.find(entry=>entry.parameter===s)?.value;
    const available=declaration?.values.filter(value=>value!==listed(param))??[];
    node.innerHTML='<section class="surface tuning-panel"><h2>Workload</h2><div class="tuning-fields">'
      +'<label for="tuning-target">Verified model<select id="tuning-target">'+inventory.map(model=>option(model.id,model.model+" · "+backendName[model.backend],selected)).join("")+'</select></label>'
      +'<label for="tuning-pattern">Synthetic prompt family<select id="tuning-pattern">'+Object.entries({prose:"Prose",code:"Code",table:"Table"}).map(([key,label])=>option(key,label,workload.pattern)).join("")+'</select></label>'
      +Object.entries(limit).map(([key,[min,max]])=>'<label for="tuning-'+key+'">'+({promptTokens:"Prompt length (tokens)",generateTokens:"Generated length (tokens)",repeats:"Measured repeats"})[key]
        +'<input required type="number" id="tuning-'+key+'" min="'+min+'" max="'+max+'" value="'+esc(workload[key])+'"></label>').join("")
      +'<label for="tuning-mode">Test type<select id="tuning-mode">'+option("baseline","Baseline only",mode)
      +(current.parameters.length?option("sweep","Compare eligible settings",mode):"")+'</select></label></div>'
      +'<p class="quiet">'+esc(current.runtime)+" · "+esc(current.device)+". The reviewed setup requested "+current.maxContextTokens
        +' context tokens. For this review, prompt and output together have a '+(current.maxContextTokens-1)
        +'-token limit, leaving the final slot free. The worker may allocate fewer tokens.</p>'
      +'<p class="quiet" id="tuning-quick-workload">'+(quick===standardWorkload?"Quick baseline: ":"Compact quick baseline: ")
        +quick.promptTokens+' prompt tokens, '+quick.generateTokens+(quick.generateTokens===1?' output token':' output tokens')
        +' and '+quick.repeats+' measured repeats. Reset uses these values; manual edits stay when you switch or refresh models.'
        +(quick.generateTokens===1?' One output token cannot show sustained throughput.':'')+'</p>'
      +(mode==="sweep"?'<div class="tuning-sweep"><label for="tuning-parameter">Settings to vary<select id="tuning-parameter">'
        +current.parameters.map(entry=>option(entry.parameter,parameters[entry.parameter],param)).join("")
        +'</select></label><fieldset><legend>Choose up to three eligible alternatives</legend>'
        +available.map(value=>'<label><input type="checkbox" data-tuning-value="'+value+'"'+(values.has(value)?' checked':'')+'> '+value+'</label>').join("")
        +'</fieldset></div>':current.parameters.length?"":'<p class="quiet">This setup has no supported settings to compare. A baseline run is still available.</p>')
      +'<p class="quiet">One isolated worker at a time. One warmup per case. Tests stop admitting work after seven minutes, followed by bounded cleanup.</p>'
      +'<div class="actions">'+action("preview","Review benchmark","primary")+action("defaults","Reset to quick baseline")+refresh()+'</div>'
      +'<h3>Session profile</h3><p id="tuning-profile-settings"></p><p class="quiet">A confirmed profile is for the next matching app-owned launch from this stopped setup. Different launch settings do not use it; a new stopped setup or an app restart invalidates it. It cannot change a running service.</p>'
      +'<div id="tuning-profile-action"></div></section>';
    syncProfile();
    if(focusKey) get(focusKey.slice("tuning-".length))?.focus({preventScroll:true});
    sync();
  }
  function syncProfile() {
    const current=target(), slot=get("profile-action");
    if(!current||!slot)return;
    const profile=profiles.find(entry=>entry?.targetId===current.id&&same(entry.fingerprint,current.fingerprint));
    write("profile-settings",settings(profile?.active));
    // A confirmed change only revises these profile facts. Neither the
    // Workload form nor the existing benchmark report has changed.
    if(profile?.canRevert===true){
      if(!slot.firstElementChild)slot.innerHTML=action("revert","Review profile revert");
    } else if(slot.firstElementChild)slot.replaceChildren();
  }
  function sync(){
    if(!mount)return;
    const primary=get("form-slot"),localLock=busy()||review!==null||evaluation.locksTuning();
    const checking=pending?.kind==="preview"||pending?.kind==="inventory"?pending.origin:null;
    // Keep the exact action keyboard-reachable while its read is pending.
    // The existing pending guard still rejects all duplicate activations.
    primary.querySelectorAll("input,select,button").forEach(node=>disabled(node,node!==checking&&
      (localLock||Boolean(context.blocked&&node.dataset.tuningAction!=="refresh"))));
    const results=get("results");
    results.querySelectorAll("button").forEach(node=>disabled(node,node!==checking&&(localLock||Boolean(context.blocked))));
    const busyNotice=get("workstation-busy"),message=context.blockedReason||workstationBusy;
    if(busyNotice.textContent!==message)busyNotice.textContent=message;
    busyNotice.hidden=!context.blocked;
    const confirm=get("review")?.querySelector('[data-tuning-action="confirm"]');
    disabled(confirm,Boolean(context.blocked||review?.memory?.requiresAcknowledgement&&!review.memoryAcknowledged));
    disabled(get("memory-ack"),Boolean(context.blocked));
    const bar=get("progress");
    bar.hidden=!run;
    evaluation.update(evaluationContext());
    if(run) {
      const note=run.progress;
      get("progress-text").textContent=run.cancelling?"Cancellation requested. Waiting for local work to stop."
        :note?(stages[note.stage]??"Running the benchmark")+". Case "+(note.caseIndex+1)+" of "+note.caseCount+"."
        :"Rechecking the approved model and runtime.";
      const progress=get("progress-count");
      const actual=note?.recordedSamples;
      if(Number.isSafeInteger(actual)&&Number.isSafeInteger(note.samplesPerCase)&&note.samplesPerCase>0&&actual>=0&&actual<=note.samplesPerCase) {
        progress.max=note.samplesPerCase;progress.value=actual;
      } else progress.removeAttribute("value");
      disabled(bar.querySelector("button"),run.cancelling);
    }
  }

  function revealFocus(node,block="nearest"){
    if(node&&node===document.activeElement)node.scrollIntoView({block,inline:"nearest"});
  }
  function revealHeading(heading) {
    heading?.focus({preventScroll:true});
    revealFocus(heading,"start");
  }

  function showReview(moveFocus=false) {
    const node=get("review");if(!node)return;
    node.hidden=!review;
    if(!review){node.replaceChildren();status("");sync();return;}
    const {plan,kind,memory}=review;
    const title=kind==="run"?"Review isolated benchmark":kind==="revert"?"Review profile revert":"Review measured profile";
    const body=kind==="run"
      ? '<p>'+plan.workload.promptTokens+' prompt tokens · '+plan.workload.generateTokens
        +(plan.workload.generateTokens===1?' requested output token · ':' requested output tokens · ')
        +plan.workload.repeats+' measured repeats plus one warmup per case.</p><ol>'
        +plan.cases.map(entry=>'<li>'+esc(cases[entry.kind]??"Case")+': '+esc(settings(entry.profile))+'</li>').join("")+'</ol>'
      : '<dl class="tuning-metrics"><div><dt>Before</dt><dd>'+esc(settings(plan.before))+'</dd></div><div><dt>After</dt><dd>'+esc(settings(plan.after))+'</dd></div></dl>';
    node.innerHTML='<h2 tabindex="-1" id="tuning-review-title">'+title+'</h2><p>'+esc(plan.target.model)
      +' · '+esc(backendName[plan.target.backend])+' · '+esc(plan.target.device)+'</p>'+body
      +'<p class="quiet">'+(kind==="run"?"This starts a separate worker with the approved local model. It will not stop, reuse or change your service.":"This changes the next matching app-owned launch only. No running service or user file changes.")+'</p>'
      +(kind==="run"?renderMemoryReview(memory):"")
      +(kind==="run"?'<p class="quiet">Finish any install or update you already opened in a terminal before starting. Desktop cannot see when an external terminal finishes.</p>':"")
      +'<div class="actions">'+action("dismiss","Cancel review")+action("confirm",kind==="run"?"Start reviewed benchmark":kind==="revert"?"Revert for future launch":"Apply for future launch","primary")+'</div>';
    // Move directly from an owned trigger, before locking it for review.
    if(moveFocus)revealHeading(node.querySelector("#tuning-review-title"));
    status(moveFocus?"":"Review ready. Continue to the review below.");
    sync();
  }
  function mountReport(node,receipt){
    const readings=caseEvidence(receipt);
    const {promptTokens,generateTokens}=receipt.workload;
    node.innerHTML='<h2 tabindex="-1" id="tuning-results-title">'+(receipt.cancelled?"Canceled benchmark":"Benchmark results")
      +'</h2><p>'+esc(receipt.target.model)+" · "+esc(receipt.target.runtime)+" · "+esc(receipt.target.device)+'</p>'
      +'<p class="quiet">Requested workload: '+promptTokens+' prompt tokens and '+generateTokens
        +(generateTokens===1?' output token. One-token results cannot show sustained throughput.':' output tokens. Rates describe requests of these lengths only.')
        +(generateTokens>1&&promptTokens+generateTokens<standardContext?' Short requests do not establish sustained throughput.':'')+'</p>'
      +tradeoffs(readings)
      +'<details><summary>Exact model, runtime, hardware and environment fingerprints</summary><dl class="tuning-fingerprint">'
      +fingerprints.map(key=>'<div><dt>'+fingerprintLabels[key]+'</dt><dd><code>'+esc(receipt.target.fingerprint[key])+'</code></dd></div>').join("")+'</dl>'
      +'<p class="quiet">The model receipt identifies the source revision and file manifest. The runtime checks each model file separately; this digest is not a weight-file hash.</p></details>'
      +'<p class="quiet">Median and observed range, not a guarantee. Rates based on backend timings are shown only when present. Request timings exclude model load and warmup. Worker peak RAM includes both.</p>'
      +'<p class="quiet" id="tuning-report-eligibility" hidden></p>'
      +readings.map((reading,index)=>{const {entry,complete}=reading;return '<article class="tuning-case"'
        +(entry.kind==="candidate"&&complete?' data-tuning-profile-candidate="'+index+'"':"")+'><h3>'+esc(cases[entry.kind]??"Case")+' · '+esc(statuses[entry.status]??"Not verified")
        +'</h3><p>'+esc(settings(entry.profile))+'</p><p class="quiet">'+entry.samples.length+' of '+receipt.workload.repeats+' measured samples.'
        +(entry.effectiveContextTokens!==null?' Worker reported '+number(entry.effectiveContextTokens)+' context tokens for the verified requests.':'')
        +(entry.reason?" "+esc(reasons[entry.reason]??"The worker did not return a verified result."):"")
        +(!complete&&entry.status==="completed"?" Not comparable at the requested token lengths or baseline.":"")+'</p>'
        +(entry.kind==="baseline"?"":comparison(reading,readings[0]))+metricMarkup(entry)+evidenceSamples(entry)
        +'</article>';}).join("");
    return {receipt,note:node.querySelector("#tuning-report-eligibility"),candidates:[...node.querySelectorAll("[data-tuning-profile-candidate]")],
      canApply:false};
  }
  function syncReportEligibility(visit,rendered) {
    const {receipt,note,candidates}=rendered,current=target();
    const targetMatches=matchesReportTarget(current,receipt.target);
    const canApply=targetMatches&&latestProfileRunId===receipt.id;
    const message=!current?"No verified model and runtime is available to recheck this report. Profiles cannot be applied.":
      !targetMatches?"The currently selected model or runtime no longer matches this report. Profiles cannot be applied.":
      candidates.length&&!canApply?(latestProfileRunId===undefined?
        "This report is readable, but its profile eligibility is unconfirmed. Use Refresh eligible models to check, or run a new comparison.":
        "This is a historical report. Run a new comparable benchmark before applying a profile."):"";
    if(note.textContent!==message)note.textContent=message;
    if(note.hidden!==!message)note.hidden=!message;
    if(rendered.canApply===canApply)return;
    rendered.canApply=canApply;
    const priorFocus=!canApply&&document.hasFocus()?document.activeElement:null;
    let removedFocusedAction=false;
    for(const candidate of candidates) {
      if(canApply)candidate.insertAdjacentHTML("beforeend",action("apply","Review this measured profile","ghost",candidate.dataset.tuningProfileCandidate));
      else {
        const button=candidate.querySelector('[data-tuning-action="apply"]');
        if(button&&button===priorFocus)removedFocusedAction=true;
        button?.remove();
      }
    }
    if(removedFocusedAction&&sameVisit(visit)&&document.activeElement===document.body){
      const title=get("results-title");
      title?.focus({preventScroll:true});
      revealFocus(title);
    }
  }
  function showReport(){
    const node=get("results"),visit=mount;
    if(!node)return;
    const hidden=!report;
    if(node.hidden!==hidden)node.hidden=hidden;
    if(!report){if(visit.renderedReport){node.replaceChildren();visit.renderedReport=null;}return;}
    // Eligibility can change without any new measurement. Keep the exact
    // evidence and the user's reading position for this mounted receipt.
    if(visit.renderedReport?.receipt!==report)visit.renderedReport=mountReport(node,report);
    syncReportEligibility(visit,visit.renderedReport);
    sync();
  }
  async function load(origin=null){
    if(busy()||review||!sameVisit(mount))return;
    const reading=pending={kind:"inventory",view:mount,origin};
    const currentRead=()=>pending===reading&&sameVisit(reading.view);
    let accepted=false;
    origin?.setAttribute("aria-disabled","true");
    sync();status("Checking eligible models…");
    // Do not withdraw a still-true alert for the currently displayed form.
    if(!contextCorrection||errorMessage!==overflowMessage)error(null,contextCorrection);
    try {
      const response=await invoke("inference_tuning_inventory");
      if(!currentRead())return;
      if(!Array.isArray(response?.targets)||response.targets.length>32||!response.targets.every(usableTarget))
        throw new Error("The local runtime did not return verified benchmark targets.");
      inventory=response.targets;unavailable=response.unavailable;
      profiles=Array.isArray(response.profiles)?response.profiles.slice(0,32):[];
      if(!target()) selected=inventory[0]?.id??"";
      const latest=response.latestProfileRunId;
      latestProfileRunId=response.unavailable===null&&(latest===null||id(latest))?latest:undefined;
      setParameter();accepted=true;
    } catch(cause){if(currentRead()){
      inventory=[];profiles=[];latestProfileRunId=undefined;unavailable="invalidEvidence";error(text(cause),contextCorrection);
    }}
    finally {
      const deliver=currentRead();
      if(pending===reading)pending=null;
      if(deliver){
        const owned=origin!==null&&document.activeElement===origin&&document.hasFocus();
        loaded=true;status("");
        updateForm();
        if(accepted)reconcileContextCorrection();
        showReport();
        // Replacing the form may dispose the focused Refresh button even
        // after an empty result or a failure. Only its owner gets a handoff.
        if(origin?.isConnected)origin.removeAttribute("aria-disabled");
        if(owned&&!origin.isConnected&&document.activeElement===document.body&&sameVisit(reading.view)){
          const next=get("form-slot")?.querySelector('[data-tuning-action="refresh"]:enabled:not([aria-disabled="true"])');
          next?.focus({preventScroll:true});
          revealFocus(next);
        }
      }
    }
  }
  function setParameter(){
    mode="baseline";param=target()?.parameters[0]?.parameter??"";values.clear();
  }
  function readWorkload(){
    const result={pattern:draft?.pattern??standardWorkload.pattern};
    for(const [key,range] of Object.entries(limit)){
      const field=get(key),value=field?.valueAsNumber;
      if(!field?.reportValidity()||!inRange(value,range))return null;
      result[key]=value;
    }
    if(!fitsContext(result.promptTokens,result.generateTokens,target().maxContextTokens)) {
      error(overflowMessage,true);return null;
    }
    return result;
  }
  async function preview(kind,button){
    if(busy()||review||context.blocked||!target()||!sameVisit(mount))return;
    let request;const current=target();
    if(kind==="run"){
      const measured=readWorkload();if(!measured)return;
      if(mode==="sweep"&&!(values.size>=1&&values.size<=3)){error("Choose one to three reported alternatives.");return;}
      request={targetId:selected,workload:measured,search:mode==="sweep"
        ?{kind:"sweep",parameter:param,alternatives:[...values]}:{kind:"baseline"}};
    } else if(kind==="revert")request={kind:"revert",targetId:selected};
    else {
      const index=Number(button.dataset.index),entry=report?.cases[index];
      if(!report||report.cancelled||report.id!==latestProfileRunId||!matchesReportTarget(current,report.target)||
        !Number.isSafeInteger(index)||!entry||!isProfileCandidate(entry,report.workload))return;
      request={kind:"useCandidate",runId:report.id,caseIndex:index};
    }
    // Merely looking at a plan neither owns a worker nor locks other tools.
    // Navigation discards this route's review, even if it returns later.
    const reading=pending={kind:"preview",view:mount,origin:button};
    const currentRead=()=>pending===reading&&sameVisit(reading.view);
    button.setAttribute("aria-disabled","true");
    status(kind==="run"?"Preparing benchmark review…":"Preparing profile review…");sync();error(null);
    try {
      const plan=await invoke(kind==="run"?"inference_tuning_preview":"inference_tuning_profile_preview",{request});
      if(!currentRead()||context.blockedReason)return;
      if(!id(plan?.id)||!usableTarget(plan?.target)||!same(plan.target.fingerprint,current.fingerprint)||plan.target.id!==current.id||
        (kind==="run"&&(!Array.isArray(plan.cases)||!(plan.cases.length>=1&&plan.cases.length<=5)||!workloadMatches(plan.workload,request.workload)))) {
        throw new Error("The benchmark preview was not for this verified model and runtime.");
      }
      if(kind==="run"&&plan.target.maxContextTokens!==current.maxContextTokens)
        throw new Error("The benchmark context changed before review. Refresh eligible models and review the current setup.");
      const memory=kind==="run"?memoryFacts(plan.memory,current.modelFileBytes):null;
      if(kind==="run"&&(!memory||plan.target.modelFileBytes!==current.modelFileBytes))
        throw new Error("The benchmark review did not contain valid memory readings for this model receipt.");
      review={plan,kind,memory,memoryAcknowledged:false,origin:button};
    } catch(cause){if(currentRead()&&!context.blockedReason)error(text(cause));}
    finally {
      const deliver=currentRead();
      if(pending===reading)pending=null;
      if(deliver){
        const owned=document.activeElement===button;
        if(owned&&context.blockedReason)get("workstation-busy")?.focus({preventScroll:true});
        button.removeAttribute("aria-disabled");
        showReview(owned&&!context.blockedReason);
      }
    }
  }
  async function confirm(){
    if(!review||busy()||context.blocked||!sameVisit(mount))return;
    const {plan,kind,memory,memoryAcknowledged}=review;
    if(!sameTarget(plan.target)||memory?.requiresAcknowledgement&&!memoryAcknowledged)return;
    const transfer=ownsReviewFocus();
    review=null;error(null);
    if(kind==="run"){
      // Native retires its previous candidate on admission, before it can
      // return a new report. A failed Invoke cannot tell us which happened.
      latestProfileRunId=undefined;
      const active=run={id:plan.id,progress:null,cancelling:false};
      sync();
      const progressTitle=transfer?get("progress-title"):null;
      progressTitle?.focus({preventScroll:true});
      showReview();revealFocus(progressTitle);changed();
      let completed=false;
      try {
        const progress=channel();
        progress.onmessage=update=>{
          if(run!==active||update?.runId!==active.id||!Number.isSafeInteger(update.caseIndex)||!Number.isSafeInteger(update.caseCount)
            ||update.caseIndex<0||update.caseIndex>=update.caseCount||update.caseCount>5)return;
          active.progress=update;sync();
        };
        const response=await invoke("inference_tuning_run",{planId:plan.id,confirmed:true,memoryAcknowledged,progress});
        if(response?.id!==plan.id||!usableTarget(response?.target)||!same(response.target.fingerprint,plan.target.fingerprint)||
          response.target.id!==plan.target.id||response.target.backend!==plan.target.backend||response.target.modelFileBytes!==plan.target.modelFileBytes||
          response.target.maxContextTokens!==plan.target.maxContextTokens||typeof response.cancelled!=="boolean"||
          !Array.isArray(response.cases)||response.cases.length!==plan.cases.length||!workloadMatches(response.workload,plan.workload)||
          !response.cases.every((entry,index)=>entry&&entry.kind===plan.cases[index]?.kind&&Object.hasOwn(statuses,entry.status)&&
            sameProfile(entry.profile,plan.cases[index].profile)&&typeof entry.comparable==="boolean"&&
            Array.isArray(entry.samples)&&entry.samples.length<=5&&entry.samples.every(sample=>Number.isSafeInteger(sample?.promptTokens)&&
              Number.isSafeInteger(sample?.generatedTokens)&&sample.promptTokens>=0&&sample.generatedTokens>=0))||
          !capacityReceiptConsistent(response)) {
          throw new Error("No benchmark report could be verified for this plan.");
        }
        report=response;
        latestProfileRunId=!response.cancelled&&response.cases.some(entry=>isProfileCandidate(entry,response.workload))?response.id:null;
        completed=true;announce(response.cancelled?"Benchmark canceled.":"Benchmark report is ready.");
      } catch(cause){error(text(cause));}
      finally {
        let destination=null;
        if(sameVisit(mount)){
          const focus=get("progress")?.contains(document.activeElement);
          showReport();
          if(focus){
            destination=get(completed?"results-title":"error");
            destination?.focus({preventScroll:true});
          }
        }
        run=null;
        if(sameVisit(mount)){sync();revealFocus(destination);}
        changed();
      }
    } else {
      // The explicit mutation remains exclusive across navigation, but its
      // receipt never takes focus on a later visit or from another control.
      const message=kind==="revert"?"Reverting the session profile…":"Applying the session profile…";
      const applying=pending={kind:"apply",target:plan.target,message};
      presentProfile(applying.target,message);
      const destination=transfer?get("profile-result"):null;
      destination?.focus({preventScroll:true});
      showReview();revealFocus(destination);changed();
      let outcome;
      try {
        const applied=await invoke("inference_tuning_profile_apply",{planId:plan.id,confirmed:true});
        if(applied?.targetId!==plan.target.id||!same(applied.fingerprint,plan.target.fingerprint))
          throw new Error("The runtime did not confirm a profile change on this fingerprint.");
        if(applied.canRevert!==(kind==="apply")||!sameProfile(applied.active,plan.after))
          throw new Error("The runtime did not confirm the reviewed profile settings.");
        profiles=profiles.filter(entry=>entry?.targetId!==applied.targetId);
        if(applied.active)profiles.push(applied);
        outcome=kind==="revert"?"Reverted the session profile.":"Applied the profile for the next matching app-owned launch.";
      } catch(cause){outcome="Could not change the profile. "+text(cause);}
      finally {
        pending=null;
        if(presentProfile(applying.target,outcome))syncProfile();
        else announce(outcome);
        if(sameVisit(mount))sync();
        changed();
      }
    }
  }
  async function cancel(){
    if(!run||run.cancelling)return;
    const active=run;
    active.cancelling=true;sync();
    try {if(await invoke("inference_tuning_cancel",{runId:active.id})!==true)throw new Error("The benchmark may already be finishing.");}
    catch(cause){if(run===active){active.cancelling=false;sync();error(text(cause));}}
  }
  function dismiss(){
    if(!review||!sameVisit(mount))return;
    const transfer=ownsReviewFocus(),{origin}=review;
    review=null;
    let destination=null;
    if(transfer){
      // Move before hiding the review, then reveal in the resulting layout.
      sync();
      destination=origin.isConnected&&!origin.disabled?origin:mount.root.querySelector("#page-title");
      destination?.focus({preventScroll:true});
    }
    showReview();revealFocus(destination);changed();
  }
  function click(event){
    if(!event.isTrusted)return;
    const button=event.target.closest("[data-tuning-action]");
    if(!button||button.disabled||!mount?.root.contains(button))return;
    const name=button.dataset.tuningAction;
    if(name==="cancel"){void cancel();return;}
    if(name==="dismiss"){dismiss();return;}
    if(name==="confirm"){void confirm();return;}
    if(busy()||review||evaluation.locksTuning())return;
    if(name==="refresh")void load(button);
    else if(name==="defaults"&&target()){
      draft=null;error(null);setParameter();updateForm();
      get("form-slot")?.querySelector('[data-tuning-action="defaults"]')?.focus();
    }
    else if(name==="preview")void preview("run",button);
    else if(name==="apply"||name==="revert")void preview(name,button);
  }
  function editWorkload(key,value) {
    const current=target();if(!current)return;
    draft??={...quickWorkload(current.maxContextTokens)};
    draft[key]=value;
  }
  function input(event){
    if(!event.isTrusted||busy()||context.blocked||evaluation.locksTuning())return;
    if(review){
      if(review.memory?.requiresAcknowledgement&&event.target===get("memory-ack")){
        review.memoryAcknowledged=event.target.checked;sync();
      }
      return;
    }
    const field=event.target,key=field.id.slice("tuning-".length),value=field.value;
    if(Object.hasOwn(limit,key)){
      editWorkload(key,value);
      if(key==="promptTokens"||key==="generateTokens")reconcileContextCorrection();
      return;
    }
    if(key==="pattern"){if(["prose","code","table"].includes(value))editWorkload(key,value);return;}
    if(key==="target"&&inventory.some(entry=>entry.id===value)){selected=value;error(null);setParameter();}
    else if (key==="mode"&&(value==="baseline"||value==="sweep")) {mode=value;values.clear();}
    else if (key==="parameter"&&target()?.parameters.some(entry=>entry.parameter===value)){param=value;values.clear();}
    else if (field.hasAttribute("data-tuning-value")) {
      const candidate=Number(field.dataset.tuningValue);
      if (!supported()?.values.includes(candidate)) return;
      if (field.checked) values.add(candidate);else values.delete(candidate);
      return;
    } else return;
    updateForm();showReport();
  }
  function update(next={}) {
    const wasBlocked=context.blocked===true;
    const changedScope=context.targetLabel!==next.targetLabel;
    context=next;
    if(!sameVisit(mount))return;
    if(changedScope)get("target-scope").textContent=next.targetLabel??"";
    if(next.blockedReason&&review){dismiss();return;}
    sync();
    if(wasBlocked&&!next.blocked&&!busy()&&!review)void load();
  }
  return {
    activity,
    blocksHostActions:()=>activity()!==null,
    update,
    mount(next={}){
      context=next;
      if(mount&&view.contains(mount.root))return;
      const events=new AbortController();
      view.innerHTML=initial();
      const root=view.querySelector(".tuning");
      mount={root,events,hash:location.hash};
      evaluation.mount(get("evaluation"),evaluationContext());
      get("target-scope").textContent=context.targetLabel??"";
      root.addEventListener("click",click,{signal:events.signal});
      root.addEventListener("input",input,{signal:events.signal});
      root.addEventListener("keydown",event=>{if(event.isTrusted&&event.key==="Escape"&&get("review")?.contains(event.target)){event.preventDefault();dismiss();}},{signal:events.signal});
      // A remount must accept its own inventory before showing an earlier
      // visit's context correction. Retain only the need to recheck it.
      if(contextCorrection)error(null,true);
      updateForm();showReview();showReport();sync();syncError();
      if(pending?.kind==="apply")presentProfile(pending.target,pending.message);
      if(!busy()&&!review&&!evaluation.activity())void load();
    },
    unmount(){
      if(!mount)return;
      mount.events.abort();mount=null;
      evaluation.unmount();
      review=null;
      if(pending?.kind!=="apply")pending=null;
    },
  };
}
