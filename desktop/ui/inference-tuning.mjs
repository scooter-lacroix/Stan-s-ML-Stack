import {esc} from "./text.mjs";
import {createModelEvaluation} from "./inference-eval.mjs";
import {createTuningHistory,decodeHistoryPage,historyStorageMessage} from "./tuning-history.mjs";
import {decodeOptimizationHint,supportsOptimizationHandoff} from "./model-context-handoff.mjs";

const limit = {promptTokens:[16,8192],generateTokens:[1,512],repeats:[2,5]};
const standardWorkload = Object.freeze({pattern:"prose",promptTokens:128,generateTokens:64,repeats:3});
const workstationBusy="Finish the active managed host operation or stop the local service before reviewing another benchmark.";
const standardContext = standardWorkload.promptTokens + standardWorkload.generateTokens;
const minimumWorkload = limit.promptTokens[0] + limit.generateTokens[0];
const minimumContext = minimumWorkload + 1;
const overflowMessage = "Prompt and output must leave one unused token in the benchmark context.";
const inRange = (value,[min,max])=>Number.isInteger(value)&&value>=min&&value<=max;
const validContext = (value,min)=>Number.isSafeInteger(value)&&value>=min&&value<=0xffffffff;
const optionalContext = (value,min)=>value===null||value===undefined||validContext(value,min);
const runtimeBudget = target=>Math.min(target.maxContextTokens,target.observedSlotContextTokens??target.maxContextTokens)-1;
// The pinned llama.cpp owner cannot allocate a slot larger than the
// verified training declaration, even if the prior slot wasn't recorded.
const trainingSlotCap = target=>target.backend==="llamaCpp"?target.modelTrainingContextTokens??null:null;
const workloadBudget = target=>Math.min(runtimeBudget(target),target.modelTrainingContextTokens==null
  ?Infinity:target.modelTrainingContextTokens-(target.backend==="llamaCpp"?1:0));
function contextCorrectionMessage(target) {
  const training=trainingSlotCap(target);
  return training!==null&&training-1<runtimeBudget(target)
    ?"Leave one token free under this model’s "+number(training)+"-token slot ceiling. Shorten the prompt or requested output; the live slot could be smaller."
    :overflowMessage;
}
const sameContext = (a,b)=>a.maxContextTokens===b.maxContextTokens&&
  (a.observedSlotContextTokens??null)===(b.observedSlotContextTokens??null)&&
  (a.modelTrainingContextTokens??null)===(b.modelTrainingContextTokens??null);
const emptyWorkload = Object.freeze({...standardWorkload,promptTokens:"",generateTokens:""});
function quickWorkload(budget) {
  // Only the preset follows new evidence. Never resize a manual draft.
  if(budget<minimumWorkload)return null;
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
  modelTrainingContextUnverified:"Desktop could not verify the model’s training context from its local files. Check these files again in Model Library or choose another verified model.",
  slotContextInconsistent:"The worker reported a slot larger than the verified model training context. Check the model files and runtime in Model Library and Inference services. No comparison is available.",
  effectiveContextUnverified:"The isolated worker did not verify the slot context for this request. In Inference services, start and stop the model to check the setup, then refresh eligible models. No comparison is available.",
  effectiveContextTooSmall:"The workload needed more room than the isolated worker reported, including one unused token. Shorten the prompt or requested output and review again. Your workload was not changed.",
  effectiveContextChanged:"The isolated worker reported a different slot context from an earlier request. Recheck the setup in Inference services before reviewing another run. Do not compare these cases.",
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
const contextFailures = new Set(["effectiveContextUnverified","effectiveContextTooSmall","effectiveContextChanged","slotContextInconsistent"]);
const cohortStops = new Set(["activeService","memoryReviewChanged","identityChanged","workerUnavailable","deadline","cancelled",...contextFailures]);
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


// Inventory profile receipts resolve possibly-committed Apply/Revert calls.
// A loose self-comparison proves neither Rust's Setting wire shape nor that
// these settings could belong to the reported, exactly eligible target.
const exactNativeKeys=(value,keys)=>value!==null&&typeof value==="object"&&!Array.isArray(value)&&
  Object.keys(value).length===keys.length&&keys.every(key=>Object.hasOwn(value,key));
function nativeParameterValue(backend,parameter,value) {
  if(!Number.isSafeInteger(value)||value<0||value>0xffffffff)return false;
  const maxBatch=limit.promptTokens[1]+limit.generateTokens[1];
  if(backend==="llamaCpp")return parameter==="cpuThreads"?value>0:parameter==="gpuLayers"?value<=512:
    (parameter==="batchTokens"||parameter==="microBatchTokens")&&value>=1&&value<=maxBatch;
  if(backend==="vllm")return parameter==="schedulerTokens"?value>=1&&value<=maxBatch:
    parameter==="schedulerSequences"&&value>=1&&value<=64;
  return false;
}
function nativeProfileShape(profile,backend) {
  if(!exactNativeKeys(profile,["settings"])||!Array.isArray(profile.settings)||profile.settings.length>6)return false;
  const settings=new Map();
  for(const row of profile.settings){
    if(!exactNativeKeys(row,["parameter","value"])||typeof row.parameter!=="string"||
       settings.has(row.parameter)||!nativeParameterValue(backend,row.parameter,row.value))return false;
    settings.set(row.parameter,row.value);
  }
  return !settings.has("batchTokens")||!settings.has("microBatchTokens")||
    settings.get("microBatchTokens")<=settings.get("batchTokens");
}
export function validInventoryProfileReceipt(entry,targets) {
  if(!exactNativeKeys(entry,["targetId","fingerprint","active","canRevert"])||!id(entry.targetId)||
     !exactNativeKeys(entry.fingerprint,fingerprints)||typeof entry.canRevert!=="boolean"||!Array.isArray(targets))return false;
  const current=targets.filter(target=>target?.id===entry.targetId);
  if(current.length!==1)return false;
  const target=current[0],active=entry.active,baseline=target.baseline,backend=target.backend;
  if(!same(entry.fingerprint,target.fingerprint)||!nativeProfileShape(active,backend)||
     !nativeProfileShape(baseline,backend)||active.settings.length!==baseline.settings.length||
     !Array.isArray(target.parameters)||target.parameters.length>6)return false;
  const options=new Map();
  for(const option of target.parameters){
    if(!exactNativeKeys(option,["parameter","values"])||typeof option.parameter!=="string"||
       options.has(option.parameter)||!Array.isArray(option.values)||option.values.length<2||option.values.length>8||
       new Set(option.values).size!==option.values.length||
       !option.values.every(value=>nativeParameterValue(backend,option.parameter,value))||
       !option.values.includes(baseline.settings.find(row=>row.parameter===option.parameter)?.value))return false;
    options.set(option.parameter,option.values);
  }
  // Native Profile::switched retains all other baseline settings and their
  // order. A current applied override is a distinct reviewed alternative;
  // an unmodified template is represented by an empty profiles inventory.
  if(active.settings.some((row,index)=>row.parameter!==baseline.settings[index].parameter))return false;
  const changed=active.settings.filter((row,index)=>row.value!==baseline.settings[index].value);
  if(changed.length!==1)return false;
  const [row]=changed,previous=baseline.settings.find(setting=>setting.parameter===row.parameter)?.value;
  if(!options.get(row.parameter)?.includes(row.value))return false;
  // The native Rusty Llama manager currently admits only a lower explicit
  // CPU-thread setting, never a changed GPU, batch or context setting.
  return backend!=="llamaCpp"||row.parameter==="cpuThreads"&&row.value<previous;
}

function settings(profile) {
  if (!profile?.settings?.length) return "Unmodified backend template";
  return profile.settings.filter(s=>Object.hasOwn(parameters,s.parameter)&&Number.isSafeInteger(s.value))
    .map(s=>parameters[s.parameter]+": "+s.value).join(" · ") || "Unmodified backend template";
}

const slotWithinTraining = (slot,training)=>slot===null||slot===undefined||
  training===null||training===undefined||slot<=training;
function targetShape(target) {
  return target && id(target.id) && Object.hasOwn(backendName,target.backend) &&
    ["model","runtime","device"].every(key=>typeof target[key]==="string"&&target[key].length>0&&target[key].length<=160) &&
    same(target.fingerprint,target.fingerprint) && validContext(target.maxContextTokens,minimumContext) &&
    optionalContext(target.observedSlotContextTokens,2) && optionalContext(target.modelTrainingContextTokens,1) &&
    (target.backend!=="llamaCpp"||target.modelTrainingContextTokens==null||target.modelTrainingContextTokens<=0x7fffffff) &&
    Number.isSafeInteger(target.modelFileBytes)&&target.modelFileBytes>0 &&
    Array.isArray(target.parameters) && target.parameters.length<=6 &&
    target.parameters.every(entry=>Object.hasOwn(parameters,entry.parameter)&&Array.isArray(entry.values)&&
      entry.values.length<=8&&entry.values.every(Number.isSafeInteger)) && Array.isArray(target.baseline?.settings);
}

function usableTarget(target) {
  return targetShape(target)&&slotWithinTraining(target.observedSlotContextTokens,trainingSlotCap(target));
}

// A speed-only refusal cannot authorize a benchmark. The fixed evaluation
// makes its own native review of this stopped target and checks its own live slot.
function evaluationTargetFrom(response) {
  const t=response.evaluationOnlyTarget;
  if(t==null)return null;
  if(response.targets.length===0&&targetShape(t)&&t.backend==="llamaCpp"&&(
    response.unavailable==="modelTrainingContextUnverified"&&t.modelTrainingContextTokens===null||
    response.unavailable==="slotContextInconsistent"&&t.observedSlotContextTokens!=null&&
      t.modelTrainingContextTokens!=null&&t.observedSlotContextTokens>t.modelTrainingContextTokens))return t;
  throw new Error("The local runtime did not confirm the separate evaluation target.");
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

function contextFacts(target,stage) {
  const {maxContextTokens,observedSlotContextTokens,modelTrainingContextTokens}=target;
  const show=value=>value===null||value===undefined?"Not available":number(value)+" tokens";
  const fact=(label,value,source)=>'<div><dt>'+label+'</dt><dd>'+show(value)+' <small>'+source+'</small></dd></div>';
  const allowed=workloadBudget(target);
  const budget=allowed>=minimumWorkload?number(allowed)+" tokens for prompt + output":"No eligible workload";
  return '<h3>Context for this setup</h3><dl class="tuning-metrics">'
    +fact("Requested launch context",maxContextTokens,"Setting from the prior managed service, not measured.")
    +fact("Prior worker slot",observedSlotContextTokens,"Per-slot capacity reported when the prior worker was ready, before its confirmed stop.")
    +fact("Model training context",modelTrainingContextTokens,"From the verified local model header when available; not a tested runtime limit.")
    +'<div><dt>Workload planning limit</dt><dd>'+budget
    +' <small>Leaves one token free under the lowest known slot ceiling. The live slot may be smaller.</small></dd></div></dl>'
    +'<p class="quiet">'+(stage==="result"
      ?"These are the setup facts retained with this report. Each case below shows its isolated worker evidence, when verified."
      :"Desktop checks the isolated worker’s slot before each request. It will not shorten your workload if the context is smaller or unverified.")
    +' Context is not a RAM, VRAM, or model fit estimate.</p>';
}

function renderMemoryReview(facts) {
  const measured=bytes=>bytes===null?"Unknown":bytes<1048576?number(bytes)+" bytes":valueOf(bytes,"MiB");
  const group=facts.cgroupState==="noVisibleLimit"?"No visible limit":measured(facts.cgroupHeadroomBytes);
  const notice=facts.pressure?
    "The model files are larger than at least one current RAM reading. Free memory or change the setup before testing if possible.":
    facts.unknown?"At least one memory reading is unavailable. Desktop cannot estimate the pressure from that source.":"";
  return '<h3>Memory at review</h3><dl class="tuning-metrics"><div><dt>Local model files</dt><dd>'+esc(measured(facts.modelFileBytes))
    +'</dd></div><div><dt>Linux available RAM</dt><dd>'+esc(measured(facts.hostAvailableBytes))
    +'</dd></div><div><dt>App group RAM headroom</dt><dd>'+esc(group)+'</dd></div></dl>'
    +'<p class="quiet">These are current host readings, not a fit estimate. File size is not resident RAM, and this check neither measures VRAM nor reserves memory.</p>'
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
    const reviewedSlot=report.target.observedSlotContextTokens??null;
    const fits=validContext(observed,2)&&workload.promptTokens+workload.generateTokens<observed&&
      (reviewedSlot===null||observed===reviewedSlot)&&slotWithinTraining(observed,trainingSlotCap(report.target));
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

function tradeoffs(readings,titleId="tuning-tradeoffs-title",title="Current benchmark measured tradeoffs") {
  const rows=readings.map(({entry,complete,rate,warning})=>
    '<li><h4>'+esc(cases[entry.kind]??"Case")+'</h4><p>'+esc(settings(entry.profile))+'</p><dl>'
    +'<div><dt>Median output rate</dt><dd>'+(complete?(rate?valueOf(rate.median,"tok/s"):"Not available"):"Not comparable")+'</dd></div>'
    +'<div><dt>Observed output range</dt><dd>'+(rate?valueOf(rate.min,"tok/s")+" to "+
      valueOf(rate.max,"tok/s")+' <small>'+rate.count+' samples</small>':"No comparable range")+'</dd></div>'
    +'<div><dt>Worker peak RSS</dt><dd>'+(peakRss(entry)?valueOf(entry.workerPeakRssBytes,"MiB"):"Not measured")+'</dd></div>'
    +'<div><dt>Attributed VRAM</dt><dd>Not measured</dd></div></dl>'
    +(warning?'<p class="quiet tuning-tradeoff-note">'+warning+'</p>':"")+'</li>').join("");
  return '<section class="tuning-tradeoffs" aria-labelledby="'+esc(titleId)+'"><h3 id="'+esc(titleId)+'">'+esc(title)+'</h3>'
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

// Only bounded historical data enters the read-only renderer; it is never
// assigned to the live report or used in its profile eligibility calculation.
export function validHistoricalReport(report) {
  const keys=(v,names)=>v&&typeof v==="object"&&!Array.isArray(v)&&Object.keys(v).length===names.length&&names.every(k=>Object.hasOwn(v,k));
  if(!keys(report,["id","target","workload","cancelled","invalidatedProfile","cases"])||
     typeof report.id!=="string"||!/^tuning-[1-9][0-9]*$/.test(report.id)||report.id.length>27||
     !keys(report.target,["id","model","backend","runtime","device","fingerprint","maxContextTokens","observedSlotContextTokens",
       "modelTrainingContextTokens","modelFileBytes","baseline","parameters"])||
     !Array.isArray(report.target.parameters)||!report.target.parameters.every(entry=>entry&&typeof entry==="object")||
     !usableTarget(report.target)||report.target.backend!=="llamaCpp"||!/^native-[a-f0-9]{64}$/.test(report.target.id)||
     !sameProfile(report.target.baseline,report.target.baseline)||
     typeof report.cancelled!=="boolean"||typeof report.invalidatedProfile!=="boolean"||
     !Array.isArray(report.cases)||![1,3,4,5].includes(report.cases.length))return false;
  const w=report.workload;
  if(!keys(w,["pattern","promptTokens","generateTokens","repeats"])||!["prose","code","table"].includes(w.pattern)||
     !Object.keys(limit).every(key=>inRange(w[key],limit[key]))||w.promptTokens+w.generateTokens>workloadBudget(report.target))return false;
  const positive=(x,max)=>Number.isFinite(x)&&x>0&&x<=max;
  const near=(a,b)=>Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<=Math.max(Math.abs(a),Math.abs(b),1)*1e-12;
  const sampleValid=sample=>keys(sample,["promptTokens","generatedTokens","elapsedMs","firstOutputMs","firstTokenMs",
    "requestTokensPerSecond","prefillTokensPerSecond","decodeTokensPerSecond"])&&
    inRange(sample.promptTokens,[1,w.promptTokens])&&inRange(sample.generatedTokens,[1,w.generateTokens])&&
    positive(sample.elapsedMs,45000)&&positive(sample.requestTokensPerSecond,sample.generatedTokens*1000000)&&
    near(sample.requestTokensPerSecond,sample.generatedTokens*1000/sample.elapsedMs)&&
    [sample.firstOutputMs,sample.firstTokenMs].every(value=>value===null||positive(value,sample.elapsedMs))&&
    (sample.prefillTokensPerSecond===null||positive(sample.prefillTokensPerSecond,sample.promptTokens*1000000))&&
    (sample.decodeTokensPerSecond===null||positive(sample.decodeTokensPerSecond,sample.generatedTokens*1000000));
  const distribution=(summary,values)=>{
    if(!values.length)return summary===null;
    const ordered=[...values].sort((a,b)=>a-b),middle=Math.floor(ordered.length/2);
    return keys(summary,["count","median","min","max"])&&summary.count===ordered.length&&
      near(summary.min,ordered[0])&&near(summary.max,ordered.at(-1))&&
      near(summary.median,ordered.length%2?ordered[middle]:(ordered[middle-1]+ordered[middle])/2);
  };
  const metricKeys=metrics.map(([key])=>key);
  if(!report.cases.every((entry,index)=>{
    const kind=index===0?"baseline":index===report.cases.length-1?"baselineRepeat":"candidate";
    if(!keys(entry,["kind","profile","status","reason","samples","effectiveContextTokens","summary","workerPeakRssBytes","comparable"])||
      entry.kind!==kind||!sameProfile(entry.profile,entry.profile)||!Object.hasOwn(statuses,entry.status)||
      !(entry.reason===null||Object.hasOwn(reasons,entry.reason))||typeof entry.comparable!=="boolean"||
      !Array.isArray(entry.samples)||entry.samples.length>w.repeats||!entry.samples.every(sampleValid)||
      !(entry.workerPeakRssBytes===null||Number.isSafeInteger(entry.workerPeakRssBytes)&&entry.workerPeakRssBytes>=0)||
      !keys(entry.summary,metricKeys)||!metricKeys.every(key=>distribution(entry.summary[key],
        entry.samples.map(sample=>sample[key]).filter(value=>value!==null))))return false;
    if(kind!=="candidate"&&!sameProfile(entry.profile,report.target.baseline))return false;
    if(entry.status==="completed")return entry.reason===null&&entry.samples.length===w.repeats;
    if(entry.reason===null)return false;
    if(entry.status==="skipped")return !entry.samples.length&&entry.effectiveContextTokens===null&&entry.workerPeakRssBytes===null;
    return entry.status==="cancelled"?entry.reason==="cancelled":entry.reason!=="cancelled";
  }))return false;
  const target=report.target;
  if(report.cases.length>1&&!target.parameters.some(option=>{
    const original=target.baseline.settings.find(row=>row.parameter===option.parameter)?.value;
    const alternatives=report.cases.slice(1,-1).map(entry=>entry.profile.settings.find(row=>row.parameter===option.parameter)?.value);
    return Number.isSafeInteger(original)&&new Set(alternatives).size===alternatives.length&&alternatives.every((value,index)=>
      Number.isSafeInteger(value)&&value!==original&&option.values.includes(value)&&sameProfile(report.cases[index+1].profile,
        {settings:target.baseline.settings.map(row=>row.parameter===option.parameter?{...row,value}:row)}));
  }))return false;
  return capacityReceiptConsistent(report);
}

// Live advice is not part of a historical report or the profile authority.
// Independently verify an advertised candidate against the exact raw report;
// an older/malformed reply remains readable but cannot display a recommendation.
// Must match the native RUSTY_LLAMA_ARCHIVE_SHA256. A contract test checks
// that the renderer and Rust owner pin cannot silently drift apart.
const pinnedAdvisoryRuntimeSha256="2a72d51c7a251d8d5c9c4f8085da0874f5981096932b8ad09aae95ac0fec31a7";
const validOptimizationTargetShape=target=>{
  try{return usableTarget(target)===true;}catch{return false;}
};
const nativeOptimizationTarget=target=>validOptimizationTargetShape(target)&&target.backend==="llamaCpp"&&
  typeof target.id==="string"&&target.id.length===71&&/^native-[a-f0-9]{64}$/.test(target.id)&&
  exactNativeKeys(target.fingerprint,fingerprints)&&fingerprints.every(key=>target.fingerprint[key].length===64)&&
  target.fingerprint.runtimeSha256===pinnedAdvisoryRuntimeSha256&&
  [target.model,target.runtime,target.device].every(value=>value.trim()===value&&!/[\p{Cc}]/u.test(value))&&
  nativeProfileShape(target.baseline,target.backend)&&
  target.baseline.settings.every(row=>["cpuThreads","gpuLayers"].includes(row.parameter));
// The native id includes a stopped-service generation. Resolve only from
// fresh inventory using the exact verified manifest, never build an id from
// a handle or select a friendly name/size match.
export function resolveOptimizationTarget(raw,targets) {
  const hint=decodeOptimizationHint(raw);
  if(!hint||!Array.isArray(targets)||targets.length>32||!targets.every(validOptimizationTargetShape)||
      new Set(targets.map(target=>target.id)).size!==targets.length)return null;
  const matching=targets.filter(target=>target.fingerprint.modelReceiptSha256===hint.handle.slice(5));
  const [target]=matching;
  return matching.length===1&&nativeOptimizationTarget(target)&&target.modelFileBytes===hint.modelFileBytes&&
    (target.parameters.length===0||cpuOptimizationAlternatives(target)!==null)?target:null;
}
export function cpuOptimizationAlternatives(target) {
  if(!nativeOptimizationTarget(target)||target.parameters.length!==1)return null;
  const [option]=target.parameters,baseline=target.baseline.settings.find(row=>row.parameter==="cpuThreads")?.value;
  if(!exactNativeKeys(option,["parameter","values"])||option.parameter!=="cpuThreads"||
      !Number.isSafeInteger(baseline)||baseline<=1||option.values.length<2||option.values.length>4||
      new Set(option.values).size!==option.values.length||!option.values.includes(baseline)||
      !option.values.every(value=>Number.isSafeInteger(value)&&value>0&&value<=baseline))return null;
  const alternatives=option.values.filter(value=>value<baseline);
  return alternatives.length>=1&&alternatives.length<=3?alternatives:null;
}
export function exactOptimizationCases(plan,target,alternatives) {
  const current=cpuOptimizationAlternatives(target);
  if(!current||!Array.isArray(alternatives)||current.length!==alternatives.length||
      !current.every((value,index)=>value===alternatives[index])||
      !Array.isArray(plan?.cases)||plan.cases.length!==alternatives.length+2)return false;
  return plan.cases.every((entry,index)=>{
    const candidate=index>0&&index<plan.cases.length-1;
    const profile=candidate?{settings:target.baseline.settings.map(row=>row.parameter==="cpuThreads"
      ?{...row,value:alternatives[index-1]}:row)}:target.baseline;
    return entry?.kind===(candidate?"candidate":index===0?"baseline":"baselineRepeat")&&
      nativeProfileShape(entry.profile,target.backend)&&sameProfile(entry.profile,profile);
  });
}

const advisoryReasons=Object.freeze({
  cleanupUnconfirmed:"The owned worker's cleanup was not confirmed.",
  cancelled:"The benchmark was canceled.",
  profileInvalidated:"The runtime withdrew an earlier session profile.",
  invalidEvidence:"The native benchmark evidence was not complete and consistent.",
  noComparison:"A baseline-only run cannot establish a faster alternative. Review a supported comparison.",
  unsupportedComparison:"No reviewed lower CPU-thread comparison on the supported native runtime qualified.",
  incompleteComparison:"Not every scheduled case completed with matching workload and context evidence.",
  baselineDrift:"The starting and repeat baseline ranges do not overlap.",
  noSeparatedCandidate:"Observed ranges do not establish one faster candidate over both baselines and all other tested profiles.",
  displayPrecision:"The observed separation is too small to distinguish at the displayed precision.",
  unverified:"A verified live measured recommendation was not returned."
});
const nativeAdvisoryReasons=new Set(Object.keys(advisoryReasons).filter(reason=>reason!=="displayPrecision"&&reason!=="unverified"));
const inconclusive=reason=>({state:"inconclusive",reason});
export function decodeLiveAdvisory(receipt) {
  if(!receipt||receipt.cleanupConfirmed!==true)
    return inconclusive(receipt?.cleanupConfirmed===false?"cleanupUnconfirmed":"unverified");
  const {measuredAdvisory:native,cleanupConfirmed,historyStorage,...report}=receipt;
  if(!native||typeof native!=="object"||Array.isArray(native))return inconclusive("unverified");
  if(native.state==="inconclusive"&&Object.keys(native).length===2&&Object.hasOwn(native,"reason")&&
      typeof native.reason==="string"&&nativeAdvisoryReasons.has(native.reason))return inconclusive(native.reason);
  if(native.state!=="observedFaster"||Object.keys(native).length!==2||!Object.hasOwn(native,"caseIndex")||
      !Number.isSafeInteger(native.caseIndex))return inconclusive("unverified");
  try{if(!validHistoricalReport(report))return inconclusive("unverified");}catch{return inconclusive("unverified");}
  const {cases:entries,target,workload}=report,last=entries.length-1;
  if(target.fingerprint.runtimeSha256!==pinnedAdvisoryRuntimeSha256||
     report.cancelled||report.invalidatedProfile||entries.length<3||
     !entries.every(entry=>completeCase(entry,workload)&&entry.effectiveContextTokens===entries[0].effectiveContextTokens))
    return inconclusive("unverified");
  const [option]=target.parameters;
  const baselineThreads=target.baseline.settings.find(row=>row.parameter==="cpuThreads")?.value;
  if(target.parameters.length!==1||option?.parameter!=="cpuThreads"||!Number.isSafeInteger(baselineThreads)||baselineThreads<=1||
     !option.values.includes(baselineThreads)||new Set(option.values).size!==option.values.length||
     !option.values.every(value=>Number.isSafeInteger(value)&&value>0&&value<=baselineThreads)||
     !entries.slice(1,last).every(entry=>{
       const value=entry.profile.settings.find(row=>row.parameter==="cpuThreads")?.value;
       return Number.isSafeInteger(value)&&value>0&&value<baselineThreads&&option.values.includes(value)&&
         sameProfile(entry.profile,{settings:target.baseline.settings.map(row=>
           row.parameter==="cpuThreads"?{...row,value}:row)});
     }))return inconclusive("unverified");
  const ranges=entries.map(entry=>{
    const rates=entry.samples.map(sample=>sample.generatedTokens*1000/sample.elapsedMs);
    return {min:Math.min(...rates),max:Math.max(...rates)};
  });
  if(!ranges.every(range=>Number.isFinite(range.min)&&Number.isFinite(range.max)&&range.min>0&&range.min<=range.max))
    return inconclusive("unverified");
  const baseline=ranges[0],repeat=ranges[last];
  if(baseline.min>repeat.max||repeat.min>baseline.max)return inconclusive("unverified");
  const winners=ranges.map((range,index)=>({range,index})).filter(({range,index})=>
    index>0&&index<last&&ranges.every((other,i)=>i===index||range.min>other.max));
  if(winners.length!==1||winners[0].index!==native.caseIndex)return inconclusive("unverified");
  const {range,index}=winners[0];
  const competing=Math.max(...ranges.filter((_,i)=>i!==index).map(bounds=>bounds.max));
  // Do not show a "faster" recommendation when the user sees the same
  // rounded values at the normal displayed rate precision.
  if(number(range.min)===number(competing))return inconclusive("displayPrecision");
  const otherRanges=ranges.slice(1,last).filter((_,i)=>i+1!==index);
  return {state:"observedFaster",caseIndex:index,range,baseline,repeat,otherMaximum:otherRanges.length?
    Math.max(...otherRanges.map(bounds=>bounds.max)):null,
    threads:entries[index].profile.settings.find(row=>row.parameter==="cpuThreads").value};
}

export function liveAdvisoryMarkup(advice,workload) {
  const title='<h3>Measured recommendation</h3>';
  if(advice.state!=="observedFaster")return '<div class="tuning-advisory">'+title+
    '<p>No recommendation. '+esc(advisoryReasons[advice.reason])+'</p></div>';
  const range=value=>number(value.min)+" to "+number(value.max)+" tok/s";
  return '<div class="tuning-advisory">'+title+'<p><strong>CPU threads: '+number(advice.threads)+
    ' — highest observed output rate among these tested profiles for this workload.</strong></p>'+
    '<dl class="tuning-metrics"><div><dt>Recommended case range</dt><dd>'+range(advice.range)+'</dd></div>'+
    '<div><dt>Starting baseline range</dt><dd>'+range(advice.baseline)+'</dd></div>'+
    '<div><dt>Repeat baseline range</dt><dd>'+range(advice.repeat)+'</dd></div>'+
    (advice.otherMaximum===null?"":'<div><dt>Other tested candidate maximum</dt><dd>'+number(advice.otherMaximum)+' tok/s</dd></div>')+
    '</dl><p class="quiet">'+number(workload.promptTokens)+' prompt tokens · '+number(workload.generateTokens)+
    ' requested output tokens · '+number(workload.repeats)+' samples per case. Observed end-to-end request rates only; '+
    (workload.generateTokens===1?'one-token requests do not establish sustained throughput. ':'')+
    'no statistical confidence, future speed, RAM/VRAM fit, or hardware qualification is implied. Review is available only for the current exact setup.</p>'+
    '<div id="tuning-advisory-action"></div></div>';
}


// Two distinct native archive rows, not live run IDs. This is deliberately
// stricter than historical inspection; a valid old report can lack the
// explicit settings or complete evidence needed to pair observations.
const historyMismatchLabels=Object.freeze({
  invalidReceipt:"The two distinct saved receipts could not be verified.",
  cleanup:"Worker cleanup was not confirmed for both receipts.",
  incomplete:"Both reports must contain complete, comparable samples for every recorded case.",
  retiredProfile:"One report withdrew its previous session profile at recording.",
  unknownProfile:"One or more profiles have missing/default or unsupported recorded settings; exact explicit CPU threads and GPU layers are required.",
  model:"Model receipt identity or exact recorded file bytes differ.",
  runtime:"Runtime archive fingerprint differs.",
  hardware:"Recorded visible hardware-scope fingerprint differs.",
  environment:"Recorded GPU launch-environment fingerprint differs.",
  captions:"Recorded model, runtime or device descriptions differ.",
  context:"Recorded requested/previous/declared context or actual worker-reported slot differs.",
  workload:"Recorded pattern, prompt/output counts or repeat count differ.",
  roster:"Recorded baseline and ordered test-case profiles or parameter choices differ."
});
function explicitArchivedProfile(profile) {
  return nativeProfileShape(profile,"llamaCpp")&&profile.settings.length===2&&
    profile.settings.some(row=>row.parameter==="cpuThreads")&&profile.settings.some(row=>row.parameter==="gpuLayers");
}
function sameArchivedProfile(a,b) {
  return explicitArchivedProfile(a)&&explicitArchivedProfile(b)&&
    a.settings.every((row,index)=>row.parameter===b.settings[index].parameter&&row.value===b.settings[index].value);
}
function archivedTargetShape(target) {
  if(!usableTarget(target)||target.backend!=="llamaCpp"||target.id.length!==71||
     !/^native-[a-f0-9]{64}$/.test(target.id)||!exactNativeKeys(target.fingerprint,fingerprints)||
     !fingerprints.every(k=>target.fingerprint[k].length===64&&digest(target.fingerprint[k]))||
     ![target.model,target.runtime,target.device].every(v=>v.trim()===v&&!/[\p{Cc}]/u.test(v))||
     ![target.observedSlotContextTokens,target.modelTrainingContextTokens].every(v=>v===null||validContext(v,1))||
     !nativeProfileShape(target.baseline,"llamaCpp")||target.parameters.length>1)return false;
  if(!target.parameters.length)return true;
  const [option]=target.parameters,threads=target.baseline.settings.find(row=>row.parameter==="cpuThreads")?.value;
  return exactNativeKeys(option,["parameter","values"])&&option.parameter==="cpuThreads"&&
    option.values.length>=2&&option.values.length<=4&&new Set(option.values).size===option.values.length&&
    option.values.includes(threads)&&option.values.every(v=>nativeParameterValue("llamaCpp","cpuThreads",v)&&v<=threads);
}
function archivedProfileRoster(report) {
  if(!explicitArchivedProfile(report.target.baseline)||!report.cases.every(entry=>explicitArchivedProfile(entry.profile)))return false;
  const baseline=report.target.baseline,option=report.target.parameters[0],threads=baseline.settings.find(row=>row.parameter==="cpuThreads").value;
  return report.cases.every(entry=>{
    if(entry.kind!=="candidate")return sameArchivedProfile(entry.profile,baseline);
    const chosen=entry.profile.settings.find(row=>row.parameter==="cpuThreads").value;
    return option?.values.includes(chosen)&&chosen<threads&&sameArchivedProfile(entry.profile,
      {settings:baseline.settings.map(row=>row.parameter==="cpuThreads"?{...row,value:chosen}:row)});
  });
}
function observedDistribution(values) {
  if(!values.length)return null;
  const sorted=[...values].sort((a,b)=>a-b),middle=Math.floor(sorted.length/2);
  return {count:sorted.length,min:sorted[0],max:sorted.at(-1),median:
    sorted.length%2?sorted[middle]:(sorted[middle-1]+sorted[middle])/2};
}
function archivedObservation(entry) {
  // The admitted report already corroborates each summary against raw
  // samples. Recompute request rate directly from actual output / elapsed
  // time and retain independently observed optional counts, never fill zero.
  return {output:observedDistribution(entry.samples.map(s=>s.generatedTokens*1000/s.elapsedMs)),
    firstToken:observedDistribution(entry.samples.map(s=>s.firstTokenMs).filter(v=>v!==null)),
    firstText:observedDistribution(entry.samples.map(s=>s.firstOutputMs).filter(v=>v!==null)),
    workerPeakRssBytes:peakRss(entry)?entry.workerPeakRssBytes:null};
}
function archivePairRow(row) {
  const runId=row?.report?.id;
  if(typeof row?.archiveId!=="string"||row.archiveId.length!==63||typeof runId!=="string"||
     runId.length>27||runId.trim()!==runId||!/^tuning-[1-9][0-9]*$/.test(runId)||
     BigInt(runId.slice(7))>18446744073709551615n)return false;
  return decodeHistoryPage({reports:[row],before:null,excludedReceipts:0,storedRecords:1,capacity:128},validHistoricalReport)!==null;
}
export function compareSavedBenchmarks(a,b) {
  try{
    if(!archivePairRow(a)||!archivePairRow(b)||a.archiveId===b.archiveId)
      return {state:"unavailable",reasons:["invalidReceipt"],receipts:[]};
    const receipts=[a,b],reports=receipts.map(row=>row.report),[ra,rb]=reports,[ta,tb]=reports.map(r=>r.target);
    if(!reports.every(r=>archivedTargetShape(r.target)&&r.cases.every(entry=>nativeProfileShape(entry.profile,"llamaCpp"))))
      return {state:"unavailable",reasons:["invalidReceipt"],receipts:[]};
    const issues=[];
    const flag=(condition,reason)=>{if(condition)issues.push(reason);};
    flag(receipts.some(row=>row.cleanupConfirmed!==true),"cleanup");
    flag(reports.some(r=>r.cancelled||!r.cases.every(entry=>completeCase(entry,r.workload)&&
      entry.effectiveContextTokens===r.cases[0].effectiveContextTokens)),"incomplete");
    flag(reports.some(r=>r.invalidatedProfile),"retiredProfile");
    const explicit=reports.every(archivedProfileRoster);
    flag(!explicit,"unknownProfile");
    flag(ta.fingerprint.modelReceiptSha256!==tb.fingerprint.modelReceiptSha256||ta.modelFileBytes!==tb.modelFileBytes,"model");
    flag(ta.fingerprint.runtimeSha256!==tb.fingerprint.runtimeSha256,"runtime");
    flag(ta.fingerprint.hardwareSha256!==tb.fingerprint.hardwareSha256,"hardware");
    flag(ta.fingerprint.environmentSha256!==tb.fingerprint.environmentSha256,"environment");
    flag(["model","runtime","device"].some(key=>ta[key]!==tb[key]),"captions");
    flag(!sameContext(ta,tb)||ra.cases[0].effectiveContextTokens!==rb.cases[0].effectiveContextTokens,"context");
    flag(!workloadMatches(ra.workload,rb.workload),"workload");
    flag(explicit&&(!sameArchivedProfile(ta.baseline,tb.baseline)||ta.parameters.length!==tb.parameters.length||
      ta.parameters.some((option,index)=>{const other=tb.parameters[index];return option.parameter!==other.parameter||
        option.values.length!==other.values.length||option.values.some((v,i)=>v!==other.values[i]);})||
      ra.cases.length!==rb.cases.length||ra.cases.some((entry,index)=>entry.kind!==rb.cases[index].kind||
        !sameArchivedProfile(entry.profile,rb.cases[index].profile))),"roster");
    if(issues.length)return {state:"unavailable",reasons:issues,receipts};
    const pairs=ra.cases.map((entry,index)=>({kind:entry.kind,profile:entry.profile,
      observed:[archivedObservation(entry),archivedObservation(rb.cases[index])]}));
    const drift=[0,1].map(i=>{
      if(pairs.length===1)return null;
      const first=pairs[0].observed[i].output,last=pairs.at(-1).observed[i].output;
      return first.min>last.max||last.min>first.max;
    });
    return {state:"recordedMatch",receipts,pairs,drift,workload:ra.workload,
      effectiveContextTokens:ra.cases[0].effectiveContextTokens,sameGeneration:ta.id===tb.id};
  }catch{return {state:"unavailable",reasons:["invalidReceipt"],receipts:[]};}
}
function archivedCompareProvenance(row,slot) {
  const t=row.report.target;
  const tokens=value=>value===null?"Not recorded":number(value)+" tokens";
  const context=(label,value)=>'<div><dt>'+label+'</dt><dd>'+tokens(value)+'</dd></div>';
  return '<div class="tuning-history-provenance"><h4>Receipt '+slot+' · '+esc(new Date(row.recordedMs).toLocaleString())+'</h4>'+
    '<p>'+esc(t.model)+' · '+esc(t.runtime)+'</p><p>'+esc(t.device)+' · '+
    (row.cleanupConfirmed?"Cleanup confirmed at recording":"Cleanup not confirmed at recording")+'</p>'+
    '<details><summary>Recorded identity for '+slot+'</summary><dl class="tuning-metrics">'+
    '<div><dt>Archive ID</dt><dd><code>'+esc(row.archiveId)+'</code></dd></div>'+
    '<div><dt>Stopped-service generation</dt><dd><code>'+esc(t.id)+'</code></dd></div>'+
    '<div><dt>Model file bytes</dt><dd>'+number(t.modelFileBytes)+' bytes</dd></div>'+
    context("Recorded requested launch context",t.maxContextTokens)+
    context("Recorded prior worker slot",t.observedSlotContextTokens)+
    context("Recorded GGUF training context",t.modelTrainingContextTokens)+
    fingerprints.map(key=>'<div><dt>'+fingerprintLabels[key]+'</dt><dd><code>'+esc(t.fingerprint[key])+'</code></dd></div>').join("")+
    '</dl></details></div>';
}
export function renderSavedBenchmarkComparison(a,b) {
  const result=compareSavedBenchmarks(a,b);
  const title='<h3 tabindex="-1">Saved benchmark comparison</h3>';
  const provenance=result.receipts.length?'<div class="tuning-history-pair">'+result.receipts.map((row,index)=>
    archivedCompareProvenance(row,index===0?"A":"B")).join("")+'</div>':"";
  if(result.state!=="recordedMatch")return title+provenance+
    '<p class="quiet"><strong>These saved receipts cannot be paired as matching recorded observations.</strong> Their original details remain separately inspectable.</p>'+
    '<ul>'+result.reasons.map(reason=>'<li>'+esc(historyMismatchLabels[reason])+'</li>').join("")+'</ul>';
  const format=(distribution,unit)=>distribution?
    valueOf(distribution.median,unit)+' median <small>'+valueOf(distribution.min,unit)+' to '+valueOf(distribution.max,unit)+
      ' · '+distribution.count+' observed samples</small>':"Not observed";
  const measure=(label,value)=>'<div><dt>'+label+'</dt><dd>'+value+'</dd></div>';
  const columns=pairs=>pairs.map(({kind,profile,observed})=>
    '<article class="tuning-history-paired-case"><h4>'+esc(cases[kind])+' · '+esc(settings(profile))+'</h4>'+
    '<div class="tuning-history-pair">'+observed.map((reading,index)=>
      '<div><h5>Receipt '+(index===0?"A":"B")+'</h5><dl>'+
      measure("End-to-end request output",format(reading.output,"tok/s"))+
      measure("Time to first observed token",format(reading.firstToken,"ms"))+
      measure("Time to first streamed text",format(reading.firstText,"ms"))+
      measure("Worker peak RSS",reading.workerPeakRssBytes===null?"Not measured":
        valueOf(reading.workerPeakRssBytes,"MiB")+' <small>'+number(reading.workerPeakRssBytes)+' bytes; may include shared pages</small>')+
      measure("Attributed VRAM","Not measured")+'</dl></div>').join("")+'</div></article>').join("");
  const w=result.workload;
  return title+provenance+'<p><strong>Matching recorded conditions only; separate historical observations.</strong></p>'+
    '<p>'+esc(w.pattern)+' · '+number(w.promptTokens)+' prompt tokens · '+number(w.generateTokens)+' output tokens · '+
    number(w.repeats)+' repeats per case · '+number(result.effectiveContextTokens)+' worker-reported context tokens per slot.</p>'+
    '<p class="quiet">'+(result.sameGeneration?"Same recorded stopped-service generation.":"Different stopped-service generations.")+
    ' The model/runtime and recorded scope fingerprints match, not independently measured physical hardware. Fixed input digests, benchmark code revision, boot/thermal state and current scope were not established by these receipts.</p>'+
    (result.drift[0]===null?'<p class="quiet">Baseline-only receipts; no repeat baseline to assess drift.</p>':
      result.drift.some(Boolean)?'<p class="quiet"><strong>Baseline drift:</strong> '+result.drift.map((v,i)=>v?"Receipt "+(i===0?"A":"B"):"").filter(Boolean).join(" and ")+
      ' starting and repeat baseline ranges do not overlap. Do not infer a performance change.</p>':
      '<p class="quiet">Each receipt’s starting and repeat baseline ranges overlap; that does not establish statistical repeatability.</p>')+
    columns(result.pairs)+'<p class="quiet">'+(w.generateTokens===1?"One-token requests do not measure sustained throughput. ":"")+
    'Displayed rates are rounded; equal displayed values are not evidence of equivalence. Worker RSS is a historical process peak, not allocated system RAM or VRAM. No controlled speedup, statistical confidence, rank, recommendation, current model fit or hardware qualification follows. No settings will change.</p>';
}

export function renderHistoricalReport(row,ordinal) {
  const receipt=row.report;
  const readings=caseEvidence(receipt).map(reading=>row.cleanupConfirmed?reading:
    {...reading,complete:false,rate:null,warning:"Worker cleanup was not confirmed. Do not compare these cases."});
  return '<h3 tabindex="-1">Historical benchmark details</h3><p>'+esc(receipt.target.model)+" · "+esc(receipt.target.runtime)+" · "+esc(receipt.target.device)+'</p>'+
    '<p class="quiet">Read-only saved observation. No profile can be applied from history. '+(row.cleanupConfirmed?"Worker cleanup was confirmed at recording.":"Worker cleanup was not confirmed at recording.")+
      (receipt.invalidatedProfile?" At that time this run withdrew its previous session profile.":"")+'</p>'+
    '<p>'+esc(receipt.workload.pattern)+' · '+number(receipt.workload.promptTokens)+' prompt tokens · '+number(receipt.workload.generateTokens)+
      ' requested output tokens · '+number(receipt.workload.repeats)+' measured repeats'+(receipt.cancelled?' · Canceled':'')+'</p>'+
    contextFacts(receipt.target,"result")+tradeoffs(readings,"history-tradeoffs-title-"+row.archiveId,
      "Measured tradeoffs for saved benchmark receipt "+ordinal)+
    '<details><summary>Recorded fingerprints</summary><dl class="tuning-metrics">'+fingerprints.map(key=>
      '<div><dt>'+fingerprintLabels[key]+'</dt><dd><code>'+esc(receipt.target.fingerprint[key])+'</code></dd></div>').join("")+'</dl>'+
    '<p class="quiet">The model receipt digest identifies the exact manifest; it is not a model weight-file hash. These are past facts, not a new hardware or fit check.</p></details>'+
    readings.map(reading=>{const entry=reading.entry;return '<article class="tuning-case"><h4>'+esc(cases[entry.kind])+' · '+esc(statuses[entry.status])+
      '</h4><p>'+esc(settings(entry.profile))+'</p><p>'+entry.samples.length+' of '+receipt.workload.repeats+' measured samples.'+
      (entry.effectiveContextTokens===null?'':' Worker reported '+number(entry.effectiveContextTokens)+' context tokens per slot.')+
      (entry.reason?' '+esc(reasons[entry.reason]):'')+'</p>'+
      metricMarkup(entry)+evidenceSamples(entry)+'</article>';}).join("");
}

export function renderModelHistoricalReport(row) {
  const report=row.report,target=report.target,readings=caseEvidence(report);
  const fact=(label,value)=>'<div><dt>'+esc(label)+'</dt><dd>'+esc(value)+'</dd></div>';
  return '<h3 tabindex="-1">Past measurements for these files</h3><p>'+esc(new Date(row.recordedMs).toLocaleString())+' · '+esc(target.device)+'</p>'+
    '<p class="quiet">Worker cleanup was confirmed. This receipt records an earlier workload on the displayed hardware scope and runtime; neither has been matched to the current setup. Historical worker RSS is not an estimate of current RAM or VRAM, and must not be added to the illustrative CPU budget above.'+
    (report.invalidatedProfile?' At recording, this run withdrew its previous session profile.':'')+'</p>'+
    '<dl class="model-facts">'+fact("Recorded runtime",target.runtime)+
      fact("Measured workload",report.workload.pattern+" · "+number(report.workload.promptTokens)+" prompt tokens · "+number(report.workload.generateTokens)+
        " generated tokens · "+number(report.workload.repeats)+" repeats per case")+
      fact("Requested launch context",number(target.maxContextTokens)+" tokens (historical setting)")+
      fact("Declared model training context",target.modelTrainingContextTokens==null?"Not available":number(target.modelTrainingContextTokens)+" tokens (not tested capacity)")+
      '</dl><p class="quiet">Each case shows its measured output range and worker-reported slot. No quality ranking, inferred GPU fit, current capacity or recommended launch setting follows from this receipt.</p>'+
    readings.map(reading=>{
      const {entry,rate,warning}=reading;
      return '<article><h4>'+esc(cases[entry.kind]??"Case")+'</h4><dl class="model-facts">'+
        fact("Recorded settings",settings(entry.profile))+
        fact("Worker-reported context per slot",number(entry.effectiveContextTokens)+" tokens")+
        fact("Median end-to-end output",rate?valueOf(rate.median,"tok/s"):"Not available")+
        fact("Observed output range",rate?valueOf(rate.min,"tok/s")+" to "+valueOf(rate.max,"tok/s")+" · "+rate.count+" samples":"Not available")+
        fact("Worker peak RSS",peakRss(entry)?valueOf(entry.workerPeakRssBytes,"MiB")+" (through the last request; may include shared pages)":"Not measured")+
        fact("Attributed VRAM","Not measured")+'</dl>'+
        (warning?'<p class="quiet">'+esc(warning)+'</p>':"")+
        comparison(reading,readings[0])+'</article>';
    }).join("")+
    '<details><summary>Recorded fingerprints</summary><dl class="model-facts">'+fingerprints.map(key=>
      '<div><dt>'+fingerprintLabels[key]+'</dt><dd><code>'+esc(target.fingerprint[key])+'</code></dd></div>').join("")+
    '</dl><p class="quiet">Model receipt digest identifies the verified manifest, not an individual weight-file digest.</p></details>';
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
    +'<details class="surface tuning-panel" id="tuning-history"><summary>Benchmark history</summary></details>'
    +'<details class="surface tuning-panel" id="tuning-evaluation"><summary>Model evaluation and local leaderboard</summary></details></section>';
}

export function createInferenceTuning({invoke,channel,announce=()=>{},view,changed=()=>{},reviewOptimizationSetup}) {
  // A null draft follows the selected target's quick preset. The first
  // workload edit keeps the whole draft until the user explicitly resets it.
  let mount=null,inventory=[],evaluationOnly=null,profiles=[],selected="",draft=null,mode="baseline",param="",values=new Set();
  let loaded=false,pending=null,run=null,report=null,review=null,unavailable=null,errorMessage="",contextCorrection=false,context={};
  // Undefined means we have no current authority receipt; null means
  // native explicitly has no eligible report. An ID binds one report only.
  let latestProfileRunId;
  // Never transfer advice authority across visits, pending inventory reads or
  // departed runs. The evidence itself can still be inspected.
  let advisoryAuthority=null,advisoryEpoch=0;
  // A failed/malformed mutation reply does not establish whether the native
  // profile changed. No cached profile state or latest run may resolve it.
  let profileInventoryUnconfirmed=false;
  const target=()=>inventory.find(entry=>entry.id===selected);
  const busy=()=>pending!==null||run!==null;
  const evaluationContext=()=>({target:target()??evaluationOnly,evaluationOnly:evaluationOnly!==null,
    blocked:context.blocked||busy()||review!==null});
  const evaluation=createModelEvaluation({invoke,channel,announce,changed:()=>{sync();changed();}});
  const history=createTuningHistory({invoke,validateReport:validHistoricalReport,renderReport:renderHistoricalReport,
    renderComparison:renderSavedBenchmarkComparison});
  const activity=()=>run||evaluation.activity()?"benchmark":pending?.kind==="apply"?"profile":null;
  const refresh=()=>action("refresh","Refresh eligible models");
  const get = name=>mount?.root.querySelector("#tuning-"+name);
  const sameVisit=visit=>visit!==null&&mount===visit&&visit.hash===location.hash;
  const equalTarget=(current,expected)=>current?.id===expected.id&&same(current?.fingerprint,expected.fingerprint);
  const matchesReportTarget=(current,expected)=>equalTarget(current,expected)&&current.backend===expected.backend&&
    current.modelFileBytes===expected.modelFileBytes&&sameContext(current,expected);
  const matchesAdvisoryTarget=(current,expected)=>matchesReportTarget(current,expected)&&
    current.model===expected.model&&current.runtime===expected.runtime&&current.device===expected.device&&
    sameProfile(current.baseline,expected.baseline)&&current.parameters.length===expected.parameters.length&&
    current.parameters.every((option,index)=>option.parameter===expected.parameters[index]?.parameter&&
      option.values.length===expected.parameters[index].values.length&&
      option.values.every((value,i)=>value===expected.parameters[index].values[i]));
  const sameTarget=expected=>matchesReportTarget(target(),expected);
  const profileMatches=(entry,current)=>entry?.targetId===current.id&&same(entry.fingerprint,current.fingerprint);
  const appliedProfile=current=>profiles.find(entry=>profileMatches(entry,current));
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
  function reconcileWorkload(checkCorrection=true){
    const fields=mount.workloadFields;
    const prompt=fields?.prompt.valueAsNumber,output=fields?.output.valueAsNumber;
    const total=inRange(prompt,limit.promptTokens)&&inRange(output,limit.generateTokens)?prompt+output:null;
    if(fields){
      const summary=total===null?"Enter valid prompt and output lengths to see their total."
        :"Entered workload: "+number(total)+" tokens (prompt + requested output).";
      if(fields.summary.textContent!==summary)fields.summary.textContent=summary;
    }
    if(!checkCorrection||!contextCorrection)return;
    // Incomplete input still belongs to the ordinary field validation.
    const current=target();
    if(!current||total===null)error(null,true);
    else if(total>workloadBudget(current))error(contextCorrectionMessage(current),true);
    else error(null);
  }
  function write(name,value){
    const box=get(name);if(box&&box.textContent!==value)box.textContent=value;
  }
  const status=message=>write("status",message);
  function presentProfile(target,message,active){
    if(!sameVisit(mount)||!sameTarget(target))return false;
    mount.profileResult={target,active};
    write("profile-result",message);
    return true;
  }
  function reconcileProfileResult(knownProfiles){
    const shown=mount.profileResult;
    if(!shown)return;
    if(!sameTarget(shown.target)){
      mount.profileResult=null;
      write("profile-result",document.activeElement===get("profile-result")
        ?"The verified benchmark setup changed. Review the current target before changing a profile.":"");
    } else if(knownProfiles&&shown.active!==undefined&&
        !sameProfile(appliedProfile(shown.target)?.active??null,shown.active)){
      mount.profileResult=null;
      write("profile-result","The earlier confirmation no longer describes the current session profile. Review the current setup.");
    }
  }
  function acceptProfileInvalidation(current){
    // A positive native receipt is scoped to this exact reviewed generation.
    if(!inventory.some(entry=>matchesReportTarget(entry,current)))return;
    profiles=profiles.filter(entry=>!profileMatches(entry,current));
    if(presentProfile(current,"The runtime withdrew the previous session profile. Review a new comparable benchmark before applying one."))
      syncProfile();
  }
  const disabled=(node,value)=>{if(node && node.disabled!==value)node.disabled=value;};
  function supported() {return target()?.parameters.find(entry=>entry.parameter===param);}
  function canReviewOptimizationSetup(){
    return Boolean(reviewOptimizationSetup&&sameVisit(mount)&&mount.optimization?.hint&&
      !mount.optimization.retired&&supportsOptimizationHandoff(context)&&!context.blocked&&loaded&&!target()&&
      (unavailable===null||["readyBaselineRequired","explicitContextRequired","noVerifiedTarget",
        "effectiveContextUnverified","effectiveContextChanged"].includes(unavailable)));
  }
  function updateForm(knownProfiles=false) {
    const node=get("form-slot");
    if (!node) return;
    reconcileProfileResult(knownProfiles);
    const current=target();
    const place=document.activeElement;
    const focusKey=node.contains(place)?place.id:null;
    const optimization=mount.optimization;
    const optimizationChoice=optimization?'<p class="quiet">Requested exact model: <strong>'+esc(optimization.hint?.repo??"Unavailable choice")+
      '</strong>'+(optimization.hint?' · Revision '+esc(optimization.hint.revision.slice(0,12))+' · Manifest '+esc(optimization.hint.handle.slice(5,17))+
        ' · '+number(optimization.hint.modelFileBytes)+' bytes':"")+'. Only its current verified stopped setup is eligible.</p>':"";
    const otherSetup=optimization?action("optimization-other","Choose another eligible setup"):"";
    if(!current) {
      mount.workloadFields=null;mount.noWorkload=false;
      node.innerHTML='<section class="surface tuning-panel"><h2>'+(optimization?
        !loaded&&!optimization.retired?"Checking the requested model":"No eligible benchmark for the requested model":"No eligible local benchmark")+'</h2>'
        +optimizationChoice+'<p>'+esc(optimization?.retired?"This model choice is no longer current on this target. Return to Model Library and choose it again.":
          loaded?(reasons[unavailable]??reasons.noVerifiedTarget):"Looking for a verified local runtime and model…")+'</p>'
        +(optimization?'<p class="quiet">No other model was selected. '+(canReviewOptimizationSetup()?
          'Review these exact files in Services. Choose an explicit context size and CPU threads, confirm your launch, wait for Ready, then Stop. The stopped-model receipt can return here for a fresh eligibility check.':
          'Return to Model Library to recheck the exact files before choosing a service setup.')+'</p>':"")
        +'<p class="quiet">An installed runtime alone is not enough. Tuning never attaches to a running chat service or downloads model files.</p>'
        +'<div class="actions">'+(canReviewOptimizationSetup()?action("optimization-setup","Review this model in Services","primary"):"")+
        (optimization?.retired?"":refresh())+otherSetup+
        (optimization?'<a href="#models">Return to Model Library</a>':"")+'</div></section>';
      sync();
      if(optimization&&!node.contains(place)&&focusKey!==null&&
         (document.activeElement===document.body||document.activeElement===place)&&sameVisit(mount)){
        const next=node.querySelector('[data-tuning-action="refresh"]:enabled,[data-tuning-action="optimization-other"]:enabled');
        (next??mount.root.querySelector("#page-title"))?.focus({preventScroll:true});
      }
      return;
    }
    const quick=quickWorkload(workloadBudget(current)),workload=draft??quick??emptyWorkload;
    const declaration=supported();
    const listed=s=>current.baseline.settings.find(entry=>entry.parameter===s)?.value;
    const available=declaration?.values.filter(value=>value!==listed(param))??[];
    const optimizationAlternatives=optimization?cpuOptimizationAlternatives(current):null;
    node.innerHTML='<section class="surface tuning-panel"><h2>Workload</h2>'+optimizationChoice+'<div class="tuning-fields">'
      +'<label for="tuning-target">Verified model<select id="tuning-target">'+inventory.map(model=>option(model.id,model.model+" · "+backendName[model.backend],selected)).join("")+'</select></label>'
      +'<label for="tuning-pattern">Synthetic prompt family<select id="tuning-pattern">'+Object.entries({prose:"Prose",code:"Code",table:"Table"}).map(([key,label])=>option(key,label,workload.pattern)).join("")+'</select></label>'
      +Object.entries(limit).map(([key,[min,max]])=>'<label for="tuning-'+key+'">'+({promptTokens:"Prompt length (tokens)",generateTokens:"Generated length (tokens)",repeats:"Measured repeats"})[key]
        +'<input required type="number" id="tuning-'+key+'" min="'+min+'" max="'+max+'" value="'+esc(workload[key])+'"></label>').join("")
      +'<label for="tuning-mode">Test type<select id="tuning-mode">'+option("baseline","Baseline only",mode)
      +(current.parameters.length?option("sweep","Compare eligible settings",mode):"")+'</select></label></div>'
      +'<p class="quiet">'+esc(current.runtime)+" · "+esc(current.device)+'</p>'
      +'<p class="quiet" id="tuning-workload-total"></p>'+contextFacts(current,"form")
      +'<p class="quiet" id="tuning-quick-workload">'+(quick
        ?(quick===standardWorkload?"Quick baseline: ":"Compact quick baseline: ")
          +quick.promptTokens+' prompt tokens, '+quick.generateTokens+(quick.generateTokens===1?' output token':' output tokens')
          +' and '+quick.repeats+' measured repeats. Reset uses these values; manual edits stay when you switch or refresh models.'
          +(quick.generateTokens===1?' One output token cannot show sustained throughput.':'')
        :'The minimum workload is '+minimumWorkload+' tokens for prompt and output. Choose another verified model or review a new setup in Inference services. Your edits are kept.')+'</p>'
      +(mode==="sweep"?'<div class="tuning-sweep"><label for="tuning-parameter">Settings to vary<select id="tuning-parameter">'
        +current.parameters.map(entry=>option(entry.parameter,parameters[entry.parameter],param)).join("")
        +'</select></label><fieldset><legend>Choose up to three eligible alternatives</legend>'
        +available.map(value=>'<label><input type="checkbox" data-tuning-value="'+value+'"'+(values.has(value)?' checked':'')+'> '+value+'</label>').join("")
        +'</fieldset></div>':current.parameters.length?"":'<p class="quiet">This setup has no supported settings to compare. A baseline run is still available.</p>')
      +'<p class="quiet">One isolated worker at a time. One warmup per case. Tests stop admitting work after seven minutes, followed by bounded cleanup.</p>'
      +(optimization?'<p class="quiet">'+(optimizationAlternatives
        ?"Review a comparison of the current CPU-thread baseline with the reported lower alternatives ("+optimizationAlternatives.join(", ")+"). Uses the displayed workload; results may be inconclusive. No settings are applied automatically."
        :"This stopped setup has no eligible lower CPU-thread comparison. You can review a baseline or review a different explicit CPU-thread setting in Services.")+'</p>':"")
      +'<div class="actions">'+(optimizationAlternatives?action("optimize-review","Review CPU optimization comparison","primary"):"")
        +action("preview","Review benchmark",optimizationAlternatives?"secondary":"primary")+action("defaults","Reset to quick baseline")+refresh()+otherSetup+'</div>'
      +'<h3>Session profile</h3><p id="tuning-profile-settings"></p><p class="quiet">A confirmed profile is for the next matching app-owned launch from this stopped setup. Different launch settings do not use it; a new stopped setup or an app restart invalidates it. It cannot change a running service.</p>'
      +'<div id="tuning-profile-action"></div></section>';
    mount.workloadFields={summary:get("workload-total"),prompt:get("promptTokens"),output:get("generateTokens")};
    mount.noWorkload=quick===null;
    reconcileWorkload(false);
    syncProfile();
    if(focusKey) get(focusKey.slice("tuning-".length))?.focus({preventScroll:true});
    sync();
  }
  function syncProfile() {
    const current=target(), slot=get("profile-action");
    if(!current||!slot)return;
    const profile=appliedProfile(current);
    write("profile-settings",profileInventoryUnconfirmed?
      "Session profile is unconfirmed. Refresh eligible models to check the actual state.":settings(profile?.active));
    // A confirmed change only revises these profile facts. Neither the
    // Workload form nor the existing benchmark report has changed.
    if(!profileInventoryUnconfirmed&&profile?.canRevert===true){
      if(!slot.firstElementChild)slot.innerHTML=action("revert","Review profile revert");
    } else if(slot.firstElementChild)slot.replaceChildren();
  }
  function invalidateAdvisoryAuthority() {
    advisoryAuthority=null;
    advisoryEpoch++;
  }
  function acceptAdvisoryAuthority(visit,scope,epoch) {
    if(epoch===advisoryEpoch&&sameVisit(visit)&&scope===context.targetLabel&&!context.blocked&&
       !profileInventoryUnconfirmed&&report&&latestProfileRunId===report.id&&matchesAdvisoryTarget(target(),report.target))
      advisoryAuthority={receipt:report,visit,scope,epoch};
  }
  function canReviewAdvisory(visit,rendered) {
    return !!(rendered?.advice.state==="observedFaster"&&sameVisit(visit)&&!context.blocked&&!profileInventoryUnconfirmed&&
      advisoryAuthority?.receipt===rendered.receipt&&advisoryAuthority.visit===visit&&advisoryAuthority.epoch===advisoryEpoch&&
      advisoryAuthority.scope===context.targetLabel&&report===rendered.receipt&&
      latestProfileRunId===report.id&&matchesAdvisoryTarget(target(),report.target)&&
      !sameProfile(appliedProfile(target())?.active??null,rendered.receipt.cases[rendered.advice.caseIndex].profile));
  }
  function syncAdvisoryAction(visit,rendered) {
    const slot=rendered?.adviceSlot;
    if(!slot)return;
    const existing=slot.querySelector("button"),eligible=canReviewAdvisory(visit,rendered);
    if(eligible&&!existing){
      slot.innerHTML=action("apply","Review recommended measured profile","primary",rendered.advice.caseIndex);
      slot.firstElementChild.setAttribute("data-tuning-recommendation","true");
    }else if(!eligible&&existing){
      const focused=existing===document.activeElement&&document.hasFocus();
      existing.remove();
      if(focused&&sameVisit(visit)&&document.activeElement===document.body){
        const title=get("results-title");title?.focus({preventScroll:true});revealFocus(title);
      }
    }
  }
  function sync(){
    if(!mount)return;
    const primary=get("form-slot"),localLock=busy()||review!==null||evaluation.locksTuning();
    const checking=pending?.kind==="preview"||pending?.kind==="inventory"?pending.origin:null;
    // Keep the exact action keyboard-reachable while its read is pending.
    // The existing pending guard still rejects all duplicate activations.
    const {noWorkload}=mount;
    primary.querySelectorAll("input,select,button").forEach(node=>{
      const name=node.dataset.tuningAction;
      disabled(node,node!==checking&&(localLock||Boolean(context.blocked&&name!=="refresh")
        ||noWorkload&&(name==="preview"||name==="optimize-review"||name==="defaults")));
    });
    const results=get("results");
    syncAdvisoryAction(mount,mount.renderedReport);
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
      +(kind==="run"?contextFacts(plan.target,"review")+renderMemoryReview(memory):"")
      +(kind==="run"?'<p class="quiet">Finish any install or update you already opened in a terminal before starting. Desktop cannot see when an external terminal finishes.</p>':"")
      +'<div class="actions">'+action("dismiss","Cancel review")+action("confirm",kind==="run"?"Start reviewed benchmark":kind==="revert"?"Revert for future launch":"Apply for future launch","primary")+'</div>';
    // Move directly from an owned trigger, before locking it for review.
    if(moveFocus)revealHeading(node.querySelector("#tuning-review-title"));
    status(moveFocus?"":"Review ready. Continue to the review below.");
    sync();
  }
  function mountReport(node,receipt){
    const readings=caseEvidence(receipt),advice=decodeLiveAdvisory(receipt);
    const {promptTokens,generateTokens}=receipt.workload;
    node.innerHTML='<h2 tabindex="-1" id="tuning-results-title">'+(receipt.cancelled?"Canceled benchmark":"Benchmark results")
      +'</h2><p>'+esc(receipt.target.model)+" · "+esc(receipt.target.runtime)+" · "+esc(receipt.target.device)+'</p>'
      +'<p class="quiet">Requested workload: '+promptTokens+' prompt tokens and '+generateTokens
        +(generateTokens===1?' output token. One-token results cannot show sustained throughput.':' output tokens. Rates describe requests of these lengths only.')
        +(generateTokens>1&&promptTokens+generateTokens<standardContext?' Short requests do not establish sustained throughput.':'')+'</p>'
      +contextFacts(receipt.target,"result")+liveAdvisoryMarkup(advice,receipt.workload)+tradeoffs(readings)
      +'<details><summary>Exact model, runtime, hardware and environment fingerprints</summary><dl class="tuning-fingerprint">'
      +fingerprints.map(key=>'<div><dt>'+fingerprintLabels[key]+'</dt><dd><code>'+esc(receipt.target.fingerprint[key])+'</code></dd></div>').join("")+'</dl>'
      +'<p class="quiet">The model receipt identifies the source revision and file manifest. The runtime checks each model file separately; this digest is not a weight-file hash.</p></details>'
      +'<p class="quiet">Median and observed range, not a guarantee. Rates based on backend timings are shown only when present. Request timings exclude model load and warmup. Worker peak RAM includes both.</p>'
      +'<p class="quiet">'+esc(historyStorageMessage(receipt.historyStorage))+'</p>'
      +'<p class="quiet" id="tuning-report-eligibility" hidden></p>'
      +readings.map((reading,index)=>{const {entry,complete}=reading;return '<article class="tuning-case"'
        +(entry.kind==="candidate"&&complete?' data-tuning-profile-candidate="'+index+'"':"")+'><h3>'+esc(cases[entry.kind]??"Case")+' · '+esc(statuses[entry.status]??"Not verified")
        +'</h3><p>'+esc(settings(entry.profile))+'</p><p class="quiet">'+entry.samples.length+' of '+receipt.workload.repeats+' measured samples.'
        +(entry.effectiveContextTokens!==null?' Worker reported '+number(entry.effectiveContextTokens)
          +' context tokens per slot for requests already verified in this case.':'')
        +(entry.reason?" "+esc(entry.status==="skipped"&&contextFailures.has(entry.reason)
          ?"Not run after the context check stopped the benchmark."
          :reasons[entry.reason]??"The worker did not return a verified result."):"")
        +(!complete&&entry.status==="completed"?" Not comparable at the requested token lengths or baseline.":"")+'</p>'
        +(entry.kind==="baseline"?"":comparison(reading,readings[0]))+metricMarkup(entry)+evidenceSamples(entry)
        +'</article>';}).join("");
    return {receipt,advice,adviceSlot:node.querySelector("#tuning-advisory-action"),
      note:node.querySelector("#tuning-report-eligibility"),candidates:[...node.querySelectorAll("[data-tuning-profile-candidate]")],canApply:false};
  }
  function syncReportEligibility(visit,rendered) {
    const {receipt,note,candidates}=rendered,current=target();
    const targetMatches=matchesReportTarget(current,receipt.target);
    const canApply=!profileInventoryUnconfirmed&&targetMatches&&latestProfileRunId===receipt.id;
    const message=profileInventoryUnconfirmed?"Current profile state is unconfirmed. Refresh eligible models before reviewing a profile.":
      !current?"No verified model and runtime is available to recheck this report. Profiles cannot be applied.":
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
    if(busy()||review||!sameVisit(mount)||mount.optimization?.retired)return;
    invalidateAdvisoryAuthority();
    const reading=pending={kind:"inventory",view:mount,origin,scope:context.targetLabel,advisoryEpoch};
    const currentRead=()=>pending===reading&&sameVisit(reading.view);
    let accepted=false,knownProfiles=false;
    origin?.setAttribute("aria-disabled","true");
    sync();status("Checking eligible models…");
    // Do not withdraw a still-true alert for the currently displayed form.
    const current=target();
    if(!contextCorrection||!current||errorMessage!==contextCorrectionMessage(current))error(null,contextCorrection);
    try {
      const response=await invoke("inference_tuning_inventory");
      if(!currentRead())return;
      // Even A→B→A is a different scope generation. Do not publish an
      // old read that happens to have the same final label.
      if(reading.advisoryEpoch!==advisoryEpoch||reading.scope!==context.targetLabel){
        latestProfileRunId=undefined;
        error("The benchmark setup changed while checking eligible models. Refresh the current setup.");
        return;
      }
      if(!Array.isArray(response?.targets)||response.targets.length>32||!response.targets.every(usableTarget))
        throw new Error("The local runtime did not return verified benchmark targets.");
      if(response.evaluationOnlyTarget!=null&&reading.scope!==context.targetLabel)
        throw new Error("The evaluation setup changed while checking eligible models. Refresh the current setup.");
      const optimization=mount.optimization;
      if(optimization){
        const matching=response.unavailable===null&&response.evaluationOnlyTarget==null
          ?resolveOptimizationTarget(optimization.hint,response.targets):null;
        inventory=matching?[matching]:[];selected=matching?.id??"";
        evaluationOnly=null;unavailable=response.unavailable;
      }else{
        evaluationOnly=evaluationTargetFrom(response);
        inventory=response.targets;unavailable=response.unavailable;
      }
      const receipts=Array.isArray(response.profiles)?response.profiles.slice(0,32):[];
      profiles=receipts.filter(entry=>validInventoryProfileReceipt(entry,inventory));
      knownProfiles=response.unavailable===null&&Array.isArray(response.profiles)&&profiles.length===response.profiles.length;
      if(!target()) selected=inventory[0]?.id??"";
      const latest=response.latestProfileRunId;
      latestProfileRunId=response.unavailable===null&&(!optimization||target())&&(latest===null||id(latest))?latest:undefined;
      setParameter();accepted=true;
      // A complete current profile inventory is necessary to resolve an
      // uncertain Apply/Revert; missing or malformed profile data is not
      // proof that the unmodified template is active.
      const confirmedProfiles=knownProfiles&&new Set(profiles.map(entry=>entry.targetId)).size===profiles.length&&
        profiles.every(entry=>inventory.some(current=>profileMatches(entry,current)));
      if(confirmedProfiles){
        const wasUnconfirmed=profileInventoryUnconfirmed;
        profileInventoryUnconfirmed=false;
        if(wasUnconfirmed&&target())
          presentProfile(target(),"Refreshed the current session profile.",appliedProfile(target())?.active??null);
        acceptAdvisoryAuthority(reading.view,reading.scope,reading.advisoryEpoch);
      }else if(profileInventoryUnconfirmed){
        latestProfileRunId=undefined;
      }
    } catch(cause){if(currentRead()){
      inventory=[];evaluationOnly=null;profiles=[];latestProfileRunId=undefined;unavailable="invalidEvidence";error(text(cause),contextCorrection);
    }}
    finally {
      const deliver=currentRead();
      if(pending===reading)pending=null;
      if(deliver){
        const owned=origin!==null&&document.activeElement===origin&&document.hasFocus();
        loaded=true;status("");
        updateForm(knownProfiles);
        if(accepted&&contextCorrection)reconcileWorkload();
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
    const current=target();
    if(result.promptTokens+result.generateTokens>workloadBudget(current)) {
      error(contextCorrectionMessage(current),true);return null;
    }
    return result;
  }
  async function preview(kind,button){
    if(busy()||review||context.blocked||!target()||!sameVisit(mount)||
       kind!=="run"&&profileInventoryUnconfirmed)return;
    let request;const current=target();
    const optimizationAtActivation=mount.optimization??null,optimizationEpoch=advisoryEpoch;
    const quickOptimization=button.dataset.tuningAction==="optimize-review";
    if(optimizationAtActivation&&(optimizationAtActivation.retired||
       resolveOptimizationTarget(optimizationAtActivation.hint,inventory)!==current))return;
    const recommended=button.dataset.tuningRecommendation==="true";
    const adviceAtActivation=recommended?advisoryAuthority:null;
    if(kind==="run"){
      const measured=readWorkload();if(!measured)return;
      if(quickOptimization){
        const alternatives=cpuOptimizationAlternatives(current);
        if(!optimizationAtActivation||!alternatives)return;
        request={targetId:selected,workload:measured,search:{kind:"sweep",parameter:"cpuThreads",alternatives}};
      }else{
        if(mode==="sweep"&&!(values.size>=1&&values.size<=3)){error("Choose one to three reported alternatives.");return;}
        request={targetId:selected,workload:measured,search:mode==="sweep"
          ?{kind:"sweep",parameter:param,alternatives:[...values]}:{kind:"baseline"}};
      }
    } else if(kind==="revert")request={kind:"revert",targetId:selected};
    else {
      const index=Number(button.dataset.index),entry=report?.cases[index];
      if(recommended&&(!canReviewAdvisory(mount,mount.renderedReport)||index!==mount.renderedReport.advice.caseIndex))return;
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
      if(optimizationAtActivation&&(mount.optimization!==optimizationAtActivation||optimizationAtActivation.retired||
          optimizationEpoch!==advisoryEpoch||context.blocked||!sameTarget(current)))
        throw new Error("The requested model setup changed during review. Refresh eligible models.");
      if(!id(plan?.id)||!usableTarget(plan?.target)||!same(plan.target.fingerprint,current.fingerprint)||plan.target.id!==current.id||
        (kind==="run"&&(!Array.isArray(plan.cases)||!(plan.cases.length>=1&&plan.cases.length<=5)||!workloadMatches(plan.workload,request.workload)))) {
        throw new Error("The benchmark preview was not for this verified model and runtime.");
      }
      if(!sameContext(plan.target,current))
        throw new Error("The benchmark context changed before review. Refresh eligible models and review the current setup.");
      if(quickOptimization&&(!matchesAdvisoryTarget(current,plan.target)||
          !exactOptimizationCases(plan,current,request.search.alternatives)))
        throw new Error("The CPU comparison did not match the requested verified profiles. Refresh and review again.");
      if(recommended&&(adviceAtActivation!==advisoryAuthority||!canReviewAdvisory(mount,mount.renderedReport)||
          plan.action!=="apply"||!matchesAdvisoryTarget(target(),plan.target)||
          !sameProfile(plan.after,adviceAtActivation.receipt.cases[request.caseIndex].profile)))
        throw new Error("The recommended measured profile is no longer verified for this review. Refresh the current setup.");
      const memory=kind==="run"?memoryFacts(plan.memory,current.modelFileBytes):null;
      if(kind==="run"&&(!memory||plan.target.modelFileBytes!==current.modelFileBytes))
        throw new Error("The benchmark review did not contain valid memory readings for this model receipt.");
      review={plan,kind,memory,memoryAcknowledged:false,origin:button,adviceAtActivation,
        optimizationAtActivation,optimizationEpoch};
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
    const {plan,kind,memory,memoryAcknowledged,adviceAtActivation,optimizationAtActivation,optimizationEpoch}=review;
    if(optimizationAtActivation&&(mount.optimization!==optimizationAtActivation||optimizationAtActivation.retired||
        optimizationEpoch!==advisoryEpoch||resolveOptimizationTarget(optimizationAtActivation.hint,inventory)!==target())){
      dismiss();error("The requested model setup is no longer current. Refresh eligible models.");return;
    }
    if(adviceAtActivation&&(adviceAtActivation!==advisoryAuthority||!canReviewAdvisory(mount,mount.renderedReport))){
      dismiss();error("The recommended measured profile is no longer current. Refresh eligible models.");return;
    }
    if(!matchesReportTarget(target(),plan.target)||memory?.requiresAcknowledgement&&!memoryAcknowledged||
       kind!=="run"&&profileInventoryUnconfirmed)return;
    const transfer=ownsReviewFocus();
    review=null;error(null);
    if(kind==="run"){
      // Native retires its previous candidate on admission, before it can
      // return a new report. A failed Invoke cannot tell us which happened.
      latestProfileRunId=undefined;invalidateAdvisoryAuthority();
      const active=run={id:plan.id,progress:null,cancelling:false,visit:mount,scope:context.targetLabel,advisoryEpoch};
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
          !sameContext(response.target,plan.target)||typeof response.cancelled!=="boolean"||
          response.invalidatedProfile!==undefined&&typeof response.invalidatedProfile!=="boolean"||
          !Array.isArray(response.cases)||response.cases.length!==plan.cases.length||!workloadMatches(response.workload,plan.workload)||
          !response.cases.every((entry,index)=>entry&&entry.kind===plan.cases[index]?.kind&&Object.hasOwn(statuses,entry.status)&&
            sameProfile(entry.profile,plan.cases[index].profile)&&typeof entry.comparable==="boolean"&&
            Array.isArray(entry.samples)&&entry.samples.length<=5&&entry.samples.every(sample=>Number.isSafeInteger(sample?.promptTokens)&&
              Number.isSafeInteger(sample?.generatedTokens)&&sample.promptTokens>=0&&sample.generatedTokens>=0))||
          !capacityReceiptConsistent(response)) {
          throw new Error("No benchmark report could be verified for this plan.");
        }
        report=response;
        if(response.invalidatedProfile===true)acceptProfileInvalidation(response.target);
        latestProfileRunId=!response.cancelled&&response.cases.some(entry=>isProfileCandidate(entry,response.workload))?response.id:null;
        acceptAdvisoryAuthority(active.visit,active.scope,active.advisoryEpoch);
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
      const previousAuthority=advisoryAuthority;
      invalidateAdvisoryAuthority();
      const applying=pending={kind:"apply",target:plan.target,message,visit:mount,scope:context.targetLabel,advisoryEpoch};
      presentProfile(applying.target,message);
      const destination=transfer?get("profile-result"):null;
      destination?.focus({preventScroll:true});
      showReview();revealFocus(destination);changed();
      let outcome,active,confirmed=false;
      try {
        const applied=await invoke("inference_tuning_profile_apply",{planId:plan.id,confirmed:true});
        if(applied?.targetId!==plan.target.id||!same(applied.fingerprint,plan.target.fingerprint))
          throw new Error("The runtime did not confirm a profile change on this fingerprint.");
        if(applied.canRevert!==(kind==="apply")||!sameProfile(applied.active,plan.after))
          throw new Error("The runtime did not confirm the reviewed profile settings.");
        profiles=profiles.filter(entry=>entry?.targetId!==applied.targetId);
        if(applied.active)profiles.push(applied);
        active=applied.active;confirmed=true;
        outcome=kind==="revert"?"Reverted the session profile.":"Applied the profile for the next matching app-owned launch.";
      } catch(cause){
        // The native mutation may have completed before its reply was lost
        // or malformed. Retire both caches rather than claim it did not apply.
        invalidateAdvisoryAuthority();
        latestProfileRunId=undefined;profiles=[];profileInventoryUnconfirmed=true;
        outcome="Could not confirm the profile change. It may already have changed; refresh eligible models before another profile review. "+text(cause);
      }
      finally {
        pending=null;
        if(confirmed&&previousAuthority?.receipt===report&&previousAuthority.visit===applying.visit&&
           previousAuthority.scope===applying.scope)
          acceptAdvisoryAuthority(applying.visit,applying.scope,applying.advisoryEpoch);
        if(presentProfile(applying.target,outcome,active))syncProfile();
        else announce(outcome);
        if(sameVisit(mount)){
          if(profileInventoryUnconfirmed){syncProfile();showReport();}
          else sync();
        }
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
    else if(name==="optimization-setup"&&canReviewOptimizationSetup()){
      reviewOptimizationSetup(mount.optimization.hint);
    }
    else if(name==="optimization-other"&&mount.optimization&&!context.blocked){
      const focused=document.activeElement===button;
      mount.optimization=null;clearOptimizationInventory();invalidateAdvisoryAuthority();
      updateForm();showReport();
      const refreshButton=get("form-slot")?.querySelector('[data-tuning-action="refresh"]');
      if(focused&&sameVisit(mount)&&(document.activeElement===document.body||document.activeElement===button))
        refreshButton?.focus({preventScroll:true});
      void load(focused?refreshButton:null);
    }
    else if(name==="optimize-review")void preview("run",button);
    else if(name==="defaults"&&target()){
      draft=null;error(null);setParameter();updateForm();
      get("form-slot")?.querySelector('[data-tuning-action="defaults"]')?.focus();
    }
    else if(name==="preview")void preview("run",button);
    else if(name==="apply"||name==="revert")void preview(name,button);
  }
  function editWorkload(key,value) {
    const current=target();if(!current)return;
    draft??={...(quickWorkload(workloadBudget(current))??emptyWorkload)};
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
      if(key==="promptTokens"||key==="generateTokens")reconcileWorkload();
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
  function clearOptimizationInventory(){
    inventory=[];selected="";evaluationOnly=null;profiles=[];latestProfileRunId=undefined;loaded=false;unavailable=null;
  }
  function update(next={}) {
    const wasBlocked=context.blocked===true;
    const changedScope=context.targetLabel!==next.targetLabel;
    const optimization=mount?.optimization;
    const retireOptimization=Boolean(optimization&&!optimization.retired&&
      (!supportsOptimizationHandoff(next)||next.targetLabel!==optimization.targetLabel));
    const invalidateOptimization=Boolean(optimization&&(retireOptimization||
      next.blocked&&!wasBlocked&&!run&&pending?.kind!=="apply"));
    context=next;
    if(changedScope||next.blocked&&!wasBlocked||retireOptimization)invalidateAdvisoryAuthority();
    if(!sameVisit(mount))return;
    if(invalidateOptimization){
      if(retireOptimization)optimization.retired=true;
      if(review)dismiss();
      clearOptimizationInventory();updateForm();showReport();
    }
    if(changedScope){
      history.update(next.targetLabel);
      evaluationOnly=null;
      get("target-scope").textContent=next.targetLabel??"";
    }
    if(review&&(next.blockedReason||review.adviceAtActivation&&review.adviceAtActivation!==advisoryAuthority)){dismiss();return;}
    sync();
    if(wasBlocked&&!next.blocked&&!busy()&&!review)void load();
  }
  return {
    activity,
    blocksHostActions:()=>activity()!==null,
    optimizationChoice:()=>mount?.optimization?{hint:mount.optimization.hint,retired:mount.optimization.retired}:null,
    update,
    mount(next={},rawOptimization=null){
      context=next;
      if(mount&&view.contains(mount.root))return;
      invalidateAdvisoryAuthority();
      let optimization=null;
      if(rawOptimization!==null&&rawOptimization!==undefined){
        const envelope=exactNativeKeys(rawOptimization,["hint","retired"])&&typeof rawOptimization.retired==="boolean";
        const hint=envelope?decodeOptimizationHint(rawOptimization.hint):null;
        optimization={hint,targetLabel:next.targetLabel,retired:!hint||rawOptimization.retired!==false||
          !supportsOptimizationHandoff(next)||Boolean(next.blocked)};
        clearOptimizationInventory();
      }
      const events=new AbortController();
      view.innerHTML=initial();
      const root=view.querySelector(".tuning");
      mount={root,events,hash:location.hash,optimization};
      evaluation.mount(get("evaluation"),evaluationContext());
      history.mount(get("history"),context.targetLabel);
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
      const previous=mount;
      mount.events.abort();mount=null;evaluationOnly=null;invalidateAdvisoryAuthority();
      if(previous.optimization)clearOptimizationInventory();
      evaluation.unmount();history.unmount();
      review=null;
      if(pending?.kind!=="apply")pending=null;
    },
  };
}
