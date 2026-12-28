function validCounter(value) {
  return Number.isSafeInteger(value) && value >= 0;
}

function recordId(seen,id) {
  if (typeof id!=="string" || !id || id.trim()!==id || seen.has(id)) return false;
  seen.add(id);
  return true;
}

const classifications = ["safe", "guarded", "candidate", "experimental", "blocked"];

function verifyReport(value,expectedMode) {
  if (!["full","enhanced","build"].includes(expectedMode) || value?.mode !== expectedMode || !Array.isArray(value.items)
      || ![value.passed,value.failed,value.total].every(validCounter)
      || value.passed + value.failed !== value.total || value.items.length !== value.total) return null;
  let detected = 0;
  const items = [];
  const seen=new Set();
  for (const item of value.items) {
    if (!item || !recordId(seen,item.component_id) || typeof item.label !== "string" || !item.label.trim() || typeof item.installed !== "boolean") return null;
    if (item.installed) detected++;
    // This stable CLI id probes a historical Python import/checkout. The
    // aggregate counters stay as reported, but are not modern Core readiness.
    items.push(item.component_id==="ml-stack-core"
      ?{label:"Legacy Python wrapper",installed:item.installed,legacyWrapper:true}
      :{label:item.label,installed:item.installed});
  }
  if (detected !== value.passed || value.all_passed !== (value.failed === 0)) return null;
  return {kind:"verify", items, detected, missing:value.failed};
}

// Raw CLI totals still validate its exit code. Desktop describes the optional
// historical wrapper independently instead of reporting the whole stack missing.
export function componentSummary(report){
  if(report?.kind!=="verify"||!Array.isArray(report.items))return null;
  const legacy=report.items.find(item=>item.legacyWrapper===true);if(!legacy)return null;
  const others=report.items.filter(item=>item!==legacy),present=others.filter(item=>item.installed).length;
  const missing=others.length-present,wrapper="Optional legacy wrapper "+(legacy.installed?"detected":"not detected");
  return {title:missing?"Components not detected":legacy.installed?"Component check finished":"Optional wrapper not detected",
    checked:others.length,present,missing,summary:(others.length?present+" of "+others.length+" other checked items detected.":"No modern component was checked.")+" "+wrapper+".",
    wrapper};
}

function scanReport(value) {
  if (value?.summary?.status !== "scan_only" || value.summary.scan_only !== true || value.apply !== null) return null;
  const plan = value.plan;
  if (!Array.isArray(plan?.plan) || plan.summary?.total !== plan.plan.length) return null;
  const items = [];
  const counts = Object.fromEntries(classifications.map(label => [label,0]));
  const seen=new Set();
  for (const item of plan.plan) {
    if (!item || !recordId(seen,item.component_id) || !Object.hasOwn(counts,item.classification)
        || typeof item.current_version !== "string" || typeof item.proposed_version !== "string"
        || typeof item.rationale !== "string" || typeof item.visible !== "boolean") return null;
    counts[item.classification]++;
    if (item.visible) items.push({id:item.component_id, current:item.current_version, proposed:item.proposed_version,
      classification:item.classification, rationale:item.rationale});
  }
  if (!classifications.every(label => counts[label] === plan.summary[label])) return null;
  return {kind:"scan", total:plan.summary.total, items};
}

// These are the four *existing* single-workload host checks, not the
// isolated inference tuner or the CLI's aggregate "all" suite. The CLI's
// convert_result serializes a BenchmarkResult inside its outer BenchmarkOutput.
// Do not infer performance from command success, an aggregate, or error text.
const benchmarkNames=Object.freeze({
  "gpu-capability":"gpu-info","memory-bandwidth":"memory-bandwidth",
  "tensor-core":"tensor-core",gemm:"gemm"
});
const object=value=>value!==null&&typeof value==="object"&&!Array.isArray(value);
const boundedText=value=>typeof value==="string"&&value.length>0&&value.length<=160&&
  value.trim()===value&&!/[\u0000-\u001f\u007f-\u009f]/.test(value);
const rate=value=>typeof value==="number"&&Number.isFinite(value)&&value>0&&value<=Number.MAX_SAFE_INTEGER;
const rateSamples=(samples,count,peak)=>Array.isArray(samples)&&samples.length===count&&
  samples.every(rate)&&rate(peak)&&Math.max(...samples)===peak;
const exactErrors=(inner,outer)=>Array.isArray(inner)&&inner.length===outer.length&&
  inner.every((error,i)=>typeof error==="string"&&error===outer[i]);
// Only the failed/degraded branches carry these fields. The successful
// fixed arithmetic workloads do not carry probe markers at all.
const degradedMarkers=["mode","component","reason","available","gcn_arch"];
const probeMarkers=["gpu_runtime_stable","probe_available","probe_gcn_arch"];
const hasAny=(value,keys)=>keys.some(key=>Object.hasOwn(value,key));


function benchmarkMetrics(value, name) {
  const missing={state:value.success?"unavailable":"failed"};
  const result=value.results;
  if(!Object.hasOwn(benchmarkNames,name)||!object(result)||result.name!==benchmarkNames[name]||
      result.success!==value.success||result.execution_time_ms!==value.execution_time_ms||
      !exactErrors(result.errors,value.errors)||!object(result.metrics)) return missing;
  const m=result.metrics;
  if(!value.success) {
    // The current helper emits zero placeholders on failed runtime probes.
    // Never promote them to measurements. Only this exact marker identifies
    // an unavailable runtime; other failures keep their original CLI result.
    if(m.mode==="degraded"&&m.component===benchmarkNames[name]&&
        m.gpu_runtime_stable===false&&typeof m.reason==="string"&&m.reason.length>0&&
        value.errors.length>0) return {state:"runtimeUnavailable"};
    return missing;
  }
  if(hasAny(m,degradedMarkers)) return missing;
  if(name==="gpu-capability") {
    // _gpu_info may return success for properties even if its compute probe
    // failed. The CLI's boolean is a probe claim, not desktop verification.
    if(typeof m.gpu_runtime_stable!=="boolean"||typeof m.probe_available!=="boolean"||
        (m.probe_available?!boundedText(m.probe_gcn_arch):Object.hasOwn(m,"probe_gcn_arch"))||
        (m.gpu_runtime_stable&&(!m.probe_available||value.errors.length!==0))||
        (!m.gpu_runtime_stable&&value.errors.length===0)||
        !Array.isArray(m.gpus)||m.gpus.length>64) return missing;
    const seen=new Set(),local=new Set(),devices=[];
    for(const row of m.gpus) {
      if(!object(row)||!validCounter(row.index)||!validCounter(row.local_index)||
          seen.has(row.index)||local.has(row.local_index)||!boundedText(row.gpu_model)||
          !boundedText(row.gcn_arch)||!(row.vram_gb===0||rate(row.vram_gb))||!validCounter(row.compute_units))
        return missing;
      seen.add(row.index);local.add(row.local_index);
      devices.push({index:row.index,model:row.gpu_model,architecture:row.gcn_arch,
        memoryGB:row.vram_gb||null,computeUnits:row.compute_units||null});
    }
    return {state:"inventory",probeReported:m.gpu_runtime_stable,devices};
  }
  // A successful arithmetic test is not a physical tensor-core or bandwidth
  // characterization. Preserve only the exact fixed workload's valid rates.
  // The legacy host-to-device field reuses the read+write byte count; do not
  // display it or the derived ratio as a measured link bandwidth.
  if(value.errors.length||hasAny(m,probeMarkers)) return missing;
  if(name==="memory-bandwidth"&&rateSamples(m.hbm_samples_gbps,4,m.hbm_peak_gb_s))
    return {state:"measured",kind:"memory",peak:m.hbm_peak_gb_s,samples:[...m.hbm_samples_gbps]};
  if(name==="tensor-core"&&rateSamples(m.fp16_samples_tflops,3,m.fp16_tflops)&&
      rate(m.fp32_tflops)&&(m.bf16_tflops===0||rate(m.bf16_tflops))&&m.tf32_tflops===0)
    return {state:"measured",kind:"matmul",peak:m.fp16_tflops,samples:[...m.fp16_samples_tflops],
      bf16:m.bf16_tflops||null,fp32:m.fp32_tflops};
  if(name==="gemm"&&rateSamples(m.fp16_samples_gflops,3,m.fp16_peak_gflops))
    return {state:"measured",kind:"gemm",peak:m.fp16_peak_gflops,samples:[...m.fp16_samples_gflops]};
  return missing;
}

function benchmarkReport(value, expectedName) {
  if (typeof expectedName!=="string" || !expectedName || value?.name!==expectedName ||
      typeof value.success!=="boolean" || !Number.isSafeInteger(value.execution_time_ms) ||
      value.execution_time_ms<0 || !Array.isArray(value.errors) ||
      !value.errors.every(error=>typeof error==="string")) return null;
  return {kind:"benchmark",success:value.success,timeMs:value.execution_time_ms,errors:value.errors,
    metrics:benchmarkMetrics(value,expectedName)};
}

export function parseCheckReport(kind, output, expected="full") {
  if (typeof output!=="string" || (kind!=="scan" && kind!=="verify" && kind!=="benchmark")) return null;
  try {
    const value=JSON.parse(output);
    if (kind==="verify") return verifyReport(value,expected);
    if (kind==="scan") return scanReport(value);
    return benchmarkReport(value,expected);
  } catch { return null; }
}

function completedAs(outcome, code) {
  return outcome?.ok===(code===0) && outcome.exitCode===code &&
    !outcome.error && !outcome.cancelled && !outcome.outputTruncated;
}

export function isVerificationEvidence(outcome, report) {
  if (report?.kind!=="verify" || !validCounter(report.missing)) return false;
  return completedAs(outcome,report.missing>0?1:0);
}

// The CLI prints a valid verify/benchmark result on exit 1 for an expected
// missing component or unsuccessful benchmark, not on transport failure.
// A scan-only plan is accepted only on exit 0. Keep rejected output raw.
export function parseCheckResult(kind, outcome, expected="full") {
  const code=outcome?.exitCode;
  if (!(code===0 || (code===1 && (kind==="verify" || kind==="benchmark"))) || !completedAs(outcome,code)) return null;
  const report=parseCheckReport(kind,outcome.output,expected);
  if (kind==="verify") return isVerificationEvidence(outcome,report)?report:null;
  if (kind==="benchmark") return report?.success===(code===0)?report:null;
  return report;
}
// Local CLI-reported observation notebook wire. This is separate from
// verified inference-tuning history and never provides a replay or profile action.
const exactFields=(value,keys)=>object(value)&&Object.keys(value).length===keys.length&&keys.every(key=>Object.hasOwn(value,key));
const notebookId=id=>{
  if(typeof id!=="string"||id.length!==69||!/^cli-observation-\d{20}-[a-f0-9]{32}$/.test(id))return null;
  const encoded=id.slice("cli-observation-".length,"cli-observation-".length+20);
  const ms=Number(encoded);
  return validCounter(ms)&&ms<=8640000000000000&&String(ms).padStart(20,"0")===encoded?ms:null;
};
const unusableReasons=["outputTruncated","exitContract","malformedJson","outerContract"];
function notebookOutcome(record){
  const o=record.outcome;
  if(!object(o)||typeof o.status!=="string")return false;
  if(record.outputTruncated&&(o.status!=="unusable"||o.reason!=="outputTruncated"))return false;
  switch(o.status){
    case "unusable":return exactFields(o,["status","reason"])&&typeof o.reason==="string"&&unusableReasons.includes(o.reason);
    case "unavailable":case "failed":case "runtimeUnavailable":return exactFields(o,["status"]);
    case "inventory":{
      if(record.benchmark!=="gpu-capability"||!exactFields(o,["status","probeReported","devices"])||
          typeof o.probeReported!=="boolean"||!Array.isArray(o.devices)||o.devices.length>64)return false;
      const seen=new Set();
      return o.devices.every(device=>{
        if(!exactFields(device,["index","memoryGb","computeUnits"])||!validCounter(device.index)||seen.has(device.index)||
            !(device.memoryGb===null||rate(device.memoryGb))||
            !(device.computeUnits===null||validCounter(device.computeUnits)&&device.computeUnits>0))return false;
        seen.add(device.index);return true;
      });
    }
    case "memory":
      return record.benchmark==="memory-bandwidth"&&exactFields(o,["status","durationMs","peak","samples"])&&
        validCounter(o.durationMs)&&rateSamples(o.samples,4,o.peak);
    case "matmul":
      return record.benchmark==="tensor-core"&&exactFields(o,["status","durationMs","peak","samples","bf16","fp32"])&&
        validCounter(o.durationMs)&&rateSamples(o.samples,3,o.peak)&&(o.bf16===null||rate(o.bf16))&&rate(o.fp32);
    case "gemm":
      return record.benchmark==="gemm"&&exactFields(o,["status","durationMs","peak","samples"])&&
        validCounter(o.durationMs)&&rateSamples(o.samples,3,o.peak);
    default:return false;
  }
}
function notebookRecord(row){
  return exactFields(row,["version","archiveId","recordedMs","benchmark","sourceScope","transport","cliIdentity",
    "workerCleanup","outputTruncated","diagnosticsTruncated","outcome"])&&row.version===1&&
    notebookId(row.archiveId)!==null&&notebookId(row.archiveId)===row.recordedMs&&typeof row.benchmark==="string"&&
    Object.hasOwn(benchmarkNames,row.benchmark)&&row.sourceScope==="linux"&&row.transport==="bridgeCompleted"&&
    row.cliIdentity==="unverified"&&row.workerCleanup==="unconfirmed"&&typeof row.outputTruncated==="boolean"&&
    typeof row.diagnosticsTruncated==="boolean"&&notebookOutcome(row);
}

export function decodeNotebookPage(value,before=null){
  if(!(before===null||notebookId(before)!==null)||
      !exactFields(value,["records","before","storedRecords","excludedRecords","capacity"])||value.capacity!==128||
      !validCounter(value.storedRecords)||value.storedRecords>256||!validCounter(value.excludedRecords)||
      !Array.isArray(value.records)||value.records.length>8)return null;
  const count=value.records.length+value.excludedRecords;
  if(count>8||count>value.storedRecords||(before===null&&value.before===null&&count!==value.storedRecords))return null;
  const next=value.before;
  if(next!==null&&(notebookId(next)===null||count!==8||value.storedRecords<=count||(before!==null&&next>=before)))return null;
  let prior=before;
  for(const row of value.records){
    if(!notebookRecord(row)||(prior!==null&&row.archiveId>=prior)||(next!==null&&row.archiveId<next))return null;
    prior=row.archiveId;
  }
  return value;
}

export function notebookStorageMessage(state){
  if(typeof state!=="string")return "";
  switch(state){
    case "saved":return "Saved a local CLI-reported observation. CLI identity unverified • helper cleanup not confirmed.";
    case "full":return "The observation notebook is full (128 stored entries). This run was not saved; earlier entries were retained.";
    case "notSaved":return "This observation was not saved to the local notebook.";
    case "publicationUnconfirmed":return "Notebook publication could not be confirmed. Refresh the notebook to check; do not assume it was saved.";
    case "unsupportedTarget":return "Saved CLI-reported observations are unavailable on this target.";
    default:return "";
  }
}
