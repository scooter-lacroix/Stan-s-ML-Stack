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

function benchmarkReport(value, expectedName) {
  if (typeof expectedName!=="string" || !expectedName || value?.name!==expectedName ||
      typeof value.success!=="boolean" || !Number.isSafeInteger(value.execution_time_ms) ||
      value.execution_time_ms<0 || !Array.isArray(value.errors) ||
      !value.errors.every(error=>typeof error==="string")) return null;
  return {kind:"benchmark",success:value.success,timeMs:value.execution_time_ms,errors:value.errors};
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
