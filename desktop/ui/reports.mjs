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
    items.push({label:item.label, installed:item.installed});
  }
  if (detected !== value.passed || value.all_passed !== (value.failed === 0)) return null;
  return {kind:"verify", items, detected, missing:value.failed};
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

// Interpret only complete, known output. Never infer installed state from a failed,
// truncated, prefixed, or newly formatted response. Raw logs remain available.
export function parseCheckReport(kind, output, expectedMode="full") {
  if (kind !== "scan" && kind !== "verify") return null;
  try {
    const value = JSON.parse(output);
    return kind === "verify" ? verifyReport(value,expectedMode) : scanReport(value);
  } catch { return null; }
}
