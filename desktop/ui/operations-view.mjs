import {esc} from "./text.mjs";
import {advancedInstallMarkup,mountAdvancedInstall,manualInstallHelp} from "./advanced-install.mjs";
import {targetsByScope,validatedPlan} from "./host-plan.mjs";
import {componentSummary,parseCheckResult,decodeNotebookPage,notebookStorageMessage} from "./reports.mjs";

const modes = Object.freeze({
  core: ["Core checks", "--full", "Inspect the core software detected by the CLI."],
  enhanced: ["Enhanced runtime checks", "--enhanced", "Include ROCm tools, Python imports and environment files."],
  build: ["Build readiness", "--build", "Identify missing build-critical components. This does not rebuild them."]
});
const benchmarks = Object.freeze({
  "gpu-capability": "GPU capability",
  "memory-bandwidth": "Memory bandwidth",
  "tensor-core": "Tensor operation throughput",
  gemm: "Matrix multiplication (GEMM)"
});
const actionTitles = Object.freeze({
  install:"Review installation", update:"Review selected updates",
  uninstall:"Review removal impact", reinstall:"Review reinstall impact"
});
const emptyContext = Object.freeze({scope:null,targetLabel:"",ready:false,terminal:false,blocked:false,catalog:[]});
const allowedScopes = new Set(Object.keys(targetsByScope));
const namedPattern = /^[a-z0-9][a-z0-9_-]{0,63}$/i;
const componentPattern = /^[a-zA-Z0-9][a-zA-Z0-9-]*$/;
const validName = name => typeof name === "string" && namedPattern.test(name) && !/\s/.test(name) && !/^global$/i.test(name);
const nameRule = "Use 1–64 letters (A–Z), digits, underscores or hyphens. Start with a letter or digit. The name global is reserved.";
const options = entries => entries.map(([id,label]) => '<option value="'+id+'">'+label+'</option>').join("");
const verifyOptions = options(Object.entries(modes).map(([id,[label]])=>[id,label]));
const benchmarkOptions = options(Object.entries(benchmarks));
const benchmarkWorkloads=Object.freeze(Object.entries(benchmarks));
const suiteMarkup=()=>`<details id="host-op-suite" class="host-op-disclosure"><summary>Guided system benchmark sequence</summary>
  <p>Run the four workloads available in Desktop, one at a time. Inspect each result before choosing another. The GPU workloads may require ROCm or Python tools and use GPU memory. Nothing runs automatically.</p>
  <p class="host-op-note">Latest settled attempts for this identified target are shown here until the app closes or the target changes. These are CLI-reported observations, not verified hardware limits or comparisons. Saved observations are separate.</p>
  <p id="host-op-suite-progress" class="host-op-note"></p><ol class="host-op-suite-list" role="list">${benchmarkWorkloads.map(([id,label])=>`<li data-suite-case="${id}"><div><strong>${label}</strong><p data-suite-result>Not attempted</p><p data-suite-notebook hidden></p></div><button type="button" class="button ghost" data-host-op="benchmark-suite" data-suite-run="${id}" aria-label="Run ${label}">Run</button></li>`).join("")}</ol></details>`;
const button = (id,label,kind="ghost") => '<button type="button" class="button '+kind+'" data-host-op="'+id+'">'+label+'</button>';
const nodeText = (node,text) => { if (node.textContent !== text) node.textContent = text; };
const disabled = (node,value) => { if (node.disabled !== value) node.disabled = value; };
const sayDisabled = (node,value) => {
  if (value) { if (node.getAttribute("aria-disabled")!=="true") node.setAttribute("aria-disabled","true"); }
  else if (node.hasAttribute("aria-disabled")) node.removeAttribute("aria-disabled");
};

function markup() {
  return `<div class="host-operations">
    <div id="host-op-live" class="host-op-outcome">
      <p id="host-op-receipt" class="host-op-note" hidden></p>
      <section id="host-op-result" aria-labelledby="host-op-result-title" hidden></section>
    </div>
    <section class="host-op-group" aria-labelledby="host-op-diagnostics">
      <header><p class="host-op-index" aria-hidden="true">01 / Runtime</p>
        <h2 id="host-op-diagnostics" tabindex="-1">Diagnostics</h2>
        <p>Inspect tools in <strong data-host-target></strong> before changing anything.</p>
      </header>
      <div class="host-op-list">
        <div class="host-op-row">
          <div><h3>Verify installed tools</h3><p id="host-op-verify-help"></p></div>
          <div class="host-op-control">
            <label for="host-op-mode">Check depth</label>
            <select id="host-op-mode" aria-describedby="host-op-verify-help">${verifyOptions}</select>
            ${button("verify","Run verification","primary")}
          </div>
        </div>
        <div class="host-op-row">
          <div><h3>Run a benchmark</h3><p>Runs one local workload. It may briefly use the GPU and require installed ROCm or Python tools.</p>
            <p id="host-op-notebook-run-note" hidden>On supported native Linux, a completed request can save a bounded local CLI-reported observation. No raw output is saved in the notebook.</p></div>
          <div class="host-op-control">
            <label for="host-op-benchmark">Benchmark</label>
            <select id="host-op-benchmark">${benchmarkOptions}</select>${button("benchmark","Run benchmark")}
          </div>
        </div>
        ${suiteMarkup()}
        <details id="host-op-notebook" class="host-op-disclosure"><summary>CLI-reported observations</summary>
          <p>Read-only records from earlier requests, not verified benchmarks or hardware comparisons.</p>
          <p id="host-op-notebook-unavailable">Saved observations are available only on supported native Linux (x86_64).</p>
          <div id="host-op-notebook-controls" hidden>
            <div class="host-op-buttons"><button type="button" class="button ghost" data-notebook-action="load">Load observations</button>
              <button type="button" class="button ghost" data-notebook-action="older" hidden>Older observations</button></div>
            <p id="host-op-notebook-status" class="host-op-note" role="status"></p>
            <div id="host-op-notebook-records"></div>
          </div>
        </details>
        <details class="host-op-disclosure"><summary>CLI commands for diagnostics</summary>
          <dl class="host-op-command-list"><dt>Verification</dt><dd><code id="host-op-verify-argv"></code></dd>
          <dt>Benchmark</dt><dd><code id="host-op-benchmark-argv"></code></dd></dl>
        </details>
      </div>
    </section>
    <section class="host-op-group" aria-labelledby="host-op-targets">
      <header><p class="host-op-index" aria-hidden="true">02 / Environment</p>
        <h2 id="host-op-targets">Installation target</h2>
        <p>A destination for the install plan, not a switch for checks or updates.</p>
      </header>
      <div class="host-op-list">
        <div class="host-op-row">
          <div><h3>Choose an environment</h3>
            <p id="host-op-target-path"></p><p>These are per-user Python environments. Some installer choices can also change host tools.</p>
            <p id="host-op-terminal-help" class="host-op-emphasis" hidden>Terminal handoff is unavailable. You can still review the plan and see the command.</p>
          </div>
          <div class="host-op-control">
            <label for="host-op-environment">Installer environment</label>
            <select id="host-op-environment"><option value="managedGlobal">Rusty-managed default</option><option value="named">Named environment</option></select>
            <div class="host-op-control" id="host-op-name-field" hidden>
              <label for="host-op-name">Environment name</label>
              <input id="host-op-name" type="text" maxlength="64" autocomplete="off" autocapitalize="off" spellcheck="false" aria-describedby="host-op-name-help" placeholder="e.g. vision-lab">
              <p id="host-op-name-help" class="host-op-emphasis">${nameRule}</p>
            </div>
          </div>
        </div>
        ${advancedInstallMarkup()}
        <p id="host-op-advanced-count" class="host-op-emphasis advanced-install-count" hidden></p>
        <div class="host-op-buttons"><button type="button" class="button ghost" data-host-op="install" aria-describedby="host-op-advanced-count">Review install plan</button></div>
      </div>
    </section>
    <section class="host-op-group" aria-labelledby="host-op-maintenance">
      <header><p class="host-op-index" aria-hidden="true">03 / Software</p>
        <h2 id="host-op-maintenance">Maintenance</h2>
        <p>Check available releases, review scoped updates, and inspect the impact of removal.</p>
      </header>
      <div class="host-op-list">
        <div class="host-op-row">
          <div><h3>Scan component updates</h3>
            <p>Compares the selected scope in the CLI’s detected environment. May contact release sources; does not apply changes.</p>
          </div>
          <div class="host-op-control">
            <label for="host-op-scan-scope">Scan scope</label>
            <select id="host-op-scan-scope" aria-describedby="host-op-selection-info"><option value="all">All components</option>
              <option value="selected">Selected components</option></select>${button("scan","Scan for updates")}
          </div>
        </div>
        <div class="host-op-row">
          <div><h3>Update selected components</h3>
            <p>Review the command here, then decide whether to proceed with the actual plan in your terminal.</p>
          </div>
          <div class="host-op-control">${button("update","Review selected updates")}</div>
        </div>
        <details class="host-op-disclosure" id="host-op-component-picker">
          <summary>Choose components <span id="host-op-selection-count">0 selected</span></summary>
          <fieldset class="host-op-components" id="host-op-component-fields"><legend class="announcer">Components for selected scans and updates</legend></fieldset>
          <p id="host-op-selection-info" class="host-op-emphasis"></p>
          <label class="host-op-checkbox"><input type="checkbox" id="host-op-experimental"> Include experimental entries in the scan only</label>
          <dl class="host-op-command-list"><dt>Scan command</dt><dd><code id="host-op-scan-argv"></code></dd></dl>
        </details>
        <div class="host-op-row">
          <div><h3>Check the CLI version</h3>
            <p>Contacts GitHub for release metadata. Does not download or replace the CLI.</p>
          </div>
          <div class="host-op-control">${button("upgrade","Check CLI release")}</div>
        </div>
        <details class="host-op-disclosure host-op-sensitive">
          <summary>Removal and reinstall impact <span>Manual only</span></summary>
          <p>Removal can change Python packages, shell settings and Rusty Stack’s local registry. Reinstall begins with removal; there is no automatic rollback. Desktop will only display a plan.</p>
          <div class="host-op-buttons">${button("uninstall","Review removal impact")}${button("reinstall","Review reinstall impact")}</div>
        </details>
      </div>
    </section>
    <dialog class="host-op-dialog" aria-labelledby="host-op-plan-title" aria-describedby="host-op-plan-intro">
      <div class="host-op-dialog-content">
        <p class="host-op-index">Operation review</p><h2 id="host-op-plan-title"></h2><p id="host-op-plan-intro" aria-live="polite"></p>
        <div id="host-op-plan-body"></div><p id="host-op-plan-error" class="host-op-emphasis" role="alert" hidden></p>
        <div class="host-op-buttons">
          <button type="button" class="button ghost" data-host-op="close-plan" autofocus>Cancel</button>
          ${button("launch","Open terminal","primary")}
        </div>
      </div>
    </dialog>
  </div>`;
}

function defaultsForChoices(value) {
  const target = value?.installTarget;
  const named = target?.kind==="named" && validName(target.name);
  return {
    mode:Object.hasOwn(modes,value?.verifyMode) ? value.verifyMode : "core",
    benchmark:Object.hasOwn(benchmarks,value?.benchmarkName) ? value.benchmarkName : "gpu-capability",
    target:named ? "named" : "managedGlobal", name:named ? target.name : "", scanScope:"all", includeExperimental:false,
    selected:new Set()
  };
}

function catalogEntries(catalog) {
  const entries = new Map();
  for (const entry of catalog) {
    if (typeof entry?.id !== "string" || !componentPattern.test(entry.id) || /\s/.test(entry.id) || entries.has(entry.id)) continue;
    entries.set(entry.id,typeof entry.exclusiveGroup==="string" ? entry.exclusiveGroup : "");
  }
  return entries;
}

function selectedComponents(entries,selected) {
  return [...entries.keys()].filter(id=>selected.has(id));
}

function conflictGroup(entries,components) {
  const seen = new Set();
  for (const id of components) {
    const group = entries.get(id);
    if (group && seen.has(group)) return group;
    if (group) seen.add(group);
  }
  return "";
}

function commandFor(request) {
  switch (request.kind) {
    case "verify": return "rusty-stack verify "+modes[request.mode][1]+" --json";
    case "benchmark": return "rusty-stack bench "+request.name+" --json";
    case "scanUpdates": return ["rusty-stack update --scan-only --json",...(request.includeExperimental ? ["--include-experimental"] : []),...(request.components??[])].join(" ");
    case "upgradeCheck": return "rusty-stack upgrade --dry-run";
  }
}
function labelFor(request) {
  switch (request.kind) {
    case "verify": return modes[request.mode][0];
    case "benchmark": return benchmarks[request.name];
    case "scanUpdates": return "Component update scan";
    case "upgradeCheck": return "CLI release check";
  }
}

function parseStructured(request,outcome) {
  if (request.kind==="verify") return parseCheckResult("verify",outcome,modes[request.mode][1].slice(2));
  if (request.kind==="scanUpdates") return parseCheckResult("scan",outcome);
  if (request.kind==="benchmark") return parseCheckResult("benchmark",outcome,request.name);
  return null;
}

// Keep the numeric text available independently of the decorative visual
// comparison. Every label and unit comes from the closed workload above.
function rateTable(caption,workloads,samples,peak,unit) {
  return '<table class="host-op-metric-table"><caption>'+esc(caption)+'</caption>'+
    '<thead><tr><th scope="col">Fixed workload</th><th scope="col">Reported rate ('+esc(unit)+')</th></tr></thead><tbody>'+
    samples.map((value,i)=>'<tr><th scope="row">'+esc(workloads[i])+'</th><td><span>'+esc(String(value))+
      '</span><meter aria-hidden="true" min="0" max="'+peak+'" value="'+value+'"></meter></td></tr>').join("")+
    '</tbody></table>';
}

export function benchmarkMetricsMarkup(metrics) {
  if(metrics?.state==="runtimeUnavailable")
    return '<p class="host-op-note">The CLI reported an unavailable compute runtime. No performance measurement is shown.</p>';
  if(metrics?.state==="failed")
    return '<p class="host-op-note">This benchmark did not complete. No performance measurement is shown.</p>';
  if(metrics?.state==="inventory") {
    return '<h3>Reported device inventory</h3>'+
      '<p class="host-op-note">'+(metrics.probeReported?
        'The CLI reported that its basic runtime probe passed. This is inventory, not a performance measurement or verification of supported hardware or model readiness.':
        'The CLI reported that its basic runtime probe did not establish readiness. No performance measurement is shown.')+'</p>'+
      (metrics.devices.length?'<ul class="host-op-results-list" aria-label="CLI-reported devices">'+
        metrics.devices.map(device=>'<li><div><strong>'+esc(device.model)+'</strong><p>Architecture: '+esc(device.architecture)+
          ' · Reported index '+esc(String(device.index))+'</p><p>Compute units: '+(device.computeUnits===null?"Not reported":esc(String(device.computeUnits)))+
          '</p></div><span>'+(device.memoryGB===null?"Memory not reported":esc(String(device.memoryGB))+" GB reported memory")+'</span></li>').join("")+'</ul>':
        '<p>No discrete devices were reported by this check.</p>');
  }
  if(metrics?.state!=="measured")
    return '<p class="host-op-note">No usable structured performance metrics were returned. The CLI output remains available below.</p>';
  const {kind,peak,samples}=metrics;
  const unit=kind==="memory"?"GB/s":kind==="matmul"?"TFLOPS":"GFLOPS";
  const title=kind==="memory"?"Device read + write rate":kind==="matmul"?"FP16 matrix multiplication rate":"FP16 GEMM rate";
  const workloads=kind==="memory"?["64 MiB","128 MiB","256 MiB","512 MiB"]:
    kind==="matmul"?["512 × 512","1024 × 1024","2048 × 2048"]:["1024 × 1024 × 1024","1536 × 1536 × 1536","2048 × 2048 × 2048"];
  const description=kind==="memory"?
    'Fixed in-place FP32 tensor additions. The reported byte rate counts both reads and writes; it is not physical memory or host-link bandwidth.':
    'Fixed FP16 matrix multiplications. Nominal floating-point operations divided by measured workload time; not a verified tensor-core or hardware peak.';
  return '<div class="host-op-benchmark-metrics"><h3>'+title+'</h3><p class="host-op-note">'+description+'</p>'+
    '<p><strong>Highest reported rate: '+esc(String(peak))+' '+unit+'</strong></p>'+
    rateTable(title+' by workload',workloads,samples,peak,unit)+
    (kind==="matmul"?'<dl class="host-op-command-list"><dt>BF16 highest reported rate</dt><dd>'+
      (metrics.bf16===null?"Not measured":esc(String(metrics.bf16))+" TFLOPS")+
      '</dd><dt>FP32 highest reported rate</dt><dd>'+esc(String(metrics.fp32))+
      ' TFLOPS</dd></dl><p class="host-op-note">TF32 is not measured by this workload.</p>':"")+'</div>';
}

// An attempt is not synonymous with a measurement. Reuse only validated
// structured metrics, never raw rates, failed probes or a zero fallback.
export function benchmarkAttemptSummary(result) {
  if(result?.error?.kind==="canceled")return "Attempt cancelled";
  if(result?.error?.kind==="timeout")return "Attempt timed out";
  const metrics=result?.structured?.kind==="benchmark"?result.structured.metrics:null;
  if(metrics?.state==="inventory")return "Inventory reported · runtime probe "+(metrics.probeReported?"reported ready":"not confirmed");
  if(metrics?.state==="measured") {
    const unit={memory:"GB/s",matmul:"TFLOPS",gemm:"GFLOPS"}[metrics.kind];
    if(unit)return "Highest CLI-reported rate: "+metrics.peak+" "+unit;
  }
  if(metrics?.state==="runtimeUnavailable")return "Compute runtime unavailable · no rate";
  if(metrics?.state==="failed")return "Attempt failed · no rate";
  return "No usable reading from latest attempt";
}

const notebookLabel="CLI identity unverified • helper cleanup not confirmed";
const notebookStatuses=Object.freeze({unusable:"Unusable terminal result",unavailable:"No usable readings",failed:"Benchmark failed",
  runtimeUnavailable:"CLI reported runtime unavailable",inventory:"Reported device inventory",
  memory:"Reported device read + write rate",matmul:"Reported matrix multiplication rate",gemm:"Reported GEMM rate"});
const notebookReasons=Object.freeze({outputTruncated:"Output capture was incomplete.",exitContract:"Unexpected command exit status.",
  malformedJson:"Unusable structured output.",outerContract:"Mismatched command result."});

function notebookDetails(outcome){
  if(outcome.status==="unusable")return '<p>'+notebookReasons[outcome.reason]+'</p>';
  if(outcome.status==="inventory")return '<p>'+(outcome.probeReported?"CLI reported that its basic runtime probe passed; this is not a readiness verdict.":
    "CLI reported that its basic runtime probe did not establish readiness.")+'</p>'+
    (outcome.devices.length?'<ul class="host-op-results-list">'+outcome.devices.map(d=>
      '<li><div><strong>Reported device index '+d.index+'</strong><p>Compute units: '+(d.computeUnits===null?"Not reported":d.computeUnits)+
      '</p></div><span>'+(d.memoryGb===null?"Memory not reported":d.memoryGb+" GB reported memory")+'</span></li>').join("")+'</ul>':
      '<p>No discrete devices were reported.</p>');
  if(!["memory","matmul","gemm"].includes(outcome.status))return '<p>No performance measurement was saved.</p>';
  const memory=outcome.status==="memory",matmul=outcome.status==="matmul";
  const unit=memory?"GB/s":matmul?"TFLOPS":"GFLOPS";
  const sizes=memory?["64 MiB","128 MiB","256 MiB","512 MiB"]:matmul?["512 × 512","1024 × 1024","2048 × 2048"]:
    ["1024 × 1024 × 1024","1536 × 1536 × 1536","2048 × 2048 × 2048"];
  return '<p>CLI-reported duration: '+outcome.durationMs+' ms.</p><p>Reported peak: '+outcome.peak+' '+unit+'</p>'+
    '<ul class="host-op-results-list">'+outcome.samples.map((rate,i)=>'<li><span>'+sizes[i]+'</span><span>'+rate+' '+unit+'</span></li>').join("")+'</ul>'+
    (memory?'<p>Fixed read + write workload rate, not measured physical or host-link bandwidth.</p>':
      '<p>Nominal workload operation rate, not verified tensor-core use or hardware peak.</p>')+
    (matmul?'<p>BF16 reported peak: '+(outcome.bf16===null?"Not measured":outcome.bf16+" TFLOPS")+
      ' · FP32 reported peak: '+outcome.fp32+' TFLOPS. TF32 was not measured.</p>':"");
}

export function notebookRowsMarkup(page){
  return '<p>'+page.storedRecords+' stored entries · capacity '+page.capacity+'.</p>'+
    (page.excludedRecords?'<p>'+page.excludedRecords+' unreadable or invalid '+(page.excludedRecords===1?"entry was":"entries were")+
      ' excluded on this page. Files were not removed.</p>':"")+
    (page.records.length?'<ol class="host-op-notebook-list">'+page.records.map(row=>{
      const date=new Date(row.recordedMs);
      return '<li><details><summary><strong>'+esc(benchmarks[row.benchmark])+'</strong> · <time datetime="'+esc(date.toISOString())+'">'+
        esc(date.toLocaleString())+'</time><br><span>'+notebookStatuses[row.outcome.status]+' · '+notebookLabel+'</span></summary>'+
        '<p class="host-op-note">'+notebookLabel+'</p>'+notebookDetails(row.outcome)+
        (row.diagnosticsTruncated?'<p>CLI diagnostics were partial.</p>':"")+'</details></li>';
    }).join("")+'</ol>':'<p>No usable saved observations on this page.</p>');
}

function resultsMarkup(data,canPrepare) {
  if (data?.kind==="verify") return `<p>${componentSummary(data)?.summary??(data.detected+" detected · "+data.missing+" not detected")}</p>
    <ul class="host-op-results-list" aria-label="Verified components">${data.items.map(item=>
      `<li><span>${esc(item.label)}</span><span>${item.installed?"Detected":"Not detected"}</span></li>`).join("")}</ul>`+(data.items.some(x=>x.legacyWrapper)
      ?'<p class="host-op-note">“ML Stack Core” here means the optional historical Python wrapper, not an installed ROCm or modern ML stack.</p>'+(canPrepare?'<a href="#core-setup">Prepare a Python workspace</a>':''):'');
  if (data?.kind==="scan") {
    const count = data.items.length===data.total ? `${data.total} planned entries` : `${data.items.length} visible of ${data.total} planned entries`;
    return `<p>${count}. No updates were applied.</p>`+(data.items.length
      ? `<ul class="host-op-results-list" aria-label="Visible update entries">${data.items.map(item=>
        `<li><div><strong>${esc(item.id)}</strong><p>${esc(item.current||"Not reported")} → ${esc(item.proposed||"Not reported")}</p>
          <p>${esc(item.rationale)}</p></div><span>${esc(item.classification)}</span></li>`).join("")}</ul>` : "");
  }
  if (data?.kind==="benchmark") return `<p>CLI-reported duration: ${data.timeMs} ms.</p>`
    +benchmarkMetricsMarkup(data.metrics)
    +(data.errors.length ? "<ul>"+data.errors.map(error=>"<li>"+esc(error)+"</li>").join("")+"</ul>" : "");
  return "";
}

const errorText = (error,fallback) => typeof error?.message==="string" && error.message ? error.message
  : typeof error==="string" && error ? error : fallback;
const titleForResult = result => result.error?.kind==="canceled" ? "Cancelled"
  : result.error?.kind==="timeout" ? "Timed out"
  : componentSummary(result.structured)?componentSummary(result.structured).title
  : result.structured?.kind==="verify" && result.structured.missing>0 ? "Components not detected"
  : result.structured?.kind==="benchmark" && !result.structured.success ? "Benchmark did not complete"
  : result.ok ? "Command finished" : "Check failed";
const rawText = (value,limit) => typeof value==="string" ? value.slice(0,limit) : "";
const outputLimit = 128*1024;

/**
 * Mount on the non-native Checks route only. The shell owns runtime/target
 * discovery and must consult blocksHostActions() before starting another host
 * or native operation. Unmounting a route never cancels an admitted check.
 */
export function createOperations({invoke,createReceipt,announce=()=>{},onActivityChange=()=>{},requestCancellation=()=>invoke("cancel_check"),ownsReceiptFocus=()=>true,beginObservation=()=>null,onObservation=()=>"observed",reviewHost=()=>{},receiptCurrent=()=>true,defaultsFor=()=>null}) {
  let context=emptyContext, preferred=defaultsForChoices(), choices=defaultsForChoices(), entries=new Map();
  let mount=null, job=null, result=null, review=null, launch=null, receiptNote=null, pendingCancellation=null;
  let notebookPage=null,notebookPending=null,notebookGeneration=0,notebookPublication=0,notebookMessage="",notebookStale=false;
  const suiteAttempts=new Map();
  let suiteEvidence=null,suiteGeneration=0;
  function clearSuite(){suiteAttempts.clear();suiteEvidence=null;++suiteGeneration;}
  function syncSuite(){
    if(!mount)return;
    const {nodes,suiteRows}=mount;
    const running=job?.request.kind==="benchmark"&&job.suiteGeneration===suiteGeneration?job.request.name:null;
    nodeText(nodes.suiteProgress,suiteAttempts.size+" of "+benchmarkWorkloads.length+" workloads with a settled attempt on the current target.");
    for(const [id,{status,notebook}] of suiteRows){
      const attempt=suiteAttempts.get(id);
      const text=running===id?"Attempt in progress":attempt?.summary??"Not attempted";
      nodeText(status,text);
      const note=attempt?.history?"Notebook: "+attempt.history:"";
      if(notebook.hidden!==!note)notebook.hidden=!note;
      nodeText(notebook,note);
    }
  }
  const busy=()=>Boolean(job||review||launch||pendingCancellation);
  const notebookSupported=()=>context.scope==="linux";
  function resetNotebook(){
    notebookGeneration++;
    notebookPage=null;notebookPending=null;notebookMessage="";notebookStale=false;
  }
  function markNotebookStale(){
    if(!notebookSupported())return;
    notebookPublication++;
    if(notebookPage)notebookStale=true;
  }
  function syncNotebook(){
    if(!mount)return;
    const {nodes}=mount;
    const available=notebookSupported();
    if(nodes.notebookRunNote.hidden===available)nodes.notebookRunNote.hidden=!available;
    if(nodes.notebookUnavailable.hidden!==available)nodes.notebookUnavailable.hidden=available;
    if(nodes.notebookControls.hidden===available)nodes.notebookControls.hidden=!available;
    const replaceRecords=mount.notebookPage!==notebookPage;
    const load=nodes.notebookControls.querySelector('[data-notebook-action="load"]');
    const older=nodes.notebookControls.querySelector('[data-notebook-action="older"]');
    if(available){
      nodeText(load,notebookPage?"Refresh latest observations":"Load observations");
      sayDisabled(load,Boolean(notebookPending||busy()||context.blocked));
      // Hand off before hiding/removing the currently focused notebook item.
      // A late refresh must not move focus from any other control or route.
      const focused=document.activeElement;
      if((replaceRecords&&nodes.notebookRecords.contains(focused)||
          !older.hidden&&!notebookPage?.before&&focused===older)&&
          ownsReceiptFocus()&&load.isConnected&&nodes.notebookControls.closest("details")?.open){
        load.focus({preventScroll:true});
      }
    }
    if(replaceRecords){
      mount.notebookPage=notebookPage;
      nodes.notebookRecords.innerHTML=available&&notebookPage?notebookRowsMarkup(notebookPage):"";
    }
    if(!available){
      nodeText(nodes.notebookStatus,"");
      return;
    }
    if(older.hidden===Boolean(notebookPage?.before))older.hidden=!notebookPage?.before;
    sayDisabled(older,Boolean(notebookPending||busy()||context.blocked||notebookStale));
    nodeText(nodes.notebookStatus,notebookMessage||(notebookStale?"A benchmark was requested since this page was read. Refresh for current saved entries.":""));
  }
  async function loadNotebook(before=null){
    if(!mount||!notebookSupported()||notebookPending||busy()||context.blocked)return;
    if(before!==null&&(!notebookPage||notebookPage.before!==before||notebookStale))return;
    const flight={owner:mount,generation:notebookGeneration,publication:notebookPublication};
    notebookPending=flight;notebookMessage="Loading local CLI-reported observations…";syncNotebook();
    try{
      const response=await invoke("host_benchmark_history",{request:{before}});
      if(notebookPending!==flight||mount!==flight.owner||notebookGeneration!==flight.generation||!notebookSupported())return;
      if(notebookPublication!==flight.publication){
        notebookMessage="A benchmark was requested during this read. Refresh for current saved entries.";
        if(notebookPage)notebookStale=true;
        return;
      }
      const page=decodeNotebookPage(response,before);
      if(!page)throw Error("Invalid observation notebook page.");
      notebookPage=page;notebookStale=false;notebookMessage="Observation notebook page loaded.";
    }catch{
      if(notebookPending===flight&&mount===flight.owner&&notebookGeneration===flight.generation&&notebookSupported())
        notebookMessage="The local observation notebook could not be read. Refresh to try again.";
    }finally{
      if(notebookPending===flight&&mount===flight.owner&&notebookGeneration===flight.generation&&notebookSupported()){
        notebookPending=null;syncNotebook();
      }
    }
  }
  const getTarget=()=>choices.target==="named" ? {kind:"named",name:choices.name} : {kind:"managedGlobal"};
  const terminalAllowed=()=>context.ready && context.terminal && !context.blocked;

  function refreshPreferences(reset=false) {
    const next=defaultsForChoices(defaultsFor(context.scope));
    if (reset) choices={...next,selected:new Set()};
    else {
      if (next.mode!==preferred.mode) choices.mode=next.mode;
      if (next.benchmark!==preferred.benchmark) choices.benchmark=next.benchmark;
      if (next.name!==preferred.name||next.target!==preferred.target) {
        choices.target=next.target;
        choices.name=next.name;
      }
    }
    preferred=next;
  }

  function scanRequest(components) {
    return {kind:"scanUpdates",...(components.length ? {components} : {}),...(choices.includeExperimental ? {includeExperimental:true} : {})};
  }

  function syncControls() {
    if (!mount) return;
    const {nodes,buttons}=mount;
    const components=selectedComponents(entries,choices.selected);
    const conflict=conflictGroup(entries,components);
    const selectionReady=components.length>0 && !conflict;
    const blocked=context.blocked || busy() || !allowedScopes.has(context.scope);
    const useNamed=choices.target==="named";
    const nameInvalid=useNamed && !validName(choices.name);
    mount.advanced.sync(blocked,context.ready);
    for (const el of mount.targets) nodeText(el,context.targetLabel || "the selected environment");
    if (nodes.mode.value!==choices.mode) nodes.mode.value=choices.mode;
    if (nodes.benchmark.value!==choices.benchmark) nodes.benchmark.value=choices.benchmark;
    if (nodes.environment.value!==choices.target) nodes.environment.value=choices.target;
    if (nodes.name.value!==choices.name) nodes.name.value=choices.name;
    if (nodes.scanScope.value!==choices.scanScope) nodes.scanScope.value=choices.scanScope;
    if (nodes.experimental.checked!==choices.includeExperimental) nodes.experimental.checked=choices.includeExperimental;
    for (const control of [nodes.mode,nodes.benchmark,nodes.environment,nodes.name,nodes.scanScope,nodes.componentFields,nodes.experimental]) disabled(control,blocked);
    nodes.nameField.hidden=!useNamed;
    nodes.name.setAttribute("aria-invalid",nameInvalid && choices.name!=="" ? "true" : "false");
    nodeText(nodes.verifyHelp,modes[choices.mode][2]);
    nodeText(nodes.verifyArgv,commandFor({kind:"verify",mode:choices.mode}));
    nodeText(nodes.benchmarkArgv,commandFor({kind:"benchmark",name:choices.benchmark}));
    nodeText(nodes.targetPath,useNamed ? (nameInvalid ? "Enter the name of the environment you want to use."
      : "~/.mlstack/envs/"+choices.name+"/ · The installer can create it or reuse it.") : "~/.mlstack/global/ · Rusty Stack’s managed default.");
    nodes.terminalHelp.hidden=context.terminal===true && context.ready===true;
    nodeText(nodes.selectionCount,components.length+" selected");
    nodeText(nodes.selectionInfo,conflict ? "These components are alternatives in "+conflict+". Choose only one."
      : components.length ? "Used for selected updates and when scan scope is set to Selected components."
      : "Choose at least one component to review a selected update or scan.");
    nodeText(nodes.scanArgv,choices.scanScope==="selected" && !selectionReady ? "Select compatible components first."
      : commandFor(scanRequest(choices.scanScope==="selected"?components:[])));
    nodeText(nodes.receipt,receiptNote?.text ?? "");
    nodes.receipt.hidden=!receiptNote;
    nodes.receipt.classList.toggle("host-op-emphasis",receiptNote?.error===true);
    for (const [id,node] of buttons) {
      const forbidden=blocked || (["verify","benchmark","benchmark-suite","scan","upgrade"].includes(id)&&!context.ready)
        || ((id==="scan"&&choices.scanScope==="selected"||id==="update")&&!selectionReady)
        || ((id==="install"||id==="reinstall")&&nameInvalid);
      sayDisabled(node,forbidden);
    }
    const retry=nodes.result.querySelector('[data-host-op="retry"]');
    if (retry) sayDisabled(retry,blocked||!context.ready);
  }

  function syncCatalog() {
    if (!mount) return;
    const {componentFields}=mount.nodes;
    const different=mount.catalog!==entries;
    if (different) {
      mount.catalog=entries;
      componentFields.replaceChildren(componentFields.firstElementChild);
      const fragment=document.createDocumentFragment();
      for (const id of entries.keys()) {
        const label=document.createElement("label");
        const input=document.createElement("input");
        input.type="checkbox";
        input.dataset.hostComponent=id;
        label.append(input,document.createTextNode(id));
        fragment.append(label);
      }
      if (!entries.size) {
        const hint=document.createElement("p");
        hint.textContent="No components were received from the desktop runtime.";
        fragment.append(hint);
      }
      componentFields.append(fragment);
    }
    for (const input of componentFields.querySelectorAll("[data-host-component]")) {
      const checked=choices.selected.has(input.dataset.hostComponent);
      if (input.checked!==checked) input.checked=checked;
    }
  }

  function syncResult() {
    if (!mount) return;
    const section=mount.nodes.result;
    if (job) {
      if (mount.job!==job) {
        mount.job=job;
        mount.result=null;
        section.hidden=false;
        section.setAttribute("aria-busy","true");
        section.innerHTML=`<div class="host-op-result-head">
          <div><p class="host-op-index" aria-hidden="true">Activity</p><h2 id="host-op-result-title" tabindex="-1">${esc(labelFor(job.request))}</h2></div>
          ${button("cancel","Cancel check")}</div><progress aria-label="Check in progress"></progress>
          <p class="host-op-note" id="host-op-progress"></p><p><code>${esc(commandFor(job.request))}</code></p>`;
      }
      const cancel=section.querySelector('[data-host-op="cancel"]');
      sayDisabled(cancel,job.cancelPending||job.cancelAccepted);
      nodeText(cancel,job.cancelPending||job.cancelAccepted ? "Stopping…" : "Cancel check");
      nodeText(section.querySelector("#host-op-progress"),job.cancelError || (job.cancelPending||job.cancelAccepted
        ? "Waiting for the check to stop." : "Waiting for the CLI. You can navigate elsewhere while it runs."));
      return;
    }
    if (!mount.job && mount.result===result) return;
    const previousFocus=document.activeElement;
    const focusWasInside=section.contains(previousFocus);
    mount.job=null;
    mount.result=result;
    section.hidden=!result;
    section.removeAttribute("aria-busy");
    if (!result) {
      section.replaceChildren();
      // A discarded check has no result heading to receive focus. Only the
      // retiring section's own focus can move to the next heading in Checks.
      if (focusWasInside && ownsReceiptFocus() &&
          (document.activeElement===document.body || document.activeElement===previousFocus)) {
        mount.nodes.diagnostics.focus();
      }
      return;
    }
    const outputMessage=result.outputTruncated ? "CLI output exceeded the capture limit. The partial output has no structured summary."
      : result.structured ? "This operation did not install or update software."
      : result.error ? errorText(result.error,"The check did not finish.")
      : result.output || result.diagnostics ? "Open the available CLI output below for details." : "The CLI returned no text.";
    section.innerHTML=`<div class="host-op-result-head">
      <div><p class="host-op-index" aria-hidden="true">Latest result</p><h2 id="host-op-result-title" tabindex="-1">${esc(labelFor(result.request))}</h2></div>
      <p class="host-op-pill">${titleForResult(result)}</p></div>
      <p><code>${esc(commandFor(result.request))}</code></p>
      <p class="host-op-note">${esc(outputMessage)}${Number.isInteger(result.exitCode) ? " Exit code: "+result.exitCode+"." : ""}</p>
      ${result.diagnosticsTruncated ? '<p class="host-op-note">CLI diagnostics exceeded the capture limit and are partial.</p>' : ""}
      ${resultsMarkup(result.structured,context.corePython===true&&context.scope==="linux")}
      ${result.historyMessage ? '<p class="host-op-note">'+esc(result.historyMessage)+'</p>' : ""}
      ${result.output ? '<details class="host-op-raw" data-report-stream="output"><summary>Raw CLI output</summary></details>' : ""}
      ${result.diagnostics ? '<details class="host-op-raw" data-report-stream="diagnostics"><summary>CLI diagnostics</summary></details>' : ""}
      <div class="host-op-buttons">${button("retry","Run this check again")}</div>`;
    if (focusWasInside && ownsReceiptFocus() &&
        (document.activeElement===document.body || document.activeElement===previousFocus)) {
      section.querySelector("h2").focus({preventScroll:true});
    }
  }

  function sync() {
    syncResult();
    syncControls();
    syncNotebook();
    syncSuite();
  }
  function activityChanged() {
    sync();
    onActivityChange();
  }

  async function run(request,{moveFocus=false}={}) {
    if (!context.ready||context.blocked||busy()) return;
    if (request.kind==="scanUpdates"&&request.components?.length
        && (request.components.some(id=>!entries.has(id))||conflictGroup(entries,request.components))) {
      announce("The previous selection changed. Choose compatible components and try again.");
      return;
    }
    if(request.kind==="benchmark"){
      markNotebookStale();
      notebookMessage="";
    }
    const active={request,evidence:beginObservation(),cancelPending:false,cancelAccepted:false,cancelError:""};
    if(request.kind==="benchmark"){
      if(suiteEvidence!==active.evidence)clearSuite();
      suiteEvidence=active.evidence;
      active.suiteGeneration=suiteGeneration;
      // A retry supersedes this row's previous measurement immediately.
      suiteAttempts.delete(request.name);
    }
    job=active;
    result=null;
    receiptNote=null;
    activityChanged();
    if (moveFocus) mount?.nodes.result.querySelector("h2")?.focus({preventScroll:true});
    announce(labelFor(request)+" started.");
    let outcome;
    try {
      const raw=await invoke("run_host_check",{request});
      const output=rawText(raw?.output,outputLimit);
      const diagnostics=rawText(raw?.diagnostics,outputLimit);
      const outputTruncated=raw?.outputTruncated===true || (raw?.output?.length??0)>output.length;
      outcome={target:raw?.target,ok:typeof raw?.ok==="boolean"?raw.ok:null,exitCode:raw?.exitCode,output,diagnostics,outputTruncated,
        diagnosticsTruncated:raw?.diagnosticsTruncated===true || (raw?.diagnostics?.length??0)>diagnostics.length};
      outcome.structured=parseStructured(request,outcome);
      if(request.kind==="benchmark"){
        outcome.historyMessage=notebookStorageMessage(raw?.benchmarkHistoryStorage)||
          (notebookSupported()?"Notebook publication was not confirmed for this result.":"");
      }
    } catch (error) {
      outcome={target:error?.target,error};
    }
    if (job!==active) return;
    job=null;
    const disposition=onObservation(active.evidence,labelFor(request),outcome,request.kind==="verify"?request.mode:null,outcome.structured);
    if (disposition==="stale") {
      clearSuite();result=null;activityChanged();announce("The execution target was rechecked. The earlier check result was discarded.");return;
    }
    result=disposition==="unknown"?{request,error:{kind:"host",message:"The execution target could not be identified. Refresh the connection."}}:{request,...outcome};
    if(disposition==="unknown")clearSuite();
    if(request.kind==="benchmark"&&active.suiteGeneration===suiteGeneration&&suiteEvidence===active.evidence&&beginObservation()===active.evidence){
      if(disposition==="observed"&&receiptCurrent(outcome.target,active.evidence))suiteAttempts.set(request.name,{summary:benchmarkAttemptSummary(result),history:result.historyMessage??""});
      else if(disposition==="cancelled-before-target")suiteAttempts.set(request.name,{summary:"Attempt cancelled before target observation",history:""});
    }
    activityChanged();
    announce(labelFor(request)+": "+titleForResult(result).toLowerCase()+".");
  }

  async function cancel() {
    const active=job;
    if (!active||active.cancelPending||active.cancelAccepted) return;
    active.cancelPending=true;
    pendingCancellation=active;
    active.cancelError="";
    try {
      const reply=requestCancellation();
      activityChanged();
      active.cancelAccepted=await reply===true;
      if (!active.cancelAccepted) active.cancelError="The check may already be finishing.";
    } catch (error) {
      active.cancelError=errorText(error,"Could not request cancellation.");
    } finally {
      active.cancelPending=false;
      pendingCancellation=null;
      activityChanged();
      if (job===active && active.cancelError) announce(active.cancelError);
    }
  }

  function dialogError(message) {
    const node=mount?.nodes.planError;
    if (!node) return;
    nodeText(node,message);
    node.hidden=!message;
  }

  function showPlan(plan) {
    const {nodes}=mount;
    nodes.planBody.innerHTML=plan ? `<div class="host-op-plan-commands"><h3 id="host-op-command-title">Exact command${plan.commands.length===1 ? "" : "s"}</h3>
      <ol id="host-op-command-list" aria-labelledby="host-op-command-title">${plan.commands.map(line=>"<li><code>"+esc(line)+"</code></li>").join("")}</ol></div>
      <h3>What it does</h3><ul>${plan.effects.map(effect=>"<li>"+esc(effect)+"</li>").join("")}</ul>
      <h3>Before proceeding</h3><ul>${plan.cautions.map(caution=>"<li>"+esc(caution)+"</li>").join("")}</ul>
      ${plan.disposition==="manualOnly" && review?.request.kind==="install" ? manualInstallHelp(review.request) : ""}` : "";
    const handoff=plan?.disposition==="terminal";
    const reviewedTarget=plan?.target?.kind==="wsl2" ? "WSL 2 distribution "+plan.target.distribution : context.targetLabel;
    nodes.launchButton.hidden=!handoff||!terminalAllowed();
    nodeText(nodes.planIntro,plan?.disposition==="manualOnly"
      ? (context.scope==="wsl2"?"Manual WSL guidance. Select and verify the distribution yourself.":"Manual only in "+context.targetLabel+".")+" Rusty Stack Desktop will not run these commands."
      : plan ? (terminalAllowed() ? "Review this plan for "+reviewedTarget+". Opening a terminal does not verify the outcome."
        : "Terminal handoff is unavailable. You can inspect the plan and run the command yourself in "+reviewedTarget+".")
        : "Preparing an operation plan for "+context.targetLabel+"…");
    nodeText(nodes.closePlan,plan?.disposition==="manualOnly"||plan&&!terminalAllowed() ? "Close" : "Cancel");
  }

  async function preview(request,origin) {
    if (context.blocked||busy()||!mount) return;
    const active={request,origin,plan:null,evidence:beginObservation()};
    const {nodes}=mount;
    review=active;
    nodeText(nodes.planTitle,actionTitles[request.kind]);
    dialogError("");
    showPlan(null);
    nodes.dialog.showModal();
    nodes.closePlan.focus();
    activityChanged();
    try {
      const plan=validatedPlan(request,await invoke("preview_host_action",{request}),context.scope);
      if (review!==active||!mount) return;
      reviewHost(plan.target,active.evidence);
      active.plan=plan;
      showPlan(plan);
    } catch (error) {
      if (review!==active||!mount) return;
      nodeText(nodes.planIntro,request.options ? "Advanced choices could not be verified. No installation was started."
        : "The plan could not be prepared. Nothing was run.");
      dialogError(errorText(error,"Close this review and try again."));
    }
  }

  function closeReview() {
    if (!review) return;
    const {origin}=review;
    review=null;
    if (mount?.nodes.dialog.open) {
      const restore=mount.nodes.dialog.contains(document.activeElement);
      mount.nodes.dialog.close();
      if (restore && origin.isConnected) origin.focus({preventScroll:true});
    }
    activityChanged();
  }

  function settleLaunch(active,outcome) {
    if (launch!==active) return;
    if (!active.accepted) { active.early={outcome}; return; }
    // A successful *launcher* receipt is not evidence that the installer ran.
    const detail=typeof outcome?.detail==="string" ? outcome.detail
      : outcome?.detail===null ? "" : "The terminal launcher returned no recognizable outcome. Verify the result separately.";
    receiptNote=!receiptCurrent(active.target,active.evidence)?null:detail
      ? {text:detail,error:true}
      : {text:"Terminal handoff reported no launcher error. Follow the prompts in your terminal, then run verification here."};
    launch=null;
    activityChanged();
    if (detail&&receiptNote) announce("The terminal launcher reported a problem.");
  }

  async function openTerminal() {
    // A route departure can be requested before Checks is unmounted.
    if (!review||review.plan?.disposition!=="terminal"||!terminalAllowed()||launch||!mount||!ownsReceiptFocus()) return;
    const requestedReview=review;
    const {request,plan:{target}}=requestedReview;
    try {reviewHost(target,requestedReview.evidence);} catch(error) {review.plan=null;showPlan(null);dialogError(errorText(error,"Refresh the connection and review again."));return;}
    const active={accepted:false,early:null,target,evidence:beginObservation()};
    const {nodes}=mount;
    launch=active;
    receiptNote=null;
    activityChanged();
    disabled(nodes.launchButton,true);
    disabled(nodes.closePlan,true);
    nodeText(nodes.launchButton,"Requesting terminal…");
    dialogError("");
    try {
      const receipt=createReceipt();
      receipt.onmessage=outcome=>settleLaunch(active,outcome);
      await invoke("open_host_terminal",{request,confirmed:true,target,receipt});
    } catch (error) {
      launch=null;
      const originalDialog=review===requestedReview && mount?.nodes===nodes && nodes.dialog.open;
      const showHere=originalDialog && ownsReceiptFocus();
      const reason=errorText(error,"Review the plan again before trying to open another terminal.");
      if (originalDialog) {
        requestedReview.plan=null;
        nodes.launchButton.hidden=true;
      }
      if (showHere) dialogError(reason);
      else if (receiptCurrent(target,active.evidence)) {
        const detail=reason.length>1024?reason.slice(0,1024)+"…":reason;
        receiptNote={text:"Terminal launch could not be confirmed. "+detail,error:true};
      }
      activityChanged();
      if (showHere) { disabled(nodes.closePlan,false); nodes.closePlan.focus(); }
      else announce(receiptNote ? "Terminal launch could not be confirmed. See System checks for details."
        : "Terminal launch could not be confirmed.");
      return;
    } finally {
      disabled(nodes.launchButton,false);
      disabled(nodes.closePlan,false);
      nodeText(nodes.launchButton,"Open terminal");
    }
    active.accepted=true;
    if (request.kind==="install" && request.options) mount?.advanced.reset();
    receiptNote=receiptCurrent(target,active.evidence)?{text:"Terminal launch requested. Follow the prompts if a window opens. The result has not been verified."}:null;
    if (review===requestedReview) closeReview();
    else if (!active.early) syncControls();
    announce("Terminal launch requested.");
    if (active.early) settleLaunch(active,active.early.outcome);
  }

  function onClick(event) {
    if (!event.isTrusted) return;
    const notebookControl=event.target instanceof Element&&event.target.closest("[data-notebook-action]");
    if(notebookControl){
      if(notebookControl.getAttribute("aria-disabled")==="true")return;
      if(notebookControl.dataset.notebookAction==="load")void loadNotebook();
      if(notebookControl.dataset.notebookAction==="older"&&notebookPage?.before)void loadNotebook(notebookPage.before);
      return;
    }
    const control=event.target instanceof Element && event.target.closest("[data-host-op]");
    if (!control || control.getAttribute("aria-disabled")==="true") return;
    const action=control.dataset.hostOp;
    if (action==="close-plan") { if (!launch) closeReview(); return; }
    if (action==="launch") { void openTerminal(); return; }
    if (action==="cancel") { void cancel(); return; }
    if (busy()||context.blocked||!allowedScopes.has(context.scope)) return;
    if (action==="retry"&&result) { void run(result.request,{moveFocus:true}); return; }
    if (action==="verify") { void run({kind:"verify",mode:choices.mode}); return; }
    if (action==="benchmark") { void run({kind:"benchmark",name:choices.benchmark}); return; }
    if (action==="benchmark-suite") {
      const name=control.dataset.suiteRun;
      if (mount?.nodes.suite.open&&mount.suiteRows.get(name)?.button===control&&ownsReceiptFocus())
        void run({kind:"benchmark",name});
      return;
    }
    if (action==="upgrade") { void run({kind:"upgradeCheck"}); return; }
    if (action==="scan"||action==="update") {
      const components=selectedComponents(entries,choices.selected);
      const narrowed=action==="update"||choices.scanScope==="selected";
      if (narrowed&&(!components.length||conflictGroup(entries,components))) return;
      if (action==="scan") void run(scanRequest(narrowed ? components : []));
      else void preview({kind:"update",components},control);
      return;
    }
    if (action==="uninstall") { void preview({kind:"uninstall"},control); return; }
    if (action==="install"||action==="reinstall") {
      const target=getTarget();
      if (target.kind==="named"&&!validName(target.name)) return;
      const options=action==="install" ? mount.advanced.options() : undefined;
      void preview(options ? {kind:action,target,options} : {kind:action,target},control);
    }
  }

  function onChange(event) {
    if (busy()||context.blocked) return;
    const {nodes}=mount;
    const control=event.target;
    if (control===nodes.mode && Object.hasOwn(modes,control.value)) choices.mode=control.value;
    else if (control===nodes.benchmark && Object.hasOwn(benchmarks,control.value)) choices.benchmark=control.value;
    else if (control===nodes.environment && (control.value==="named"||control.value==="managedGlobal")) choices.target=control.value;
    else if (control===nodes.name) choices.name=control.value;
    else if (control===nodes.scanScope && (control.value==="all"||control.value==="selected")) {
      choices.scanScope=control.value;
      if (control.value==="selected"&&!choices.selected.size) nodes.componentPicker.open=true;
    } else if (control===nodes.experimental) choices.includeExperimental=control.checked;
    else if (control instanceof HTMLInputElement && control.type==="checkbox" && entries.has(control.dataset.hostComponent)) {
      const id=control.dataset.hostComponent;
      if (control.checked) choices.selected.add(id);
      else choices.selected.delete(id);
    } else return;
    syncControls();
  }

  function onToggle(event) {
    if (!result || job) return;
    const disclosure=event.target;
    if (!(disclosure instanceof HTMLDetailsElement)||!mount.nodes.result.contains(disclosure)) return;
    const stream=disclosure.dataset.reportStream;
    if (stream!=="output"&&stream!=="diagnostics") return;
    const previous=disclosure.querySelector("pre");
    if (!disclosure.open) { previous?.remove(); return; }
    if (previous) return;
    const pre=document.createElement("pre");
    pre.className="output";
    pre.tabIndex=0;
    pre.setAttribute("role","region");
    pre.setAttribute("aria-label",stream==="output" ? "CLI output" : "CLI diagnostics");
    pre.textContent=result[stream];
    disclosure.append(pre);
  }

  function unmount() {
    if (!mount) return;
    const departed=mount;
    resetNotebook();
    mount=null;
    departed.events.abort();
    departed.host.replaceChildren();
    if (review) {
      review=null;
      queueMicrotask(onActivityChange);
    }
  }

  return {
    mount(host) {
      if (mount?.host===host) return;
      unmount();
      if (!busy()&&allowedScopes.has(context.scope)) refreshPreferences();
      host.innerHTML=markup();
      const names=["mode","benchmark","environment","name","name-field","target-path","verify-help","verify-argv","benchmark-argv",
        "terminal-help","scan-scope","experimental","component-fields","component-picker","selection-count","selection-info","scan-argv","receipt",
         "result","diagnostics","plan-title","plan-intro","plan-body","plan-error","notebook-run-note","notebook-unavailable",
        "notebook-controls","notebook-status","notebook-records","suite","suite-progress"];
      const nodes=Object.fromEntries(names.map(name=>[name.replace(/-([a-z])/g,(_,letter)=>letter.toUpperCase()),host.querySelector("#host-op-"+name)]));
      nodes.dialog=host.querySelector("dialog");
      nodes.closePlan=host.querySelector('[data-host-op="close-plan"]');
      nodes.launchButton=host.querySelector('[data-host-op="launch"]');
      const buttons=Array.from(host.querySelectorAll(".host-op-group [data-host-op]"),node=>[node.dataset.hostOp,node]);
      const events=new AbortController();
      const options={signal:events.signal};
      const advanced=mountAdvancedInstall(host.querySelector(".advanced-install"),host.querySelector("#host-op-advanced-count"),events.signal);
      const suiteRows=new Map(Array.from(nodes.suite.querySelectorAll("[data-suite-case]"),row=>[row.dataset.suiteCase,
        {button:row.querySelector("[data-suite-run]"),status:row.querySelector("[data-suite-result]"),notebook:row.querySelector("[data-suite-notebook]")}]));
      mount={host,nodes,buttons,events,advanced,suiteRows,targets:host.querySelectorAll("[data-host-target]"),catalog:null,job:null,result:null};
      host.addEventListener("click",onClick,options);
      host.addEventListener("input",onChange,options);
      host.addEventListener("toggle",onToggle,{...options,capture:true});
      nodes.dialog.addEventListener("cancel",event=>{
        event.preventDefault();
        if (!launch) closeReview();
      },options);
      syncCatalog();
      sync();
    },
    update(next) {
      if (!allowedScopes.has(next.scope) && next.scope!=="windows-native" && next.scope!==null) return;
      const changedScope=context.scope!==next.scope;
      // The parent target picker is gated by blocksHostActions(). A racing
      // update cannot replace an admitted request's session under it.
      if (changedScope&&busy()) return;
      if (changedScope || context.targetLabel!==next.targetLabel || suiteEvidence!==null&&suiteEvidence!==beginObservation())clearSuite();
      if (changedScope) {
        resetNotebook();
        result=null;
        receiptNote=null;
        mount?.advanced.reset();
      }
      const changedCatalog=context.catalog!==next.catalog;
      const changedTerminal=terminalAllowed()!==(next.ready===true&&next.terminal===true&&!next.blocked);
      context={...next};
      if (changedScope && allowedScopes.has(next.scope)) refreshPreferences(true);
      if (changedCatalog) {
        entries=catalogEntries(next.catalog??[]);
        syncCatalog();
      } else if (changedScope) syncCatalog();
      if (mount&&review?.plan&&changedTerminal&&!launch) showPlan(review.plan);
      sync();
    },
    runningEvidence:()=>job?.evidence??null,
    clearHostEvidence(){result=null;receiptNote=null;clearSuite();},
    unmount,
    blocksHostActions:busy
  };
}
