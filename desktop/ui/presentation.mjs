import {esc} from "./text.mjs";
import {componentSummary} from "./reports.mjs";
import {chapter,inferenceCleanupInstruction,inferenceRestartInstruction,guideControls,controlRoom,noActivity,firstAnswerLink,hostGuideStorage} from "./workbench.mjs";
export {esc};
export const routes = ["overview", "components", "checks", "guide", "first-answer", "core-setup", "training-data", "preferences", "models", "marketplace", "services", "playground", "tuning"];

const paths = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.3"/><rect x="14" y="3" width="7" height="7" rx="1.3"/><rect x="3" y="14" width="7" height="7" rx="1.3"/><rect x="14" y="14" width="7" height="7" rx="1.3"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
  pulse: '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
  compass: '<circle cx="12" cy="12" r="9"/><path d="m15.5 8.5-2 5-5 2 2-5 5-2Z"/>',
  monitor: '<rect x="3" y="4" width="18" height="13" rx="2"/><path d="m8 21 4-4 4 4"/>',
  arrow: '<path d="M4 12h15m-6-6 6 6-6 6"/>',
  back: '<path d="M20 12H5m6 6-6-6 6-6"/>',
  terminal: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="m7 9 3 3-3 3m6 0h4"/>',
  shield: '<path d="M12 22s7-3 7-10V6l-7-3-7 3v6c0 7 7 10 7 10Z"/><path d="m9 12 2 2 4-4"/>',
  spark: '<path d="M12 2c.8 6 3.4 8.6 9.4 10-6 1.4-8.6 4-9.4 10-1.1-6-4-8.6-10-10 6-1.4 8.9-4 10-10Z"/>',
  cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M10 10h4v4h-4zM9 3v3m6-3v3m-6 12v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.01"/>',
  search: '<circle cx="10.5" cy="10.5" r="5.75"/><path d="m15 15 4.5 4.5"/>',
  refresh: '<path d="M19.5 10a8 8 0 1 0 .2 4.5M19.5 4v6h-6"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="2"/>'
};

export const icon = (id) => '<svg class="icon" aria-hidden="true" focusable="false" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round">' + (paths[id] ?? paths.info) + '</svg>';
const button = (label, action, key, type = "secondary", symbol = "", disabled = false) => '<button type="button" class="button ' + type + '" data-' + action + '="' + key + '"' + (disabled ? ' disabled' : '') + '>' + (symbol ? icon(symbol) : '') + label + '</button>';
const go = (label, path, type = "secondary", symbol = "") => '<a class="button ' + type + '" href="#' + path + '">' + (symbol ? icon(symbol) : '') + label + '</a>';
const badge = (text, tone = "") => '<span class="badge ' + tone + '">' + esc(text) + '</span>';

const categories = [
  ["Foundation","Foundation","cpu","red"], ["Core","Core libraries","layers",""],
  ["Extension","Extensions","spark","gold"], ["UiUx","Interfaces","monitor",""],
  ["Environment","Environment","terminal","gold"]
];

export const checkList = {
  scan: { title: "Scan for updates", short: "Update scan", icon: "layers", tone: "", description: "Compare detected components with the available manifest. Rusty Stack does not apply updates in this mode." },
  verify: { title: "Verify installed tools", short: "Installation verification", icon: "shield", tone: "gold", description: "Check the Rusty Stack core components and see which ones are detected in the target environment." },
  benchmarks: { title: "List benchmarks", short: "Benchmark list", icon: "pulse", tone: "red", description: "See the benchmark names supported by your local CLI without running a GPU workload." }
};

export function banner(title, details, extras = "", error = false, {alert=true}={}) {
  return '<div class="banner' + (error ? ' error' : '') + '"' + (error && alert ? ' role="alert"' : '') + '>' + icon("info") + '<div><strong>' + esc(title) + '</strong><p>' + esc(details) + '</p>' + (extras ? '<div class="actions">' + extras + '</div>' : '') + '</div></div>';
}

export function windowsTargetPicker(selected,disabled=false) {
  return '<label class="native-target-picker">Execution target <select id="windows-execution-target"'
    +(disabled?' disabled':'')+'><option value="native"'+(selected==="native"?' selected':'')+'>Windows (this PC)</option>'
    +'<option value="wsl2"'+(selected==="wsl2"?' selected':'')+'>Existing WSL 2</option></select></label>';
}

export function scopeName(state) {
  if (state.platform === "windows") return state.windowsTarget==="wsl2" ? (state.observedTarget?.kind==="wsl2" ? "WSL 2 / "+state.observedTarget.distribution : "Default WSL distribution") : "This Windows PC";
  if (state.sandbox === "flatpak") return "Linux host";
  return state.platform === "linux" ? "This Linux machine" : "Workstation";
}

export const needsWslReview = state => state.platform==="windows" && state.windowsTarget==="wsl2"
  && state.observedTarget?.kind!=="wsl2";

export function runtimeTitle(state) {
  if (state.startup === "error") return "Desktop connection unavailable";
  if (state.probing) return needsWslReview(state) ? "Reviewing WSL connection…" : "Detecting CLI…";
  if (needsWslReview(state)) return "WSL connection not reviewed";
  if (state.runtime.available) return "CLI detected";
  if (state.runtime.available === false) return "CLI not detected";
  return "Runtime not checked";
}

function terminalAvailable(state, action) {
  return !state.probing && state.capabilities.terminal === true
    && (action === "setup" ? state.capabilities.cargo === true : state.runtime.available === true);
}

export function canLaunch(state, action, {review=action==="install"}={}) {
  if (state.wslSwitching||needsWslReview(state)) return false;
  // Install review may return manual instructions even when the CLI or a
  // terminal is unavailable. Actual launch still requires both.
  const available=action==="install" && review
    ? state.startup==="ready" && !state.probing : terminalAvailable(state,action);
  return available && !state.inferenceBusy && !state.hostBusy && !state.job && !state.checkCancellationPending && !state.launching && !state.terminalReceipt;
}

export function inferenceGateMessage(state) {
  if (state.inferenceActivity==="restartRequired") return inferenceRestartInstruction;
  if (state.inferenceActivity==="cleanupPending") return inferenceCleanupInstruction;
  return "";
}

function terminalWait(state) {
  const gate=inferenceGateMessage(state);
  if(gate)return gate;
  if (state.inferenceBusy) return "Stop the managed service or finish the benchmark before opening a managed terminal operation.";
  if (state.job) return "Finish or cancel the current check before opening a terminal.";
  if (state.checkCancellationPending) return "Wait for the cancellation request to finish before opening a terminal.";
  if (state.launching || state.terminalReceipt) return "Finish the active terminal launch before starting another.";
  return "";
}

export const refreshLabel = state => state.probing ? (needsWslReview(state) ? "Reviewing…" : "Detecting…") : needsWslReview(state) ? "Review WSL connection" : "Refresh connection";
export const refreshDisabled = state => state.probing || state.wslSwitching || state.startup === "loading";
const refresh = state => button(refreshLabel(state),"action","refresh","ghost","refresh",refreshDisabled(state));
const launch = (state, action, label, kind = "primary", blocked = false) => button(label, "terminal", action, kind, "terminal", blocked || !canLaunch(state, action));

export const overviewCatalogLabel = state => state.catalog.length ? state.catalog.length+" catalog entries" : "Awaiting catalog";
export const runtimeBadgeClass = state => "status-tone "+(state.runtime.available===true?"ok":state.runtime.available===false?"gold":"neutral");
const checkingTarget=Object.freeze({label:"Checking execution target…",detail:"Previous results stay hidden until the current Windows Subsystem for Linux distribution is identified."});
const inferenceActivities=Object.freeze({
  benchmark:{label:"Benchmark in progress",detail:"Follow the isolated worker or request cancellation in Benchmark & Tune.",route:"tuning"},
  profile:{label:"Session profile change in progress",detail:"See whether the change completed in Benchmark & Tune.",route:"tuning"},
  service:{label:"Local inference activity",detail:"See the managed runtime’s state and available controls in Inference services.",route:"services"},
  cleanupPending:{label:"Confirming earlier inference cleanup",detail:inferenceCleanupInstruction,route:"services"},
  restartRequired:{label:"Restart required",detail:inferenceRestartInstruction,route:"services"}
});
export const overviewInventory=state=>state.probing&&state.windowsTarget==="wsl2"&&state.platform==="windows"?checkingTarget:state.workspaceInventory;
export function overviewActivity(state) {
  if (state.probing&&state.windowsTarget==="wsl2"&&state.platform==="windows") return checkingTarget;
  if ((state.job&&state.job.evidence!==state.evidenceRevision)||(state.hostCheckEvidence!=null&&state.hostCheckEvidence!==state.evidenceRevision)) return {label:"Earlier check finishing",detail:"Its results will not be applied to the newly checked target."};
  if (state.job) return {label:checkList[state.job.kind].short+" in progress",
    detail:quickCheckProgress(state.job,"The host is checking this target. You can stop the check.").detail};
  if (state.checkCancellationPending) return {label:"Finishing a cancellation request",detail:"Wait for the host to acknowledge the request before starting another operation."};
  if (state.hostBusy) return {label:"Host operation in progress",detail:"Open System checks to follow the active operation."};
  if (Object.hasOwn(inferenceActivities,state.inferenceActivity)) return inferenceActivities[state.inferenceActivity];
  return state.workspaceActivity??noActivity();
}
export const nativeCoreSetup=state=>state.startup==="ready"&&state.platform==="linux"&&state.sandbox==="native"&&state.nativePythonWorkspaceSupported===true;
const coreLink='<a href="#core-setup" class="button secondary">Prepare a Python workspace</a>';
const nativeSteps=["Choose where your tools run","Prepare your workspace","Check before you change","Install the stack"];
export const guideTitles=state=>nativeCoreSetup(state)?nativeSteps:guideSteps;
export function overview(state, targetMarkup="", activity=overviewActivity(state), {guideStorageNotice="",welcomeDismissDisabled=false}={}) {
  const guideLabel=state.guide.finished?"Reopen the guide":state.guide.skipped||state.guide.step?"Resume guided setup":"Open guided setup";
  const stop=state.job?quickCheckProgress(state.job):null;
  return controlRoom({target:scopeName(state),runtime:runtimeTitle(state),detail:state.runtime.detail,tone:runtimeBadgeClass(state),
    source:"Bundled manifest",count:overviewCatalogLabel(state),guideLabel,guideStep:state.guide.step+1,guideTotal:guideSteps.length,
    guideTitle:guideTitles(state)[state.guide.step],guideFinished:state.guide.finished,showWelcome:!state.guide.finished&&!state.guide.skipped&&!state.guide.step,
    guideStorageNotice,welcomeDismissDisabled,inventory:overviewInventory(state)??undefined,activity,
    primaryMarkup:button("Check installed components","check","verify","primary","shield",!canRunChecks(state))
      +'<button type="button" class="button ghost" data-action="cancel" id="overview-cancel-check"'
      +(stop?' aria-disabled="'+stop.pending+'"':' hidden')+'>'+(stop?.label??"Cancel check")+'</button>',
    browseMarkup:go("Browse components","components","ghost","arrow")+'<a id="overview-owner-runtime" class="button secondary" href="#components"'+
      (state.startup==="ready"&&state.platform==="linux"&&state.sandbox==="native"&&state.nativeInferenceSupported===true?'':' hidden')+'>Set up local inference</a><a id="overview-core-setup" href="#core-setup" class="button secondary"'+(nativeCoreSetup(state)?'':' hidden')+'>Check or prepare Core</a>',refreshMarkup:refresh(state),targetMarkup});
}

function categoryInfo(value) {
  return categories.find(item => item[0] === value) ?? [value, value, "layers", ""];
}
const componentNames = {
    "rocm":"ROCm","rocm-smi":"ROCm SMI","pytorch":"PyTorch","triton":"Triton","onnx":"ONNX Runtime",
    "migraphx":"MIGraphX","migraphx-python":"MIGraphX Python","flash-attn":"FlashAttention",
    "flash-attn-triton":"FlashAttention (Triton)","flash-attn-ck":"FlashAttention (CK)","mpi4py":"mpi4py",
    "megatron":"Megatron","aiter":"AITER","deepspeed":"DeepSpeed","vllm":"vLLM","bitsandbytes":"bitsandbytes",
    "wandb":"Weights & Biases","comfyui":"ComfyUI","vllm-studio":"vLLM Studio",
    "textgen":"Text Generation Web UI","permanent-env":"Persistent environment","llama-cpp":"llama.cpp"
};
function titleFor(component) {
  return Object.hasOwn(componentNames,component.id) ? componentNames[component.id] : component.id;
}

const catalogIndexes = new WeakMap();

export function indexCatalog(catalog) {
  let entries = catalogIndexes.get(catalog);
  if (!entries) {
    entries = catalog.map(item => {
      const [,label] = categoryInfo(item.category);
      const title = titleFor(item);
      const search = (item.id + " " + title + " " + label).toLowerCase();
      return {...item,title,label,status:item.validationTier,search};
    });
    catalogIndexes.set(catalog,entries);
  }
  return entries;
}

export function catalogBar(state) {
  const count = state.selected.size;
  return '<span class="quiet" role="status"><span id="selection-count">' + count + ' selected' + (count ? ' across all filters' : '') + '</span><strong id="selection-conflict"></strong><span id="library-hidden-selected" hidden></span></span>'
    + '<div class="actions">' + button("Clear selection","action","clear","ghost","",!count) + launch(state,"update","Review updates","primary",!count) + '</div>';
}
export function catalogNotice(state) {
  return state.startup === "error" ? banner("Desktop catalog unavailable",state.runtime.detail,refresh(state),true)
    : state.startup !== "ready" ? banner("Waiting for the desktop catalog", state.runtime.detail, refresh(state))
    : !terminalAvailable(state,"update") && state.platform==="linux"&&state.sandbox==="native"&&state.nativeInferenceSupported===true
      ? banner("Install Rusty Llama here", "You don’t need the CLI to review and install the pinned local inference runtime. Bulk updates are a separate operation.",
        '<a id="catalog-owner-runtime" class="button secondary" href="#components">Review Rusty Llama setup</a>')
    : !terminalAvailable(state,"update") ? banner("You can browse without the CLI", "Connect a Rusty Stack CLI and a terminal to review selected updates.", go("Open guided setup","guide","ghost"))
    : terminalWait(state) ? banner("Terminal action paused",terminalWait(state)) : "";
}

function reportSummary(report,state) {
  if (!report) return "";
  if (report.kind === "verify") {
    const label = componentSummary(report)?.summary ?? report.detected + " detected · " + report.missing + " missing";
    return '<p class="report-count">' + label + '</p><ul class="report-list" aria-label="Verified components">' + report.items.map(item =>
      '<li><span>' + esc(item.label) + '</span>' + badge(item.installed ? "Detected" : "Not detected",item.installed ? "ok" : "gold") + '</li>').join("") + '</ul>'
      +(report.items.some(item=>item.legacyWrapper)?'<p class="quiet">The CLI labels its optional historical Python wrapper “ML Stack Core.” This result does not say whether ROCm, PyTorch or your modern stack is ready.</p>'
        +(nativeCoreSetup(state)?coreLink:''):'');
  }
  const visible = report.items.length;
  const line = visible === report.total ? visible + ' planned ' + (visible === 1 ? 'entry' : 'entries')
    : visible + ' visible of ' + report.total + ' planned entries';
  const rows = report.items.map(item => '<li><div><strong>' + esc(titleFor({id:item.id})) + '</strong>'
      + '<p class="small-copy">' + esc(item.current || "Not reported") + ' → ' + esc(item.proposed || "Not reported") + '</p>'
      + (item.rationale ? '<p class="small-copy">' + esc(item.rationale) + '</p>' : '')
      + '</div>' + badge(item.classification,item.classification === "safe" ? "ok" : "gold") + '</li>').join("");
  return '<p class="report-count">' + line + '</p>' + (visible ? '<ul class="report-list" aria-label="Visible update entries">' + rows + '</ul>' : '');
}
function streamDisclosure(stream,label) {
  return '<details class="report-raw" data-report-stream="' + stream + '"><summary>' + label + '</summary></details>';
}

function resultGuidance(result, hasMissing) {
  if(componentSummary(result.report))return "Read the component results below. This check did not install or update anything.";
  if (result.cancelled) return "The cancelled check did not apply any changes.";
  if (hasMissing) return "The verification ran. Missing components can be normal before installation.";
  if (result.report) return "Read the results below. This command did not install or update components.";
  if (result.ok && result.kind === "benchmarks" && result.output) {
    return "Expand Raw CLI output below to see the available benchmarks.";
  }
  const details = result.output && result.diagnostics ? "Raw CLI output and CLI diagnostics"
    : result.output ? "Raw CLI output" : result.diagnostics ? "CLI diagnostics" : "";
  if (result.ok) return details ? "Expand " + details + " below to review what the CLI returned."
    : "The CLI completed without returning output.";
  return (details ? "Expand " + details + " below for details." : "The CLI returned no output or diagnostics.")
    + " Refresh the runtime or try again.";
}

export function quickCheckProgress(job,running="Waiting for the CLI to finish. You can use the other views while it runs.") {
  const pending=job.cancelPending||job.cancelRequested;
  return {pending,label:job.cancelRequested?"Stopping…":job.cancelPending?"Requesting cancellation…":"Cancel check",
    detail:job.cancelError||(job.cancelRequested?"Waiting for the check to stop.":job.cancelPending
      ?"Waiting for the cancellation request to be accepted.":running)};
}

export function operation(state) {
  const {job, result} = state;
  if (!job && !result) return "";
  if (job) {
    const {pending,label,detail}=quickCheckProgress(job);
    return '<section class="surface operation" aria-labelledby="operation-title" aria-busy="true"><div class="operation-head"><h2 id="operation-title" tabindex="-1">' + esc(checkList[job.kind].short)
      + '</h2><button type="button" class="button ghost" data-action="cancel" aria-disabled="'+pending+'">'+icon("stop")+'<span>'+label+'</span></button>'
      + '</div><progress aria-label="Check in progress"></progress><p class="quiet" id="quick-check-detail">'+esc(detail)+'</p></section>';
  }
  const hasMissing = result.report?.kind === "verify" && result.report.missing > 0;
  const separate=componentSummary(result.report);
  const outcome = result.cancelled ? "Cancelled" : separate?separate.title:hasMissing ? "Components not detected" : result.ok ? "Command finished" : "Check failed";
  return '<section class="surface operation" aria-labelledby="operation-title"><div class="operation-head"><h2 id="operation-title" tabindex="-1">' + esc(checkList[result.kind].short) + '</h2>' + badge(outcome,result.ok && !hasMissing ? "ok" : "gold") + '</div>'
    + '<p class="quiet">' + resultGuidance(result,hasMissing)
    + (Number.isInteger(result.exitCode) ? " Exit code: " + result.exitCode + "." : "") + '</p>'
    + (result.outputTruncated ? '<p class="quiet">The CLI output exceeded the capture limit. Partial output is shown without a structured summary.</p>' : '')
    + (result.diagnosticsTruncated ? '<p class="quiet">The CLI diagnostics exceeded the capture limit. Partial diagnostics are shown.</p>' : '')
    + reportSummary(result.report,state)
    + (result.output ? streamDisclosure("output","Raw CLI output") : '')
    + (result.diagnostics ? streamDisclosure("diagnostics","CLI diagnostics") : '')
    + '</section>';
}
export function canRunChecks(state) {
  return !state.wslSwitching && !needsWslReview(state) && !state.inferenceBusy && !state.hostBusy && !state.job && !state.checkCancellationPending && !state.handoff && !state.launching && !state.terminalReceipt && !state.probing && state.runtime.available === true;
}

export function checkStatus(state) {
  return banner(runtimeTitle(state), scopeName(state) + ": " + state.runtime.detail,
    refresh(state) + (state.runtime.available !== true ? go("Open guide","guide","ghost") : ""),state.startup === "error");
}

export const frameDiagnosticIntro = '<p class="quiet">Measure this window’s frame scheduling while you navigate or filter. A short capture stays local and does not record typed text.</p>';

export function frameDiagnosticsPanel() {
  return '<section id="frame-diagnostics" class="surface operation" aria-labelledby="frame-diagnostics-title">'
    + '<h2 id="frame-diagnostics-title" tabindex="-1">Frame diagnostics</h2>'
    + frameDiagnosticIntro
    + '<div class="actions"><button class="button ghost" type="button" data-frame-action="load">Measure frame timing</button></div>'
    + '<p class="quiet" role="status" id="frame-load-status"></p></section>';
}

export function checks(state) {
  return chapter("03","Operations","System checks","Check an installation, choose a workload, or review a change for this target.")
    +'<div id="check-runtime"></div><p id="checks-core-workspace"'+(nativeCoreSetup(state)?'':' hidden')+'>For Python-based tools: '+coreLink+'. Local inference does not require this workspace.</p><section class="surface summary" data-rocm-plan data-rocm-top-level aria-label="Matching ROCm dependency review" hidden><p role="status">Opening dependency review controls…</p></section><div class="quick-strip"><h2>Quick checks</h2><div class="actions">'
    +Object.entries(checkList).map(([key,item])=> button("Run "+item.short.toLowerCase(),"check",key,"ghost",item.icon,!canRunChecks(state))).join("")
    +'</div></div><div id="operation"></div><div id="host-operations-slot"></div>'+frameDiagnosticsPanel();
}

export const guideSteps = ["Choose where your tools run","Connect the Rusty Stack CLI","Check before you change","Install the stack"];
export const finalStep = guideSteps.length - 1;
export const systemBenchmarksConnected=state=>state.startup==="ready"&&!state.probing&&
  !state.wslSwitching&&!needsWslReview(state)&&state.runtime?.available===true;


function platformInstructions(state) {
  if (state.platform === "windows") return '<li>Existing WSL 2 uses the default Linux distribution in <strong>Windows Subsystem for Linux</strong>. It does not see native Windows installs, and the app does not enable WSL or install a distribution.</li>'
    + '<li>Open <strong>Start</strong>, search for <strong>PowerShell</strong>, and open it normally. Type <code>wsl --list --verbose</code> and press Enter. Confirm the default distribution is marked with <code>*</code> and its version is <code>2</code>.</li>'
    + '<li>If no WSL 2 distribution is ready, switch the execution target to Windows (this PC) instead.</li>'
    + '<li>On the next step, choose <strong>Review WSL connection</strong> before this app starts a check. Switching the view is not permission to start a Linux distribution.</li>'
    + '<li>For the rest of the WSL steps use the existing Linux distribution’s terminal, not PowerShell. Retest here after changing distributions.</li>';
  if (state.sandbox === "flatpak") return '<li>The Flatpak is the desktop interface. Cargo, the Rusty Stack CLI and your ML tools belong on the <strong>Linux host</strong>, outside the app sandbox.</li>'
    + '<li>From your desktop’s applications menu, search for <strong>Terminal</strong> and open it normally. If Flatpak policy blocks handoff, you can still type the commands shown here into that terminal. Do not loosen the sandbox just to make the app connect.</li>';
  return '<li>Open your desktop’s applications menu, search for <strong>Terminal</strong>, and open it in the same user account as Rusty Stack.</li><li>Checking or installing software in a different account or environment can return a different result. Use your normal account, not a root shell.</li>';
}
export function guidePlatformList(state) {
  if (state.platform!=="linux" && state.platform!=="windows") return "";
  return platformInstructions(state) + '<li>Try <code>pwd</code> in the Linux terminal. It prints the current folder without changing anything. You will need an internet connection and free disk space for the downloads later, not for this test.</li>';
}

export function guideTerminalNote(state,action) {
  if (needsWslReview(state)) return "Review the WSL connection before asking Desktop to prepare a command. You can still run the printed examples in your own Linux terminal.";
  if (action === "setup" && !terminalAvailable(state,action) && !state.probing) {
    return "Automatic handoff needs both Cargo and a supported terminal. You can still run the command in your target terminal.";
  }
  if (action === "install" && !terminalAvailable(state,action)) {
    return "Review the selected destination for manual instructions. Opening a terminal from Desktop requires a detected CLI and terminal.";
  }
  return terminalWait(state);
}

function guideNote(state,action) {
  const text = guideTerminalNote(state,action);
  return '<p id="guide-terminal-note" class="small-copy"' + (text ? '' : ' hidden') + '>' + esc(text) + '</p>';
}

function guideBody(state, step, installDefault) {
  if(nativeCoreSetup(state)){
    const link='<div class="actions">'+coreLink+'</div>';
    if(step===0)return '<p class="quiet">This desktop app works on your Linux computer. You can prepare a Python workspace or set up the supported local inference runtime without first installing the command-line app.</p><ul id="guide-platform-list"><li>Opening the guide changes nothing. Each supported setup step shows its own review, outcome and next check.</li></ul>';
    if(step===1)return '<p class="quiet">For Python tools, check whether you can prepare the separate named workspace <code>desktop-workspace</code>. Desktop uses local Python and does not change your global environment.</p>'+link+'<p class="small-copy">For text inference, the First Answer walkthrough prepares Rusty Llama separately; Python setup is not required.</p>'+firstAnswerLink;
    if(step===2)return '<p class="quiet">Check the exact component you intend to use. A prepared Python workspace is not a GPU or package test. In older CLI reports, “ML Stack Core” refers to a legacy Python wrapper, not to all the modern tools.</p><div class="actions"><a class="button secondary" href="#core-setup">Check Core components</a>'+go("Go to checks","checks","ghost","pulse")+'</div>';
    return '<p class="quiet">Prepare Python for Python-based tools, or follow First Answer for a local model. Review and confirm each change in the app. Neither step installs the whole ROCm stack.</p>'+link+'<p class="small-copy">Other components may not yet have a native installer. The separate command-line application remains available for those workflows.</p>';
  }
  switch (step) {
    case 0: {
      const tips=guidePlatformList(state);
      return (state.platform==="windows"?windowsTargetPicker(state.windowsTarget):'')+'<p class="quiet">A terminal is a window where you type a command and press Enter to run it. First, open the one that will run your ML tools. The app does not install drivers, Rust, or WSL on launch.</p>'
        + '<ul id="guide-platform-list"'+(tips?"":" hidden")+'>'+tips+'</ul>';
    }
    case 1: return '<p class="quiet">CLI means command-line interface: the Rusty Stack tool you can run by name in the terminal. It inspects and installs your ML tools. Cargo, Rust’s package manager, installs the CLI when it is missing.</p>'
      + '<ul><li>In the target terminal, run <code>cargo --version</code>. If Cargo is missing, enter <code>rust-lang.org/tools/install/</code> in your browser and follow the Linux or WSL instructions inside that same environment. Reopen its terminal and try the version check again.</li>'
      + '<li>Use <code>cargo install rusty-stack --locked</code>, or open the terminal below. It can take several minutes. Leave the terminal open until Cargo finishes.</li>'
      + '<li>If Cargo says it cannot find a compiler or other system dependencies, read its error before retrying. Once installed, try <code>rusty-stack --version</code> in the same terminal, then refresh the connection here.</li></ul>'
      + banner(runtimeTitle(state),state.runtime.detail,launch(state,"setup","Set up the CLI","primary") + refresh(state))
      + guideNote(state,"setup");
    case 2: return '<p class="quiet">A read-only check tells you which tools the CLI sees without installing or updating anything.</p>'
      + '<ul><li>Use <strong>Scan for updates</strong> to see available updates. The CLI may write a diagnostic log or check a configured update manifest. You can cancel if it takes too long.</li>'
      + '<li>Use <strong>Verify installed tools</strong> to check what is already present. Missing components can be normal on a fresh machine. Read the actual result before you install.</li>'
      + '<li>If detection fails, confirm the CLI works in the target terminal, then refresh the result. On Windows, check the default WSL distribution; on Flatpak, use the Linux host.</li></ul>'
      + '<div class="actions">' + go("Go to checks","checks","ghost","pulse") + '</div>';
    default: {
      const destination=installDefault?.kind==="named"?"named environment <code>"+esc(installDefault.name)+"</code>"
        :installDefault?.kind==="managedGlobal"?"Rusty-managed default":null;
      return '<p class="quiet">When you are ready, review how to start Rusty Stack’s interactive installer. Its prompts explain what will be installed and can request administrator approval for host tools.</p>'
        + '<ul><li>To use a different environment without changing the default in Preferences, open <strong>Choose install environment</strong>. In System checks, select the environment and choose <strong>Review install plan</strong> on that page.</li>'
        + '<li><strong>Open stack installer</strong> here uses the install default from Preferences'
        + (destination?': <strong>'+destination+'</strong>':"")
        + '. The Rusty-managed default is a Python environment under your account, not a system-wide Python install.</li>'
        + '<li>Review the choices in the terminal before proceeding. If it fails or closes, reopen the review and check what remains. Run verification after installation. For later updates, select components in the library and review the final choices in the terminal.</li></ul>'
        + '<div class="actions">' + launch(state,"install","Open stack installer")
        + '<a class="button secondary" href="#checks" data-guide-install-target>'+icon("arrow")+'Choose install environment</a></div>'
        + guideNote(state,"install");
    }
  }
}
export function guide(state,installDefault=null,saveFailed=false) {
  const step = state.guide.step;
  const routeSteps=guideTitles(state);
  return chapter("04","Field guide","Guided setup","Start from scratch, or jump to the step you need. Rusty Stack remembers your place for this target.")
    + guideControls(routeSteps,step,"host-guide-step",button("Pause guide","action","skip","ghost"))
    + '<div class="guide-layout"><ol class="surface guide-steps" aria-label="Guide steps">'
    + routeSteps.map((label,index) => '<li><button class="step-link" type="button" data-step="' + index + '"' + (index === step ? ' aria-current="step"' : '') + '><span class="step-no">0' + (index + 1) + '</span><span>' + label + '</span></button></li>').join("")
    + '</ol><section class="surface guide-card" aria-labelledby="guide-step-title"'+(step===0?' data-guide-first':'')+'>'
    + '<p class="step-label">STEP 0' + (step + 1) + ' / 0' + guideSteps.length + '</p><h2 id="guide-step-title" tabindex="-1">' + routeSteps[step] + '</h2>'
    + (saveFailed?hostGuideStorage():"")
    + '<div id="guide-checkpoint" hidden><p id="guide-checkpoint-status" class="quiet"></p>'
    + '<button type="button" class="button ghost" data-action="guide-retry" hidden>Retry desktop connection</button></div>'
    + guideBody(state,step,installDefault) + '<div class="actions">'
    + (step ? button("Back","step",String(step - 1),"ghost","back") : "")
    + (step < finalStep ? button("Continue","step",String(step + 1),"primary","arrow") : button("Finish guide","action","finish","primary"))
    + button("Skip for now","action","skip","ghost") + '</div>'
    + (step===finalStep ? '<p class="first-answer-next">Optional next lesson · '+firstAnswerLink+'</p>'
      +'<p id="guide-benchmark-next" class="small-copy"'+(systemBenchmarksConnected(state)?"":" hidden")+'>With the connected CLI backend, you can optionally <a href="#checks">open System checks and review the guided four-workload benchmark sequence</a> inside the app. Opening Checks does not start a workload.</p>'
      +'<p id="guide-benchmark-unavailable" class="small-copy"'+(systemBenchmarksConnected(state)?" hidden":"")+'>The existing System checks benchmarks require a connected CLI backend. They are unavailable for this target right now.</p>' : '')
    + '</section></div>';
}
