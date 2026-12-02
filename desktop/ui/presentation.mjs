export const routes = ["overview", "components", "checks", "guide"];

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
const chars = {"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"};
export const esc = (text) => String(text ?? "").replace(/[&<>"']/g, ch => chars[ch]);
const button = (label, action, key, type = "secondary", symbol = "", disabled = false) => '<button type="button" class="button ' + type + '" data-' + action + '="' + key + '"' + (disabled ? ' disabled' : '') + '>' + (symbol ? icon(symbol) : '') + label + '</button>';
const go = (label, path, type = "secondary", symbol = "") => '<a class="button ' + type + '" href="#' + path + '">' + (symbol ? icon(symbol) : '') + label + '</a>';
const box = (symbol, tone = "") => '<span class="icon-box ' + tone + '">' + icon(symbol) + '</span>';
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
export const terminalActions = {
  setup: { title: "Set up the CLI in a terminal", command: "cargo install rusty-stack --locked" },
  install: { title: "Start the stack installer", command: "rusty-stack install --global" },
  update: { title: "Review updates in a terminal", command: "rusty-stack update" }
};

const heading = (area, title, description) => '<header class="page-head"><p class="eyebrow">' + area + '</p><h1 id="page-title">' + title + '</h1><p>' + description + '</p></header>';
export function banner(title, details, extras = "", error = false) {
  return '<div class="banner' + (error ? ' error' : '') + '"' + (error ? ' role="alert"' : '') + '>' + icon("info") + '<div><strong>' + esc(title) + '</strong><p>' + esc(details) + '</p>' + (extras ? '<div class="actions">' + extras + '</div>' : '') + '</div></div>';
}

export function windowsTargetPicker(selected,disabled=false) {
  return '<label class="native-target-picker">Execution target <select id="windows-execution-target"'
    +(disabled?' disabled':'')+'><option value="native"'+(selected==="native"?' selected':'')+'>Windows (this PC)</option>'
    +'<option value="wsl2"'+(selected==="wsl2"?' selected':'')+'>Existing WSL 2</option></select></label>';
}

export function scopeName(state) {
  if (state.platform === "windows") return state.windowsTarget==="wsl2" ? "Default WSL distribution" : "This Windows PC";
  if (state.sandbox === "flatpak") return "Linux host";
  return state.platform === "linux" ? "This Linux machine" : "Workstation";
}

export function runtimeTitle(state) {
  if (state.startup === "error") return "Desktop connection unavailable";
  if (state.probing) return "Detecting CLI…";
  if (state.runtime.available) return "CLI detected";
  if (state.runtime.available === false) return "CLI not detected";
  return "Runtime not checked";
}

function terminalAvailable(state, action) {
  return !state.probing && state.capabilities.terminal === true
    && (action === "setup" ? state.capabilities.cargo === true : state.runtime.available === true);
}

export function canLaunch(state, action) {
  return terminalAvailable(state,action) && !state.job && !state.launching && !state.terminalReceipt;
}

function terminalWait(state) {
  if (state.job) return "Finish or cancel the current check before opening a terminal.";
  if (state.launching || state.terminalReceipt) return "Finish the active terminal launch before starting another.";
  return "";
}

export const refreshLabel = state => state.probing ? "Detecting…" : "Refresh connection";
export const refreshDisabled = state => state.probing || state.startup === "loading";
const refresh = state => button(refreshLabel(state),"action","refresh","ghost","refresh",refreshDisabled(state));
const launch = (state, action, label, kind = "primary", blocked = false) => button(label, "terminal", action, kind, "terminal", blocked || !canLaunch(state, action));

function shortcut(route, symbol, tone, label, copy, copyId = "") {
  return '<a class="surface shortcut" href="#' + route + '">' + box(symbol,tone) + '<span><strong>' + label + '</strong><span class="small-copy"' + (copyId ? ' id="' + esc(copyId) + '"' : '') + '>' + copy + '</span></span><span class="arrow">' + icon("arrow") + '</span></a>';
}
export const overviewCatalogLabel = state => state.catalog.length ? state.catalog.length + " entries in the bundled catalog" : "Software and tooling";
export const runtimeBadgeClass = state => "badge " + (state.runtime.available === true ? "ok" : state.runtime.available === false ? "gold" : "neutral");

export function overview(state) {
  const guideText = state.guide.finished ? "Reopen the guide" : state.guide.skipped || state.guide.step > 0 ? "Resume guided setup" : "Open guided setup";
  return '<section class="hero" aria-labelledby="page-title"><img class="hero-art" src="./atelier.svg" width="602" height="420" alt="">'
    + '<div class="hero-content"><p class="eyebrow">RUSTY STACK / WORKSPACE</p><h1 id="page-title">Your ML workstation.</h1>'
    + '<p>Set up your local stack, explore components, and check what’s running where you work.</p><div class="actions">'
    + go(guideText,"guide","primary","compass") + go("Browse components","components","secondary") + '</div></div><span class="hero-mark" aria-hidden="true">FIG. 01 / COMPUTE MODULE</span></section>'
    + '<div class="dashboard"><section class="surface summary"><div class="summary-head">' + box("terminal","red") + '<span id="overview-runtime-state" class="' + runtimeBadgeClass(state) + '">' + esc(runtimeTitle(state)) + '</span>'
    + '</div><div><h2>Runtime connection</h2><p id="overview-runtime-description" class="quiet">' + esc(state.runtime.detail) + '</p></div>'
    + '<div class="actions">' + refresh(state) + go("View checks","checks","ghost") + '</div></section>'
    + '<section class="surface summary"><div class="summary-head">' + box("compass","gold") + badge(state.guide.finished ? "Guide complete" : "Step " + (state.guide.step+1) + " of " + guideSteps.length, "gold")
    + '</div><div><h2>' + (state.guide.finished ? "Verify what’s installed" : guideSteps[state.guide.step]) + '</h2><p class="quiet">'
    + (state.guide.finished ? "Finishing the guide does not install the stack. Use the installation check to see what the CLI detects."
      : state.guide.skipped || state.guide.step>0 ? "The guide will reopen at this step. You can still browse the catalog or run checks."
      : "Start with the terminal for your machine. The guide explains the prerequisites before you install anything.")
    + '</p></div><p class="summary-note"><span class="eyebrow">' + (state.guide.finished ? "FOLLOW-UP" : "GUIDED SETUP") + '</span> '
    + (state.guide.finished ? "Verification does not install components." : "You can skip or return at any time.") + '</p></section></div>'
    + '<div class="section-title"><h2>At your fingertips</h2><span class="small-copy">Start with a read-only check or plan your next update.</span></div>'
    + '<div class="shortcuts">' + shortcut("components","layers","","Component library",overviewCatalogLabel(state),"overview-catalog-count")
    + shortcut("checks","pulse","red","Workstation checks","Inspect updates, verification, and available benchmarks") + '</div>';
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
      const [,label,symbol,style] = categoryInfo(item.category);
      const title = titleFor(item);
      const search = (item.id + " " + title + " " + label).toLowerCase();
      return {item,title,label,symbol,style,search};
    });
    catalogIndexes.set(catalog,entries);
  }
  return entries;
}

export function catalogCards(entries, selected) {
  return entries.map(({item,title,label,symbol,style}) => {
    const facts = [
      item.dependencies.length ? "Requires " + item.dependencies.join(", ") : "",
      item.exclusiveGroup ? "Alternative in " + item.exclusiveGroup : "",
      item.minRocmVersion ? "Catalog requires ROCm " + item.minRocmVersion + " or later" : ""
    ].filter(Boolean);
    return '<article class="surface component"><div class="component-head">' + box(symbol,style)
      + '<div class="component-name"><h2>' + esc(title) + '</h2><span class="small-copy mono">' + esc(item.id) + '</span></div>'
      + '<label class="checkbox-hit"><input type="checkbox" aria-label="Select ' + esc(title) + ' for review" data-component="' + esc(item.id) + '"' + (selected.has(item.id) ? ' checked' : '') + '></label></div>'
      + (facts.length ? '<p class="facts">' + esc(facts.join(" · ")) + '</p>' : '')
      + '<div class="tags">' + badge(label,"neutral") + badge(item.version || "Unspecified","neutral") + badge(item.validationTier || "Unspecified",item.validationTier === "Validated" ? "ok" : "gold")
      + '</div></article>';
  }).join("");
}
function catalogBar(state) {
  const count = state.selected.size;
  return '<span class="quiet" role="status"><span id="selection-count">' + count + ' selected' + (count ? ' across all filters' : '') + '</span><strong id="selection-conflict"></strong></span>'
    + '<div class="actions">' + button("Clear selection","action","clear","ghost","",!count) + launch(state,"update","Review updates","primary",!count) + '</div>';
}
export function catalogNotice(state) {
  return state.startup !== "ready" ? banner("Waiting for the desktop catalog", state.runtime.detail, refresh(state))
    : !terminalAvailable(state,"update") ? banner("You can browse without the CLI", "Connect a Rusty Stack CLI and a terminal to review selected updates.", go("Open guided setup","guide","ghost"))
    : terminalWait(state) ? banner("Terminal action paused",terminalWait(state)) : "";
}

export function components(state,cards) {
  return heading("COMPONENT LIBRARY", "Explore components.", "Browse the bundled manifest. Catalog versions and validation tiers are not claims about what is installed on this machine.")
    + '<div class="tool-strip"><div class="search"><label for="catalog-search">Search components</label><div class="searchbox">' + icon("search") + '<input id="catalog-search" aria-controls="catalog-list" type="search" maxlength="100" placeholder="For example, PyTorch" value="' + esc(state.query) + '"></div></div>'
    + '<div class="filter"><label for="catalog-category">Category</label><select id="catalog-category" aria-controls="catalog-list"><option value="">All categories</option>'
    + categories.map(([key,label]) => '<option value="' + key + '"' + (state.category === key ? ' selected' : '') + '>' + label + '</option>').join("")
    + '</select></div></div><div class="catalog-bar" id="catalog-bar">' + catalogBar(state)
    + '</div><div class="catalog-grid" id="catalog-list">' + cards + '<p class="surface empty" id="catalog-empty" hidden></p></div>'
    + '<div class="spaced-banner" id="catalog-status" hidden></div>';
}


function reportSummary(report) {
  if (!report) return "";
  if (report.kind === "verify") {
    const label = report.detected + " detected · " + report.missing + " missing";
    return '<p class="report-count">' + label + '</p><ul class="report-list" aria-label="Verified components">' + report.items.map(item =>
      '<li><span>' + esc(item.label) + '</span>' + badge(item.installed ? "Detected" : "Not detected",item.installed ? "ok" : "gold") + '</li>').join("") + '</ul>';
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

export function operation(state) {
  const {job, result} = state;
  if (!job && !result) return "";
  if (job) return '<section class="surface operation" aria-labelledby="operation-title" aria-busy="true"><div class="operation-head"><h2 id="operation-title">' + esc(checkList[job.kind].short)
      + '</h2>' + button(job.cancelPending ? "Stopping…" : "Cancel check","action","cancel","ghost","stop",job.cancelPending || job.cancelRequested) + '</div><progress aria-label="Check in progress"></progress>'
      + '<p class="quiet">' + esc(job.cancelError || (job.cancelPending || job.cancelRequested ? "Waiting for the check to stop." : "Waiting for the CLI to finish. You can use the other views while it runs.")) + '</p></section>';
  const hasMissing = result.report?.kind === "verify" && result.report.missing > 0;
  const outcome = result.cancelled ? "Cancelled" : hasMissing ? "Components not detected" : result.ok ? "Command finished" : "Check failed";
  return '<section class="surface operation" aria-labelledby="operation-title"><div class="operation-head"><h2 id="operation-title">' + esc(checkList[result.kind].short) + '</h2>' + badge(outcome,result.ok && !hasMissing ? "ok" : "gold") + '</div>'
    + '<p class="quiet">' + resultGuidance(result,hasMissing)
    + (Number.isInteger(result.exitCode) ? " Exit code: " + result.exitCode + "." : "") + '</p>'
    + (result.outputTruncated ? '<p class="quiet">The CLI output exceeded the capture limit. Partial output is shown without a structured summary.</p>' : '')
    + (result.diagnosticsTruncated ? '<p class="quiet">The CLI diagnostics exceeded the capture limit. Partial diagnostics are shown.</p>' : '')
    + reportSummary(result.report)
    + (result.output ? streamDisclosure("output","Raw CLI output") : '')
    + (result.diagnostics ? streamDisclosure("diagnostics","CLI diagnostics") : '')
    + '</section>';
}
export function canRunChecks(state) {
  return !state.job && !state.launching && !state.probing && state.runtime.available === true;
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
  return heading("RUNTIME & ACTIVITY","Check your workstation.","These checks inspect the CLI’s target environment without installing or updating components.")
    + '<div id="check-runtime"></div><div class="check-grid">' + Object.entries(checkList).map(([key,item]) => '<section class="surface check">' + box(item.icon,item.tone)
      + '<h2>' + item.title + '</h2><p class="quiet">' + item.description + '</p>' + button("Run " + item.short.toLowerCase(),"check",key,"secondary","arrow",!canRunChecks(state)) + '</section>').join("") + '</div>'
    + '<div id="operation"></div>'+frameDiagnosticsPanel();
}

const guideSteps = ["Choose where your tools run","Connect the Rusty Stack CLI","Check before you change","Install the stack"];
export const finalStep = guideSteps.length - 1;

function platformInstructions(state) {
  if (!state.platform) return '<li>Rusty Stack could not detect the platform. Refresh the connection from Overview before choosing a target.</li>';
  if (state.platform === "windows") return '<li>Existing WSL 2 uses the default Linux distribution in <strong>Windows Subsystem for Linux</strong>. It does not see native Windows installs, and the app does not enable WSL or install a distribution.</li>'
    + '<li>Open <strong>Start</strong>, search for <strong>PowerShell</strong>, and open it normally. Type <code>wsl --list --verbose</code> and press Enter. Confirm the default distribution is marked with <code>*</code> and its version is <code>2</code>.</li>'
    + '<li>If no WSL 2 distribution is ready, switch the execution target to Windows (this PC) instead.</li>'
    + '<li>For the rest of the WSL steps use the existing Linux distribution’s terminal, not PowerShell. Retest here after changing distributions.</li>';
  if (state.sandbox === "flatpak") return '<li>The Flatpak is the desktop interface. Cargo, the Rusty Stack CLI and your ML tools belong on the <strong>Linux host</strong>, outside the app sandbox.</li>'
    + '<li>From your desktop’s applications menu, search for <strong>Terminal</strong> and open it normally. If Flatpak policy blocks handoff, you can still type the commands shown here into that terminal. Do not loosen the sandbox just to make the app connect.</li>';
  return '<li>Open your desktop’s applications menu, search for <strong>Terminal</strong>, and open it in the same user account as Rusty Stack.</li><li>Checking or installing software in a different account or environment can return a different result. Use your normal account, not a root shell.</li>';
}
export function guidePlatformList(state) {
  return platformInstructions(state) + '<li>Try <code>pwd</code> in the Linux terminal. It prints the current folder without changing anything. You will need an internet connection and free disk space for the downloads later, not for this test.</li>';
}

export function guideTerminalNote(state,action) {
  if (action === "setup" && !terminalAvailable(state,action) && !state.probing) {
    return "Automatic handoff needs both Cargo and a supported terminal. You can still run the command in your target terminal.";
  }
  if (action === "install" && !terminalAvailable(state,action)) {
    return "The app needs a detected CLI and terminal for handoff. You can run the shown command in the target terminal yourself.";
  }
  return terminalWait(state);
}

function guideNote(state,action) {
  const text = guideTerminalNote(state,action);
  return '<p id="guide-terminal-note" class="small-copy"' + (text ? '' : ' hidden') + '>' + esc(text) + '</p>';
}

function guideBody(state, step) {
  switch (step) {
    case 0: return (state.platform==="windows"?windowsTargetPicker(state.windowsTarget):'')+'<p class="quiet">A terminal is a window where you type a command and press Enter to run it. First, open the one that will run your ML tools. The app does not install drivers, Rust, or WSL on launch.</p><ul id="guide-platform-list">'
      + guidePlatformList(state) + '</ul>';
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
    default: return '<p class="quiet">When you are ready, open Rusty Stack’s interactive installer. Its prompts explain what will be installed and can request administrator approval for host tools.</p>'
      + '<ul><li>The app opens <code>rusty-stack install --global</code> in a terminal. “Global” means the Rusty Stack managed default environment in your account, not that the desktop app runs as administrator.</li>'
      + '<li>Use the terminal to review choices before proceeding. If it fails or you close it, reopen it to see whether setup still needs to run. Run verification afterward to check the result.</li>'
      + '<li>To update later, browse components, select what you want to review, and confirm the final choices in the terminal.</li></ul>'
      + '<div class="actions">' + launch(state,"install","Open stack installer") + go("Browse components","components","ghost","layers") + '</div>'
      + guideNote(state,"install");
  }
}
export function guide(state) {
  const step = state.guide.step;
  return heading("START HERE","Set up your stack.","Start from scratch, or jump to the step you need. Your place in the guide stays on this device.")
    + '<div class="guide-layout"><ol class="surface guide-steps" aria-label="Guide steps">'
    + guideSteps.map((label,index) => '<li><button class="step-link" type="button" data-step="' + index + '"' + (index === step ? ' aria-current="step"' : '') + '><span class="step-no">0' + (index + 1) + '</span><span>' + label + '</span></button></li>').join("")
    + '</ol><section class="surface guide-card" aria-labelledby="guide-step-title">'
    + '<p class="step-label">STEP 0' + (step + 1) + ' / 0' + guideSteps.length + '</p><h2 id="guide-step-title" tabindex="-1">' + guideSteps[step] + '</h2>'
    + guideBody(state,step) + '<div class="actions">'
    + (step ? button("Back","step",String(step - 1),"ghost","back") : "")
    + (step < finalStep ? button("Continue","step",String(step + 1),"primary","arrow") : button("Finish guide","action","finish","primary"))
    + button("Skip for now","action","skip","ghost") + '</div></section></div>';
}
