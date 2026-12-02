import {parseCheckReport} from "./reports.mjs";
import {banner, canLaunch, catalogCards, checkList, checks, components, esc, finalStep, guide, icon, overview, routes, runtimeTitle, scopeName, terminalActions} from "./presentation.mjs";

const view = document.getElementById("view");
const modal = document.getElementById("confirmation");
const announcement = document.getElementById("announcement");
const storeKey = "rusty-stack.guide.v1";
const invoke = (command, args) => {
  const core = window.__TAURI__?.core;
  if (typeof core?.invoke !== "function") return Promise.reject("This page is not connected to the Rusty Stack Desktop runtime.");
  return core.invoke(command, args);
};

function readGuide() {
  const defaults = {step:0, skipped:false, finished:false};
  try {
    const raw = localStorage.getItem(storeKey);
    if (!raw || raw.length > 150) return defaults;
    const saved = JSON.parse(raw);
    if (!Number.isInteger(saved?.step) || saved.step < 0 || saved.step > finalStep) return defaults;
    return {step:saved.step, skipped:saved.skipped === true, finished:saved.finished === true};
  } catch { return defaults; }
}
function saveGuide() {
  try { localStorage.setItem(storeKey, JSON.stringify(state.guide)); }
  catch { /* Setup can still run in this session if persistent storage is unavailable. */ }
}

const state = {
  view: routeFromLocation(),
  startup: "loading",
  platform: null,
  sandbox: null,
  version: "",
  runtime: {available:null, detail:"Waiting for the desktop runtime."},
  capabilities: {terminal:false, cargo:false},
  catalog: [],
  selected: new Set(),
  query: "",
  category: "",
  guide: readGuide(),
  probing: false,
  job: null,
  result: null,
  handoff: null,
  launching: false,
  notice: null
};

function routeFromLocation() {
  const requested = location.hash.slice(1);
  return routes.includes(requested) ? requested : "overview";
}

function focusIdentity() {
  const node = document.activeElement;
  if (!view.contains(node) || node === view) return null;
  const key = Object.keys(node.dataset).find(k => ["action","check","step","terminal","component"].includes(k));
  if (key) return {selector:"[data-" + key + '="' + CSS.escape(node.dataset[key]) + '"]'};
  if (!node.id) return null;
  return {selector:"#" + CSS.escape(node.id)};
}

function refocus(saved) {
  if (!saved) return;
  const node = view.querySelector(saved.selector);
  if (node && !node.disabled) node.focus({preventScroll:true});
  else view.focus({preventScroll:true});
}

const views = {overview,components,checks,guide};
function render() {
  const saved = focusIdentity();
  document.querySelectorAll("[data-route]").forEach(link => {
    if (link.dataset.route === state.view) link.setAttribute("aria-current","page");
    else link.removeAttribute("aria-current");
  });
  document.getElementById("platform").textContent = state.platform === "windows" ? "Windows / WSL"
    : state.platform === "linux" ? (state.sandbox === "flatpak" ? "Linux / Flatpak" : "Linux workstation") : "Workstation";
  document.getElementById("desktop-version").textContent = state.version ? "Desktop " + state.version : "Rusty Stack";
  document.getElementById("connection").dataset.state = state.probing ? "loading" : state.runtime.available === true ? "available" : state.runtime.available === false ? "unavailable" : "loading";
  document.getElementById("connection-label").textContent = runtimeTitle(state);
  view.innerHTML = views[state.view](state);
  if (state.notice) view.insertAdjacentHTML("afterbegin", '<div class="spaced-notice">' + banner(state.notice.title,state.notice.detail,
    '<button type="button" class="button ghost" data-action="dismiss">Dismiss notice</button>') + '</div>');
  refocus(saved);
}

function announce(text) {
  announcement.textContent = text;
}

function navigate(target) {
  if (state.view === target) {
    view.focus({preventScroll:true});
  } else {
    location.hash = target;
  }
}
window.addEventListener("hashchange", () => {
  const next = routeFromLocation();
  if (next === state.view) return;
  state.view = next;
  render();
  window.scrollTo(0,0);
  view.focus({preventScroll:true});
});

function displayError(err, fallback) {
  const text = typeof err === "string" ? err : err instanceof Error ? err.message : "";
  return text.trim() || fallback;
}

function useProbe(result) {
  state.runtime = result.runtime;
  state.capabilities = result.capabilities;
}

async function connect() {
  state.startup = "loading";
  state.runtime = {available:null, detail:"Waiting for the desktop runtime."};
  render();
  try {
    const context = await invoke("startup");
    state.startup = "ready";
    state.platform = context.platform;
    state.sandbox = context.sandbox;
    state.version = context.version;
    state.catalog = context.catalog;
    state.runtime = context.runtime;
    state.capabilities = {...state.capabilities, ...context.capabilities};
    const probing = refresh(); // Commits the first catalog-backed view before starting host detection.
    await new Promise(resolve => requestAnimationFrame(resolve));
    const componentCount = new Set(state.catalog.map(item => item.id)).size;
    try { await invoke("ui_ready",{componentCount}); }
    catch (err) { console.error(displayError(err,"Could not signal native desktop readiness.")); }
    await probing;
  } catch (err) {
    state.startup = "error";
    state.runtime = {available:false,detail:displayError(err,"Could not open a desktop connection.")};
    render();
    announce("Desktop connection unavailable.");
  }
}

async function refresh() {
  if (state.probing) return;
  if (state.startup !== "ready") {
    if (state.startup === "error") await connect();
    return;
  }
  state.probing = true;
  state.runtime = {available:null,detail:"Looking for Cargo, a supported terminal and Rusty Stack in the target environment."};
  render();
  try {
    useProbe(await invoke("probe_runtime"));
  } catch (err) {
    state.runtime = {available:false,detail:displayError(err,"Runtime detection failed. Try refreshing.")};
    state.capabilities = {terminal:false,cargo:false};
  } finally {
    state.probing = false;
    render();
    announce(runtimeTitle(state) + ".");
  }
}

function renderSelection() {
  const bar = document.getElementById("catalog-bar");
  if (!bar) return;
  const count = document.getElementById("selection-count");
  count.textContent = state.selected.size + " selected" + (state.selected.size ? " across all filters" : "");
  const clear = bar.querySelector('[data-action="clear"]');
  const review = bar.querySelector('[data-terminal="update"]');
  clear.disabled = !state.selected.size;
  review.disabled = !state.selected.size || !canLaunch(state,"update");
}
function renderCatalog() {
  const list = document.getElementById("catalog-list");
  if (list) list.innerHTML = catalogCards(state);
}

async function runCheck(kind) {
  if (!Object.hasOwn(checkList,kind) || state.job || state.probing || state.runtime.available !== true) return;
  const job = {kind,cancelPending:false,cancelled:false,cancelError:"", cancellation:null};
  state.job = job;
  state.result = null;
  render();
  announce(checkList[kind].short + " started.");
  let result;
  try {
    const response = await invoke("run_check",{kind});
    result = {ok:response.ok === true, output:String(response.output ?? ""), diagnostics:String(response.diagnostics ?? ""),
      truncated:response.truncated === true, exitCode:response.exitCode};
  } catch (err) {
    result = {ok:false, output:"", diagnostics:displayError(err,"The CLI did not run successfully."), exitCode:null};
  }
  if (job.cancellation) await job.cancellation;
  state.job = null;
  state.result = job.cancelled ? {kind,ok:false,output:"",exitCode:null,cancelled:true} : {kind,...result,report:result.truncated ? null : parseCheckReport(kind,result.output)};
  render();
  announce(checkList[kind].short + (job.cancelled ? " cancelled." : state.result.report || result.ok ? " finished." : " failed."));
}

function cancelCheck() {
  const job = state.job;
  if (!job || job.cancelPending || job.cancelled) return;
  job.cancelPending = true;
  job.cancelError = "";
  render();
  job.cancellation = invoke("cancel_check").then(accepted => {
    job.cancelled = accepted === true;
    if (!job.cancelled) job.cancelError = "The check may already be finishing.";
  }, err => {
    job.cancelError = displayError(err,"The check could not be cancelled.");
  }).finally(() => {
    job.cancelPending = false;
    render();
    if (job.cancelError) announce(job.cancelError);
  });
}

function confirmTerminal(action, origin) {
  if (!Object.hasOwn(terminalActions,action) || !canLaunch(state,action) || modal.open || state.launching) return;
  const components = action === "update" ? state.catalog.map(item => item.id).filter(id => state.selected.has(id)) : [];
  if (action === "update" && !components.length) return;
  state.handoff = {action, components, origin, focus:focusIdentity()};
  const details = terminalActions[action];
  const command = [details.command,...components].join(" ");
  modal.innerHTML = '<h2 id="dialog-title">' + details.title + '</h2><p id="dialog-body">Rusty Stack will open a terminal in ' + esc(scopeName(state).toLowerCase()) + '. Review the command and follow the steps there. Opening a terminal does not verify that the work finished.</p>'
    + '<pre class="output" tabindex="0" role="region" aria-label="Command"><code>' + esc(command) + '</code></pre><p id="terminal-error" class="quiet" hidden role="alert"></p>'
    + '<div class="actions"><button type="button" class="button ghost" data-dialog="close" autofocus>Cancel</button><button type="button" class="button primary" data-dialog="launch">' + icon("terminal") + 'Open terminal</button></div>';
  modal.showModal();
}

async function launchTerminal() {
  const handoff = state.handoff;
  if (!handoff || state.launching) return;
  const {action,components} = handoff;
  const launchButton = modal.querySelector('[data-dialog="launch"]');
  const closeButton = modal.querySelector('[data-dialog="close"]');
  const error = modal.querySelector("#terminal-error");
  state.launching = true;
  launchButton.disabled = true;
  closeButton.disabled = true;
  error.hidden = true;
  launchButton.textContent = "Opening terminal…";
  try {
    await invoke("open_terminal",{action,components});
    state.notice = {title:"Handed off to a terminal",detail:"Follow the prompts there. When it finishes, use Workstation checks to see the result."};
    modal.close();
    render();
    announce("Handed off to a terminal.");
  } catch (err) {
    error.textContent = displayError(err,"Unable to open a terminal. You can run the shown command manually.");
    error.hidden = false;
    launchButton.innerHTML = icon("terminal") + "Open terminal";
    launchButton.disabled = false;
    closeButton.disabled = false;
    launchButton.focus();
  } finally {
    state.launching = false;
  }
}
modal.addEventListener("cancel", event => {
  if (state.launching) event.preventDefault();
});
modal.addEventListener("close", () => {
  const handoff = state.handoff;
  state.handoff = null;
  if (handoff?.origin.isConnected) handoff.origin.focus({preventScroll:true});
  else if (handoff?.focus) refocus(handoff.focus);
  else view.focus({preventScroll:true});
});

function handleAction(action) {
  if (action === "refresh") void refresh();
  if (action === "cancel") cancelCheck();
  if (action === "dismiss") {
    state.notice = null;
    render();
  }
  if (action === "clear") {
    state.selected.clear();
    renderSelection();
    renderCatalog();
    document.getElementById("catalog-search")?.focus();
  }
  if (action === "finish" || action === "skip") {
    state.guide.finished = action === "finish" || state.guide.finished;
    state.guide.skipped = action === "skip";
    saveGuide();
    navigate("overview");
    announce(action === "finish" ? "Guide finished. You can reopen it anytime." : "Guide paused. Your place is saved on this device.");
  }
}

document.addEventListener("click", event => {
  const control = event.target.closest("button,.skip-link");
  if (!control || control.disabled) return;
  if (control.matches(".skip-link")) {
    event.preventDefault();
    view.focus();
    return;
  }
  const {go, action, check, terminal, step, dialog} = control.dataset;
  if (go && routes.includes(go)) navigate(go);
  if (action) handleAction(action);
  if (check) void runCheck(check);
  if (terminal) confirmTerminal(terminal,control);
  if (step !== undefined && Number(step) >= 0 && Number(step) <= finalStep) {
    state.guide.step = Number(step);
    state.guide.skipped = false;
    saveGuide();
    render();
    document.getElementById("guide-step-title").focus();
  }
  if (dialog === "close") modal.close();
  if (dialog === "launch") void launchTerminal();
});

view.addEventListener("input", event => {
  const target = event.target;
  if (target.id === "catalog-search") {
    state.query = target.value.slice(0,100);
    renderCatalog();
  }
});
view.addEventListener("change", event => {
  const target = event.target;
  if (target.id === "catalog-category") {
    state.category = target.value;
    renderCatalog();
  }
  const id = target.dataset.component;
  if (id && state.catalog.some(item => item.id === id)) {
    if (target.checked) state.selected.add(id);
    else state.selected.delete(id);
    renderSelection();
  }
});

document.querySelectorAll("[data-icon]").forEach(node => {node.innerHTML = icon(node.dataset.icon);});
void connect();
