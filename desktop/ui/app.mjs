import {createChecksView} from "./checks-view.mjs";
import {parseCheckReport} from "./reports.mjs";
import {banner, canLaunch, canRunChecks, catalogCards, catalogNotice, checkList, components, esc, finalStep, guide, guidePlatformList, guideTerminalNote, icon, indexCatalog, overview, overviewCatalogLabel, refreshDisabled, refreshLabel, routes, runtimeBadgeClass, runtimeTitle, scopeName, terminalActions, windowsTargetPicker} from "./presentation.mjs";

const view = document.getElementById("view");
const workbenchScroll = document.querySelector(".workbench-scroll");
const fixedChrome = window.matchMedia("(min-width: 791px)");
const modal = document.getElementById("confirmation");
const announcement = document.getElementById("announcement");
const storeKey = "rusty-stack.guide.v1";
const windowsTargetKey = "rusty-stack.windows-target.v1";
let windowsView=null, legacyProbeRevision=0;
function readWindowsTarget() {
  try { return localStorage.getItem(windowsTargetKey)==="wsl2" ? "wsl2" : "native"; }
  catch { return "native"; }
}
function nativeSelected() { return state.platform==="windows" && state.windowsTarget==="native"; }
function targetPicker() {
  return windowsTargetPicker(state.windowsTarget,Boolean(state.job||state.launching||state.terminalReceipt||windowsView?.blocksSwitch()));
}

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
  windowsTarget:"native",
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
  terminalReceipt: null,
  notice: null
};

function routeFromLocation() {
  const requested = location.hash.slice(1);
  return routes.includes(requested) ? requested : "overview";
}

function focusIdentity(node = document.activeElement) {
  if (!view.contains(node) || node === view) return null;
  if (node.dataset.nativeAction && (node.dataset.nativeAction!=="step" || !node.dataset.nativeId)) {
    const id=node.dataset.nativeId;
    return {selector:'[data-native-action="'+CSS.escape(node.dataset.nativeAction)+'"]'
      +(id?'[data-native-id="'+CSS.escape(id)+'"]':'')};
  }
  const key = Object.keys(node.dataset).find(k => ["action","check","step","terminal","component"].includes(k));
  if (key) return {selector:"[data-" + key + '="' + CSS.escape(node.dataset[key]) + '"]'};
  if (!node.id) return null;
  return {selector:"#" + CSS.escape(node.id)};
}

function refocus(saved) {
  if (!saved) return;
  const node = view.querySelector(saved.selector);
  const target = node && !node.disabled ? node : view;
  if (document.activeElement !== target) target.focus({preventScroll:true});
}

let renderedRoute = null;
let guideStep, guideScope;
let catalogMount = null;
const checksView = createChecksView(view,() => state.view);
const rail = {
  links:new Map(Array.from(document.querySelectorAll("[data-route]"),link => [link.dataset.route,link])),
  platform:document.getElementById("platform"),
  version:document.getElementById("desktop-version"),
  connection:document.getElementById("connection"),
  label:document.getElementById("connection-label"),
  active:null
};
let noticeNode = null;
let renderedNotice = null;

function writeText(node,text) {
  if (node.textContent !== text) node.textContent = text;
}

function syncRail() {
  if (rail.active !== state.view) {
    rail.links.get(rail.active)?.removeAttribute("aria-current");
    rail.links.get(state.view)?.setAttribute("aria-current","page");
    rail.active = state.view;
  }
  writeText(rail.platform,state.platform === "windows" ? (nativeSelected()?"Windows (this PC)":"Windows / WSL")
    : state.platform === "linux" ? (state.sandbox === "flatpak" ? "Linux / Flatpak" : "Linux workstation") : "Workstation");
  writeText(rail.version,state.version ? "Desktop " + state.version : "Rusty Stack");
  const native=nativeSelected()?windowsView?.info():null;
  const connection = native ? (native.tone==="ok"?"available":native.tone==="gold"?"unavailable":"loading")
    : state.probing ? "loading" : state.runtime.available === true ? "available" : state.runtime.available === false ? "unavailable" : "loading";
  if (rail.connection.dataset.state !== connection) rail.connection.dataset.state = connection;
  writeText(rail.label,native?.title ?? runtimeTitle(state));
}

function syncNotice() {
  if (!state.notice) {
    noticeNode?.remove();
    noticeNode = renderedNotice = null;
  } else if (state.notice !== renderedNotice || !noticeNode?.isConnected) {
    noticeNode?.remove();
    noticeNode = document.createElement("div");
    noticeNode.className = "spaced-notice";
    noticeNode.innerHTML = banner(state.notice.title,state.notice.detail,
      '<button type="button" class="button ghost" data-action="dismiss">Dismiss notice</button>',state.notice.error);
    view.prepend(noticeNode);
    renderedNotice = state.notice;
  }
}

function setDisabled(button,value) {
  if (button.disabled !== value) button.disabled = value;
}

function syncRefresh(button) {
  // The label is a text node after the decorative icon; do not replace either.
  writeText(button.lastChild,refreshLabel(state));
  setDisabled(button,refreshDisabled(state));
}

function syncOverview() {
  if (renderedRoute !== "overview") {
    // Guide progress changes only while that route is open.
    view.innerHTML = overview(state) + (state.platform==="windows"
      ? '<section class="surface summary"><h2>Execution target</h2>'+targetPicker()+'</section>' : '');
    return;
  }
  const badge = document.getElementById("overview-runtime-state");
  const tone = runtimeBadgeClass(state);
  if (badge.className !== tone) badge.className = tone;
  writeText(badge,runtimeTitle(state));
  writeText(document.getElementById("overview-runtime-description"),state.runtime.detail);
  writeText(document.getElementById("overview-catalog-count"),overviewCatalogLabel(state));
  if (state.platform==="windows" && !view.querySelector("#windows-execution-target")) {
    view.insertAdjacentHTML("beforeend",'<section class="surface summary"><h2>Execution target</h2>'+targetPicker()+'</section>');
  }
  syncRefresh(view.querySelector('[data-action="refresh"]'));
}

function syncGuide() {
  const step = state.guide.step;
  const scope = scopeName(state);
  if (renderedRoute !== "guide" || guideStep !== step) {
    view.innerHTML = guide(state);
    guideStep = step;
    guideScope = scope;
    return;
  }
  if (step === 0 && guideScope !== scope) {
    document.getElementById("guide-platform-list").innerHTML = guidePlatformList(state);
    if (state.platform==="windows" && !view.querySelector("#windows-execution-target")) {
      document.getElementById("guide-platform-list").insertAdjacentHTML("beforebegin",targetPicker());
    }
    guideScope = scope;
  }
  if (step !== 1 && step !== finalStep) return;
  const action = step === 1 ? "setup" : "install";
  const terminal = view.querySelector('[data-terminal="' + action + '"]');
  setDisabled(terminal,!canLaunch(state,action));
  if (step === 1) {
    const refresh = view.querySelector('[data-action="refresh"]');
    const banner = refresh.closest(".banner");
    writeText(banner.querySelector("strong"),runtimeTitle(state));
    writeText(banner.querySelector("p"),state.runtime.detail);
    syncRefresh(refresh);
  }
  const note = document.getElementById("guide-terminal-note");
  const text = guideTerminalNote(state,action);
  const hidden = !text;
  if (note.hidden !== hidden) note.hidden = hidden;
  writeText(note,text);
}

function render() {
  const active = document.activeElement;
  const saved = focusIdentity(active);
  syncRail();
  if (state.view !== "checks") checksView.reset();
  if (nativeSelected()) {
    catalogMount=null;
    if (windowsView) {
      if (state.view==="checks") checksView.update(state,windowsView);
      else windowsView.mount(state.view);
    } else {
      const titles={overview:"Your ML workstation.",components:"Explore components.",checks:"Check your workstation.",guide:"Set up your stack."};
      view.innerHTML='<header class="page-head"><h1 id="page-title">'+titles[state.view]+'</h1></header>'
        +'<section class="surface summary"><h2>Native setup unavailable</h2><p class="quiet">'
        +'The native Windows workspace could not load. Existing WSL 2 remains a separate target.</p>'+targetPicker()+'</section>';
    }
  } else if (state.view === "components") syncCatalog();
  else {
    catalogMount = null;
    if (state.view === "checks") checksView.update(state);
    else if (state.view === "overview") syncOverview();
    else syncGuide();
  }
  renderedRoute = state.view;
  syncNotice();
  // A mounted Continue/Back can share a data-step with the guide sidebar.
  // Resolve by selector only if the original can no longer retain focus.
  if (saved && (active !== document.activeElement || active.disabled)) refocus(saved);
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
  const from = state.view;
  state.view = next;
  const desktop = fixedChrome.matches;
  // Reset the old content before replacing it, not during the new layout.
  if (desktop) workbenchScroll.scrollTop = 0;
  render();
  if (!desktop) window.scrollTo(0,0);
  view.focus({preventScroll:true});
  checksView.routeArrived(from,next,document.activeElement===view);
});

function displayError(err, fallback) {
  const text = typeof err === "string" ? err : typeof err?.message === "string" ? err.message : "";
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
    if (state.platform==="windows") {
      state.windowsTarget=readWindowsTarget();
      try {
        const {createWindowsNativeView}=await import("./windows-native.mjs");
        windowsView=createWindowsNativeView({startup:context.windowsNative,invoke,
          channel:()=>new window.__TAURI__.core.Channel(),view,modal,active:nativeSelected,
          render,announce,navigate,targetPicker});
      } catch (error) {
        windowsView=null;
        console.error(displayError(error,"The native Windows workspace could not load."));
      }
    }
    const probing = nativeSelected() ? undefined : refresh(); // Linux and explicit WSL keep their original detection.
    if (nativeSelected()) render();
    if (context.smokeRequired === true) {
      await new Promise(resolve => requestAnimationFrame(resolve));
      const componentCount = new Set(state.catalog.map(item => item.id)).size;
      try { await invoke("ui_ready",{componentCount}); }
      catch (err) { console.error(displayError(err,"Could not signal native desktop readiness.")); }
    }
    await probing;
  } catch (err) {
    state.startup = "error";
    state.runtime = {available:false,detail:displayError(err,"Could not open a desktop connection.")};
    render();
    announce("Desktop connection unavailable.");
  }
}

async function refresh() {
  if (nativeSelected()) { windowsView?.handle("discover"); return; }
  if (state.probing) return;
  if (state.startup !== "ready") {
    if (state.startup === "error") await connect();
    return;
  }
  const origin = {route:state.view, focus:focusIdentity()};
  const request=++legacyProbeRevision;
  state.probing = true;
  state.runtime = {available:null,detail:"Looking for Cargo, a supported terminal and Rusty Stack in the target environment."};
  render();
  try {
    const found=await invoke("probe_runtime");
    if (request!==legacyProbeRevision) return;
    useProbe(found);
  } catch (err) {
    if (request!==legacyProbeRevision) return;
    state.runtime = {available:false,detail:displayError(err,"Runtime detection failed. Try refreshing.")};
    state.capabilities = {terminal:false,cargo:false};
  } finally {
    if (request!==legacyProbeRevision) return;
    state.probing = false;
    render();
    if (state.view === origin.route && document.activeElement === view) refocus(origin.focus);
    announce(runtimeTitle(state) + ".");
  }
}

function renderSelection() {
  if (!catalogMount) return;
  const {count,clear,review,conflicted} = catalogMount;
  const selected = state.selected.size;
  const label = selected + " selected" + (selected ? " across all filters" : "");
  if (count.textContent !== label) count.textContent = label;
  clear.disabled = !selected;
  review.disabled = !selected || conflicted || !canLaunch(state,"update");
}

function validateCatalogSelection() {
  const mount = catalogMount;
  if (!mount) return;
  const groups = new Map();
  for (const id of state.selected) {
    const row = mount.rows.get(id);
    const group = row?.item.exclusiveGroup;
    if (!group) continue;
    const names = groups.get(group);
    if (names) names.push(row.title);
    else groups.set(group,[row.title]);
  }
  const conflicts = [...groups.values()].filter(names => names.length > 1);
  const message = conflicts.length ? ". Deselect all but one option " + (conflicts.length === 1 ? "from this group: " : "from each group: ")
    + conflicts.map(names => names.join(", ")).join("; ") + "." : "";
  if (mount.conflict.textContent !== message) {
    mount.conflict.textContent = message;
    if (message) mount.review.setAttribute("aria-describedby","selection-conflict");
    else mount.review.removeAttribute("aria-describedby");
  }
  mount.conflicted = conflicts.length > 0;
}

function indexMountedCatalog(entries) {
  const mount = catalogMount;
  mount.rows.clear();
  // The template emits one card per entry in the same manifest order.
  for (const [position,{item,title,search}] of entries.entries()) {
    const card = mount.list.children[position];
    mount.rows.set(item.id,{item,title,search,card,checkbox:card.querySelector("[data-component]")});
  }
  mount.source = state.catalog;
  validateCatalogSelection();
}

function syncCatalog() {
  if (!catalogMount) {
    const entries = indexCatalog(state.catalog);
    view.innerHTML = components(state,catalogCards(entries,state.selected));
    catalogMount = {
      list:document.getElementById("catalog-list"),
      empty:document.getElementById("catalog-empty"),
      status:document.getElementById("catalog-status"),
      count:document.getElementById("selection-count"),
      conflict:document.getElementById("selection-conflict"),
      conflicted:false,
      clear:view.querySelector('[data-action="clear"]'),
      review:view.querySelector('[data-terminal="update"]'),
      source:null,
      notice:"",
      rows:new Map()
    };
    indexMountedCatalog(entries);
  } else if (catalogMount.source !== state.catalog) {
    const entries = indexCatalog(state.catalog);
    catalogMount.list.replaceChildren(catalogMount.empty);
    catalogMount.empty.insertAdjacentHTML("beforebegin",catalogCards(entries,state.selected));
    indexMountedCatalog(entries);
  }
  const mount = catalogMount;
  filterCatalog();
  renderSelection();
  const notice = catalogNotice(state);
  if (notice !== mount.notice) {
    mount.status.innerHTML = notice;
    mount.status.hidden = !notice;
    mount.notice = notice;
  }
}

function filterCatalog(feedback = false) {
  const {rows,empty} = catalogMount;
  const query = state.query.trim().toLowerCase();
  const category = state.category;
  let hasMatch = false;
  for (const row of rows.values()) {
    const hidden = !((!category || row.item.category === category) && (!query || row.search.includes(query)));
    if (row.card.hidden !== hidden) row.card.hidden = hidden;
    hasMatch ||= !hidden;
  }
  if (empty.hidden !== hasMatch) {
    empty.hidden = hasMatch;
    // Announce transitions across zero results, not every keypress.
    if (feedback && rows.size) announce(hasMatch ? "Matching components are available." : "No components match this search or category.");
  }
  if (!hasMatch) {
    const message = rows.size ? "No components match this search or category."
      : state.startup === "loading" ? "Loading the local component catalog…"
      : "No catalog received from the desktop runtime.";
    if (empty.textContent !== message) empty.textContent = message;
  }
}

async function runCheck(kind) {
  if (!Object.hasOwn(checkList,kind) || !canRunChecks(state)) return;
  const job = {kind,route:state.view,focus:focusIdentity(),cancelPending:false,cancelRequested:false,cancelError:""};
  state.job = job;
  state.result = null;
  render();
  announce(checkList[kind].short + " started.");
  let result;
  try {
    const response = await invoke("run_check",{kind});
    result = {ok:response.ok === true, output:String(response.output ?? ""), diagnostics:String(response.diagnostics ?? ""),
      outputTruncated:response.outputTruncated === true, diagnosticsTruncated:response.diagnosticsTruncated === true,
      exitCode:response.exitCode};
  } catch (err) {
    result = {ok:false, cancelled:err?.kind === "canceled", output:"", diagnostics:displayError(err,"The CLI did not run successfully."), exitCode:null};
  }
  state.job = null;
  state.result = {kind,...result,report:result.outputTruncated ? null : parseCheckReport(kind,result.output)};
  render();
  if (state.view === job.route && document.activeElement === view) refocus(job.focus);
  announce(checkList[kind].short + (result.cancelled ? " cancelled." : state.result.report || result.ok ? " finished." : " failed."));
}

function cancelCheck() {
  const job = state.job;
  if (!job || job.cancelPending || job.cancelRequested) return;
  job.cancelPending = true;
  job.cancelError = "";
  render();
  void invoke("cancel_check").then(accepted => {
    job.cancelRequested = accepted === true;
    if (!job.cancelRequested) job.cancelError = "The check may already be finishing.";
  }, err => {
    job.cancelError = displayError(err,"The check could not be cancelled.");
  }).finally(() => {
    job.cancelPending = false;
    if (state.job !== job) return;
    render();
    if (job.cancelError) announce(job.cancelError);
  });
}

function confirmTerminal(action, origin) {
  if (!Object.hasOwn(terminalActions,action) || !canLaunch(state,action) || modal.open || state.launching) return;
  const components = action === "update" ? state.catalog.map(item => item.id).filter(id => state.selected.has(id)) : [];
  if (action === "update" && (!components.length || catalogMount?.conflicted)) return;
  state.handoff = {action, components, origin, route:state.view, focus:focusIdentity(origin)};
  const details = terminalActions[action];
  const command = [details.command,...components].join(" ");
  modal.innerHTML = '<h2 id="dialog-title">' + details.title + '</h2><p id="dialog-body">Rusty Stack will request a terminal in ' + esc(scopeName(state).toLowerCase()) + '. Review the command and follow the steps there. Opening a terminal does not verify that the work finished.</p>'
    + '<pre class="output" tabindex="0" role="region" aria-label="Command"><code>' + esc(command) + '</code></pre><p id="terminal-error" class="quiet" hidden role="alert"></p>'
    + '<div class="actions"><button type="button" class="button ghost" data-dialog="close" autofocus>Cancel</button><button type="button" class="button primary" data-dialog="launch">' + icon("terminal") + 'Open terminal</button></div>';
  modal.showModal();
}

async function launchTerminal() {
  const handoff = state.handoff;
  if (!handoff || !canLaunch(state,handoff.action)) return;
  const {action,components} = handoff;
  const launchButton = modal.querySelector('[data-dialog="launch"]');
  const closeButton = modal.querySelector('[data-dialog="close"]');
  const error = modal.querySelector("#terminal-error");
  state.launching = true;
  launchButton.disabled = true;
  closeButton.disabled = true;
  error.hidden = true;
  launchButton.textContent = "Requesting terminal…";
  try {
    const receipt = new window.__TAURI__.core.Channel();
    let accepted = false;
    let earlyOutcome;
    const settle = outcome => {
      if (state.terminalReceipt !== receipt) return;
      if (!accepted) {
        earlyOutcome = outcome;
        return;
      }
      state.terminalReceipt = null;
      if (outcome?.detail) {
        state.notice = {title:"Terminal launcher reported a problem",detail:outcome.detail,error:true};
        announce("Terminal launcher reported a problem.");
      }
      const restoreFocus = state.view === handoff.route && document.activeElement === view;
      render();
      if (restoreFocus) refocus(handoff.focus);
    };
    receipt.onmessage = settle;
    state.terminalReceipt = receipt;
    await invoke("open_terminal",{action,components,receipt});
    state.notice = {title:"Terminal launch requested",detail:"If a window opens, follow the prompts there. Use Workstation checks afterward to verify the outcome."};
    state.launching = false;
    accepted = true;
    modal.close();
    if (!earlyOutcome?.detail) announce("Terminal launch requested.");
    if (earlyOutcome) settle(earlyOutcome);
    else render();
  } catch (err) {
    state.terminalReceipt = null;
    state.launching = false;
    error.textContent = displayError(err,"Unable to request a terminal. You can run the shown command manually.");
    error.hidden = false;
    launchButton.innerHTML = icon("terminal") + "Open terminal";
    launchButton.disabled = false;
    closeButton.disabled = false;
    launchButton.focus();
  }
}
modal.addEventListener("cancel", event => {
  if (state.launching) event.preventDefault();
});
modal.addEventListener("close", () => {
  const handoff = state.handoff;
  state.handoff = null;
  const active = document.activeElement;
  // The queued close event must not undo focus the user moved after closing.
  if (handoff?.route !== state.view || (active !== document.body && active !== view && !modal.contains(active))) return;
  if (handoff.origin.isConnected && !handoff.origin.disabled) handoff.origin.focus({preventScroll:true});
  else if (handoff?.focus) refocus(handoff.focus);
  else view.focus({preventScroll:true});
});

function selectWindowsTarget(next,control) {
  if (state.platform!=="windows" || (next!=="native" && next!=="wsl2") || next===state.windowsTarget) return;
  if (state.job || state.launching || state.terminalReceipt || modal.open || windowsView?.blocksSwitch()) {
    control.value=state.windowsTarget;
    announce("Finish or cancel the active operation before changing the target.");
    return;
  }
  if (nativeSelected()) windowsView?.deactivate();
  state.windowsTarget=next;
  try { localStorage.setItem(windowsTargetKey,next); } catch { /* This session still has a valid target. */ }
  legacyProbeRevision++;
  state.probing=false;
  state.result=null;
  state.runtime={available:null,detail:"The selected runtime has not been checked."};
  state.capabilities={terminal:false,cargo:false};
  renderedRoute=null;
  catalogMount=null;
  checksView.reset();
  render();
  if (next==="wsl2" && state.startup==="ready") void refresh();
  announce(next==="native" ? "Windows (this PC) selected." : "Existing WSL 2 selected.");
}

function handleAction(action) {
  if (action === "refresh") void refresh();
  if (action === "cancel") cancelCheck();
  if (action === "dismiss") {
    state.notice = null;
    render();
  }
  if (action === "clear") {
    for (const id of state.selected) {
      const row = catalogMount?.rows.get(id);
      if (row) row.checkbox.checked = false;
    }
    state.selected.clear();
    validateCatalogSelection();
    renderSelection();
    document.getElementById("catalog-search")?.focus();
  }
  if (state.view === "guide" && (action === "finish" || action === "skip")) {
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
    if (fixedChrome.matches) {
      workbenchScroll.scrollTop = 0;
      view.focus({preventScroll:true});
    } else view.focus();
    return;
  }
  const {go, action, check, terminal, step, dialog, nativeAction, nativeId} = control.dataset;
  if (nativeAction) { if (event.isTrusted && nativeSelected()) windowsView?.handle(nativeAction,nativeId,control,state.view); return; }
  if (go && routes.includes(go)) navigate(go);
  if (action) handleAction(action);
  if (check && !nativeSelected()) void runCheck(check);
  if (terminal && !nativeSelected()) confirmTerminal(terminal,control);
  if (state.view === "guide" && step !== undefined && Number(step) >= 0 && Number(step) <= finalStep) {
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
  if (target.id === "catalog-search" && nativeSelected()) { windowsView?.input(target.value); return; }
  if (target.id === "catalog-search") {
    state.query = target.value.slice(0,100);
    filterCatalog(true);
  }
});
view.addEventListener("change", event => {
  const target = event.target;
  if (target.id === "windows-execution-target") { selectWindowsTarget(target.value,target); return; }
  if (target.id === "catalog-category") {
    state.category = target.value;
    filterCatalog(true);
  }
  const id = target.dataset.component;
  if (catalogMount?.rows.get(id)?.checkbox === target) {
    if (target.checked) state.selected.add(id);
    else state.selected.delete(id);
    validateCatalogSelection();
    renderSelection();
  }
});

document.querySelectorAll("[data-icon]").forEach(node => {node.innerHTML = icon(node.dataset.icon);});
void connect();
