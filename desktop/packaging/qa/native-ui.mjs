import assert from "node:assert/strict";
import {execFile,execFileSync,spawn} from "node:child_process";
import {openSync,closeSync} from "node:fs";
import {readFile,writeFile} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {performance} from "node:perf_hooks";
import {promisify} from "node:util";
import {setTimeout as sleep} from "node:timers/promises";
import {findAppPid,sampleProcessTree} from "./process-tree.mjs";
import {runNavigationTyping} from "./native-workload.mjs";
import {createHostCorrelation,correlateTrace} from "./phase-correlation.mjs";
import {measureIdle,summarizeIdle} from "./render-idle.mjs";
import {associateTrace,cleanupRecorder,finishWorkload,installSimpleInteractivePage,startRecorder,takeRecorder} from "./phase-trace.mjs";
import {analyzeScrollTrace,cleanupScrollRecorder,endScrollWork,inspectScrollViewport,makeSimpleScrollDocument,
  startScrollRecorder,takeScrollRecorder,wheelNotches} from "./scroll-trace.mjs";

const [appRun,out] = process.argv.slice(2);
assert.ok(appRun && out,"Usage: native-ui.mjs ABSOLUTE_APPRUN ABSOLUTE_OUTPUT_DIRECTORY");
const manifest = JSON.parse(await readFile(new URL("../../../rusty-stack/src/core/fixtures/baseline_manifest.json",import.meta.url),"utf8"));
const payload = value => JSON.stringify(value);
const endpoint = "http://127.0.0.1:4444";
const log = openSync(path.join(out,"tauri-driver.log"),"w");
const driver = spawn("tauri-driver",["--port","4444","--native-port","4445"],{stdio:["ignore",log,log]});
closeSync(log);
let driverError;
driver.on("error",error => { driverError = error; });
let id;

async function api(method,route,body,timeout=30000) {
  const res = await fetch(endpoint + route,{method,headers:{"Content-Type":"application/json"},
    body:body === undefined ? undefined : payload(body),signal:AbortSignal.timeout(timeout)});
  const result = (await res.json()).value;
  if (!res.ok) throw Error(method + " " + route + ": " + (result?.message || res.status));
  return result;
}

async function until(check, label, milliseconds = 10000) {
  const deadline = performance.now() + milliseconds;
  while (performance.now() < deadline) {
    if (driverError) throw driverError;
    if (driver.exitCode !== null) throw Error("tauri-driver exited with status " + driver.exitCode);
    const result = await check();
    if (result) return result;
    await sleep(90);
  }
  throw Error("Timed out waiting for " + label + ".");
}

const execution = script => api("POST","/session/" + id + "/execute/sync",{script,args:[]});
const readTitle = () => execution("return document.getElementById('page-title')?.textContent;");
const elementId = value => value["element-6066-11e4-a52e-4f735466cecf"];
const element = async selector => {
  const value = await api("POST","/session/" + id + "/element",{using:"css selector",value:selector});
  return "/session/" + id + "/element/" + elementId(value);
};
async function click(selector) { await api("POST",(await element(selector)) + "/click",{}); }
async function navigate(route,heading,observer=null) {
  if(observer){
    // These are exactly the existing find/click/title/focus calls, with the
    // same polling and assertions. Return page-clock anchors inside existing
    // title/focus replies; no extra browser execution or measured input.
    const routeElement=await observer.observe("find-"+route,()=>element('[data-route="' + route + '"]'));
    await observer.observe("click-"+route,()=>api("POST",routeElement+"/click",{}));
    await until(async () => await observer.observe("title-"+route,()=>execution(
      "const title=document.getElementById('page-title'),value=title?.textContent,result={value,at:performance.now(),origin:performance.timeOrigin};" +
      "if(value==="+JSON.stringify(heading)+"){try{result.routeIdentity=window.__rustyQaTrace?.identifyRoute?.("+JSON.stringify(route)+",title)??null;}catch{result.routeIdentity=null;}}return result;"),true)===heading,heading);
    assert.equal(await observer.observe("focus-"+route,()=>execution(
      "return {value:document.activeElement.id,at:performance.now(),origin:performance.timeOrigin};"),true),"view","Navigation must move focus to main");
    return;
  }
  await click('[data-route="' + route + '"]');
  await until(async () => await readTitle() === heading,heading);
  assert.equal(await execution("return document.activeElement.id;"),"view","Navigation must move focus to main");
}
const dimensions = () => execution(`
  const pane=document.querySelector(".workbench-scroll");
  const nested=!!pane && ["auto","scroll"].includes(getComputedStyle(pane).overflowY);
  const scroll=nested ? pane : document.scrollingElement;
  return {width:innerWidth,height:innerHeight,contents:document.documentElement.scrollWidth,
    scrollContainer:nested ? "workbench" : "document", scrollWidth:scroll.scrollWidth, clientWidth:scroll.clientWidth};
`);
function assertFits(d,route) {
  assert.ok(d.contents <= d.width,route + " overflows the native window");
  assert.ok(d.scrollWidth <= d.clientWidth,route + " overflows the actual scroll container");
}

async function screenshot(name,{reset=true}={}) {
  if (reset) await execution("document.querySelector('.workbench-scroll')?.scrollTo(0,0); window.scrollTo(0,0);");
  // Wait for a real native WebView render after scrolling, especially for sticky navigation.
  await api("POST","/session/" + id + "/execute/async",
    {script:"const done = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(done));",args:[]});
  const image = Buffer.from(await api("GET","/session/" + id + "/screenshot"),"base64");
  assert.equal(image.subarray(0,8).toString("hex"),"89504e470d0a1a0a","Screenshot must be a PNG returned by WebKit");
  await writeFile(path.join(out,name + ".png"),image);
}

const xdo = (...args) => execFileSync("xdotool",args,{timeout:5000,encoding:"utf8"}).trim();
const execNative = promisify(execFile);
const wheel = button => execNative("xdotool",["click",String(button)],{timeout:3000});
const parkPointer = () => xdo("mousemove","1900","1060");
async function openPackagedSession() {
  const connected = await api("POST","/session",{
    capabilities:{alwaysMatch:{"tauri:options":{application:appRun}},firstMatch:[{}]}
  },45000);
  assert.ok(connected.sessionId,"WebKitWebDriver returned no session");
  id = connected.sessionId;
  await until(async () => await readTitle() === "Control room","the real packaged overview");
  await until(async () => {
    const probe = await execution("return {label:document.getElementById('connection-label')?.textContent, detail:document.getElementById('overview-runtime-description')?.textContent};");
    if (["CLI not detected","Desktop connection unavailable"].includes(probe.label)) {
      throw Error(probe.detail || "The real CLI was not detected in the packaged host profile.");
    }
    return probe.label === "CLI detected";
  },"native CLI scope detection");
  const pid = await until(() => findAppPid(path.dirname(appRun)),"the AppImage's own process");
  const windows = xdo("search","--all","--onlyvisible","--pid",String(pid),"--name","^Rusty Stack$").split("\n");
  assert.equal(windows.length,1,"Expected one native Rusty Stack window");
  const win = windows[0];
  xdo("windowfocus","--sync",win);
  return {pid,win};
}

async function closePackagedSession() {
  if (!id) return;
  await api("DELETE","/session/" + id,undefined,5000);
  id = undefined;
  await until(() => !findAppPid(path.dirname(appRun)),"the previous AppImage process to close");
}

async function resize(win,width,height) {
  // Resizing a centered window without moving it can leave part offscreen.
  // Use matching wholly visible geometry for the app and empty controls.
  xdo("windowmove",win,"16","16");
  xdo("windowsize",win,String(width),String(height));
  return until(async () => {
    const d = await dimensions();
    return Math.abs(d.width-width) <= 8 && Math.abs(d.height-height) <= 48 ? d : null;
  },"native viewport " + width + "×" + height);
}

async function blankAndSimpleControl() {
  const session = await openPackagedSession();
  await resize(session.win,1600,960);
  await api("POST","/session/" + id + "/url",{url:"about:blank"});
  assert.equal(await execution("return location.href;"),"about:blank","Blank comparison must really navigate out of the app DOM");
  parkPointer();
  const blank = await measureIdle(session.pid,execution);
  await execution("document.body.style.background='#0e0d10'; document.body.style.color='#f7f0f2'; const h=document.createElement('h1'); h.textContent='Simple WebKit baseline'; document.body.append(h);");
  const simple = await measureIdle(session.pid,execution);
  await execution(installSimpleInteractivePage);
  const simpleInteractive = await nativeFrameSample(session.pid,{observeMemory:false,correlate:true,identitySurface:"control"});
  await closePackagedSession();
  return {blank,simple,simpleInteractive};
}

async function sampleNativeScroll(win) {
  const before = await execution(inspectScrollViewport);
  assert.ok(before?.point && before.maximum > 0 && before.rootY === 0,
    "The wide catalog must offer actual scroll distance from a live card");
  xdo("mousemove","--window",win,String(before.point.x),String(before.point.y));
  // A single WebKit/GTK wheel step need not cross a card boundary at every
  // DPI/scroll setting. Witness with two real notches before the timed trial.
  await wheel(5);
  await sleep(80);
  await wheel(5);
  const advanced = await until(async () => {
    const viewport = await execution(inspectScrollViewport);
    return viewport.top > before.top && viewport.visible.join("\0") !== before.visible.join("\0") ? viewport : null;
  },"native wheel to expose a different set of cards");
  // This witness is functional evidence, not part of the timing workload.
  await sleep(220);
  await wheel(4);
  await sleep(80);
  await wheel(4);
  const restored = await until(async () => {
    const viewport = await execution(inspectScrollViewport);
    return viewport.top === before.top && viewport.visible.join("\0") === before.visible.join("\0") ? viewport : null;
  },"native wheel to return to the original cards");
  await sleep(220);
  await execution(startScrollRecorder);
  try {
    await sleep(40); // record preceding rAF before the first physical wheel event
    for (let i=0;i<wheelNotches;i++) {
      await wheel(i%2===0 ? 5 : 4);
      await sleep(150);
    }
    await sleep(220); // let the final scroll movement reach the observed viewport
    await execution(endScrollWork);
    const trace = await api("POST","/session/" + id + "/execute/async",{script:takeScrollRecorder,args:[]});
    return {kind:"trusted-x11-wheel",cadenceDelayMs:150,witness:{before,advanced,restored},trace};
  } finally {
    await execution(cleanupScrollRecorder);
  }
}

async function nativeScrollScenario() {
  // Fresh installed sessions after all navigation, blur, minimal-navigation,
  // and optional style experiments. The product appearance is untouched.
  const width=1200, height=640;
  async function observe(prepare) {
    let receipt;
    try {
      const session = await openPackagedSession();
      await resize(session.win,width,height);
      await prepare();
      receipt = await sampleNativeScroll(session.win);
      return {receipt,metrics:analyzeScrollTrace(receipt),error:null};
    } catch (error) {
      // Preserve navigation evidence and any raw wheel observations for a red gate.
      return {receipt:receipt ?? null,metrics:null,error:error.message};
    } finally {
      await closePackagedSession();
    }
  }
  const production = await observe(() => navigate("components","Component library"));
  const reference = production.receipt?.witness.before;
  if (!reference) return {production,simple:null};
  const simple = await observe(async () => {
    await api("POST","/session/" + id + "/url",{url:"about:blank"});
    assert.equal(await execution("return location.href;"),"about:blank");
    await execution("window.__rustyQaScrollGeometry=" + JSON.stringify(reference) + ";");
    await execution(makeSimpleScrollDocument);
    const actual = await execution(inspectScrollViewport);
    for (const key of ["width","height","clientWidth","clientHeight","maximum"]) {
      assert.equal(actual[key],reference[key],
        "Simple scroll control must match the available physical viewport and travel (" + key + ")");
    }
  });
  return {production,simple};
}

// Native asset-protocol check in a fresh session, after performance evidence.
// WebDriver delivers normal pointer events; no alternate module URL or CSP.
async function verifyOptionalCapture() {
  const {win} = await openPackagedSession();
  try {
    await resize(win,1000,700);
    await navigate("checks","System checks");
    await click('[data-frame-action="load"]');
    const visible = selector => execution("return !!document.querySelector("+JSON.stringify(selector)+");");
    await until(() => visible('[data-frame-action="start"]'),"native import of the opted-in frame diagnostics");
    await click('[data-frame-action="start"]');
    await until(() => visible('[data-frame-action="cancel"]'),"armed native recorder");
    await click('[data-frame-action="cancel"]');
    await until(() => visible('[data-frame-action="json"]'),"retained partial capture");
    await click('[data-frame-action="json"]');
    const receipt = await execution("const field=document.querySelector('#frame-timing-json-panel textarea'); return field?.readOnly ? JSON.parse(field.value) : null;");
    assert.ok(receipt?.schemaVersion===1 && /^[0-9a-f]{24}$/.test(receipt.captureId));
    assert.equal(receipt.status,"cancelled","A cancelled local sample must remain partial");
    assert.ok(receipt.startRoute==="checks" && receipt.endRoute==="checks");
    return {schemaVersion:receipt.schemaVersion,status:receipt.status,startRoute:receipt.startRoute,endRoute:receipt.endRoute};
  } finally {
    await closePackagedSession();
  }
}

async function optionalCssAblations() {
  if (process.env.RUSTY_QA_CSS_ABLATIONS !== "1") return null;
  const {pid,win} = await openPackagedSession();
  try {
    await resize(win,1600,960);
    const sample = () => nativeFrameSample(pid,{observeMemory:false});
    const record = {referenceBefore:await sample()};
    // Fresh QA-only session after the unmodified gate and screenshots.
    // Probe painting and geometry without changing the shipping appearance.
    // The previous composite flat-shell control improved both tails. Split
    // its *effective* native paint operations; retain ordinary product QA.
    const variants = {
      chromeGradient:[".chrome{background-image:none!important}"],
      chromeSheen:[".chrome{box-shadow:none!important}"],
      signalGradient:[".signal-console,.signal-map{background-image:none!important}"],
      libraryCorners:[".library-index,.library-inspector{border-radius:0!important}"],
      otherSurfaceCorners:[".surface:not(.component){border-radius:0!important}"],
      smallCorners:[".badge,.icon-box{border-radius:0!important}"]
    };
    const stylesheet = "Array.from(document.styleSheets).find(s=>s.href?.endsWith('/app.css'))";
    const order = Object.keys(variants);
    // Each experiment runs once in each direction, with restored references at
    // both ends. A single lucky virtualized frame isn't a product optimization.
    for (const [round,keys] of [order,order.slice().reverse()].entries()) {
      for (const name of keys) {
        const rules = variants[name];
        await execution("const sheet=" + stylesheet + "; for(const rule of " + JSON.stringify(rules) + ") sheet.insertRule(rule,sheet.cssRules.length);");
        try {
          record[name+(round+1)] = await sample();
        } finally {
          await execution("const sheet=" + stylesheet + "; for(let i=0;i<" + rules.length + ";i++) sheet.deleteRule(sheet.cssRules.length-1);");
        }
      }
    }
    record.referenceAfter = await sample();
    return record;
  } finally {
    await closePackagedSession();
  }
}

async function nativeFrameSample(pid,{observeMemory=true,correlate=false,identitySurface=null} = {}) {
  const samples = [];
  const observer=correlate?createHostCorrelation(()=>performance.now(),identitySurface):null;
  let sampleError, peak;
  try {
    // Do not start the unchanged native inputs until the recorder itself
    // has seen a complete interval. This avoids censoring initial route work.
    assert.equal(await api("POST","/session/"+id+"/execute/async",{script:startRecorder,args:correlate?[true]:[]}),true,
      "The native frame recorder did not bracket the first interaction");
    if (observeMemory) {
      samples.push(sampleProcessTree(pid));
      peak=setInterval(()=>{
        try { samples.push(sampleProcessTree(pid)); }
        catch (err) { sampleError ??= err; clearInterval(peak); }
      },250);
    }
    await runNavigationTyping(observer?{
      navigate:(route,heading)=>navigate(route,heading,observer),
      element:selector=>observer.observe("find-search",()=>element(selector)),
      api:(method,route,body)=>observer.observe("type-search",()=>api(method,route,body)),
      xdo:(...args)=>observer.sync("clear-key",()=>xdo(...args))
    }:{navigate,element,api,xdo});
    await execution(finishWorkload);
    const trace = await api("POST","/session/" + id + "/execute/async",{script:takeRecorder,args:[]});
    const raw = trace.frames.slice(0,180).map(frame => frame.delta);
    assert.equal(raw.length,180,"A comparable frame sample needs its original 180 intervals");
    if (sampleError) throw sampleError;
    const sorted = raw.slice().sort((a,b) => a-b);
    const quantile = p => sorted[Math.ceil(p * sorted.length) - 1];
    const max = field => {
      const available = samples.map(x => x[field]).filter(Number.isFinite);
      return available.length ? Math.max(...available) : null;
    };
    return {frameTimesMs:raw, percentilesMs:{p50:quantile(.5),p95:quantile(.95),p99:quantile(.99),max:sorted.at(-1)},
      countAbove20ms:sorted.filter(n => n > 20).length,countAbove34ms:sorted.filter(n => n > 34).length,
      processSampleCount:samples.length, maxObservedRssKiB:max("totalRssKiB"), maxObservedPssKiB:max("totalPssKiB"),
      observedEvents:trace.events, phaseTrace:associateTrace(trace),
      ...(observer?{correlation:correlateTrace(trace,observer.snapshot())}:{})};
  } finally {
    clearInterval(peak);
    await execution(cleanupRecorder);
  }
}

try {
  await until(async () => {
    try { return await api("GET","/status",undefined,700); }
    catch { return null; }
  },"the loopback WebDriver");
  if(process.env.RUSTY_QA_EVENT_TIMING_ONLY==="1"){
    // Separate exact-head optional QA after the ordinary artifact/gate.
    // Use only the same extracted AppImage, rootless WebDriver and fixture
    // workload. No stock route, profile, memory or renderer instrumentation.
    const output=path.join(out,"native-event-timing.json");
    const {runNativeEventTimingDiagnostic,publishEventTimingReceipt}=await import("./native-event-timing.mjs");
    let report={schema:1,status:"incomplete",reason:"diagnostic-preflight"};
    try{
      const head=process.env.RUSTY_QA_EVENT_TIMING_HEAD,checkout=process.env.GITHUB_SHA;
      const stockSha=process.env.RUSTY_QA_EVENT_TIMING_STOCK_SHA;
      const bundleExpected=process.env.RUSTY_QA_EVENT_TIMING_BUNDLE_SHA;
      const version=process.env.RUSTY_QA_EVENT_TIMING_WEBKIT_VERSION;
      assert.ok([head,checkout].every(value=>/^[a-f0-9]{40}$/.test(value??""))&&
        [stockSha,bundleExpected].every(value=>/^[a-f0-9]{64}$/.test(value??""))&&version==="2.54.5");
      const bundleSha=(await execNative("sha256sum",[process.env.RUSTY_QA_APPIMAGE_BUNDLE],{
        timeout:30000,encoding:"utf8"})).stdout.slice(0,64);
      assert.equal(bundleSha,bundleExpected);
      report={headCommit:head,checkoutCommit:checkout,bundleSha256:bundleSha,
        stockCaptureSha256:stockSha,webkitVersion:version,
        webkitSourceCommit:"0916716e063b4a878ca5fc898e97929308156899",
        ...await runNativeEventTimingDiagnostic({
          open:openPackagedSession,close:closePackagedSession,execute:execution,
          executeAsync:(script,args)=>api("POST","/session/"+id+"/execute/async",{script,args}),
          workload:()=>runNavigationTyping({navigate,element,api,xdo}),
          prepare:async(surface,{win})=>{
            const bounds=await resize(win,1600,960);
            if(surface==="control"){
              await api("POST","/session/"+id+"/url",{url:"about:blank"});
              assert.equal(await execution("return location.href;"),"about:blank");
              await execution(installSimpleInteractivePage);
            }
            parkPointer();
            return {width:bounds.width,height:bounds.height};
          }
        })};
    }catch{
      // Never retain an exception message, path, arbitrary event or fallback
      // to another renderer when the normal boundary refuses the observation.
      report={schema:1,status:"incomplete",reason:"diagnostic-preflight-or-runtime"};
    }
    await publishEventTimingReceipt(output,report);
    console.log("Optional native Event Timing: "+report.status+" (stock gate unchanged).");
  } else if(process.env.RUSTY_QA_ROUTE_ABLATION_ONLY==="1"){
    const output=path.join(out,"native-route-ablation.json");
    let report;
    try {
      const {openRouteProvenance}=await import("./native-route-host.mjs");
      const {runNativeRouteAblation}=await import("./native-route-ablation.mjs");
      const provenance=openRouteProvenance({appRun});
      report=await runNativeRouteAblation({
        open:openPackagedSession,close:closePackagedSession,execute:execution,
        executeAsync:script=>api("POST","/session/"+id+"/execute/async",{script,args:[]}),
        navigate,park:parkPointer,xdo,provenance,
        prepare:async(surface,{win})=>{
          await resize(win,1600,960);
          if(surface==="simple"){
            await api("POST","/session/"+id+"/url",{url:"about:blank"});
            assert.equal(await execution("return location.href;"),"about:blank");
            await execution(installSimpleInteractivePage);
          }
          parkPointer();
        }
      });
    } catch(error) {
      // Never retry with different guards or let a diagnostic replace the
      // uploaded stock evidence. OS read failures are named without paths.
      report={schemaVersion:1,status:"unqualified",scope:"diagnostic only; stock gate unchanged",
        sourceCommit:process.env.GITHUB_SHA,reason:error?.code&&error.code!=="ERR_ASSERTION"?
          "Ordinary witness unavailable ("+String(error.code).slice(0,40)+").":
          String(error?.message??error).slice(0,300)};
    }
    await writeFile(output,JSON.stringify(report,null,2)+"\n");
    console.log("Native route-ablation diagnostic: "+report.status+" (stock gate unchanged).");
  } else {
  const {pid,win} = await openPackagedSession();
  await resize(win,1600,960);
  parkPointer();
  const beforeSnapshots = await measureIdle(pid,execution);
  // Invoke a benign real CLI operation through the packaged UI. The external
  // launcher audit runs before the CLI and never changes its stdout.
  await navigate("checks","System checks");
  await click('[data-check="benchmarks"]');
  await until(async () => {
    const status = await execution("return document.querySelector('#operation .badge')?.textContent;");
    if (status === "Check failed") {
      if (await execution("return Boolean(document.querySelector('#operation details[data-report-stream=diagnostics]'));")) {
        await click('#operation details[data-report-stream="diagnostics"] summary');
        const detail = await until(() => execution("return document.querySelector('#operation details[data-report-stream=diagnostics] pre')?.textContent;"),"CLI failure details");
        throw Error(detail);
      }
      throw Error("The genuine CLI check did not finish successfully.");
    }
    return status === "Command finished";
  },"genuine Rusty Stack CLI completion");
  await click('#operation details[data-report-stream="output"] summary');
  const cliOutput = await until(async () => {
    const result = await execution("return {status:document.querySelector('#operation .badge')?.textContent, output:document.querySelector('#operation pre.output')?.textContent, diagnostics:document.querySelector('#operation pre[aria-label=\"CLI diagnostics\"]')?.textContent};");
    if (result.status === "Check failed") throw Error(result.diagnostics || result.output || "The real CLI check failed.");
    return result.status === "Command finished" && result.output?.includes("Available benchmarks:") && result.output.includes("gpu-capability") ? result.output : null;
  },"genuine Rusty Stack bench --list output");
  const hostAudit = await readFile(process.env.RUSTY_QA_HOST_RECEIPT,"utf8");
  assert.match(hostAudit,/Exact bench --list argv, host HOME, clean injected paths, preserved ROCm env/);
  await writeFile(path.join(out,"host-benchmark-list.txt"),cliOutput);
  await navigate("overview","Control room");
  const viewports = [];
  for (const [name,width,height] of [["min",600,480],["medium",1000,700],["wide",1600,960]]) {
    const viewport = await resize(win,width,height);
    assertFits(viewport,"Overview at native " + name);
    assert.equal(viewport.scrollContainer,width >= 791 ? "workbench" : "document");
    viewports.push({name,requested:{width,height},actual:viewport});
    await screenshot(name + "-overview");

    await navigate("components","Component library");
    assert.equal(await execution("return document.querySelectorAll('.component').length;"),manifest.components.length);
    let d = await dimensions();
    assertFits(d,"Catalog at native " + name);
    await screenshot(name + "-catalog");
    await click("#catalog-search");
    const field = await element("#catalog-search");
    await api("POST",field + "/value",{text:"pytorch"});
    await until(async () => await execution("return document.querySelectorAll('#catalog-list .component:not([hidden])').length;") === 1,"catalog filter");
    xdo("key","ctrl+a","BackSpace");
    await until(async () => await execution("return document.querySelectorAll('#catalog-list .component:not([hidden])').length;") === manifest.components.length,"native keyboard clearing of the catalog filter");

    const row = "#catalog-list [data-library-open=rocm]";
    await click(row);
    assert.ok(await execution(`const button=document.querySelector("${row}"), inspector=document.getElementById("library-inspector");
      const focused=document.getElementById("library-inspector-title");
      return button?.getAttribute("aria-expanded")==="true" && focused===document.activeElement
        && focused.textContent==="ROCm" && inspector.textContent.includes("Bundled Rusty Stack manifest")
        && (innerWidth>=1150 ? inspector.parentElement?.classList.contains("library-inspector-dock")
          : inspector.parentElement?.dataset.libraryRow==="rocm");`),"Real library inspector, catalog source and arranged focus");
    assertFits(await dimensions(),"Catalog inspector at native " + name);
    await screenshot(name + "-catalog-inspector",{reset:false});
    xdo("key","Escape");
    await until(() => execution(`const row=document.querySelector("${row}"); return document.activeElement===row
      && row.getAttribute("aria-expanded")==="false";`),"native Escape restores focus to the selected component");
    await execution("document.querySelector('.workbench-scroll')?.scrollTo(0,0); window.scrollTo(0,0);");
    if (name === "medium") {
      // A real wheel gesture tests nested scrolling independently of the
      // unchanged frame-budget workload used for matched comparisons.
      const viewport = await execution(inspectScrollViewport);
      assert.ok(viewport.point,"Medium catalog must offer a real card under the native wheel");
      xdo("mousemove","--window",win,String(viewport.point.x),String(viewport.point.y));
      xdo("click","--repeat","3","5");
      await until(() => execution("const p=document.querySelector('.workbench-scroll'); return p.scrollTop>0 && window.scrollY===0;"),
        "wheel scroll confined to the workbench");
    }
    await navigate("overview","Control room");
    if (name === "medium") {
      assert.equal(await execution("return document.querySelector('.workbench-scroll').scrollTop;"),0,
        "Native route navigation must reset its workbench scroll after wheel input");
    }
    // The guide is not the first focusable child of the redesigned main.
    // Position on its actual preceding workspace link and use native keys.
    await execution("document.querySelector('nav [data-route=checks]').focus({preventScroll:true});");
    assert.equal(await execution("return document.activeElement?.dataset.route;"),"checks");
    xdo("key","Tab");
    await until(async () => await execution("return document.activeElement?.dataset.route;") === "guide","native Tab focus on the guide navigation link");
    xdo("key","Return");
    await until(async () => await readTitle() === "Guided setup","keyboard opening of the guide");
    assert.equal(await execution("return document.activeElement.id;"),"view");
    d = await dimensions();
    assertFits(d,"Guide at native " + name);
    await screenshot(name + "-guide");
    await navigate("overview","Control room");
  }

  parkPointer();
  const idle = await measureIdle(pid,execution);
  const pureFrameInteraction = await nativeFrameSample(pid,{observeMemory:false,correlate:true,identitySurface:"product"});
  parkPointer();
  const afterPrimaryInteraction = await measureIdle(pid,execution);
  // Retain an identical legacy run with peak-sampled PSS for comparison with
  // earlier receipts; the pure frame trace above never reads smaps_rollup.
  const interaction = await nativeFrameSample(pid);
  const visualComparisons = {};
  // A/B control: restore the opt-in chrome live blur in this disposable test
  // only. Never override the packaged UI during the primary measurements.
  await execution("const style=document.querySelector('.chrome').style; style.setProperty('background','#141115e8','important'); style.setProperty('backdrop-filter','blur(7px)','important'); style.setProperty('-webkit-backdrop-filter','blur(7px)','important');");
  const liveBackdrop = await measureIdle(pid,execution);
  assert.match(liveBackdrop.contentsAfter.chrome.filter,/blur\(7px\)/,
    "The old-blur comparison must actually activate WebKit's live effect");
  const pureLiveBackdropInteraction = await nativeFrameSample(pid,{observeMemory:false});
  const liveBackdropInteraction = await nativeFrameSample(pid);
  await execution("const style=document.querySelector('.chrome').style; style.removeProperty('background'); style.removeProperty('backdrop-filter'); style.removeProperty('-webkit-backdrop-filter');");
  visualComparisons.liveBackdrop = liveBackdrop;
  parkPointer();
  visualComparisons.defaultRestored = await measureIdle(pid,execution);
  if (await execution("return [...document.querySelectorAll('.chrome')].some(el=>getComputedStyle(el).position==='sticky');")) {
    await execution("for(const el of document.querySelectorAll('.chrome'))el.style.setProperty('position','static','important');");
    visualComparisons.withoutSticky = await measureIdle(pid,execution);
  }
  const webkitUserAgent = await execution("return navigator.userAgent;");
  await closePackagedSession();
  const controls = await blankAndSimpleControl();
  const scroll = await nativeScrollScenario();
  let cssAblations=null, cssAblationError=null;
  try { cssAblations=await optionalCssAblations(); }
  catch (error) { cssAblationError=error.message; console.warn("Optional, non-gating style diagnostic: "+error.message); }
  const evidence = {
    mode:"Extracted release AppImage, real WebKitGTK under a software Xvfb display",
    limitations:"WebKit rAF timestamps measure browser scheduling, not physical compositor presentation. RSS includes shared mappings; PSS can be unavailable. No hardware GPU, display refresh, or low-end host claim.",
    host:{os:os.release(),arch:os.arch(),cpu:os.cpus()[0]?.model,logicalCpus:os.availableParallelism(),
      webkitUserAgent, display:process.env.DISPLAY},
    viewports,idle,interaction,pureFrameInteraction,beforeSnapshots,afterPrimaryInteraction,visualComparisons,
    liveBackdropInteraction,pureLiveBackdropInteraction,controls:{...controls,simpleScroll:scroll.simple?.receipt ?? null},
    scrollInteraction:scroll.production.receipt,
    scrollErrors:{product:scroll.production.error,simpleControl:scroll.simple?.error ?? null},cssAblations,cssAblationError,hostOperation:{arguments:["bench","--list"],audit:hostAudit.trim()}
  };
  await writeFile(path.join(out,"native-linux-ui.json"),JSON.stringify(evidence,null,2) + "\n");
  console.log("Native UI metrics (software virtual display): " + JSON.stringify({
    viewports, idleComparisons:{beforeSnapshots:summarizeIdle(beforeSnapshots),afterSnapshots:summarizeIdle(idle),
      afterPrimaryInteraction:summarizeIdle(afterPrimaryInteraction),
      blank:summarizeIdle(controls.blank),simple:summarizeIdle(controls.simple),
      ...Object.fromEntries(Object.entries(visualComparisons).map(([name,m]) => [name,summarizeIdle(m)]))},
    frameOnlyMs:pureFrameInteraction.percentilesMs,frameOnlyAbove20Ms:pureFrameInteraction.countAbove20ms,
    frameOnlyAbove34Ms:pureFrameInteraction.countAbove34ms,
    liveBackdropFrameOnlyMs:pureLiveBackdropInteraction.percentilesMs,
    liveBackdropFrameOnlyAbove20Ms:pureLiveBackdropInteraction.countAbove20ms,
    liveBackdropFrameOnlyAbove34Ms:pureLiveBackdropInteraction.countAbove34ms,
    frameMs:interaction.percentilesMs, above20Ms:interaction.countAbove20ms, above34Ms:interaction.countAbove34ms,
    liveBackdropFrameMs:liveBackdropInteraction.percentilesMs,
    liveBackdropAbove20Ms:liveBackdropInteraction.countAbove20ms,liveBackdropAbove34Ms:liveBackdropInteraction.countAbove34ms,
    simpleInteractiveFrameOnlyMs:controls.simpleInteractive.percentilesMs,
    simpleInteractiveAbove20Ms:controls.simpleInteractive.countAbove20Ms,
    phaseComparison:{default:pureFrameInteraction.phaseTrace,liveBackdrop:pureLiveBackdropInteraction.phaseTrace,
      simpleInteractive:controls.simpleInteractive.phaseTrace},
    idleMs:idle.elapsedMs, idleCpuPercentOfOneCore:idle.cpuPercentOfOneCore, idleRssKiB:idle.after.totalRssKiB,
    idlePssKiB:idle.after.totalPssKiB, maxObservedRssKiB:interaction.maxObservedRssKiB, maxObservedPssKiB:interaction.maxObservedPssKiB
  }));
  const scrollViewport = scroll.production.receipt?.witness.before;
  console.log("Actual X11 wheel timing (software virtual display): " + JSON.stringify({
    product:scroll.production.metrics, simpleControl:scroll.simple?.metrics ?? null, errors:evidence.scrollErrors,
    geometry:scrollViewport ? {width:scrollViewport.width,height:scrollViewport.height,
      viewport:scrollViewport.clientHeight,scrollRange:scrollViewport.maximum} : null,
    note:"rAF timestamps are quantized to milliseconds here; exact 1000/60 and 2000/60 crossings are descriptive, not physical presentation."
  }));
  if (cssAblations) console.log("Optional test-only CSS controls: " + JSON.stringify(
    Object.fromEntries(Object.entries(cssAblations).map(([name,trace])=>[name,trace.phaseTrace]))));
  const optionalCapture = await verifyOptionalCapture();
  await writeFile(path.join(out,"native-opt-in-capture.json"),JSON.stringify(optionalCapture,null,2)+"\n");
  console.log("Verified the optional recorder on the packaged asset protocol: explicit load, start, cancel, truthful readonly result.");
  if (process.env.RUSTY_QA_DOM_COST==="1") {
    // The ordinary frame, scroll and package reports are already complete.
    // Never read this optional evidence to make an acceptance decision.
    try {
      const {runDomCostDiagnostic}=await import("./native-dom-cost.mjs");
      let matchingViewport;
      const report=await runDomCostDiagnostic({
        open:openPackagedSession,close:closePackagedSession,catalogSize:manifest.components.length,
        execute:execution,workload:()=>runNavigationTyping({navigate,element,api,xdo}),
        prepare:async (mode,{win})=>{
          const bounds=await resize(win,1600,960);
          const viewport={width:bounds.width,height:bounds.height};
          if (mode==="product") matchingViewport=viewport;
          else {
            assert.deepEqual(viewport,matchingViewport,"DOM diagnostic viewports must match");
            await api("POST","/session/"+id+"/url",{url:"about:blank"});
            assert.equal(await execution("return location.href;"),"about:blank");
            await execution(installSimpleInteractivePage);
          }
          parkPointer();
        }
      });
      await writeFile(path.join(out,"native-linux-dom-cost.json"),JSON.stringify(report,null,2)+"\n");
      console.log("Optional native DOM-cost diagnostic: "+report.status+" (does not feed the frame gate).");
    } catch {
      console.warn("Optional native DOM-cost diagnostic could not produce evidence.");
    }
  }
  if (process.env.RUSTY_QA_RENDER_ISOLATION==="1") {
    // The unmodified cadence and package receipts already exist. The
    // render diagnostic cannot affect or substitute for those receipts.
    try {
      const {runRenderIsolation}=await import("./native-render-isolation.mjs");
      const report=await runRenderIsolation({
        open:openPackagedSession,close:closePackagedSession,execute:execution,navigate,
        catalogSize:manifest.components.length,
        prepare:async ({win})=>{ await resize(win,1600,960); parkPointer(); },
        sample:({pid})=>nativeFrameSample(pid,{observeMemory:false})
      });
      await writeFile(path.join(out,"native-linux-render-isolation.json"),JSON.stringify(report,null,2)+"\n");
      console.log("Optional native render isolation: "+report.status+" (does not feed the frame gate).");
    } catch {
      console.warn("Optional native render isolation could not produce evidence.");
    }
  }
  const {captureOrdinaryVisuals}=await import("./native-visual-witness.mjs");
  await captureOrdinaryVisuals({out,bundle:process.env.RUSTY_QA_APPIMAGE_BUNDLE,head:process.env.GITHUB_SHA,
    open:openPackagedSession,close:closePackagedSession,resize,navigate,dimensions,assertFits,execution,click,screenshot,xdo,until,
    hashBundle:async bundle=>(await execNative("sha256sum",[bundle],{timeout:60_000,encoding:"utf8"})).stdout.slice(0,64)});
  console.log("Verified ordinary packaged screenshots for first-run guide, Preferences and draft inference controls separately from the timing gate.");
  if (process.env.RUSTY_QA_RENDER_ISOLATION==="1") {
    // Reuse the exact-head opt-in; no changes to the product or cadence gate.
    // All interactions in the timed clear window are the existing real X11 keys.
    try {
      const {runSearchClearIsolation}=await import("./native-search-clear-isolation.mjs");
      const report=await runSearchClearIsolation({
        open:openPackagedSession,close:closePackagedSession,
        execute:execution,executeAsync:script=>api("POST","/session/"+id+"/execute/async",{script,args:[]}),
        clear:()=>xdo("key","ctrl+a","BackSpace"),
        prepare:async ({win,pid},catalogScope)=>{
          const checkOwner=()=>{
            assert.equal(xdo("getwindowpid",win),String(pid),"Search isolation must use the owned native window");
            assert.equal(xdo("getwindowfocus"),win,"Search isolation native window lost foreground");
          };
          await resize(win,1600,960);
          await navigate("components","Component library");
          await click("#catalog-search");
          if (catalogScope==="foundation") {
            // Same trusted Tab/Down transition proven by the ordinary keyboard witness.
            checkOwner();
            assert.equal(await execution("return document.activeElement.id;"),"catalog-search");
            xdo("key","Tab");
            await until(()=>execution("return document.activeElement.id==='catalog-category';"),"native Category focus");
            checkOwner();
            xdo("key","Down");
            await until(()=>execution("return document.getElementById('catalog-category').value==='Foundation';"),"native Foundation category");
            await click("#catalog-search");
          }
          await api("POST",(await element("#catalog-search"))+"/value",{text:"rocm"});
          parkPointer();
          await until(()=>execution(`const rows=[...document.querySelectorAll("#catalog-list [data-library-row]")];
            return document.activeElement?.id==="catalog-search" && document.activeElement.value==="rocm"
              && rows.filter(row=>!row.hidden).length===2
              && document.getElementById("catalog-category").value===${JSON.stringify(catalogScope==="all"?"":"Foundation")};`),"matched search-clear starting state");
          // Excluded from sampling: settle and witness geometry before the recorder is armed.
          await api("POST","/session/"+id+"/execute/async",{script:"const done=arguments[0]; requestAnimationFrame(()=>requestAnimationFrame(()=>done(true)));",args:[]});
          checkOwner();
          return execution(`const field=document.getElementById("catalog-search"),rows=[...document.querySelectorAll("#catalog-list [data-library-row]")],
            rect=node=>{const r=node.getBoundingClientRect(); return [r.x,r.y,r.width,r.height];},
            visible=rows.filter(row=>!row.hidden), pane=document.querySelector(".workbench-scroll");
            return {category:document.getElementById("catalog-category").value,query:field.value,
              focused:document.activeElement===field&&document.hasFocus()&&!document.querySelector("dialog[open]"),tally:document.getElementById("library-results-count").textContent,
              selectedOrExpanded:!!document.querySelector("#catalog-list input[type=checkbox]:checked, #catalog-list [data-library-open][aria-expanded=true]"),
              rows:rows.map(row=>row.dataset.libraryRow),visibleIds:visible.map(row=>row.dataset.libraryRow).sort(),
              viewport:[innerWidth,innerHeight],scroll:[window.scrollX,window.scrollY,pane.scrollLeft,pane.scrollTop],
              fieldRect:rect(field),rowRects:visible.map(row=>rect(row))};`);
        }
      });
      await writeFile(path.join(out,"native-linux-search-clear-isolation.json"),JSON.stringify(report,null,2)+"\n");
      console.log("Optional native search-clear isolation: "+report.status+" (does not feed the frame gate).");
    } catch (error) {
      await writeFile(path.join(out,"native-linux-search-clear-isolation.json"),JSON.stringify({
        schema:1,status:"unqualified",reason:String(error?.message??error),scope:"diagnostic-only"
      },null,2)+"\n");
      console.warn("Optional native search-clear isolation could not produce evidence.");
    }
  }

  if (process.env.RUSTY_QA_OFFSCREEN_ROWS==="1") {
    // A different surface from shell containment and input isolation. The
    // actual normal package/frame reports already exist; this is never a gate.
    try {
      const {runOffscreenIsolation}=await import("./native-offscreen-isolation.mjs");
      const report=await runOffscreenIsolation({
        open:openPackagedSession,close:closePackagedSession,
        ids:manifest.components.map(item=>item.id),
        adapter:async ({win,pid},viewport)=>{
          const bounds=await resize(win,viewport.width,viewport.height);
          assert.equal(bounds.width,viewport.width,"exact offscreen viewport breakpoint");parkPointer();
          const own=()=>{
            assert.equal(xdo("getwindowpid",win),String(pid),"offscreen test owns native window");
            assert.equal(xdo("getwindowfocus"),win,"offscreen native window lost foreground");
          };
          const keyMap={"Control+a":"ctrl+a","Backspace":"BackSpace","Enter":"Return","Space":"space"};
          return {execute:execution,navigate,click,
            key:async key=>{own();xdo("key",keyMap[key]??key);},
            type:async text=>{own();await api("POST",(await element("#catalog-search"))+"/value",{text});},
            settle:async ()=>{await api("POST","/session/"+id+"/execute/async",{
              script:"const done=arguments[0];requestAnimationFrame(()=>requestAnimationFrame(()=>done(true)));",args:[]});},
            wheel:async ()=>{
              own();const bounds=await dimensions(),view=await execution(inspectScrollViewport);
              const point=view?.point??{x:Math.floor(bounds.width/2),y:Math.floor(bounds.height*0.8)};
              xdo("mousemove","--window",win,String(point.x),String(point.y));xdo("click","--repeat","4","5");
            },
            ax:async state=>{
              const active=state.rows.filter(row=>!row.hidden);
              const probes=[active[0],active.at(-1)].filter((row,i,all)=>row&&all.indexOf(row)===i);
              try{
                const values=[];
                for(const row of probes){
                  const e=await element('#catalog-list [data-library-open="'+row.id+'"]');
                  const role=await api("GET",e+"/computedrole"),label=await api("GET",e+"/computedlabel");
                  values.push({id:row.id,role,label});
                }
                assert.ok(values.every(value=>value.role==="button"&&typeof value.label==="string"&&value.label.length>0),
                  "Native computed accessible role/name invalid");
                return {supported:true,values};
              }catch(error){
                if(error?.name==="AssertionError")throw error;
                return {supported:false,reason:"Native computed role/label endpoint unavailable"};
              }
            },
            screenshot:async name=>{parkPointer();await screenshot("offscreen-"+name,{reset:false});
              return readFile(path.join(out,"offscreen-"+name+".png"));}
          };
        },
        sample:({pid})=>nativeFrameSample(pid,{observeMemory:false})
      });
      await writeFile(path.join(out,"native-linux-offscreen-rows.json"),JSON.stringify({
        ...report,sourceCommit:process.env.GITHUB_SHA,bundleSha256:(await execNative("sha256sum",[process.env.RUSTY_QA_APPIMAGE_BUNDLE],{timeout:60000,encoding:"utf8"})).stdout.slice(0,64)
      },null,2)+"\n");
      console.log("Optional native offscreen rows: "+report.status+" (does not feed the frame gate).");
    }catch(error){
      await writeFile(path.join(out,"native-linux-offscreen-rows.json"),JSON.stringify({
        schema:1,status:"incomplete",sourceCommit:process.env.GITHUB_SHA,scope:"diagnostic only; stock gate unaffected",
        reason:String(error?.message??error).slice(0,1500)
      },null,2)+"\n");
      console.warn("Optional native offscreen rows did not produce qualified evidence.");
    }
  }

  if (process.env.RUSTY_QA_INPUT_ISOLATION==="1") {
    // Independent exact-head opt-in. No repeated DOM/paint/search controls.
    // Ordinary package, frame and scroll acceptance evidence is already saved.
    try {
      const {runNativeInputIsolation}=await import("./native-input-isolation.mjs");
      const report=await runNativeInputIsolation({
        open:openPackagedSession,close:closePackagedSession,execute:execution,
        executeAsync:script=>api("POST","/session/"+id+"/execute/async",{script,args:[]}),
        navigate,element,api,xdo,park:parkPointer,catalogSize:manifest.components.length,
        // Same stock selector/click/title/focus operations. Only capture the
        // host timestamp immediately before the actual click POST; no extra IPC.
        driverNavigate:async (route,heading,mark)=>{
          const target=await element('[data-route="'+route+'"]');
          await mark();
          await api("POST",target+"/click",{});
          await until(async()=>await readTitle()===heading,heading);
          assert.equal(await execution("return document.activeElement.id;"),"view","Navigation must move focus to main");
        },
        prepare:async (surface,{win})=>{
          await resize(win,1600,960);
          if(surface==="simple"){
            await api("POST","/session/"+id+"/url",{url:"about:blank"});
            assert.equal(await execution("return location.href;"),"about:blank");
            await execution(installSimpleInteractivePage);
          }
          parkPointer();
        }
      });
      await writeFile(path.join(out,"native-linux-input-isolation.json"),JSON.stringify(report,null,2)+"\n");
      console.log("Optional paced driver/persistent XTest isolation: "+report.status+" (does not feed the frame gate).");
    } catch {
      await writeFile(path.join(out,"native-linux-input-isolation.json"),JSON.stringify({
        schemaVersion:1,status:"incomplete",note:"Optional diagnostic failed before a qualified receipt; stock gate unaffected."
      },null,2)+"\n");
      console.warn("Optional native input isolation could not produce complete evidence.");
    }
  }

  console.log("Verified real native AppImage, 12 screenshots, including actual library inspectors at all three sizes, responsive layout, catalog search, keyboard focus, guide navigation, native workbench scrolling and genuine bench --list through the host.");
  }
} finally {
  if (id) await api("DELETE","/session/" + id,undefined,5000).catch(error => console.error(error.message));
  driver.kill("SIGTERM");
}
