import assert from "node:assert/strict";
import {execFile,spawn,spawnSync} from "node:child_process";
import {createHash} from "node:crypto";
import {existsSync} from "node:fs";
import {lstat,mkdir,readFile,realpath,writeFile} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {createInterface} from "node:readline";
import {fileURLToPath} from "node:url";
import {promisify} from "node:util";
import {setTimeout as sleep} from "node:timers/promises";
import {observeCatalogScroll} from "./windows-native-catalog-scroll.mjs";
import {validateUiaFrameReceipt,validateUiaFrameViewport} from "./windows-native-uia-frames.mjs";
import {classifyOwnedProfile} from "./windows-native-profile.mjs";
import {compactGuideEvidence,isCompactGuideClient} from "./windows-native-compact-guide.mjs";
import {freshModelShellProved,modelsFixtureHosted,projectNativeModelLibrary,requiredNativeRecipes,selectOrdinaryModelProfile,validateNativeDefault,validateNativeReadOnly,validateNativeStoreSnapshots} from "./windows-native-installed-evidence.mjs";

const [appPath,out,profile,modelPreSmoke,modelPostSmoke] = process.argv.slice(2);
assert.equal(process.platform,"win32","Run Windows native QA on a real Windows runner.");
assert.ok(appPath && out && profile && path.isAbsolute(appPath) && path.isAbsolute(profile),"Pass the verified installed executable, output directory and fresh absolute profile directory.");
assert.equal(path.basename(appPath),"rusty-stack-desktop.exe");
if (process.env.RUSTY_QA_MODEL_LIBRARY==="1") {
  // Direct invocation cannot launch even the disposable WebView timing
  // session with Models armed unless the installer proved the fresh shell.
  assert.ok(modelsFixtureHosted(process.env,process.platform) && existsSync(process.env.RUNNER_TEMP) &&
    modelPreSmoke==="shell-root-absent" && modelPostSmoke==="shell-root-prepared",
  "Installed Windows Models qualification requires fresh hosted-shell evidence.");
}
assert.equal(existsSync(profile),false,"WebView2 QA needs a new private profile.");
await mkdir(out,{recursive:true});
const profileAllocatedAtMs = Date.now();
await mkdir(profile,{recursive:false});
const canonicalProfile = await realpath(profile);

const config = JSON.parse(await readFile(new URL("../../src-tauri/tauri.conf.json",import.meta.url),"utf8"));
const minimum = config.app.windows.find(window => window.label === "main");
assert.ok(minimum?.minWidth > 0 && minimum?.minHeight > 0,"Expected safe minimum dimensions for the product main window.");
const evidence = {
  system:{os:os.release(),cpu:os.cpus()[0]?.model,logicalCpus:os.cpus().length,memoryBytes:os.totalmem(),runner:process.env.RUNNER_OS ?? null},
  limits:["Virtual Windows runner; no physical GPU, panel or WSL guest performance claim.",
    "Screenshots are from the installed WebView2 content surface, without title bar.",
    "CDP keyboard events target only the installed WebView2; the UIA fallback uses SendInput only after verifying the owned HWND is foreground.",
    "RSS sums working sets and can double-count shared pages. Private commit is not resident memory.",
    "Frame timestamps are native WebView requestAnimationFrame scheduling intervals, not hardware presentation.",
    "Cold launch and idle measurements include the disposable WebView2 debug configuration; cold time includes reading readiness via CDP."],
  cold:{samples:[]},
  viewports:[],
  presentation:{osCompositor:"not-measured",physicalDisplay:"not-measured",physicalGpu:"not-measured"}
};
const save = () => writeFile(path.join(out,"native-windows-report.json"),JSON.stringify(evidence,null,2) + "\n");

function ownedRpc(child,send) {
  let next = 0;
  const pending = new Map();
  const complete = (id,result,error) => {
    const item = pending.get(id);
    if (!item) return;
    clearTimeout(item.timer);
    pending.delete(id);
    if (error) item.reject(new Error(String(error)));
    else item.resolve(result);
  };
  const close = error => {
    for (const id of pending.keys()) complete(id,null,error);
  };
  if (child) {
    child.on("error",err => close(err.message));
    child.on("exit",code => close("Windows QA helper exited: " + code));
  }
  const request = (packet) => new Promise((resolve,reject) => {
    const id = ++next;
    const timer = setTimeout(() => complete(id,null,"Timed out: " + (packet.method ?? packet.op)),12000);
    pending.set(id,{resolve,reject,timer});
    try { send({...packet,id}); }
    catch (error) { complete(id,null,error.message); }
  });
  return {complete,close,request};
}

const helper = spawn("pwsh",["-NoLogo","-NoProfile","-NonInteractive","-File",
  fileURLToPath(new URL("./windows-native-win32.ps1",import.meta.url))],{windowsHide:true,stdio:["pipe","pipe","pipe"]});
let helperReady = false;
let helperError;
let helperStderr = "";
helper.on("error",err => { helperError = err; });
helper.stdin.on("error",err => { helperError = err; });
helper.stderr.on("data",data => { helperStderr = (helperStderr + data.toString()).slice(-8192); });
const native = ownedRpc(helper,packet => helper.stdin.write(JSON.stringify(packet) + "\n"));
createInterface({input:helper.stdout}).on("line",line => {
  try {
    const msg = JSON.parse(line);
    if (msg.ready) helperReady = true;
    else native.complete(msg.id,msg.result,msg.error);
  } catch (err) { helperError = err; }
});

let app;
let appError;
let socket;
let cdp;
let coldTimer;
let coldSample;
let startupMs;
let closed = false;
class ObservationTimeout extends Error {}
async function until(check,label,timeout=15_000) {
  const deadline = performance.now() + timeout;
  do {
    if (helperError) throw helperError;
    if (helper.exitCode !== null) throw Error(helperStderr || "Win32 QA helper exited.");
    if (appError) throw appError;
    if (app?.exitCode != null) throw Error("The installed desktop exited with " + app.exitCode);
    const result = await check();
    if (result) return result;
    await sleep(90);
  } while (performance.now() < deadline);
  throw new ObservationTimeout("Timed out waiting for " + label + ".");
}

async function activePortFile(root) {
  // The runtime owns this exact subdirectory; do not enumerate test caches
  // or system profiles while waiting for the private port file.
  const options = [path.join(root,"EBWebView","DevToolsActivePort"),path.join(root,"DevToolsActivePort")];
  for (const file of options) {
    const raw = await readFile(file,"utf8").catch(err => {
      if (err.code === "ENOENT") return "";
      throw err;
    });
    if (raw.trim()) evidence.debugger.portFilePresent = true;
    const [port,endpoint] = raw.trim().split(/\r?\n/);
    if (/^\d{1,5}$/.test(port) && +port > 0 && +port <= 65535 && /^\/devtools\/browser\/[0-9a-f-]+$/i.test(endpoint)) {
      return {port,endpoint};
    }
  }
  return null; // A new profile may still be writing this two-line file.
}
function checkedSocket(raw,port) {
  const url = new URL(raw);
  assert.equal(url.protocol,"ws:");
  assert.ok(["127.0.0.1","localhost","[::1]"].includes(url.hostname),"A non-loopback debugging endpoint is never allowed.");
  assert.equal(url.port,port);
  assert.equal(url.username + url.password + url.search + url.hash,"");
  url.hostname = "127.0.0.1";
  return url;
}
async function connectFileScope({port,endpoint}) {
  const origin = "http://127.0.0.1:" + port;
  const get = name => fetch(origin + "/json/" + name,{redirect:"error",signal:AbortSignal.timeout(1800)})
    .then(response => { if (!response.ok) throw Error("WebView discovery HTTP " + response.status); return response.json(); });
  const version = await get("version").catch(() => null);
  if (!version) return null;
  evidence.debugger.privateBrowserResponded = true;
  assert.ok(version.webSocketDebuggerUrl,"Private WebView2 discovery reply lacks a debugger endpoint.");
  assert.equal(checkedSocket(version.webSocketDebuggerUrl,port).pathname,endpoint,"The browser must match the ephemeral profile's own discovery file.");
  const list = await get("list");
  const targets = list.filter(item => item.type === "page" && /^https?:\/\/tauri\.localhost(?:[/?#]|$)/.test(item.url));
  assert.ok(targets.length <= 1,"Expected a single local packaged app target.");
  if (targets.length === 0 || !targets[0].webSocketDebuggerUrl) return null;
  const url = checkedSocket(targets[0].webSocketDebuggerUrl,port);
  assert.match(url.pathname,/^\/devtools\/page\/[0-9a-f-]+$/i);
  return {version,url};
}

const method = (method,params={}) => cdp.request({method,params});
async function evaluate(expression,awaitPromise=false) {
  const result = await method("Runtime.evaluate",{expression,awaitPromise,returnByValue:true});
  if (result.exceptionDetails) throw Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
  return result.result.value;
}
const view = () => evaluate("({width:innerWidth,height:innerHeight,layout:document.documentElement.scrollWidth,dpr:devicePixelRatio,visibility:document.visibilityState})");
const title = () => evaluate("document.getElementById('page-title')?.textContent ?? null");
async function click(selector) {
  const rect = await evaluate("(()=>{const node=document.querySelector(" + JSON.stringify(selector) + "); if (!node) throw Error('Missing control'); node.scrollIntoView({block:'nearest'});const r=node.getBoundingClientRect();return {x:r.left+r.width/2,y:r.top+r.height/2};})()");
  await method("Input.dispatchMouseEvent",{type:"mousePressed",button:"left",buttons:1,clickCount:1,...rect});
  await method("Input.dispatchMouseEvent",{type:"mouseReleased",button:"left",buttons:0,clickCount:1,...rect});
}
async function key(key,virtualKey) {
  const spec = {key,code:key,windowsVirtualKeyCode:virtualKey,nativeVirtualKeyCode:virtualKey};
  await method("Input.dispatchKeyEvent",{type:"rawKeyDown",...spec});
  if (key === "Enter") {
    await method("Input.dispatchKeyEvent",{type:"char",key,code:key,text:"\r",unmodifiedText:"\r",windowsVirtualKeyCode:virtualKey});
  }
  await method("Input.dispatchKeyEvent",{type:"keyUp",...spec});
}
async function route(name,heading) {
  await click('[data-route="' + name + '"]');
  await until(async () => await title() === heading,heading);
}
async function requireMainFocus() {
  await until(async () => await evaluate("document.activeElement?.id") === "view","focus in the main route");
}
async function screenshot(name) {
  await evaluate("new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))",true);
  const reply = await method("Page.captureScreenshot",{format:"png",fromSurface:true,captureBeyondViewport:false});
  const png = Buffer.from(reply.data,"base64");
  assert.equal(png.subarray(0,8).toString("hex"),"89504e470d0a1a0a");
  assert.ok(png.readUInt32BE(16) >= 590 && png.readUInt32BE(20) >= 450,"The app screenshot must contain the real client viewport.");
  await writeFile(path.join(out,name + ".png"),png);
}

async function geometry(name,width,height) {
  await native.request({op:"window",pid:app.pid,width,height});
  const actual = await until(async () => {
    const next = await view();
    return Math.abs(next.width-width)<=5 && Math.abs(next.height-height)<=10 ? next : null;
  },"installed window geometry " + name + " (" + width + "×" + height + ")");
  const hwnd = await native.request({op:"window",pid:app.pid});
  assert.ok(Math.abs(hwnd.clientWidth/actual.dpr-actual.width)<=5,"Win32 client width and native WebView resize must agree.");
  assert.ok(Math.abs(hwnd.clientHeight/actual.dpr-actual.height)<=10,"Win32 client height and native WebView resize must agree.");
  assert.ok(actual.layout <= actual.width,"Overview content overflows " + name);
  assert.equal(actual.visibility,"visible");
  evidence.viewports.push({name,requested:{width,height},webview:actual,nativeWindow:hwnd});
  return hwnd;
}

async function processSample() {
  const rows = await native.request({op:"processes",pid:app.pid});
  assert.ok(Array.isArray(rows),"Windows process counters must be an array.");
  const total = key => rows.reduce((sum,row) => sum + row[key],0);
  return {atMs:performance.now()-startupMs,rows,totalRssKiB:total("rssKiB"),totalPrivateKiB:total("privateKiB")};
}
const coreUse = (before,after) => {
  const earlier = new Map(before.rows.map(row=>[row.pid + ":" + row.startTicks,row.cpuMs]));
  const delta = after.rows.reduce((sum,row) => {
    const start = earlier.get(row.pid + ":" + row.startTicks);
    return sum + (start === undefined ? 0 : Math.max(0,row.cpuMs-start));
  },0);
  return {matchedCpuMs:delta,intervalMs:after.atMs-before.atMs,
    percentOfOneCore:delta/(after.atMs-before.atMs)*100,
    appeared:after.rows.filter(row => !earlier.has(row.pid + ":" + row.startTicks)).map(row => row.name),
    exitedCount:before.rows.length - after.rows.filter(row => earlier.has(row.pid + ":" + row.startTicks)).length};
};
const scheduleCold = async () => {
  if (!closed) {
    try { evidence.cold.samples.push(await processSample()); }
    catch (err) { evidence.cold.sampleError = err.message; }
  }
};

function requireRealProcesses(sample) {
  assert.ok(sample.rows.some(row => row.pid === app.pid) &&
    sample.rows.some(row => row.name.toLowerCase() === "msedgewebview2"),
    "No real application/WebView2 descendant counters were collected.");
}

async function settledIdle() {
  const before = await processSample();
  requireRealProcesses(before);
  await sleep(5000);
  const after = await processSample();
  requireRealProcesses(after);
  return {before,after,...coreUse(before,after)};
}

const runChild = promisify(execFile);
async function uiAutomation(route) {
  const file = fileURLToPath(new URL("./windows-native-uia.ps1",import.meta.url));
  const {stdout,stderr} = await runChild("powershell.exe",[
    "-NoLogo","-NoProfile","-NonInteractive","-File",file,"-AppPid",String(app.pid),"-Route",route
  ],{windowsHide:true,timeout:route === "Frames" ? 38000 : ["NativeReadOnly","ModelsOnly"].includes(route) ? 42000 : 25000,maxBuffer:route === "Frames" ? 2_000_000 : 32768});
  assert.equal(stderr.trim(),"","Unexpected native keyboard helper diagnostics.");
  const description = JSON.parse(stdout.replace(/^\uFEFF/,"").trim());
  assert.equal(description.route,route);
  if (route === "Frames") {
    assert.ok(description.inputMode==="owned-pointer-focus-and-keyboard" &&
      (description.captureJson===null || (typeof description.captureJson==="string" && description.captureJson.length<=300000)) &&
      (description.failure || typeof description.captureJson==="string"),
    "The local frame timing report must come from the bounded accessible readonly control.");
  } else if (route === "ModelsOnly") {
    assert.equal(description.schema,1);
  } else if (route === "CompactGuide") {
    assert.equal(description.schema,1);
  } else if (route === "NativeDefault") {
    validateNativeDefault(description);
  } else if (route === "NativeReadOnly") {
    validateNativeReadOnly(description);
  } else if (route !== "Scroll") {
    assert.deepEqual(description.nativeKeys,route === "Overview" ? ["Enter"] : ["Tab","Enter"]);
  }
  return description;
}

async function recordCatalogScroll() {
  const pid = app.pid;
  evidence.catalogScroll = await observeCatalogScroll({
    pid,
    inspectWindow:()=>native.request({op:"window",pid}),
    uiAutomation
  });
}

async function attestOwnedProfile() {
  const rows = await native.request({op:"webview-profile",pid:app.pid});
  assert.ok(Array.isArray(rows) && rows.length===1,"Only a single owned WebView2 browser profile can be attested.");
  const {dataDir,...identity}=rows[0];
  const location=classifyOwnedProfile(profile,dataDir) ?? classifyOwnedProfile(canonicalProfile,dataDir);
  assert.ok(location,"The owned WebView2 browser did not select the newly allocated profile.");
  const claimed=location==="root" ? profile : path.join(profile,location);
  const resolved=await realpath(claimed);
  assert.equal(classifyOwnedProfile(canonicalProfile,resolved),location,
    "The selected private profile resolves outside its approved location.");
  // Stat only known, isolated metadata. Never read or persist profile content.
  const localState=await lstat(path.join(resolved,"Local State"));
  assert.ok(localState.isFile(),"The installed WebView2 profile did not create a regular Local State file.");
  return {...identity,location,localStateBytes:localState.size,localStateBirthMs:localState.birthtimeMs,checkedAtMs:Date.now()};
}

function validatePartsAttestation(parts,raw) {
  assert.ok(Number.isInteger(parts?.partCount) && parts.partCount >= 2 && parts.partCount <= 256 &&
    parts.bytes === Buffer.byteLength(raw,"utf8") &&
    /^[0-9a-f]{64}$/.test(parts.sha256) &&
    parts.sha256 === createHash("sha256").update(raw,"utf8").digest("hex"),
  "Readonly multipart UTF-8 receipt did not retain its exact verified digest and length.");
}

function assessPartsAccessibility(observation,raw,captureId) {
  const witness = observation.partsAccessibility;
  try {
    assert.ok(witness && typeof witness === "object","Missing readonly report parts accessibility evidence.");
    assert.equal(witness.measuredTransport,observation.readMechanism,"Parts check did not identify the actual measured transport.");
    if (Buffer.byteLength(raw,"utf8") <= 4096) {
      assert.equal(witness.status,"not-required","A single-part report must not claim a multipart proof.");
    } else {
      assert.equal(witness.status,"verified",witness.reason || "Missing verified readonly report parts.");
      assert.equal(witness.exercisedSeparately,observation.readMechanism !== "visible-readonly-parts-sha256",
        "The parts report incorrectly characterized whether the frame receipt depended on that transport.");
      validatePartsAttestation(witness.attestation,raw);
      assert.equal(witness.attestation.captureId,captureId,"The visible report parts belonged to a different capture.");
    }
    return witness;
  } catch (err) {
    return {...witness,status:"failed",measuredTransport:observation.readMechanism,reason:err.message};
  }
}

async function optionalUiaFrames() {
  const evidence = {verified:false,source:"read-only in-app frame timing with owned native pointer focus and keyboard navigation"};
  try {
    const viewport = await native.request({op:"frame-window",pid:app.pid,minWidth:minimum.minWidth,minHeight:minimum.minHeight});
    validateUiaFrameViewport(viewport,app.pid);
    evidence.viewport = viewport;
    evidence.viewportPurpose = "largest fitting work-area viewport for the native same-route rail pointer focus; min and max functional checks remain separate";
    console.log("Windows hybrid timing uses actual " + viewport.clientWidth + "×" + viewport.clientHeight +
      " physical client at " + viewport.dpi + " DPI.");
    evidence.profileProof = {allocatedAtMs:profileAllocatedAtMs,before:await attestOwnedProfile()};
    const {captureJson,...observation} = await uiAutomation("Frames");
    evidence.observation = observation;
    const failure=observation.failure;
    if (failure?.foreground === true && failure.turn === -1 && !observation.arm && failure.stage !== "arm-capture") {
      // No clicks or focus recovery. Preserve what the owned app actually
      // showed on the failed pre-arm attempt, not an earlier route image.
      try { evidence.preArmFailureScreenshot = await captureOwnedClient("native-os-frame-prearm-failure.png",true); }
      catch (error) { evidence.preArmScreenshotError = error.message; }
    }
    try { evidence.profileProof.after = await attestOwnedProfile(); }
    catch (error) { evidence.profileEndError = error.message; }
    if (captureJson !== null) {
      if (observation.readMechanism === "visible-readonly-parts-sha256") {
        validatePartsAttestation(observation.partReceipt,captureJson);
      }
      try { evidence.capture = JSON.parse(captureJson); }
      catch (error) {
        evidence.receiptParseError = error.message;
        evidence.partialCaptureJson = captureJson; // already bounded and from the exact readonly app control
        if (!failure) throw error;
      }
    }
    if (observation.readMechanism === "visible-readonly-parts-sha256") {
      assert.equal(evidence.capture?.captureId,observation.partReceipt.captureId,
        "The native multipart capture ID did not match the verified receipt.");
    }
    if (failure) throw Error("Native UIA " + failure.stage + " (turn " + failure.turn + "): " + failure.reason);
    evidence.partsAccessibility = assessPartsAccessibility(observation,captureJson,evidence.capture.captureId);
    if (evidence.profileEndError) throw Error(evidence.profileEndError);
    const verified = validateUiaFrameReceipt(evidence,app.pid);
    evidence.active = {captureId:verified.captureId,elapsedMs:verified.elapsedMs,
      completedNavigationPairs:verified.completedNavigationPairs,intervalCount:verified.framesMs.length,
      measuredTransport:observation.readMechanism};
    evidence.verified = true;
    console.log("Validated the local eight-second frame timing report via readonly UIA, with " +
      verified.completedNavigationPairs + " hybrid pointer/keyboard navigation pairs and " + verified.framesMs.length + " active rAF intervals.");
  } catch (error) {
    evidence.reason = String(error.stderr || error.message).trim().slice(0,2000);
    console.log("Windows UIA frame timing is unverified: " + evidence.reason);
  }
  return evidence;
}

async function captureOwnedClient(filename,strictForeground=false) {
  const file = path.join(out,filename);
  await native.request({op:"screen",pid:app.pid,path:file,strictForeground});
  const image = await readFile(file);
  assert.equal(image.subarray(0,8).toString("hex"),"89504e470d0a1a0a");
  return filename;
}

async function recordUnavailableDebugger() {
  // Windows may disallow app debugging. Preserve evidence that can genuinely
  // be gathered from the OS without changing system policy or the package.
  evidence.osFallback = {viewports:[],lesson:
    "Stock native HWND/Win32 and UI Automation for functional verification; frame metrics have separate evidence. DOM overflow and physical composition remain unverified."};
  const nativeWindow = await until(
    () => native.request({op:"window",pid:app.pid}).catch(() => null),
    "the installed app's visible HWND");
  const chromeW = nativeWindow.outerWidth-nativeWindow.clientWidth;
  const chromeH = nativeWindow.outerHeight-nativeWindow.clientHeight;
  const wide = Math.min(1400,Math.floor((nativeWindow.workWidth-chromeW-40)*96/nativeWindow.dpi));
  const height = Math.min(860,Math.floor((nativeWindow.workHeight-chromeH-40)*96/nativeWindow.dpi));
  for (const [name,width,clientHeight] of [["min",600,480],["maximum-visible",wide,height]]) {
    if (width < 600 || clientHeight < 480) continue;
    const geometry = await native.request({op:"window",pid:app.pid,width,height:clientHeight});
    assert.ok(Math.abs(geometry.clientWidth*96/geometry.dpi-width)<=5);
    assert.ok(Math.abs(geometry.clientHeight*96/geometry.dpi-clientHeight)<=10);
    const item = {name,geometry,requested:{width,height:clientHeight},views:[]};
    evidence.osFallback.viewports.push(item);
    await sleep(380);
    // Preserve the initial owned Overview even on runners where the stock
    // accessibility provider is also unavailable.
    try { item.initialCapture = await captureOwnedClient("native-os-" + name + ".png"); }
    catch (err) { item.initialCaptureError = err.message; }
    for (const route of ["Overview","Catalog","Guide","Overview"]) {
      try {
        const result = await uiAutomation(route);
        if (item.views.some(v=>v.route===route)) continue; // final Overview restores shell state
        item.views.push(result);
        result.screenshot = await captureOwnedClient("native-os-" + name + "-" + route.toLowerCase() + ".png");
      } catch (err) {
        item.nativeUiError = String(err.stderr || err.message).trim();
        break;
      }
    }
    await save();
  }
  evidence.osFallback.nativeKeyboardVerified = evidence.osFallback.viewports.length === 2 &&
    evidence.osFallback.viewports.every(item => !item.nativeUiError &&
      ["Overview","Catalog","Guide"].every(route=>item.views.some(view=>view.route===route && view.screenshot)));
  // The suppressed debugger is not a proof that the app layout works, but we
  // can still measure idle after allowing its startup probe to settle.
  await sleep(8500);
  evidence.osFallback.idle = await settledIdle();
  if (evidence.osFallback.nativeKeyboardVerified) evidence.uiaFrame = await optionalUiaFrames();
  await recordCatalogScroll();
}

async function verifyNativeProductAfterTiming() {
  const receipt = evidence.nativeProduct;
  try {
    const viewport = await native.request({op:"frame-window",pid:app.pid,minWidth:minimum.minWidth,minHeight:minimum.minHeight});
    validateUiaFrameViewport(viewport,app.pid);
    receipt.viewport = viewport;
    receipt.store.beforeActions = await native.request({op:"native-store-snapshot"});
    assert.equal(receipt.store.beforeActions.componentsPresent,false,"Native QA cannot use or modify a pre-existing managed component store.");
    try { receipt.readOnly = await uiAutomation("NativeReadOnly"); }
    finally { receipt.store.afterActions = await native.request({op:"native-store-snapshot"}); }
    validateNativeStoreSnapshots(receipt.store);
    const samples=[...evidence.cold.samples,evidence.idle?.before,evidence.idle?.after,
      evidence.osFallback?.idle?.before,evidence.osFallback?.idle?.after].filter(Boolean);
    const wslNames = new Set(["wsl","wslhost","wslservice","wslrelay"]);
    receipt.ownedProcessObservation = {snapshots:samples.length,
      wslProcessesObserved:samples.flatMap(sample=>sample.rows.map(row=>row.name)).filter(name=>wslNames.has(name.toLowerCase())),
      scope:"Owned process snapshots only; these cannot rule out a transient process or establish WSL guest support."};
    assert.deepEqual(receipt.ownedProcessObservation.wslProcessesObserved,[]);
    receipt.verified = true;
    receipt.scope = "Native default and discovery, real native keyboard search, and the three source reviews canceled. " +
      "No consent was granted; vendor payload download, native setup/verification, GPU and the optional WSL guest were not exercised.";
    console.log("Installed native Windows UI proved default selection, discovery, search and source consent canceled; managed component store and exact PATH witnesses were unchanged.");
  } catch (err) {
    receipt.reason = String(err.stderr || err.message).trim().slice(0,2000);
    console.error("Installed native Windows product QA failed independently: " + receipt.reason);
    process.exitCode = 1;
  }
}

const webviewOverrides = new Set(["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS","WEBVIEW2_BROWSER_EXECUTABLE_FOLDER",
  "WEBVIEW2_USER_DATA_FOLDER","WEBVIEW2_RELEASE_CHANNEL_PREFERENCE","WEBVIEW2_RELEASE_CHANNELS",
  "WEBVIEW2_CHANNEL_SEARCH_KIND"]);

function stopOwnedQaApp(child) {
  if (child?.pid && child.exitCode === null && child.signalCode === null) {
    // The exact child started by this fixture, never a process selected by name.
    spawnSync("taskkill.exe",["/PID",String(child.pid),"/T","/F"],
      {timeout:5000,windowsHide:true,stdio:"ignore"});
    if (child.exitCode === null && child.signalCode === null) child.kill();
  }
}
async function finishTimingApp() {
  socket?.close();
  const child = app;
  stopOwnedQaApp(child);
  const deadline = performance.now()+5000;
  while (child.exitCode === null && child.signalCode === null && performance.now()<deadline) await sleep(40);
  assert.ok(child.exitCode !== null || child.signalCode !== null,"The instrumented owned app did not stop.");
  app = undefined;
  appError = undefined;
}

async function recordOrdinaryModelsAfterTiming() {
  if (process.env.RUSTY_QA_MODEL_LIBRARY!=="1") return;
  const refuse={schema:1,route:"ModelsOnly",status:"blocked",stage:"ordinary-profile-preflight",
    modelDownload:false,selectedWslTested:false,inference:false};
  const ordinary=evidence.ordinaryModelProfile={
    status:"blocked",
    preSmoke:["shell-root-absent","shell-root-not-proven-absent","hosted-scope-unverified",
      "known-folder-unverified","preflight-unavailable","profile-overrides-present"].includes(modelPreSmoke)?modelPreSmoke:"unavailable",
    afterFirstSmoke:["shell-root-prepared","post-smoke-unavailable","shell-acl-unverified",
      "shell-root-unverified","model-root-not-proven-absent","known-folder-unverified","hosted-scope-unverified",
      "different-owner","unprotected","wrong-explicit-grant"].includes(modelPostSmoke)?modelPostSmoke:"unavailable",
    source:"owned installed process without a WebView2 override"
  };
  evidence.modelLibrary=refuse;
  try {
    assert.ok(modelsFixtureHosted(process.env,process.platform) && existsSync(process.env.RUNNER_TEMP) &&
      ordinary.preSmoke==="shell-root-absent" && ordinary.afterFirstSmoke==="shell-root-prepared" &&
      !Object.keys(process.env).some(key=>webviewOverrides.has(key.toUpperCase())),
    "Default WebView2 Models must start with a fresh hosted shell and no WebView2 override.");
    await finishTimingApp();
    refuse.stage="ordinary-profile-launch";
    app=spawn(appPath,[],{cwd:path.dirname(appPath),stdio:"ignore"});
    app.on("error",err=>{appError=err;});
    await until(()=>app.pid,"the owned ordinary Models application",5000);
    await until(async()=>{
      const win=await native.request({op:"window",pid:app.pid}).catch(()=>null);
      return win?.identity?.pid===app.pid&&win?.identity?.title==="Rusty Stack" ? win : null;
    },"the ordinary installed application HWND",15_000);
    refuse.stage="ordinary-profile-not-observed";
    const observe=async()=>selectOrdinaryModelProfile(
      await native.request({op:"webview-profile",pid:app.pid,defaultModels:true}),app.pid);
    const before=await until(observe,"the ordinary default profile of the installed browser",8000);
    ordinary.location=before.defaultLocation;
    refuse.stage="owned-uia-transport";
    const result=projectNativeModelLibrary(await uiAutomation("ModelsOnly"));
    // A route-only pass cannot survive a failed or missing postcheck.
    evidence.modelLibrary=result.status==="verified"
      ?{...result,status:"blocked",stage:"ordinary-profile-postcheck"}
      :result;
    const after=await observe();
    ordinary.sameBrowser=after!==null && Object.keys(before).every(key=>before[key]===after[key]);
    if(!ordinary.sameBrowser){
      evidence.modelLibrary={...result,status:"blocked",stage:"ordinary-profile-identity-changed"};
    } else if(result.status==="verified"){
      const shell=result.initialStorageDiagnostic;
      if(!freshModelShellProved(shell)){
        evidence.modelLibrary={...result,status:"blocked",stage:"ordinary-shell-acl-unverified"};
      } else {
        ordinary.status="verified";
        evidence.modelLibrary=result;
        try {
          result.screenshot=await captureOwnedClient("native-model-library.png",true);
        } catch { result.screenshot=null; }
      }
    }
  } catch {
    // The verdict remains blocked; never persist exception paths or provider text.
  }
  if(evidence.modelLibrary.status!=="verified") {
    console.error("Installed Windows model library QA blocked: "+evidence.modelLibrary.stage);
    process.exitCode=1;
  }
}

async function recordCompactGuideAfterTiming() {
  let before,after,report,layout;
  try {
    const request={op:"window",pid:app.pid};
    await native.request({...request,width:600,height:480}); // modifies only the isolated test window
    before=await native.request(request); // actual, not the requested outer window rectangle
    if (isCompactGuideClient(before,app.pid)) {
      try { report=await uiAutomation("CompactGuide"); }
      catch { /* Missing or stopped UIA transport is not a passing witness. */ }
      if (cdp && report?.status==="verified-native-client") {
        try { layout=(await method("Page.getLayoutMetrics")).cssLayoutViewport; }
        catch { /* Do not infer WebView CSS size from Win32 DIPs. */ }
      }
      after=await native.request(request);
    }
  } catch { /* Geometry or UIA is independently unverified. */ }
  evidence.compactGuide=compactGuideEvidence(report,before,after,app.pid,layout);
  const guide=evidence.compactGuide;
  console.log("Installed Windows compact Guide: "+guide.status+" ("+guide.stage+"); Pause/Resume: "+
    guide.pauseResume+" ("+guide.pauseResumeStage+")."+
    (guide.pauseActivationPhase ? " Pause activation phase: "+guide.pauseActivationPhase+"." : ""));
}

async function runNativeQa() {
  await until(() => helperReady,"the Windows-only QA helper",30_000);
  evidence.nativeProduct = {verified:false,store:{beforeLaunch:await native.request({op:"native-store-snapshot"})}};
  assert.equal(evidence.nativeProduct.store.beforeLaunch.componentsPresent,false,"The hosted native QA account must have no prior managed Windows component store.");
  startupMs = performance.now();
  app = spawn(appPath,[],{cwd:path.dirname(appPath),stdio:"ignore",env:{...process.env,
    WEBVIEW2_USER_DATA_FOLDER:profile,
    WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS:"--remote-debugging-port=0 --remote-debugging-address=127.0.0.1"
  }});
  app.on("error",err => { appError = err; });
  await until(() => app.pid,"the exact NSIS-installed application PID");
  const observerQueuedMs = performance.now()-startupMs;
  const observing = native.request({op:"startup-window",pid:app.pid,minWidth:minimum.minWidth,minHeight:minimum.minHeight});
  coldSample = scheduleCold(); // queued behind the first HWND check, never precedes it
  coldTimer = setInterval(() => { coldSample = coldSample.then(scheduleCold); },400);
  const startup = await observing;
  evidence.cold.startupWindow = {observerQueuedMs,...startup};
  const initialWindow = startup.firstUsable?.window;
  evidence.cold.initialNativeWindow = initialWindow ? {
    atMs:observerQueuedMs+startup.firstUsable.elapsedMs,...initialWindow
  } : null;
  if (initialWindow) {
    console.log("Initial usable Win32 client " + initialWindow.clientWidth + "×" + initialWindow.clientHeight +
      ", outer " + initialWindow.outerWidth + "×" + initialWindow.outerHeight +
      " at (" + initialWindow.outerX + "," + initialWindow.outerY + ")" +
      ", work area " + initialWindow.workWidth + "×" + initialWindow.workHeight +
      " at (" + initialWindow.workX + "," + initialWindow.workY + "), titled " + initialWindow.identity.title +
      ", verified stable: " + startup.verified);
  }
  console.log("Owned HWND startup observations: " + startup.observations.map(row =>
    row.state + " " + row.window.clientWidth + "×" + row.window.clientHeight).join(", ") +
    "; auxiliary visible HWNDs: " + startup.nonProductWindows.length);
  await save();
  assert.ok(startup.verified && initialWindow?.withinWorkArea && initialWindow.identity.pid === app.pid,
    startup.failure || "The first usable owned Rusty Stack frame must fit stably before any resize.");
  evidence.nativeProduct.freshDefault = await uiAutomation("NativeDefault");
  await save();
  evidence.debugger = {portFilePresent:false,portFileObserved:false,privateBrowserResponded:false,matchedTarget:false};
  const target = await until(async () => {
    const entry = await activePortFile(profile);
    if (!entry) return null;
    evidence.debugger.portFileObserved = true;
    return connectFileScope(entry);
  },"WebView2's private, loopback-only debugger",35_000).catch(err => {
    if (!(err instanceof ObservationTimeout) || evidence.debugger.privateBrowserResponded ||
        (evidence.debugger.portFilePresent && !evidence.debugger.portFileObserved)) throw err;
    evidence.debugger.unavailable = err.message;
    return null;
  });
  if (!target) {
    closed = true;
    clearInterval(coldTimer);
    await coldSample;
    await recordUnavailableDebugger();
    assert.ok(evidence.osFallback.nativeKeyboardVerified && evidence.osFallback.idle,
      "Stock Windows UIA did not prove all six owned-window screenshots, keyboard routes at both sizes, and settled idle.");
    evidence.functional = {verified:true,source:"stock Win32 + Windows UI Automation",
      limits:"Private WebView2 debugging was unavailable; stock UIA does not certify DOM overflow or physical presentation."};
    await verifyNativeProductAfterTiming();
    await recordCompactGuideAfterTiming();
    await recordOrdinaryModelsAfterTiming();
    evidence.completed = true;
    await save();
    console.log("Installed Windows basic keyboard routes and owned window captures verified with stock UIA. Idle process counters sampled; independent native product and frame gates are reported separately.");
    const parts = evidence.uiaFrame?.partsAccessibility;
    if (parts?.status === "failed") {
      console.error("Windows readonly report parts accessibility failed independently: " + parts.reason);
      process.exitCode = 1;
    } else if (parts?.status === "verified") {
      console.log("Windows readonly report parts verified: " + parts.attestation.partCount + " parts; measured frame transport: " +
        parts.measuredTransport + "; parts verified separately: " + parts.exercisedSeparately + ".");
    }
    return;
  }
  evidence.debugger.matchedTarget = true;
  evidence.system.webview = target.version.Browser ?? null;
  evidence.system.protocol = target.version["Protocol-Version"] ?? null;
  socket = new WebSocket(target.url);
  let socketError;
  socket.addEventListener("error",()=> { socketError = Error("The private WebView2 debugger connection failed."); });
  cdp = ownedRpc(null,packet => socket.send(JSON.stringify(packet)));
  socket.addEventListener("close",()=> cdp.close("The private WebView2 debug socket closed."));
  socket.addEventListener("message",event => {
    const msg = JSON.parse(event.data);
    if (msg.id) cdp.complete(msg.id,msg.result,msg.error?.message);
  });
  await until(() => {
    if (socketError) throw socketError;
    return socket.readyState === WebSocket.OPEN;
  },"the owned WebView2 debugging socket");
  await method("Page.bringToFront");
  await until(async () => await title() === "Control room","packaged Rusty Stack overview",25_000);
  evidence.cold.overviewReadyMs = performance.now()-startupMs;
  closed = true;
  clearInterval(coldTimer);
  await coldSample;
  evidence.cold.samples.push(await processSample());
  await save();

  // Settled idle has only process-counter reads outside the interval. It does
  // not inject timers, sample frames, resize or send a diagnostic poll.
  await until(async () => (await evaluate("document.getElementById('connection-label')?.textContent")) === "Ready to check this PC",
    "idle fresh Windows native workspace without starting discovery",20_000);
  evidence.runtimeLabel = await evaluate("document.getElementById('connection-label')?.textContent ?? ''");
  await sleep(1500);
  evidence.idle = await settledIdle();
  await save();

  for (const [name,width,height] of [["min",600,480],["wide",1400,860]]) {
    await geometry(name,width,height);
    await screenshot(name + "-overview");
    await route("components","Component library");
    const ids = await evaluate("[...document.querySelectorAll('[data-native-card]')].map(card=>card.dataset.nativeCard)");
    for (const expected of requiredNativeRecipes) assert.ok(ids.includes(expected.id),"Missing actual native recipe: " + expected.id);
    assert.equal(await evaluate("Boolean(document.querySelector('[data-component]'))"),false,"Native catalog must not render the canonical WSL selectors.");
    assert.ok((await view()).layout <= width + 5,"Catalog content overflows " + name);
    await screenshot(name + "-catalog");
    await click("#catalog-list [data-library-open=rocm]");
    assert.ok(await evaluate(`(()=>{const row=document.querySelector("#catalog-list [data-library-open=rocm]");
      const inspector=document.getElementById("library-inspector"), heading=document.getElementById("library-inspector-title");
      return row?.getAttribute("aria-expanded")==="true" && heading===document.activeElement
        && heading.textContent==="AMD ROCm SDK" && inspector.textContent.includes("Publisher source")
        && (innerWidth>=1150 ? inspector.parentElement?.classList.contains("library-inspector-dock")
          : inspector.parentElement?.dataset.libraryRow==="rocm");})()`),"Owned native catalog opened the inspected Windows recipe with focus");
    assert.ok((await view()).layout <= width + 5,"Native inspector overflows " + name);
    await screenshot(name + "-catalog-inspector");
    await key("Escape",27);
    await until(()=>evaluate(`(()=>{const row=document.querySelector("#catalog-list [data-library-open=rocm]");
      return row?.getAttribute("aria-expanded")==="false" && row===document.activeElement;})()`),"native Escape restored focus to the component button");
    await route("overview","Control room");
    await requireMainFocus();
    await evaluate("document.querySelector('nav [data-route=checks]').focus({preventScroll:true})");
    assert.equal(await evaluate("document.activeElement?.dataset.route"),"checks");
    await key("Tab",9);
    await until(async () => await evaluate("document.activeElement?.dataset.route") === "guide","real WebView Tab focus on guide navigation");
    await key("Enter",13);
    await until(async () => await title() === "Guided setup","real WebView Enter navigation");
    await requireMainFocus();
    assert.ok((await view()).layout <= width + 5,"Guide content overflows " + name);
    await screenshot(name + "-guide");
    await route("overview","Control room");
    await save();
  }

  evidence.functional = {verified:true,source:"owned WebView2 CDP and Win32 geometry"};
  // The maximum requested layout may exceed this virtual monitor. Frame
  // sampling only uses a fully visible HWND. Keep the trace bounded by the
  // repeated interactive workload itself, not a fixed-length idle tail.
  const physical = await geometry("frame-sample",600,480);
  assert.equal(physical.withinWorkArea,true,"Native frame test requires the actual window to fit wholly inside the virtual monitor.");
  await evaluate("(()=>{ const sample={frames:[],last:null,stopped:false}; globalThis.__rustyWindowsQa=sample; function track(now){if(sample.last!==null)sample.frames.push(now-sample.last);sample.last=now;if(!sample.stopped)requestAnimationFrame(track);};requestAnimationFrame(track);})()");
  const frameStarted = performance.now();
  let completedNavigationPairs = 0;
  try {
    do {
      await route("components","Component library");
      await route("overview","Control room");
      completedNavigationPairs++;
    } while ((completedNavigationPairs < 8 || performance.now()-frameStarted < 2500) && completedNavigationPairs < 30);
  } finally {
    await evaluate("globalThis.__rustyWindowsQa.stopped=true");
  }
  const frames = await evaluate("globalThis.__rustyWindowsQa.frames");
  const elapsedMs = performance.now()-frameStarted;
  assert.ok(Array.isArray(frames) && frames.every(value => Number.isFinite(value) && value > 0),
    "Native WebView timing samples must be valid.");
  evidence.interaction = {verified:frames.length >= 40 && elapsedMs >= 2000 && completedNavigationPairs >= 8,
    source:"owned WebView2 active navigation rAF",elapsedMs,completedNavigationPairs,framesMs:frames};
  await recordCatalogScroll();
  await verifyNativeProductAfterTiming();
  await recordCompactGuideAfterTiming();
  await recordOrdinaryModelsAfterTiming();
  evidence.completed = true;
  await save();
  console.log("Installed Windows basic routes, keyboard navigation, and layout verified with the owned WebView2. Independent native product and frame gates are reported separately.");
}

try { await runNativeQa(); }
catch (err) {
  evidence.completed = false;
  evidence.functional = {verified:false,reason:err.message};
  evidence.failure = String(err.stack ?? err);
  evidence.win32HelperDiagnostics = helperStderr;
  await save();
  throw err;
} finally {
  closed = true;
  clearInterval(coldTimer);
  socket?.close();
  stopOwnedQaApp(app);
  helper.stdin.end();
  helper.kill();
}
