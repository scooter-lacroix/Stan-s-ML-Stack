import assert from "node:assert/strict";
import {execFile,spawn,spawnSync} from "node:child_process";
import {existsSync} from "node:fs";
import {mkdir,readFile,writeFile} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {createInterface} from "node:readline";
import {fileURLToPath} from "node:url";
import {promisify} from "node:util";
import {setTimeout as sleep} from "node:timers/promises";
import {measurePresentMon} from "./windows-native-presentmon.mjs";

const [appPath,out,profile] = process.argv.slice(2);
assert.equal(process.platform,"win32","Run Windows native QA on a real Windows runner.");
assert.ok(appPath && out && profile && path.isAbsolute(appPath) && path.isAbsolute(profile),"Pass the verified installed executable, output directory and fresh absolute profile directory.");
assert.equal(path.basename(appPath),"rusty-stack-desktop.exe");
assert.equal(existsSync(profile),false,"WebView2 QA needs a new private profile.");
await mkdir(out,{recursive:true});
await mkdir(profile,{recursive:false});

const manifest = JSON.parse(await readFile(new URL("../../../rusty-stack/src/core/fixtures/baseline_manifest.json",import.meta.url),"utf8"));
const evidence = {
  system:{os:os.release(),cpu:os.cpus()[0]?.model,logicalCpus:os.cpus().length,memoryBytes:os.totalmem(),runner:process.env.RUNNER_OS ?? null},
  limits:["Virtual Windows runner; no physical GPU, panel or WSL guest performance claim.",
    "Screenshots are from the installed WebView2 content surface, without title bar.",
    "CDP keyboard events target only the installed WebView2; the UIA fallback uses SendInput only after verifying the owned HWND is foreground.",
    "RSS sums working sets and can double-count shared pages. Private commit is not resident memory.",
    "Frame timestamps are native WebView requestAnimationFrame scheduling intervals, not hardware presentation.",
    "Cold launch and idle measurements include the disposable WebView2 debug configuration; cold time includes reading readiness via CDP."],
  cold:{samples:[]},
  viewports:[]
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
  throw Error("Timed out waiting for " + label + ".");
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
  if (!version?.webSocketDebuggerUrl) return null;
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
  ],{windowsHide:true,timeout:25000,maxBuffer:32768});
  assert.equal(stderr.trim(),"","Unexpected native keyboard helper diagnostics.");
  const description = JSON.parse(stdout.replace(/^\uFEFF/,"").trim());
  assert.equal(description.route,route);
  if (route === "Scroll") {
    assert.equal(description.observedMovement,true);
    assert.ok(description.presses >= 20,"The trace must contain real repeated keyboard scrolling.");
  } else {
    assert.deepEqual(description.nativeKeys,route === "Overview" ? ["Enter"] : ["Tab","Enter"]);
  }
  return description;
}

async function optionalPresentMon() {
  try {
    return await measurePresentMon({
      exe:process.env.RUSTY_QA_PRESENTMON,
      privateDir:profile,
      roles:()=>native.request({op:"webview-roles",pid:app.pid}),
      prepare:async()=>{
        const hwnd = await native.request({op:"window",pid:app.pid});
        assert.equal(hwnd.withinWorkArea,true,"Presentation sampling requires the owned window to fit on screen.");
        await uiAutomation("Catalog");
      },
      runMotion:()=>uiAutomation("Scroll")
    });
  } catch (err) {
    return {verified:false,reason:"Official PresentMon diagnostic could not be run against an owned viewport.",
      details:String(err.stderr || err.message).slice(0,1600)};
  }
}

async function captureOwnedClient(filename) {
  const file = path.join(out,filename);
  await native.request({op:"screen",pid:app.pid,path:file});
  const image = await readFile(file);
  assert.equal(image.subarray(0,8).toString("hex"),"89504e470d0a1a0a");
  return filename;
}

async function recordUnavailableDebugger() {
  // Windows may disallow app debugging. Preserve evidence that can genuinely
  // be gathered from the OS without changing system policy or the package.
  evidence.osFallback = {viewports:[],lesson:
    "Stock native HWND/Win32 and UI Automation evidence only. DOM overflow, WebView frame scheduling and physical composition remain unverified."};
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
  evidence.presentMon = await optionalPresentMon();
}

try {
  await until(() => helperReady,"the Windows-only QA helper",30_000);
  startupMs = performance.now();
  app = spawn(appPath,[],{cwd:path.dirname(appPath),stdio:"ignore",env:{...process.env,
    WEBVIEW2_USER_DATA_FOLDER:profile,
    WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS:"--remote-debugging-port=0 --remote-debugging-address=127.0.0.1"
  }});
  app.on("error",err => { appError = err; });
  await until(() => app.pid,"the exact NSIS-installed application PID");
  coldSample = scheduleCold();
  coldTimer = setInterval(() => { coldSample = coldSample.then(scheduleCold); },400);
  const initialWindow = await until(() => native.request({op:"window",pid:app.pid}).catch(() => null),
    "the first visible native HWND before any QA resizing",15000);
  evidence.cold.initialNativeWindow = {atMs:performance.now()-startupMs,...initialWindow};
  console.log("Initial Win32 client " + initialWindow.clientWidth + "×" + initialWindow.clientHeight +
    ", outer " + initialWindow.outerWidth + "×" + initialWindow.outerHeight +
    " at (" + initialWindow.outerX + "," + initialWindow.outerY + ")" +
    ", work area " + initialWindow.workWidth + "×" + initialWindow.workHeight +
    " at (" + initialWindow.workX + "," + initialWindow.workY + ")" +
    ", whole window fits: " + initialWindow.withinWorkArea);
  await save();
  assert.equal(initialWindow.withinWorkArea,true,
    "The shipped app's first visible native window must fit its monitor work area before any QA resize.");
  evidence.debugger = {portFileObserved:false,matchedTarget:false};
  const target = await until(async () => {
    const entry = await activePortFile(profile);
    if (!entry) return null;
    evidence.debugger.portFileObserved = true;
    return connectFileScope(entry);
  },"WebView2's private, loopback-only debugger",35_000);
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
  await until(async () => await title() === "Your ML workstation.","packaged Rusty Stack overview",25_000);
  evidence.cold.overviewReadyMs = performance.now()-startupMs;
  closed = true;
  clearInterval(coldTimer);
  await coldSample;
  evidence.cold.samples.push(await processSample());
  await save();

  // Settled idle has only process-counter reads outside the interval. It does
  // not inject timers, sample frames, resize or send a diagnostic poll.
  await until(async () => !(await evaluate("document.querySelector('#connection')?.dataset.state === 'loading'")),"native runtime probe to settle",20_000);
  evidence.runtimeLabel = await evaluate("document.getElementById('connection-label')?.textContent ?? ''");
  await sleep(1500);
  evidence.idle = await settledIdle();
  await save();

  for (const [name,width,height] of [["min",600,480],["wide",1400,860]]) {
    await geometry(name,width,height);
    await screenshot(name + "-overview");
    await route("components","Explore components.");
    assert.equal(await evaluate("document.querySelectorAll('.component').length"),manifest.components.length);
    assert.ok((await view()).layout <= width + 5,"Catalog content overflows " + name);
    await screenshot(name + "-catalog");
    await route("overview","Your ML workstation.");
    await requireMainFocus();
    await key("Tab",9);
    await until(async () => await evaluate("document.activeElement?.hash") === "#guide","real WebView Tab focus");
    await key("Enter",13);
    await until(async () => await title() === "Set up your stack.","real WebView Enter navigation");
    await requireMainFocus();
    assert.ok((await view()).layout <= width + 5,"Guide content overflows " + name);
    await screenshot(name + "-guide");
    await route("overview","Your ML workstation.");
    await save();
  }

  // The wide window may not fit the host's virtual monitor. Keep the measured
  // interactive trace on a fully visible, verified minimum-size native window.
  const physical = await geometry("frame-sample",600,480);
  assert.equal(physical.withinWorkArea,true,"Native frame test requires the actual window to fit wholly inside the virtual monitor.");
  await evaluate("(()=>{ const sample={frames:[],last:null,stopped:false}; globalThis.__rustyWindowsQa=sample; function track(now){if(sample.last!==null)sample.frames.push(now-sample.last); sample.last=now;if(!sample.stopped&&sample.frames.length<360)requestAnimationFrame(track);}; requestAnimationFrame(track);})()");
  const frameStarted = performance.now();
  let actionsDuringCollection = 0;
  for (let index=0;index<8;index++) {
    await route("components","Explore components.");
    await route("overview","Your ML workstation.");
    if (await evaluate("globalThis.__rustyWindowsQa.frames.length < 360")) actionsDuringCollection++;
  }
  assert.ok(actionsDuringCollection >= 3,"Need repeat interactive actions before the scheduling sample fills.");
  const frames = await until(async () => {
    const list = await evaluate("globalThis.__rustyWindowsQa.frames");
    return list.length >= 180 ? list : null;
  },"at least 180 real native WebView frame intervals",15_000);
  await evaluate("globalThis.__rustyWindowsQa.stopped=true");
  assert.ok(frames.every(value => Number.isFinite(value) && value >= 0));
  const sorted = frames.slice().sort((a,b)=>a-b);
  const quantile = probability => sorted[Math.ceil(sorted.length*probability)-1];
  evidence.interaction = {elapsedMs:performance.now()-frameStarted,completedNavigationPairs:8,actionsDuringCollection,framesMs:frames,
    frameTimeMs:{p50:quantile(.50),p95:quantile(.95),p99:quantile(.99),max:sorted.at(-1)},
    intervalsAbove16_67:sorted.filter(n=>n>16.67).length, intervalsAbove20:sorted.filter(n=>n>20).length,
    intervalsAbove33_33:sorted.filter(n=>n>33.33).length, processAfter:await processSample()};
  evidence.presentMon = await optionalPresentMon();
  evidence.completed = true;
  await save();
  console.log("Owned installed Windows WebView2: views, keyboard, responsive geometry, runtime probe, idle process tree and interaction intervals recorded.");
} catch (err) {
  evidence.completed = false;
  evidence.failure = String(err.stack ?? err);
  evidence.win32HelperDiagnostics = helperStderr;
  if (app?.pid && evidence.cold.initialNativeWindow?.withinWorkArea === true &&
      evidence.cold.overviewReadyMs === undefined && !appError && app.exitCode === null) {
    closed = true;
    clearInterval(coldTimer);
    await coldSample;
    socket?.close();
    try { await recordUnavailableDebugger(); }
    catch (fallback) { evidence.osFallbackError = String(fallback.stack ?? fallback); }
  }
  await save();
  throw err;
} finally {
  closed = true;
  clearInterval(coldTimer);
  socket?.close();
  if (app?.pid && app.exitCode === null) {
    // Only the process started above; no name-based termination of unrelated Edge apps.
    spawnSync("taskkill.exe",["/PID",String(app.pid),"/T","/F"],{timeout:5000,windowsHide:true,stdio:"ignore"});
    if (app.exitCode === null) app.kill();
  }
  helper.stdin.end();
  helper.kill();
}
