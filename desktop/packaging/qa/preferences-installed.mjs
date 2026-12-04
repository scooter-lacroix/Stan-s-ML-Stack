import assert from "node:assert/strict";
import {spawn,execFileSync} from "node:child_process";
import {createServer} from "node:net";
import {mkdir,readFile,readlink,realpath,writeFile} from "node:fs/promises";
import path from "node:path";
import {setTimeout as sleep} from "node:timers/promises";
import {assertOnlyReadOnlyProbes} from "./preferences-cli-evidence.mjs";

const [input,profile,artifactSha256,output]=process.argv.slice(2);
const evidence={schemaVersion:1,status:"unverified",artifactSha256,
  method:"Exact AppImage under private X11/DBus; stock WebKitWebDriver DOM reads, owned X11 keyboard only",
  scope:"functional preferences only; no install, GPU benchmark, terminal, operating-system change or performance proof"};
let driver=null,driverFailed=false,session=null,pid=null,windowId=null,port;
let stage="validate-private-session";
const x=(...args)=>execFileSync("xdotool",args,{timeout:4000,encoding:"utf8"}).trim();

function safeOutput() {
  delete evidence.failure;
  evidence.failure={stage,reason:"Exact expected native product observation missing; do not substitute browser fixtures."};
}
async function delayUntil(check,label,timeout=10000) {
  const deadline=performance.now()+timeout;
  while (performance.now()<deadline) {
    if (driverFailed||driver?.exitCode!==null) throw Error("Owned driver stopped.");
    const value=await check();
    if (value) return value;
    await sleep(60);
  }
  throw Error("Did not observe "+label+".");
}
async function allocateEndpoints() {
  const one=async()=>{
    const server=createServer();
    await new Promise((resolve,reject)=>server.once("error",reject).listen(0,"127.0.0.1",resolve));
    return server;
  };
  const [a,b]=[await one(),await one()];
  const ports=[a.address().port,b.address().port];
  await Promise.all([a,b].map(server=>new Promise(resolve=>server.close(resolve))));
  return ports;
}
async function request(method,route,body,timeout=20000) {
  const response=await fetch("http://127.0.0.1:"+port+route,{method,redirect:"error",
    headers:{"Content-Type":"application/json"},body:body===undefined?undefined:JSON.stringify(body),signal:AbortSignal.timeout(timeout)});
  if (!response.ok) throw Error("Stock WebDriver request failed.");
  return (await response.json()).value;
}
const read=(script,args=[])=>request("POST","/session/"+session+"/execute/sync",{script,args});
const cssValue=selector=>read("return document.querySelector(arguments[0])?.value ?? null;",[selector]);
const cssText=selector=>read("return document.querySelector(arguments[0])?.textContent.trim() ?? null;",[selector]);
const has=selector=>read("return !!document.querySelector(arguments[0]);",[selector]);
const focused=selector=>read("return document.activeElement?.matches(arguments[0]);",[selector]);

async function exactOwner() {
  assert.equal(x("getwindowpid",windowId),String(pid),"Window owner changed.");
  assert.equal(await readlink("/proc/"+pid+"/exe"),await realpath(path.join(path.dirname(input),"usr/bin/rusty-stack-desktop")));
}
async function ownedForeground() {
  await exactOwner();
  assert.equal(x("getwindowfocus"),windowId,"Owned X window lost focus.");
}
async function key(...keys) {
  await ownedForeground();
  x("key","--clearmodifiers",...keys);
}
async function focus(selector) {
  assert.ok(await has(selector),"Expected a real focusable control.");
  for (let attempt=0;attempt<90;attempt++) {
    if (await focused(selector)) return;
    await key("Tab");
  }
  throw Error("The named control was unreachable via real Tab traversal.");
}
async function press(selector) { await focus(selector); await key("Return"); }
async function navigate(route) {
  await press('[data-route="'+route+'"]');
  await delayUntil(()=>read("return location.hash===arguments[0] && !!document.querySelector(\'#page-title\');",["#"+route]),"real route");
}
async function choose(selector,target) {
  const choices=await read("return Array.from(document.querySelector(arguments[0])?.options??[],item=>item.value);",[selector]);
  assert.ok(choices.includes(target));
  const desired=choices.indexOf(target);
  const current=choices.indexOf(await cssValue(selector));
  if (current===desired) return;
  await focus(selector);
  const direction=desired>current?"Down":"Up";
  for (let index=0;index<Math.abs(desired-current);index++) await key(direction);
  if (await cssValue(selector)!==target) {
    await key("Escape");
    await focus(selector);
    // GTK can expose a popup instead of changing its closed native select.
    await key("space");
    await key("Home");
    for (let index=0;index<desired;index++) await key("Down");
    await key("Return");
  }
  await delayUntil(async()=>await cssValue(selector)===target,"trusted native select value",4000);
}
async function typeEnvironment(value) {
  assert.match(value,/^[A-Za-z0-9_-]{1,64}$/); // Built-in inert fixture names only.
  await focus("#pref-environment");
  await key("ctrl+a");
  await ownedForeground();
  x("type","--clearmodifiers","--",value);
  await delayUntil(async()=>await cssValue("#pref-environment")===value,"exact owned environment input",4000);
}
const applyEnvironment=()=>press("[data-preference-environment] button");
async function launch() {
  const response=await request("POST","/session",{capabilities:{alwaysMatch:{"tauri:options":{application:input}},firstMatch:[{}]}},45000);
  session=response?.sessionId;
  assert.ok(session,"Owned AppImage did not start with WebDriver.");
  await delayUntil(()=>has("#page-title"),"packaged page");
  const origin=await read("return location.protocol;");
  assert.equal(origin,"tauri:","Browser fixture or another origin is not accepted.");
  windowId=await delayUntil(()=>{
    try {
      const matches=x("search","--onlyvisible","--name","^Rusty Stack$").split("\n").filter(Boolean);
      return matches.length===1?matches[0]:null;
    } catch { return null; }
  },"one owned Rusty Stack X11 window");
  pid=Number(x("getwindowpid",windowId));
  assert.ok(Number.isSafeInteger(pid)&&pid>1);
  await exactOwner();
  x("windowmove",windowId,"0","0");
  x("windowsize",windowId,"1200","800");
  x("windowfocus","--sync",windowId);
  await ownedForeground();
  const p=(await readFile("/proc/"+pid+"/stat","utf8"));
  return pid+":"+p.slice(p.lastIndexOf(")")+2).split(" ")[19];
}
async function close() {
  const previous=pid;
  if (session) await request("DELETE","/session/"+session,undefined,6000);
  session=null; pid=null; windowId=null;
  if (previous) await delayUntil(async()=>{
    try { await readlink("/proc/"+previous+"/exe"); return false; }
    catch (error) { if (error.code==="ENOENT") return true; throw error; }
  },"old native process exit",7000);
}
async function prefValues() {
  return read("return Object.fromEntries(Array.from(document.querySelectorAll(\'#view [data-preference-field], #pref-environment\'),n=>[n.id,n.value]));");
}
async function actualDefaults() {
  await navigate("checks");
  assert.equal(await cssValue("#host-op-mode"),"enhanced");
  assert.equal(await cssValue("#host-op-benchmark"),"gemm");
  assert.equal(await cssValue("#host-op-environment"),"named");
  assert.equal(await cssValue("#host-op-name"),"QA_Lab2");
  assert.equal(await cssText("#host-op-verify-argv"),"rusty-stack verify --enhanced --json");
  assert.equal(await cssText("#host-op-benchmark-argv"),"rusty-stack bench gemm --json");
  assert.equal(await has("#host-op-result:not([hidden])"),false);
  await press('[data-host-op="install"]');
  const commands=await delayUntil(async()=>{
    const result=await read("return Array.from(document.querySelectorAll(\'dialog[open] #host-op-plan-body li code\'),node=>node.textContent.trim());");
    return result?.length?result:null;
  },"typed native Install review");
  assert.deepEqual(commands,["rusty-stack install --env QA_Lab2"]);
  assert.equal(await has('dialog[open] [data-host-op="launch"]:not([hidden])'),false);
  assert.equal(await focused('dialog[open] [data-host-op="close-plan"]'),true);
  await key("Escape");
  await delayUntil(async()=>!await has("dialog[open]"),"read-only review dismissed");
  assert.equal(await focused('[data-host-op="install"]'),true);
  return {verify:"enhanced",benchmark:"gemm",installKind:"named",exactPreview:true,noLaunch:true};
}
async function guideCheck(expected) {
  await navigate("guide");
  assert.equal(await read("return document.querySelector(\'.guide-steps [aria-current=step]\')?.dataset.step;"),String(expected));
}
async function accessibleViewport() {
  await ownedForeground();
  x("windowsize",windowId,"620","550");
  await delayUntil(()=>read("return innerWidth<=640 && innerHeight<=570;"),"small native viewport");
  return read("return {width:innerWidth,height:innerHeight,fit:document.documentElement.scrollWidth<=innerWidth,dir:document.dir||getComputedStyle(document.documentElement).direction,hostReduced:matchMedia(\'(prefers-reduced-motion:reduce)\').matches,hostForcedColors:matchMedia(\'(forced-colors: active)\').matches};");
}

try {
  assert.ok(process.argv.length===6&&path.isAbsolute(input)&&path.isAbsolute(output)&&path.isAbsolute(profile));
  assert.match(artifactSha256,/^[a-f0-9]{64}$/);
  assert.equal(process.env.HOME,path.join(profile,"home"));
  assert.equal(process.env.XDG_RUNTIME_DIR,path.join(profile,"runtime"));
  assert.match(process.env.DISPLAY??"",/^:\d+$/);
  assert.match(process.env.DBUS_SESSION_BUS_ADDRESS??"",/^unix:/);
  const authority=await realpath(process.env.XAUTHORITY??"/");
  assert.ok(authority.startsWith(path.join(profile,"tmp")+path.sep),"X authority is outside the disposable profile.");
  const ports=await allocateEndpoints();
  port=ports[0];
  stage="start-stock-webkit-driver";
  driver=spawn("tauri-driver",["--port",String(port),"--native-port",String(ports[1])],{stdio:"ignore"});
  driver.on("error",()=>{driverFailed=true;});
  await delayUntil(async()=>{try {return (await request("GET","/status",undefined,600))?.ready===true;}catch{return false;}},"owned loopback driver");
  stage="open-exact-packaged-app";
  const first=await launch();
  if (!await has('[data-route="preferences"]')) {
    evidence.status="unsupported-revision";
    evidence.reason="The owned package does not contain the integrated Preferences route.";
  } else {
    stage="persist-real-settings";
    await guideCheck(0);
    await press('.guide-steps [data-step="2"]');
    await navigate("preferences");
    assert.equal(await cssText("#page-title"),"Preferences");
    assert.equal(await cssValue("#pref-motion"),"system");
    await choose("#pref-motion","reduced");
    assert.equal(await read("return getComputedStyle(document.querySelector(\'#view .button\')).transitionProperty;"),"none");
    await choose("#pref-report-wrap","scroll");
    await choose("#pref-verify-mode","enhanced");
    await choose("#pref-benchmark","gemm");
    stage="unsubmitted-draft-roundtrip";
    await choose("#pref-install-kind","named");
    await typeEnvironment("QA_Unsaved");
    await choose("#pref-benchmark","memory-bandwidth");
    assert.equal(await has("[data-preference-environment]:not([hidden])"),true,"Uncommitted named form survives another setting's write.");
    assert.equal(await cssValue("#pref-install-kind"),"named");
    assert.equal(await cssValue("#pref-environment"),"QA_Unsaved");
    assert.equal(await focused("#pref-benchmark"),true);
    const saved=await delayUntil(async()=>{
      const plan=await read(`return JSON.parse(localStorage.getItem("rusty-stack.desktop-preferences.v1"))?.plans?.linux;`);
      return plan?.benchmarkName==="memory-bandwidth"?plan:null;
    },"updated benchmark in the disposable preference store",4000);
    assert.deepEqual(saved.installTarget,{kind:"managedGlobal"},"The benchmark write must not persist the named draft.");
    await choose("#pref-benchmark","gemm");
    evidence.unsubmittedDraftPreserved=true;
    stage="persist-real-settings";
    await typeEnvironment("global");
    await applyEnvironment();
    assert.equal(await read("return document.querySelector(\'#pref-environment\').validity.valid;"),false);
    await typeEnvironment("QA_Lab2");
    await applyEnvironment();
    const committed=await prefValues();
    assert.equal(committed["pref-environment"],"QA_Lab2");
    evidence.beforeRestart=await actualDefaults();
    stage="restart-owned-app-same-private-profile";
    await close();
    stage="verify-first-read-only-cli-probe";
    await assertOnlyReadOnlyProbes(profile,1);
    stage="reopen-owned-app-same-private-profile";
    const gtk=path.join(profile,"config","gtk-3.0");
    await mkdir(gtk,{recursive:true,mode:0o700});
    await writeFile(path.join(gtk,"settings.ini"),"[Settings]\ngtk-enable-animations=0\ngtk-theme-name=HighContrast\n",{flag:"wx",mode:0o600});
    const second=await launch();
    assert.notEqual(first,second,"The old renderer process must not certify persistence.");
    evidence.ownedProcessRestarted=true;
    await navigate("preferences");
    assert.deepEqual(await prefValues(),committed);
    evidence.afterRestart=await actualDefaults();
    stage="guide-reset-undo-and-keyboard";
    await navigate("preferences");
    await press('[data-preference-action="review-guide"]');
    assert.equal(await focused('[data-preference-action="cancel"]'),true);
    await key("Escape");
    assert.equal(await focused('[data-preference-action="review-guide"]'),true);
    await guideCheck(2);
    await navigate("preferences");
    await press('[data-preference-action="review-guide"]');
    await press('[data-preference-action="confirm"]');
    await guideCheck(0);
    await navigate("preferences");
    await press('[data-preference-action="undo"]');
    await guideCheck(2);
    evidence.guide={persistedStep:2,resetStep:0,undoStep:2};
    stage="app-preferences-reset-undo";
    await navigate("preferences");
    await press('[data-preference-action="review-reset"]');
    await press('[data-preference-action="confirm"]');
    assert.equal(await cssValue("#pref-motion"),"system");
    assert.equal(await cssValue("#pref-verify-mode"),"core");
    assert.equal(await cssValue("#pref-benchmark"),"gpu-capability");
    assert.equal(await cssValue("#pref-install-kind"),"managedGlobal");
    await guideCheck(2);
    await navigate("preferences");
    await press('[data-preference-action="undo"]');
    assert.deepEqual(await prefValues(),committed);
    evidence.preferencesReset={defaultsRestored:true,guideUntouched:true,undoRecoveredSavedValues:true};
    stage="small-window-and-platform-preferences";
    const accessibility=await accessibleViewport();
    assert.ok(accessibility.fit,"Preferences job detects overflowing narrow actual WebView.");
    await choose("#pref-motion","system");
    if (accessibility.hostReduced) assert.equal(await read("return getComputedStyle(document.querySelector(\'#view .button\')).transitionProperty;"),"none");
    evidence.accessibility={narrowWidth:accessibility.width,narrowHeight:accessibility.height,keyboard:"verified",
      appReducedMotion:"verified",systemReducedMotion:accessibility.hostReduced?"verified":"not exposed by runner GTK/WebKit",
      forcedColors:accessibility.hostForcedColors?"media query observed; contrast not certified":"not exposed by runner GTK/WebKit",
      rtl:accessibility.dir==="rtl"?"direction observed; localization not certified":"not a generated RTL interface"};
    stage="close-owned-session";
    await close();
    stage="verify-only-read-only-cli-probes";
    await assertOnlyReadOnlyProbes(profile,2);
    evidence.cli={targetSchemaProbeBeforeRestart:1,targetSchemaProbesTotal:2,
      targetSchemaSupported:false,noForbiddenWorkloadExecuted:true,noRejectedInvocationObserved:true,
      checkedManagedCliPathsAbsent:true};
    evidence.status="verified";
  }
} catch { safeOutput(); } finally {
  if (session) { try { await close(); } catch { evidence.status="unverified";stage="close-owned-session";safeOutput(); } }
  if (driver&&driver.exitCode===null) driver.kill("SIGTERM");
}
await writeFile(output,JSON.stringify(evidence,null,2)+"\n",{flag:"wx",mode:0o600});
if (evidence.status!=="verified") process.exitCode=1;
