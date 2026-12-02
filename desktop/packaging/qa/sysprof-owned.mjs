import assert from "node:assert/strict";
import {execFile,execFileSync,spawn} from "node:child_process";
import {createHash} from "node:crypto";
import {createReadStream} from "node:fs";
import {access,readFile,readdir,readlink,realpath,stat,unlink} from "node:fs/promises";
import {createServer} from "node:net";
import {once} from "node:events";
import {promisify} from "node:util";
import {setTimeout as sleep} from "node:timers/promises";
import {runNavigationTyping} from "./native-workload.mjs";
import {cleanupRecorder,finishWorkload,installSimpleInteractivePage,startRecorder,takeRecorder,
  associateTrace} from "./phase-trace.mjs";

const execute=promisify(execFile);
const appdir="/work/squashfs-root";
const app=appdir+"/usr/bin/rusty-stack-desktop";
const web=appdir+"/usr/lib/x86_64-linux-gnu/webkit2gtk-4.1/WebKitWebProcess";
const library=appdir+"/usr/lib/libwebkit2gtk-4.1.so.0";
const opts=["--no-perf","--no-sysprofd","--no-decode","--no-cpu","--no-memory","--no-disk","--no-network","--no-battery"];
const absentPaths=["/run/log/journal","/var/log/journal","/run/systemd/journal",
  "/run/dbus/system_bus_socket","/var/run/dbus/system_bus_socket","/home","/root","/etc/ssh","/dev/dri","/usr/local"];
const secretNames=["GITHUB_TOKEN","GH_TOKEN","ACTIONS_RUNTIME_TOKEN","SSH_AUTH_SOCK","DBUS_SYSTEM_BUS_ADDRESS",
  "WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS","WEBKIT_FORCE_SANDBOX","LD_PRELOAD","LD_AUDIT"];

async function exists(file) {
  try { await access(file); return true; }
  catch (error) { if(error.code==="ENOENT") return false; throw error; }
}

async function isolated(beforeDisplay) {
  assert.ok(process.getuid()!==0);
  const links=["pid","mnt","net"];
  for(const [i,key] of ["OUTER_PID_NS","OUTER_MOUNT_NS","OUTER_NET_NS"].entries()) {
    const expected=process.env[key];
    const actual=await readlink("/proc/self/ns/"+links[i]);
    assert.ok(expected&&actual!==expected);
  }
  const proc=await readFile("/proc/self/status","utf8");
  assert.match(proc,/^CapEff:\s*0+$/m);
  const table=(await readFile("/proc/net/dev","utf8")).trim().split("\n").slice(2);
  assert.deepEqual(table.map(line=>line.split(":")[0].trim()),["lo"]);
  for(const path of absentPaths) assert.equal(await exists(path),false);
  for(const key of secretNames) assert.equal(process.env[key],undefined);
  assert.equal(process.env.HOME,"/work/home");
  assert.equal(process.env.XDG_RUNTIME_DIR,"/run/user");
  if(beforeDisplay) {
    assert.ok((await readdir("/proc")).filter(name=>/^\d+$/.test(name)).length<=3);
    assert.equal(process.env.DISPLAY,undefined);
    assert.equal(process.env.DBUS_SESSION_BUS_ADDRESS,undefined);
  } else {
    const display=/^:(\d+)(?:\.\d+)?$/.exec(process.env.DISPLAY??"");
    const bus=/^unix:path=(\/tmp\/|\/run\/user\/)[^,;]+/.exec(process.env.DBUS_SESSION_BUS_ADDRESS??"");
    const auth=process.env.XAUTHORITY??"";
    assert.ok(display&&bus&&auth.startsWith("/tmp/"));
    assert.ok((await stat("/tmp/.X11-unix/X"+display[1])).isSocket());
    assert.ok((await stat(bus[0].slice("unix:path=".length))).isSocket());
    assert.ok((await stat(auth)).isFile());
  }
}

async function privatePort() {
  const server=createServer();
  server.listen(0,"127.0.0.1");
  await once(server,"listening");
  const port=server.address().port;
  server.close();
  await once(server,"close");
  return port;
}

async function sha256(file) {
  const hash=createHash("sha256");
  for await(const chunk of createReadStream(file)) hash.update(chunk);
  return hash.digest("hex");
}

function start(executable,args,options={}) {
  const child=spawn(executable,args,{cwd:"/work",stdio:"ignore",...options});
  const result=new Promise(resolve=> {
    child.once("error",()=>resolve(false));
    child.once("exit",(code,signal)=>resolve({code,signal}));
  });
  return {child,result};
}

async function stop(process,signal="SIGTERM") {
  if(!process) return;
  process.child.kill(signal);
  if(!await Promise.race([process.result,sleep(2500,false)])) {
    process.child.kill("SIGKILL");
    await Promise.race([process.result,sleep(750,false)]);
  }
}

async function until(fn,ms=6000) {
  const end=performance.now()+ms;
  do {
    const value=await fn();
    if(value)return value;
    await sleep(75);
  } while(performance.now()<end);
  throw Error("private probe readiness");
}

const appMatches=async pid=>(await realpath("/proc/"+pid+"/exe").catch(()=>null))===app;

async function ownedWebProcess(pid) {
  if(!await appMatches(pid)) return null;
  const maps=await readFile("/proc/"+pid+"/maps","utf8");
  if(!maps.split("\n").some(line=>line.endsWith(" "+library))) return null;
  const candidates=[];
  // This proof runs only after the new /proc and PID namespace checks. Read
  // only parent IDs; never another process's environment, arguments or memory.
  for(const dir of await readdir("/proc")) {
    if(!/^\d+$/.test(dir)) continue;
    const status=await readFile("/proc/"+dir+"/status","utf8").catch(()=>null);
    const parent=status?.match(/^PPid:\s*(\d+)$/m);
    if(parent) candidates.push({pid:Number(dir),parent:Number(parent[1]),status});
  }
  const owned=new Set([pid]);
  for(let changed=true;changed;) {
    changed=false;
    for(const {pid:candidate,parent} of candidates) {
      if(owned.has(parent)&&!owned.has(candidate)) {owned.add(candidate);changed=true;}
    }
  }
  const matches=[];
  for(const {pid:candidate,status} of candidates) {
    if(candidate===pid||!owned.has(candidate)||
      await realpath("/proc/"+candidate+"/exe").catch(()=>null)!==web) continue;
    const nestedPids=status.match(/^NSpid:[ \t]+(\d+(?:[ \t]+\d+)*)$/m)?.[1]
      .split(/\s+/).map(Number);
    const mounts=await readlink("/proc/"+candidate+"/ns/mnt").catch(()=>null);
    if(!nestedPids||nestedPids.length<2||nestedPids[0]!==candidate||!mounts||
        mounts===await readlink("/proc/self/ns/mnt")) return null;
    const statLine=await readFile("/proc/"+candidate+"/stat","utf8").catch(()=>null);
    const ticks=statLine?.slice(statLine.lastIndexOf(")") + 2).split(/\s+/)[19];
    if(!ticks||!/^\d+$/.test(ticks)) return null;
    matches.push({role:"WebProcess",outerPid:candidate,collectorPid:nestedPids.at(-1),
      startTicks:ticks,sandboxed:true,verifiedArtifact:true});
  }
  // A redundant renderer may have the same namespace-relative PID. Reject
  // ambiguous ownership; the collector only runs a single AppRun descendant.
  return matches.length===1 ? matches[0] : null;
}

function wd(port) {
  let id;
  async function api(method,url,body,timeout=6500) {
    const res=await fetch("http://127.0.0.1:"+port+url,{method,
      headers:{"Content-Type":"application/json"},
      ...(body===undefined?{}:{body:JSON.stringify(body)}),signal:AbortSignal.timeout(timeout)});
    assert.ok(res.ok);
    return (await res.json()).value;
  }
  const call=(method,url,body)=>api(method,"/session/"+id+url,body);
  const script=code=>call("POST","/execute/sync",{script:code,args:[]});
  const jsAsync=code=>call("POST","/execute/async",{script:code,args:[]});
  async function attach(inspector) {
    await until(()=>api("GET","/status").then(x=>x?.ready===true).catch(()=>false));
    const result=await api("POST","/session",{capabilities:{alwaysMatch:{"webkitgtk:browserOptions":{
      targetAddress:"127.0.0.1:"+inspector
    }},firstMatch:[{}]}},10000);
    assert.match(result.sessionId,/^[a-f\d-]{32,40}$/i);
    id=result.sessionId;
  }
  async function element(selector) {
    const result=await call("POST","/element",{using:"css selector",value:selector});
    return "/session/"+id+"/element/"+result["element-6066-11e4-a52e-4f735466cecf"];
  }
  async function navigate(route,heading) {
    await api("POST",(await element('[data-route="'+route+'"]'))+"/click",{});
    await until(async()=>await script("return document.getElementById('page-title')?.textContent;")===heading);
    assert.equal(await script("return document.activeElement.id;"),"view");
  }
  return {attach,api,call,script,jsAsync,navigate,element,close:()=>id?call("DELETE",""):null};
}

function xdo(...args) {
  return execFileSync("xdotool",args,{encoding:"utf8",timeout:5000}).trim();
}
function clock() {
  return execFileSync("/qa/read-marks",["--clock"],{encoding:"utf8",timeout:1500}).trim();
}

function summarizeMarks(tsv) {
  const groups=new Map();
  for(const line of tsv.trim().split("\n").filter(Boolean)) {
    const [group,phase,raw]=line.split("\t");
    assert.match(group,/^WebKit \((Web|UI|GPU)\)$/);
    assert.match(phase,/^[A-Za-z]+$/);
    assert.match(raw,/^\d+$/);
    const key=group+"/"+phase;
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(Number(raw)/1e6);
  }
  return Object.fromEntries(Array.from(groups,([key,values])=>{
    values.sort((a,b)=>a-b);
    const q=p=>+values[Math.ceil(values.length*p)-1].toFixed(3);
    return [key,{count:values.length,p50Ms:q(.5),p95Ms:q(.95),p99Ms:q(.99),maxMs:q(1)}];
  }));
}

const counter = `
window.__rustyTrusted = {clicks:0,inputs:0};
document.addEventListener("click",e=>{
  if (e.isTrusted && e.target?.closest?.("[data-route]")) window.__rustyTrusted.clicks++;
},{capture:true,passive:true});
document.addEventListener("input",e=>{
  if(e.isTrusted && e.target?.id==="catalog-search") window.__rustyTrusted.inputs++;
},{capture:true,passive:true});
`;
const framesComplete="const done=arguments[0]; requestAnimationFrame(()=>requestAnimationFrame(done));";

let stage="isolation";
async function run(index,mode,profiled) {
  stage="private-loopback";
  const port=await privatePort();
  const inspector=await privatePort();
  assert.notEqual(port,inspector);
  const receipt="/work/child-"+index+".pid";
  const capture="/work/private-"+index+".syscap";
  const appEnv={...process.env,TAURI_WEBVIEW_AUTOMATION:"true",
    WEBKIT_INSPECTOR_SERVER:"127.0.0.1:"+inspector,GTK_OVERLAY_SCROLLING:"1"};
  const launch=["/bin/sh","-c",'printf "%s\\n" "$$" > "$1"; exec "$2"',"rusty-probe",receipt,appdir+"/AppRun"];
  const driver=start("WebKitWebDriver",["--host=127.0.0.1","--port="+port]);
  const host=profiled?start("sysprof-cli",[...opts,capture,"--",...launch],{env:appEnv}):
    start(launch[0],launch.slice(1),{env:appEnv});
  const session=wd(port);
  let pid;
  try {
    stage=profiled?"collector-app-launch":"sandboxed-app-launch";
    pid=await until(async()=>{
      const value=Number((await readFile(receipt,"utf8").catch(()=>null))?.trim());
      return Number.isInteger(value)&&value>1&&await appMatches(value)?value:null;
    });
    stage="owned-inspector-attach";
    await session.attach(inspector);
    await until(async()=>await session.script("return document.getElementById('page-title')?.textContent;")==="Your ML workstation.");
    await until(async()=>await session.script("return document.getElementById('connection-label')?.textContent;")==="CLI detected");

    stage="owned-native-window";
    const wins=xdo("search","--all","--onlyvisible","--pid",String(pid),"--name","^Rusty Stack$").split("\n");
    assert.equal(wins.length,1);
    const win=wins[0];
    xdo("windowfocus","--sync",win);
    xdo("windowmove",win,"16","16");
    xdo("windowsize",win,"1600","960");
    const dims=await until(async()=>{
      const d=await session.script("return {width:innerWidth,height:innerHeight};");
      return Math.abs(d.width-1600)<=8&&Math.abs(d.height-960)<=48?d:null;
    });
    if(mode==="minimal") {
      await session.call("POST","/url",{url:"about:blank"});
      assert.equal(await session.script("return location.href;"),"about:blank");
      await session.script(installSimpleInteractivePage);
    }
    let catalogItems=0;
    if(mode==="product") {
      stage="canonical-22-row-catalog";
      await session.navigate("components","Explore components.");
      catalogItems=await session.script("return document.querySelectorAll('.component').length;");
      assert.equal(catalogItems,22);
      await session.navigate("overview","Your ML workstation.");
    } else {
      assert.equal(await session.script("return document.querySelectorAll('.component').length;"),0);
    }
    xdo("mousemove","1900","1060");
    await session.jsAsync(framesComplete);
    stage="sandboxed-WebProcess-identity";
    const webProcess=await until(()=>ownedWebProcess(pid));

    stage="matched-trusted-navigation";
    await session.script(counter);
    await session.script(startRecorder);
    const begin=clock();
    await runNavigationTyping({...session,xdo});
    await session.script(finishWorkload);
    await session.jsAsync(framesComplete);
    const end=clock();
    const trusted=await session.script("return window.__rustyTrusted;");
    assert.deepEqual(trusted,{clicks:8,inputs:20});
    const raw=await session.jsAsync(takeRecorder);
    await session.script(cleanupRecorder);
    const trace=associateTrace(raw);
    const navigationReached=raw.events.filter(event=>["hashchange","overview-reentry"].includes(event.phase));
    assert.equal(navigationReached.length,8);
    assert.ok(trace.fullWorkload.count>0);
    stage="sandboxed-WebProcess-identity";
    assert.deepEqual(await ownedWebProcess(pid),webProcess);

    stage="capture-flush-and-allowlist";
    if(profiled) {
      // Ask Sysprof to finish its recording first; the app stays in the job
      // namespace. No fallback to a collector started outside isolation.
      host.child.kill("SIGINT");
      const stopped=await Promise.race([host.result,sleep(5000,false)]);
      assert.ok(stopped&&stopped.code===0);
    }
    const marks=profiled?summarizeMarks((await execute("/qa/read-marks",
      [capture,begin,end,String(webProcess.collectorPid)],{timeout:3000,maxBuffer:1024*1024})).stdout):null;
    const {startTicks,...identity}=webProcess;
    return {mode,profiled,dimensions:dims,trusted,navigationReached:navigationReached.length,
      catalogItems,webProcess:identity,
      wallMs:+(Number(BigInt(end)-BigInt(begin))/1e6).toFixed(2),
      raf:{count:trace.fullWorkload.count,p95Ms:trace.fullWorkload.percentilesMs.p95,p99Ms:trace.fullWorkload.percentilesMs.p99},
      marks};
  } finally {
    try { await Promise.race([session.close(),sleep(1000)]); }catch {}
    if(pid){try{process.kill(pid,"SIGTERM");}catch(error){if(error.code!=="ESRCH")throw error;}}
    await stop(host);
    await stop(driver);
    if(profiled) await unlink(capture).catch(error=>{if(error.code!=="ENOENT")throw error;});
  }
}

async function probe() {
  stage="private-X-and-DBus-proof";
  await isolated(false);
  stage="no-perf-cli-contract";
  const {stdout,stderr}=await execute("sysprof-cli",["--help"],{timeout:3000,maxBuffer:256*1024});
  for(const opt of opts) assert.ok((stdout+stderr).includes(opt));

  stage="same-package-origin";
  await execute("/qa/bundle.AppImage",["--appimage-extract"],{cwd:"/work",timeout:10000,maxBuffer:2*1024*1024});
  assert.equal(await sha256(library),process.env.EXPECTED_WEBKIT_SHA);
  assert.equal(await sha256(web),process.env.EXPECTED_WEBPROCESS_SHA);

  const schedule=[["product",false],["minimal",false],["product",true],["minimal",true],
    ["minimal",true],["product",true],["minimal",false],["product",false]];
  const samples=[];
  for(const [i,[mode,profiled]] of schedule.entries()) samples.push(await run(i,mode,profiled));
  assert.ok(samples.every(sample=>JSON.stringify(sample.dimensions)===JSON.stringify(samples[0].dimensions)));
  const profiles=samples.filter(x=>x.profiled);
  const populated=profiles.filter(x=>Object.keys(x.marks).some(key=>key.startsWith("WebKit (Web)/")));
  const supportedSeries=/^2\.54\./.test(process.env.EXPECTED_WEBKIT_VERSION);
  const status=populated.length===profiles.length?"observed":populated.length?"incomplete-marks":
    supportedSeries?"no-allowed-marks":"unsupported-phase-map";
  return {schema:1,status,phaseAllowlistVersion:1,
    expectedAppimageSha256:process.env.EXPECTED_APPIMAGE_SHA,
    expectedWebkitPackage:process.env.EXPECTED_WEBKIT_VERSION,samples};
}

if(process.argv[2]==="preflight") await isolated(true);
else {
  try {console.log(JSON.stringify(await probe()));}
  catch {console.log(JSON.stringify({schema:1,status:"probe-blocked",stage}));}
}
