import assert from "node:assert/strict";
import {execFile,execFileSync,spawn} from "node:child_process";
import {createHash} from "node:crypto";
import {createReadStream} from "node:fs";
import {access,mkdir,readFile,readdir,readlink,realpath,stat,unlink} from "node:fs/promises";
import {promisify} from "node:util";
import {setTimeout as sleep} from "node:timers/promises";
import {inspectWebProcess,verifyOnlyPackagedWebHelper} from "./sysprof-webprocess.mjs";
import {summarizeRendererPhases,timedProfileStatus} from "./sysprof-phase-summary.mjs";
import {appProfilePaths,watchOwnedStartup} from "./sysprof-owned-launch.mjs";
import {nativeWindowDiagnostic,openOwnedWindow,VisibleProbeError} from "./sysprof-owned-visual.mjs";

const execute=promisify(execFile);
const appdir="/work/squashfs-root";
const app=appdir+"/usr/bin/rusty-stack-desktop";
const web=appdir+"/webkit-processes/WebKitWebProcess";
const library=appdir+"/usr/lib/libwebkit2gtk-4.1.so.0";
const opts=["--no-perf","--no-sysprofd","--no-decode","--no-cpu","--no-memory","--no-disk","--no-network","--no-battery"];
const absentPaths=["/run/log/journal","/var/log/journal","/run/systemd/journal",
  "/run/dbus/system_bus_socket","/var/run/dbus/system_bus_socket","/home","/root","/etc/ssh","/dev/dri","/usr/local"];
const secretNames=["GITHUB_TOKEN","GH_TOKEN","ACTIONS_RUNTIME_TOKEN","SSH_AUTH_SOCK","DBUS_SYSTEM_BUS_ADDRESS",
  "WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS","WEBKIT_FORCE_SANDBOX",
  "WEBKIT_ENABLE_DEBUG_PERMISSIONS_IN_SANDBOX","WEBKIT_INSPECTOR_SERVER",
  "WEBKIT_INSPECTOR_HTTP_SERVER","TAURI_WEBVIEW_AUTOMATION","TAURI_AUTOMATION","LD_PRELOAD","LD_AUDIT"];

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
  for(const leaf of ["block","bus","class","dev","devices"]) assert.deepEqual(await readdir("/sys/"+leaf),[]);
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

async function sha256(file) {
  const hash=createHash("sha256");
  for await(const chunk of createReadStream(file)) hash.update(chunk);
  return hash.digest("hex");
}

function start(executable,args,options={}) {
  const child=spawn(executable,args,{cwd:"/work",stdio:["ignore","ignore","pipe"],...options});
  const startup=watchOwnedStartup(child);
  let state="starting";
  child.once("spawn",()=>{state="running";});
  const result=new Promise(resolve=> {
    child.once("error",()=>{state="spawn-error";resolve(false);});
    child.once("exit",(code,signal)=>{
      state=signal?"signaled":code===0?"exited":"exit-error";
      resolve({code,signal});
    });
  });
  return {child,result,state:()=>state,startup};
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


function clock() {
  return execFileSync("/qa/read-marks",["--clock"],{encoding:"utf8",timeout:1500}).trim();
}

let stage="isolation", identityDiagnostic=null, windowDiagnostic=null, launchDiagnostic=null, ownedStartupDiagnostic=null;
const partial=[];
let onlyBundledHelper=false;

async function ownedWebProcess(pid,runtime) {
  const result=await inspectWebProcess({pid,app,library,web,onlyBundledHelper,runtime});
  identityDiagnostic=result.diagnostics;
  return result.identity;
}
async function run(index,profiled) {
  const receipt="/work/child-"+index+".pid";
  const capture="/work/private-"+index+".syscap";
  // Keep the immutable package and display fixed, but not writable
  // WebKit caches, cookies or app preferences from an earlier arm.
  const {root,environment}=appProfilePaths(index);
  // No recursive reuse: an unexpected preexisting arm is not a fresh trial.
  await mkdir(root,{mode:0o700});
  await Promise.all(Object.values(environment).map(dir=>mkdir(dir,{mode:0o700})));
  const runtime=environment.XDG_RUNTIME_DIR;
  const appEnv={...process.env,...environment};
  const launch=["/bin/sh","-c",'printf "%s\\n" "$$" > "$1"; exec "$2"',"rusty-probe",receipt,appdir+"/AppRun"];
  const host=profiled?start("sysprof-cli",[...opts,capture,"--",...launch],{env:appEnv}):
    start(launch[0],launch.slice(1),{env:appEnv});
  let pid, appReceipt="missing";
  const launcher=profiled?"sysprof-child":"direct-app";
  try {
    stage=profiled?"collector-app-launch":"sandboxed-app-launch";
    pid=await until(async()=>{
      const raw=await readFile(receipt,"utf8").catch(()=>null);
      if (raw===null) return null;
      const value=Number(raw.trim());
      if (!Number.isSafeInteger(value)||value<=1) {
        appReceipt="invalid";
        return null;
      }
      if (!await appMatches(value)) {
        appReceipt="executable-unverified";
        return null;
      }
      return value;
    });
    stage="owned-native-window";
    const window=await openOwnedWindow(pid,appMatches);
    stage="owned-visible-initial-state";
    await window.initial();

    stage="sandboxed-WebProcess-identity";
    const webProcess=await until(()=>ownedWebProcess(pid,runtime));
    const outerNetwork=await readlink("/proc/self/ns/net");
    const rendererNetwork=await readlink("/proc/"+webProcess.outerPid+"/ns/net").catch(error=>{
      if (!["EACCES","EPERM"].includes(error.code)) throw error;
      return null;
    });
    if (rendererNetwork!==null) assert.notEqual(rendererNetwork,outerNetwork);
    host.startup.finish();

    stage="owned-visible-nav-and-search";
    const begin=clock();
    const input=await window.workload();
    const end=clock();
    assert.equal(input.verifiedRoutes,8);
    assert.equal(input.verifiedFilters,8);

    stage="sandboxed-WebProcess-identity";
    assert.deepEqual(await ownedWebProcess(pid,runtime),webProcess);

    stage="capture-flush-and-allowlist";
    if(profiled) {
      // Ask Sysprof to finish its recording first; the app stays in the job
      // namespace. No fallback to a collector started outside isolation.
      host.child.kill("SIGINT");
      const stopped=await Promise.race([host.result,sleep(5000,false)]);
      assert.ok(stopped&&stopped.code===0);
    }
    const phaseSummary=profiled?summarizeRendererPhases((await execute("/qa/read-marks",
      [capture,begin,end,String(webProcess.collectorPid)],{timeout:3000,maxBuffer:1024*1024})).stdout):
      {marks:null,zeroDurationMarks:null};
    const {startTicks,...identity}=webProcess;
    return {mode:"product",profiled,dimensions:window.dimensions,input,
      webProcess:{...identity,nestedRendererNetwork:rendererNetwork===null?"link-unavailable":"distinct"},
      observationWallMs:+(Number(BigInt(end)-BigInt(begin))/1e6).toFixed(2),
      ...phaseSummary};
  } catch (error) {
    if (["collector-app-launch","sandboxed-app-launch","owned-native-window","owned-visible-initial-state",
      "sandboxed-WebProcess-identity"].includes(stage)) ownedStartupDiagnostic=await host.startup.evidence();
    if (stage==="collector-app-launch"||stage==="sandboxed-app-launch") {
      launchDiagnostic={launcher,launcherProcess:host.state(),appReceipt};
    } else if (stage==="owned-native-window"||stage==="owned-visible-initial-state"||
        stage==="owned-visible-nav-and-search") {
      const observed=nativeWindowDiagnostic(error,host.state());
      if (observed) windowDiagnostic={launcher,...observed};
    }
    throw error;
  } finally {
    if(pid&&await appMatches(pid)){
      try{process.kill(pid,"SIGTERM");}catch(error){if(error.code!=="ESRCH")throw error;}
    }
    await stop(host);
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

  const schedule=[false,true,true,false];
  onlyBundledHelper=await verifyOnlyPackagedWebHelper();
  const samples=partial;
  for(const [i,profiled] of schedule.entries()) {
    identityDiagnostic=null;
    windowDiagnostic=null;
    launchDiagnostic=null;
    ownedStartupDiagnostic=null;
    samples.push(await run(i,profiled));
  }
  assert.ok(samples.every(sample=>JSON.stringify(sample.dimensions)===JSON.stringify(samples[0].dimensions)));
  const supportedSeries=/^2\.54\./.test(process.env.EXPECTED_WEBKIT_VERSION);
  const status=timedProfileStatus(samples,supportedSeries);
  return {schema:1,status,phaseAllowlistVersion:1,phaseTimingSchema:2,
    workload:"isolated ordinary packaged app with observed native X11 input",
    state:"fresh private app profile for each arm",
    limitations:"No inspector, injected DOM or minimal-page control. Window observation adds workload; only positive durations are timing evidence. No causal phase, rAF, display or 60 Hz claim.",
    expectedAppimageSha256:process.env.EXPECTED_APPIMAGE_SHA,
    expectedWebkitPackage:process.env.EXPECTED_WEBKIT_VERSION,samples};
}

if(process.argv[2]==="preflight") await isolated(true);
else {
  try {console.log(JSON.stringify(await probe()));}
  catch (error) {
    console.log(JSON.stringify({schema:1,status:"probe-blocked",stage,
      ...(identityDiagnostic?{identityDiagnostic}:{}),
      ...(windowDiagnostic?{windowDiagnostic}:{}),
      ...(launchDiagnostic?{launchDiagnostic}:{}),
      ...(ownedStartupDiagnostic?{ownedStartupDiagnostic}:{}),
      ...(error instanceof VisibleProbeError?{visualReason:error.reason,unobservedMarkers:error.missing}:{}),
      ...(partial.length?{completedSamples:partial}:{})}));
  }
}
