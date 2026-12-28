import assert from "node:assert/strict";
import {execFileSync,spawn} from "node:child_process";
import {closeSync,openSync,readFileSync} from "node:fs";
import {writeFile} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {setTimeout as sleep} from "node:timers/promises";
import {findAppPid,idleSample} from "./process-tree.mjs";

const [appRun,out] = process.argv.slice(2);
assert.ok(appRun && out,"Usage: unattached-idle.mjs ABSOLUTE_APPRUN ABSOLUTE_OUTPUT_DIRECTORY");
const appdir = path.dirname(appRun);
const xdo = (...args) => execFileSync("xdotool",args,{encoding:"utf8",timeout:3000}).trim();
const log = openSync(path.join(out,"unattached-apprun.log"),"w");
const env = {...process.env};
delete env.TAURI_AUTOMATION;
delete env.TAURI_WEBVIEW_AUTOMATION;
const launch = spawn(appRun,[],{env,stdio:["ignore",log,log]});
closeSync(log);
let startError;
launch.once("error",error => { startError = error; });

async function waitFor(check,name) {
  for (let i = 0; i < 100; i++) {
    if (startError) throw startError;
    const result = check();
    if (result) return result;
    await sleep(120);
  }
  throw Error("The packaged app did not provide " + name + ".");
}

function mappedFiles(pid) {
  try {
    return [...new Set(readFileSync("/proc/" + pid + "/maps","utf8").split("\n").flatMap(line => {
      const match = /^\S+\s+\S+\s+\S+\s+\S+\s+\d+\s+(\/.+)$/.exec(line);
      return match ? [match[1]] : [];
    }))];
  } catch { return []; }
}

function runtimeIdentity(pid,workers) {
  const appFiles = mappedFiles(pid);
  const library = appFiles.find(file => /^libwebkit2gtk-4[.]1[.]so(?:[.]|$)/.test(path.basename(file)));
  const identity = {webkit:{mappedLibrary:library ?? null,version:null,bundled:library?.startsWith(appdir + "/") ?? null},
    glxInfo:null, appRendererDrivers:[], measurementScope:"GLX probe uses the same X display, outside the measured app and interval."};
  if (library) {
    const paths = [...new Set(appFiles.filter(file => file.startsWith(appdir + "/")).map(file => path.dirname(file)))];
    try {
      identity.webkit.version = execFileSync("python3",["-c",
        "import ctypes, sys; lib=ctypes.CDLL(sys.argv[1]); print('.'.join(str(getattr(lib,'webkit_get_'+name+'_version')()) for name in ('major','minor','micro')))",library],
        {env:{...process.env,LD_LIBRARY_PATH:paths.join(":")},encoding:"utf8",timeout:5000,stdio:["ignore","pipe","pipe"]}).trim();
    } catch (error) { identity.webkit.versionUnavailable = String(error.stderr || error.message).trim(); }
  }
  const graphics = /dri[.]so$|lib(?:EGL|GLX|LLVM|vulkan)[^/]*[.]so/;
  const observed = [pid,...workers].flatMap(id => mappedFiles(id).filter(file => graphics.test(path.basename(file))));
  identity.appRendererDrivers = [...new Set(observed)].map(file => path.basename(file));
  try {
    identity.glxInfo = execFileSync("glxinfo",["-B"],{encoding:"utf8",timeout:5000,stdio:["ignore","pipe","pipe"]})
      .split("\n").filter(line => /renderer|string:|direct rendering|Accelerated:|Device:/.test(line));
  } catch (error) { identity.glxUnavailable = String(error.stderr || error.message).trim(); }
  return identity;
}

let pid;
try {
  pid = await waitFor(() => findAppPid(appdir),"a native executable");
  const window = await waitFor(() => {
    try { return xdo("search","--all","--onlyvisible","--pid",String(pid),"--name","^Rusty Stack$"); }
    catch { return null; }
  },"a visible Rusty Stack window");
  assert.match(window,/^\d+$/);
  xdo("windowmove",window,"16","16");
  xdo("windowsize",window,"1600","960");
  xdo("mousemove","1900","1060"); // outside the app on a 1920×1080 Xvfb display
  const geometry = await waitFor(() => {
    const rows = Object.fromEntries(xdo("getwindowgeometry","--shell",window).split("\n").map(line => line.split("=",2)));
    return Number(rows.WIDTH) === 1600 && Number(rows.HEIGHT) === 960 ? rows : null;
  },"the fully visible 1600×960 window");
  await sleep(20000);
  const idle = await idleSample(pid,25000);
  const helpers = idle.after.entries.filter(p => p.pid !== pid).map(p => p.pid);
  const runtime = runtimeIdentity(pid,helpers);
  const evidence = {mode:"Extracted release AppImage, no WebDriver/Inspector, screenshots, rAF or pointer input during sample",
    settleMs:20000, requestedIdleMs:25000, geometry, display:process.env.DISPLAY,
    host:{kernel:os.release(),architecture:os.arch(),cpu:os.cpus()[0]?.model},idle,runtime};
  await writeFile(path.join(out,"native-linux-unattached.json"),JSON.stringify(evidence,null,2) + "\n");
  console.log("Native unattached metrics (software virtual display): " + JSON.stringify({
    elapsedMs:idle.elapsedMs,cpuPercentOfOneCore:idle.cpuPercentOfOneCore,rssKiB:idle.after.totalRssKiB,
    pssKiB:idle.after.totalPssKiB,processes:idle.processCpuPercentOfOneCore,runtime
  }));
} finally {
  // Only the disposable executable from this unique AppDir, never other apps.
  if (pid && findAppPid(appdir) === pid) {
    try { process.kill(pid,"SIGTERM"); }
    catch (error) { if (error.code !== "ESRCH") throw error; }
  }
  if (launch.exitCode === null && launch.signalCode === null) launch.kill("SIGTERM");
  await waitFor(() => !findAppPid(appdir),"termination before WebDriver starts");
}
