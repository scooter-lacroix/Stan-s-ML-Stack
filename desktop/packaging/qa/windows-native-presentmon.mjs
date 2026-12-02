// Test-only, portable PresentMon v2.6.0. The release's SHA-256 is from
// https://github.com/GameTechDev/PresentMon/releases/tag/v2.6.0.
import {createHash,randomUUID} from "node:crypto";
import {execFile} from "node:child_process";
import {open,readFile,stat} from "node:fs/promises";
import path from "node:path";
import {setTimeout as sleep} from "node:timers/promises";
import {promisify} from "node:util";

const SHA256 = "b2a706bc6ad475749e3b7e3409263aa1e6906d45bdcf993f6dbc0f660188f1af";
const MAX_TRACE_BYTES = 8 * 1024 * 1024;
const run = promisify(execFile);
const missing = (reason,details={}) => ({verified:false,reason,...details});
const number = value => value === "" ? NaN : Number(value);

// Exported for command-free synthetic parser tests. Validate identity before
// accepting any rows. Adopt one populated app-owned swapchain, never merge
// timelines across swapchains or preserve unrelated records.
export function summarizePresentMon(csv, target, motion) {
  const required = ["Application","ProcessID","SwapChainAddress","PresentMode",
    "CPUStartQPCTime","DisplayLatency","DisplayedTime"];
  const lines = csv.replace(/^\uFEFF/,"").trim().split(/\r?\n/);
  const headers = lines.shift().split(",");
  if (!required.every(name => headers.includes(name)) || new Set(headers).size !== headers.length) {
    return missing("PresentMon did not return the expected v2 QPC/display columns.");
  }
  const {qpcStartMs:start,qpcEndMs:end} = motion;
  if (!motion.observedMovement || !Number.isFinite(start) || !Number.isFinite(end) || end-start < 3500) {
    return missing("Verified active keyboard scrolling was absent or too brief.");
  }
  const column = Object.fromEntries(required.map(key=>[key,headers.indexOf(key)]));
  const chains = new Map();
  for (const line of lines) {
    const row = line.split(",");
    if (row.length !== headers.length || number(row[column.ProcessID]) !== target.pid ||
        !/^msedgewebview2(?:\.exe)?$/i.test(row[column.Application])) {
      return missing("PresentMon output was malformed or contained a non-target process; rows were discarded.");
    }
    const swapchain = row[column.SwapChainAddress];
    const started = number(row[column.CPUStartQPCTime]);
    const delivery = number(row[column.DisplayLatency]);
    const displayed = number(row[column.DisplayedTime]);
    const mode = row[column.PresentMode];
    if (!/^0x[0-9a-f]+$/i.test(swapchain) || !Number.isFinite(started) || !mode) {
      return missing("Attribution or QPC data were invalid; rows were discarded.");
    }
    if (started < start || started >= end) continue;
    const trace = chains.get(swapchain) ?? {durations:[],times:[],modes:new Set(),notDisplayed:0};
    chains.set(swapchain,trace);
    if (!Number.isFinite(displayed) || displayed <= 0) {
      trace.notDisplayed++;
      continue;
    }
    if (!Number.isFinite(delivery) || delivery < 0) continue;
    // Ensure the entire display interval lies inside actual interaction.
    const presented = started + delivery;
    if (presented >= start && presented + displayed <= end) {
      trace.times.push(presented);
      trace.durations.push(displayed);
      trace.modes.add(mode);
    }
  }

  const coverage = trace => trace.times.reduce((r,value)=>[Math.min(r[0],value),Math.max(r[1],value)],[Infinity,-Infinity]);
  const meaningful = [...chains].filter(([,trace]) => {
    const [first,last] = coverage(trace);
    return trace.durations.length >= 40 && last-first >= 2000;
  });
  if (meaningful.length !== 1) {
    return missing(meaningful.length === 0
      ? "No single attributable WebView swapchain recorded at least 40 displayed intervals spanning two seconds of active scrolling."
      : "More than one app-owned swapchain qualified; no unambiguous frame distribution reported.",
      {observedRowsBySwapchain:[...chains].map(([id,t])=>({id,displayed:t.durations.length,notDisplayed:t.notDisplayed}))});
  }

  const [[swapchain,trace]] = meaningful;
  const [first,last] = coverage(trace);
  const sorted = trace.durations.slice().sort((a,b)=>a-b);
  const p = quantile => sorted[Math.ceil(sorted.length * quantile)-1];
  return {verified:true,source:"Intel PresentMon v2.6.0 / virtual Windows DWM",target,swapchain,
    presentModes:[...trace.modes],observedInteractiveSpanMs:last-first,displayedIntervalsMs:trace.durations,
    notDisplayedRowsWhileActive:trace.notDisplayed,
    frameTimeMs:{p50:p(.50),p95:p(.95),p99:p(.99),max:sorted.at(-1)},
    countAbove16_67:sorted.filter(v=>v>16.67).length,countAbove20:sorted.filter(v=>v>20).length,
    countAbove33_33:sorted.filter(v=>v>33.33).length,
    limits:"No idle frames counted. Virtual GPU/compositor only; not physical panel/GPU performance."};
}

async function readTrace(file) {
  const handle = await open(file,"r");
  try {
    const {size} = await handle.stat();
    if (size > MAX_TRACE_BYTES) throw Error("PresentMon trace exceeds diagnostic allocation limit.");
    const bytes = await handle.readFile();
    return bytes[0] === 255 && bytes[1] === 254 || bytes[1] === 0
      ? bytes.toString("utf16le") : bytes.toString("utf8");
  } finally { await handle.close(); }
}

export async function measurePresentMon({exe,privateDir,roles,prepare,runMotion}) {
  if (!exe) return missing("No optional checksum-verified PresentMon binary supplied.");
  if (!path.isAbsolute(exe) || path.basename(exe).toLowerCase() !== "presentmon-2.6.0-x64.exe") {
    return missing("PresentMon must be the pinned standalone executable in the runner’s disposable directory.");
  }
  const fileInfo = await stat(exe);
  if (!fileInfo.isFile() || fileInfo.size !== 980320) {
    return missing("PresentMon file size does not match the published portable release; not executed.");
  }
  const hash = createHash("sha256").update(await readFile(exe)).digest("hex");
  if (hash !== SHA256) return missing("PresentMon SHA-256 does not match the official portable release; not executed.");

  await prepare();
  const children = await roles();
  const gpu = children.filter(row=>row.role==="gpu-process");
  const renderers = children.filter(row=>row.role==="renderer");
  const candidates = gpu.length === 0 ? renderers : gpu;
  if (candidates.length !== 1) return missing("No unambiguous app-owned WebView2 GPU or renderer target.");
  const [target] = candidates;
  if (!Number.isInteger(target.pid) || target.pid <= 0) return missing("Invalid owned process ID.");
  const file = path.join(privateDir,"owned-presentmon.csv");
  const name = "RustyDesktopQA-" + randomUUID();
  // No --restart_as_admin, service, driver, raw ETL capture, input/latency
  // collection, or hardware-provider instrumentation. The existing Windows
  // token either permits documented ETW access or the measurement is missing.
  const capture = run(exe,["--process_id",String(target.pid),"--session_name",name,
    "--output_file",file,"--no_console_stats","--no_track_input","--v2_metrics","--qpc_time_ms",
    "--timed","11","--terminate_after_timed","--terminate_on_proc_exit"],
    {windowsHide:true,timeout:19000,maxBuffer:16384}).then(
      ()=>({ok:true}), err=>({ok:false,message:String(err.stderr || err.stdout || err.message).slice(0,1800)}));
  await sleep(550);
  let motion, failure;
  try { motion = await runMotion(); } catch (err) { failure = String(err.stderr || err.message).slice(0,1600); }
  const receipt = await capture;
  if (!receipt.ok) return missing("PresentMon did not complete under the runner’s existing token.",{details:receipt.message});
  if (!motion) return missing("Real native keyboard-scroll workload not confirmed.",{details:failure});
  const stillOwned = (await roles()).some(row => row.pid === target.pid && row.startTicks === target.startTicks && row.role === target.role);
  if (!stillOwned) return missing("The target exited or changed identity before attribution was complete.");
  try {
    return {...summarizePresentMon(await readTrace(file),target,motion),motion};
  } catch (err) {
    return missing("No attributable ETW CSV could be read.",{details:String(err.message).slice(0,500),motion});
  }
}
