import {readFile} from "node:fs/promises";
import {cpus, platform, arch} from "node:os";
import {performance} from "node:perf_hooks";
import {setTimeout as sleep} from "node:timers/promises";

export function desktopSampleHost(browser) {
  return {browser:browser.version(), cpu:cpus()[0]?.model, platform:platform(), arch:arch(),
    note:"Chromium headless, synthetic IPC. Not a native compositor, low-end host, GPU, or package benchmark."};
}

async function procFootprint(pid) {
  if (platform() !== "linux") return null;
  try {
    const report = await readFile("/proc/" + pid + "/smaps_rollup","utf8");
    return Number(/^Pss:\s+(\d+)\s+kB$/m.exec(report)?.[1]) || null;
  } catch { return null; }
}

async function browserMetrics(session) {
  const {processInfo} = await session.send("SystemInfo.getProcessInfo");
  const memory = await Promise.all(processInfo.map(proc => procFootprint(proc.id)));
  return {
    processes:processInfo.map(proc => ({id:proc.id,type:proc.type,cpuSeconds:proc.cpuTime})),
    totalPssKiB:memory.every(n => n !== null) ? memory.reduce((a,b) => a + b,0) : null,
  };
}

export async function sampleIdle(browser,page,sampleMs) {
  const runtime = await browser.newBrowserCDPSession();
  const tab = await page.context().newCDPSession(page);
  await tab.send("Performance.enable");
  try {
    const renderer = async () => Object.fromEntries((await tab.send("Performance.getMetrics")).metrics.map(item => [item.name,item.value]));
    const start = performance.now();
    const before = await browserMetrics(runtime);
    const first = await renderer();
    await sleep(sampleMs);
    const last = await renderer();
    const after = await browserMetrics(runtime);
    const durationMs = performance.now() - start;
    const stable = before.processes.length === after.processes.length && after.processes.every(p => before.processes.find(q => q.id === p.id));
    const cpuSeconds = stable ? after.processes.reduce((acc,cur) => acc + cur.cpuSeconds - before.processes.find(p => p.id === cur.id).cpuSeconds,0) : null;
    return {
      elapsedMs:durationMs, processCount:after.processes.length, totalPssKiB:after.totalPssKiB,
      processCpuPercentOfOneCore:cpuSeconds === null ? null : cpuSeconds * 100_000 / durationMs,
      rendererScriptMs:(last.ScriptDuration - first.ScriptDuration) * 1_000,
      rendererLayoutCount:last.LayoutCount - first.LayoutCount,
      rendererHeapUsedBytes:last.JSHeapUsedSize
    };
  } finally {
    await tab.detach();
    await runtime.detach();
  }
}

export async function frameSample(page) {
  await page.getByRole("navigation").getByRole("link",{name:"Overview"}).click();
  await page.getByRole("heading",{name:"Your ML workstation."}).waitFor();
  const metricsPromise = page.evaluate(async () => {
    const elapsed = [];
    const longTasks = [];
    const observer = PerformanceObserver.supportedEntryTypes.includes("longtask")
      ? new PerformanceObserver(list => longTasks.push(...list.getEntries().map(entry => entry.duration))) : null;
    observer?.observe({entryTypes:["longtask"]});
    return new Promise(resolve => {
      let prior;
      const next = now => {
        if (prior === undefined) prior = now;
        else { elapsed.push(now - prior); prior = now; }
        if (elapsed.length < 150) return requestAnimationFrame(next);
        observer?.disconnect();
        const sorted = elapsed.slice().sort((a,b) => a-b);
        const quantile = p => sorted[Math.ceil(sorted.length*p)-1];
        resolve({frames:sorted.length,p50:quantile(.5),p95:quantile(.95),p99:quantile(.99),max:sorted.at(-1),
          over20ms:sorted.filter(n => n > 20).length,over34ms:sorted.filter(n => n > 34).length,longTasks});
      };
      requestAnimationFrame(next);
    });
  });
  // Let each interaction sample run while the prior transition is unwinding.
  // These timings are only workload generation, not synchronization.
  const target = page.getByRole("link",{name:"Browse components"});
  for (let i=0;i<9;i++) {
    await target.hover();
    await sleep(75);
    await page.mouse.move(10,10);
    await sleep(75);
  }
  await target.click();
  await page.getByRole("searchbox").fill("rocm");
  await page.getByRole("searchbox").fill("");
  await page.getByRole("navigation").getByRole("link",{name:"Overview"}).click();
  return metricsPromise;
}
