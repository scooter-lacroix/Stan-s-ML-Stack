import {execFileSync} from "node:child_process";
import {readFileSync, readdirSync, readlinkSync} from "node:fs";
import {basename} from "node:path";
import {performance} from "node:perf_hooks";
import {setTimeout as sleep} from "node:timers/promises";

const hz = Number(execFileSync("getconf", ["CLK_TCK"], {encoding:"utf8"}));

function read(path) {
  try { return readFileSync(path,"utf8"); } catch { return ""; }
}

function processes() {
  const snapshot = [];
  for (const name of readdirSync("/proc")) {
    if (!/^\d+$/.test(name)) continue;
    const stat = read("/proc/" + name + "/stat");
    if (!stat) continue;
    const fields = stat.slice(stat.lastIndexOf(")") + 2).split(" ");
    if (fields.length < 20) continue;
    snapshot.push({pid:Number(name), parent:Number(fields[1]), ticks:Number(fields[11]) + Number(fields[12]),
      key:name + ":" + fields[19], command:stat.slice(stat.indexOf("(") + 1,stat.lastIndexOf(")"))});
  }
  return snapshot;
}

export function findAppPid(packageRoot) {
  for (const {pid} of processes()) {
    try {
      const path = readlinkSync("/proc/" + pid + "/exe");
      if (path.startsWith(packageRoot + "/") && basename(path) === "rusty-stack-desktop") return pid;
    } catch { /* The process may have exited or belong to a different user. */ }
  }
  return null;
}

function memory(pid,path,key) {
  const value = new RegExp("^" + key + ":\\s+(\\d+)\\s+kB$", "m").exec(read("/proc/" + pid + "/" + path));
  return value ? Number(value[1]) : null;
}

export function sampleProcessTree(root) {
  const all = processes();
  const ids = new Set([root]);
  const byParent = Map.groupBy(all,entry => entry.parent);
  for (const id of ids) {
    for (const child of byParent.get(id) ?? []) ids.add(child.pid);
  }
  const entries = all.filter(p => ids.has(p.pid)).map(p =>
    ({...p,rssKiB:memory(p.pid,"status","VmRSS"),pssKiB:memory(p.pid,"smaps_rollup","Pss")}));
  if (!entries.some(p => p.pid === root)) throw Error("The extracted app did not stay alive through the process sample.");
  const total = key => entries.every(p => p[key] !== null) ? entries.reduce((sum,p) => sum + p[key],0) : null;
  return {entries,totalRssKiB:total("rssKiB"),totalPssKiB:total("pssKiB")};
}

export async function idleSample(root, milliseconds) {
  const start = performance.now();
  const before = sampleProcessTree(root);
  await sleep(milliseconds);
  const after = sampleProcessTree(root);
  const elapsedMs = performance.now() - start;
  const initial = new Map(before.entries.map(p => [p.key,p.ticks]));
  const sameTree = before.entries.length === after.entries.length && after.entries.every(p => initial.has(p.key));
  const usedTicks = sameTree ? after.entries.reduce((sum,p) => sum + p.ticks - initial.get(p.key),0) : null;
  const percent = ticks => ticks / hz * 100000 / elapsedMs;
  return {elapsedMs, before, after, clockTicksPerSecond:hz,
    cpuPercentOfOneCore:usedTicks === null ? null : percent(usedTicks),
    processCpuPercentOfOneCore:after.entries.map(p => ({process:p.command,
      cpuPercentOfOneCore:initial.has(p.key) ? percent(p.ticks - initial.get(p.key)) : null,
      rssKiB:p.rssKiB,pssKiB:p.pssKiB})),
    note:sameTree ? "Same process identities for the complete sample." : "Process tree changed; CPU could not be measured over this interval."};
}
