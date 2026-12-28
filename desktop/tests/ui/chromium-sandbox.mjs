// Test-only Linux witness for an owned Chromium fixture. Never scan /proc;
// the browser's private DevTools pipe identifies which processes to inspect.
import assert from "node:assert/strict";
import {constants} from "node:fs";
import {open, readFile, readlink, realpath} from "node:fs/promises";
import {isAbsolute} from "node:path";

const pidOk = id => Number.isSafeInteger(id) && id > 1;
const blockedSwitches = new Set([
  "no-sandbox", "single-process", "no-zygote", "disable-namespace-sandbox",
  "disable-seccomp-filter-sandbox", "disable-setuid-sandbox", "disable-gpu-sandbox",
  "remote-debugging-port",
]);

export function fixtureBrowserOptions(engine="chromium", chromiumBin=process.env.CHROMIUM_BIN) {
  return engine === "chromium" ? {executablePath:chromiumBin||undefined, chromiumSandbox:true,
    args:["--disable-dev-shm-usage"]} : {};
}

export function fixtureBrowserProgram(argv) {
  const program = argv[0];
  const switches = new Set();
  // Chromium on POSIX accepts either prefix and does not parse after --.
  for (const arg of argv.slice(1)) {
    if (arg === "--") break;
    const prefix = arg.startsWith("--") ? 2 : arg.startsWith("-") ? 1 : 0;
    if (prefix) switches.add(arg.slice(prefix).split("=",1)[0]);
  }
  assert.ok(typeof program === "string" && isAbsolute(program) && switches.has("remote-debugging-pipe")
    && [...switches].every(key => !blockedSwitches.has(key)),
  "Chromium must use only the private DevTools pipe and retain its sandbox");
  return program;
}

export function fixtureBrowserPids(processInfo) {
  const browser = processInfo.filter(p => p.type === "browser").map(p => p.id);
  const renderers = processInfo.filter(p => p.type === "renderer").map(p => p.id);
  const ids = [...browser, ...renderers];
  assert.ok(browser.length === 1 && renderers.length > 0 && renderers.length <= 8
    && ids.every(pidOk) && new Set(ids).size === ids.length,
  "Chromium must identify one browser and its first fixture renderers");
  return {browser:browser[0], renderers};
}

export async function inspectOwnedSandbox({browser, renderers}, caller, readStatus) {
  assert.ok(Number.isInteger(caller.uid) && caller.uid > 0 && pidOk(caller.pid),
    "The Chromium fixture must run as a normal user");
  const observed = new Map();
  async function inspect(pid) {
    assert.ok(pidOk(pid), "Invalid Chromium process ancestry");
    if (observed.has(pid)) return observed.get(pid);
    const status = await readStatus(pid);
    const field = name => new RegExp("^" + name + ":[ \\t]+([^\\n]+)$", "m").exec(status)?.[1].trim();
    const ns = field("NSpid")?.split(/\s+/).map(Number);
    const uids = field("Uid")?.split(/\s+/).map(Number);
    assert.ok(Number(field("Pid")) === pid && ns?.[0] === pid
      && ns.every(n => Number.isSafeInteger(n) && n > 0)
      && uids?.length === 4 && uids.every(uid => uid === caller.uid),
    "Cannot attribute Chromium process identity to the normal-user fixture");
    const result = {parent:Number(field("PPid")), depth:ns.length,
      seccomp:field("Seccomp"), filters:Number(field("Seccomp_filters")),
      nnp:field("NoNewPrivs"), zeroCaps:/^0+$/.test(field("CapEff") ?? "")};
    observed.set(pid, result);
    return result;
  }

  const root = await inspect(browser);
  assert.equal(root.parent, caller.pid, "The Chromium browser is not a direct child of this fixture");
  assert.ok(Number.isSafeInteger(root.filters) && root.filters >= 0,
    "Cannot read the Chromium browser's baseline filter count");
  const evidence = [];
  for (const id of renderers) {
    const renderer = await inspect(id);
    let parent = renderer.parent;
    const visited = new Set([id]);
    for (let hop=0; parent !== browser && hop<4; hop++) {
      assert.ok(parent !== caller.pid && !visited.has(parent), "Unowned Chromium renderer ancestry");
      visited.add(parent);
      parent = (await inspect(parent)).parent;
    }
    assert.equal(parent, browser, "The renderer is not descended from the owned Chromium browser");
    assert.ok(renderer.depth > root.depth && renderer.nnp === "1" && renderer.zeroCaps
      && renderer.seccomp === "2" && Number.isSafeInteger(renderer.filters) && renderer.filters > root.filters,
    "The owned Chromium renderer did not prove nested PID isolation and added seccomp");
    evidence.push({pidNamespaceDepth:renderer.depth-root.depth, seccompFilters:renderer.filters-root.filters});
  }
  return evidence;
}

export function processStartTicks(stat, pid) {
  const end = stat.lastIndexOf(") ");
  // /proc/PID/stat field 22; the filename in field 2 may contain spaces
  // and parentheses, so index only the numeric suffix after its close.
  const tick = stat.slice(end+2).trim().split(/\s+/)[19];
  assert.ok(end > 0 && stat.startsWith(pid+" (") && /^[0-9]+$/.test(tick ?? ""),
    "Cannot establish the Chromium process generation");
  return tick;
}

export async function verifyLinuxChromiumSandbox(browser) {
  const session = await browser.newBrowserCDPSession();
  let verified = false;
  const processInfo = async () => fixtureBrowserPids((await session.send("SystemInfo.getProcessInfo")).processInfo);
  try {
    const program = fixtureBrowserProgram((await session.send("Browser.getBrowserCommandLine")).arguments);
    const owned = await processInfo();
    const generations = new Map();
    const renderers = await inspectOwnedSandbox(owned, {pid:process.pid,uid:process.getuid()}, async pid=>{
      // The open directory binds both reads to this process even if the
      // numeric PID disappears or is reused during inspection.
      const proc = await open("/proc/"+pid, constants.O_RDONLY|constants.O_DIRECTORY|constants.O_NOFOLLOW);
      try {
        const path = "/proc/self/fd/"+proc.fd;
        generations.set(pid, processStartTicks(await readFile(path+"/stat","utf8"), pid));
        return await readFile(path+"/status","utf8");
      } finally { await proc.close(); }
    });
    assert.equal(await readlink("/proc/"+owned.browser+"/exe"), await realpath(program),
      "The Chromium browser executable differs from the Playwright launch");
    const again = await processInfo();
    assert.ok(owned.browser === again.browser && owned.renderers.length === again.renderers.length
      && owned.renderers.every(id => again.renderers.includes(id)),
    "The owned Chromium fixture changed its browser or renderer PIDs during the sandbox witness");
    for (const [pid,ticks] of generations)
      assert.equal(processStartTicks(await readFile("/proc/"+pid+"/stat","utf8"), pid), ticks,
        "The Chromium process generation changed during the sandbox witness");
    const receipt = {browser:browser.version(), renderers};
    verified = true;
    return receipt;
  } finally {
    try { await session.detach(); } catch (error) { if (verified) throw error; }
  }
}

// Verify one early owned renderer sample in each independently launched
// fixture Browser, after its first local page exists and before test input.
// This proves neither later renderer generations nor installed-app custody.
export function createFixtureSandboxWitness(engine,browser) {
  let proof;
  return async()=>{
    if(engine!=="chromium"||process.platform!=="linux")return;
    proof??=verifyLinuxChromiumSandbox(browser).then(result=>{
      console.log("Owned inference Chromium renderer sample: "+JSON.stringify(result));
      return result;
    });
    return proof;
  };
}
