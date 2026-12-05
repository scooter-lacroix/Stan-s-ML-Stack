// Private X11 diagnostic only; never used to score the product frame gate.
import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {setTimeout as sleep} from "node:timers/promises";

const width=1600,height=960;
// Calibrated against the real app at the fixed owned 1600×960 client.
const crops=Object.freeze({
  navigation:"380x68+205+0",
  runtime:"175x60+1395+4",
  overview:"600x123+48+112",
  components:"630x112+48+116",
  search:"410x59+50+255",
  rows:"500x220+50+424"
});
const points=Object.freeze({workspace:[296,32],components:[408,32],search:[245,286]});
const rocmRows=text=>/\brocm foundation\b/.test(text)&&/\brocm smi foundation\b/.test(text);
const headline={
  navigation:text=>/\bworkspace\b/.test(text)&&/\bcomponents\b/.test(text)&&/\bchecks\b/.test(text),
  runtime:text=>/\bcli *detected\b/.test(text),
  overview:text=>/\bcontrol room\b/.test(text),
  components:text=>/\bcomponent library\b/.test(text),
  searchEmpty:text=>/\bname,? id or category\b/.test(text),
  searchFiltered:text=>/\brocm\b/.test(text)&&!text.includes("id or category"),
  rowsAll:text=>rocmRows(text)&&/\bpytorch\b/.test(text)&&/\btriton\b/.test(text),
  rowsFiltered:text=>rocmRows(text)&&!/\b(?:pytorch|triton)\b/.test(text)
};
const sources={searchEmpty:"search",searchFiltered:"search",rowsAll:"rows",rowsFiltered:"rows"};
const pngMagic=Buffer.from([137,80,78,71,13,10,26,10]);
const maxCrop=512*1024;
const maxText=4096;
const x=(...args)=>execFileSync("xdotool",args,{encoding:"utf8",timeout:1800,
  stdio:["ignore","pipe","pipe"],maxBuffer:1024}).trim();

export class VisibleProbeError extends Error {
  constructor(reason,missing=[]) {
    super(reason);
    this.reason=reason;
    this.missing=missing.filter(label=>Object.hasOwn(headline,label));
  }
}

export function matchesVisible(label,ocr) {
  const normalized=ocr.toLowerCase().replace(/\s+/g," ").trim();
  return Object.hasOwn(headline,label)&&headline[label](normalized);
}

function readCrop(win,kind) {
  let image;
  try {
    image=execFileSync("import",["-silent","-limit","memory","32MiB","-limit","map","0",
      "-limit","disk","0","-window",win,"-crop",crops[kind],"+repage","-resize",kind==="rows"?"220%":"180%",
      "-colorspace","Gray","-strip","png:-"],
      {stdio:["ignore","pipe","pipe"],timeout:1800,maxBuffer:maxCrop});
  } catch { throw new VisibleProbeError("private-window-crop-failed"); }
  if (!image.subarray(0,pngMagic.length).equals(pngMagic)||image.length>=maxCrop) {
    throw new VisibleProbeError("private-window-crop-not-png");
  }
  try {
    return execFileSync("tesseract",["stdin","stdout","-l","eng","--psm","6"],
      {input:image,encoding:"utf8",stdio:["pipe","pipe","pipe"],timeout:2200,maxBuffer:maxText,
       env:{...process.env,OMP_THREAD_LIMIT:"1"}}).trim();
  } catch { throw new VisibleProbeError("private-window-ocr-failed"); }
}

const windowReasons=new Set([
  "private-x-address-invalid","private-x-display-unavailable","private-x-display-size-mismatch",
  "app-identity-lost-before-window","app-identity-lost","owned-window-not-mapped","owned-window-ambiguous",
  "owned-window-search-failed","owned-window-result-invalid","owned-window-owner-unavailable",
  "owned-window-owner-mismatch","owned-window-geometry-unavailable","owned-window-geometry-invalid",
  "owned-window-move-failed","owned-window-resize-failed","owned-window-geometry-unsettled",
  "owned-window-focus-request-failed","owned-window-focus-query-failed","owned-window-focus-unsettled",
  "owned-window-focus-lost","owned-window-pointer-input-failed","owned-window-key-input-failed"
]);
const processStates=new Set(["starting","running","exited","exit-error","signaled","spawn-error"]);
const commandStates=new Set(["timed-out","executable-not-found","output-bound","unsuccessful-exit","unavailable"]);

export class OwnedWindowError extends Error {
  constructor(reason,commandState) {
    super("exact owned native window unavailable");
    this.reason=windowReasons.has(reason)?reason:"unclassified-owned-window-failure";
    if (commandStates.has(commandState)) this.commandState=commandState;
  }
}

// Expose only bounded categories, never X/window values or subprocess text.
export function nativeWindowDiagnostic(error,processState) {
  if (!(error instanceof OwnedWindowError)) return undefined;
  return {reason:windowReasons.has(error.reason)?error.reason:"unclassified-owned-window-failure",
    ...(commandStates.has(error.commandState)?{commandState:error.commandState}:{}),
    ...(processStates.has(processState)?{launcherProcess:processState}:{})};
}

const commandState=error=>error?.code==="ETIMEDOUT"?"timed-out":
  error?.code==="ENOENT"?"executable-not-found":
  error?.code==="ENOBUFS"?"output-bound":
  Number.isInteger(error?.status)?"unsuccessful-exit":"unavailable";
const coordinate=value=>/^-?\d+$/.test(value??"")?Number(value):NaN;
const windowId=value=>/^[1-9]\d{0,9}$/.test(value)&&Number(value)<=0xffffffff;

export async function openOwnedWindow(pid, appMatches, {
  command=x,display=process.env.DISPLAY,now=()=>performance.now(),pause=sleep,
  readinessMs=6000
}={}) {
  const fail=reason=>{throw new OwnedWindowError(reason);};
  const execute=(reason,...args)=>{
    try {return command(...args);} catch (error) {throw new OwnedWindowError(reason,commandState(error));}
  };
  async function waitFor(find,missing,deadline) {
    do {
      const result=await find();
      if (result) return result;
      if (now()>=deadline) break;
      await pause(75);
    } while (now()<deadline);
    return fail(missing);
  }
  if (!/^:\d+(?:\.0)?$/.test(display??"")) fail("private-x-address-invalid");
  const confirmDisplay=()=>{
    const resolution=execute("private-x-display-unavailable","getdisplaygeometry");
    if (resolution!=="1920 1080") fail("private-x-display-size-mismatch");
  };
  confirmDisplay();
  const deadline=now()+readinessMs;
  const win=await waitFor(async()=>{
    if (!await appMatches(pid)) fail("app-identity-lost-before-window");
    let result;
    try {result=command("search","--all","--onlyvisible","--pid",String(pid),"--name","^Rusty Stack$");}
    catch (error) {
      // xdotool reports an ordinary miss with exit 1 and no stdout, but
      // uses exit 1 for a lost display too. Check the private X server.
      if (error?.status===1&&!String(error.stdout??"").trim()) {
        confirmDisplay();
        return null;
      }
      throw new OwnedWindowError("owned-window-search-failed",commandState(error));
    }
    if (!result) return null;
    const windows=result.split("\n");
    if (!windows.every(windowId)) fail("owned-window-result-invalid");
    if (windows.length!==1) fail("owned-window-ambiguous");
    return windows[0];
  },"owned-window-not-mapped",deadline);

  async function verifyOwner() {
    if (!await appMatches(pid)) fail("app-identity-lost");
    if (execute("owned-window-owner-unavailable","getwindowpid",win)!==String(pid)) {
      fail("owned-window-owner-mismatch");
    }
  }

  async function settledGeometry() {
    await verifyOwner();
    const geometry=execute("owned-window-geometry-unavailable","getwindowgeometry","--shell",win);
    const fields=Object.fromEntries(geometry.split("\n").map(line=>line.split("=",2)));
    const [left,top,w,h]=[fields.X,fields.Y,fields.WIDTH,fields.HEIGHT].map(coordinate);
    if (fields.WINDOW!==win||![left,top,w,h].every(Number.isSafeInteger)||w<=0||h<=0) {
      fail("owned-window-geometry-invalid");
    }
    return w===width&&h===height&&left>=0&&left+w<=1920&&top>=0&&top+h<=1080;
  }

  await verifyOwner();
  execute("owned-window-move-failed","windowmove",win,"16","16");
  execute("owned-window-resize-failed","windowsize",win,String(width),String(height));
  // X resize/move can settle asynchronously. Never reissue them while waiting.
  await waitFor(settledGeometry,"owned-window-geometry-unsettled",deadline);
  execute("owned-window-focus-request-failed","windowfocus",win);

  function focused() {
    // Use XGetInputFocus, not xdotool's default WM-class normalization.
    // A PID-owned, visible main window must itself have focus before input.
    return execute("owned-window-focus-query-failed","getwindowfocus","-f")===win;
  }
  await waitFor(async()=>{
    await verifyOwner();
    return focused();
  },"owned-window-focus-unsettled",deadline);

  async function verify() {
    if (!await settledGeometry()) fail("owned-window-geometry-unsettled");
  }

  async function requireVisible(labels) {
    // Crops and OCR text stay in memory, and their names and expected content
    // come only from this fixed app layout. Nothing raw reaches the artifact.
    const deadline=performance.now()+3000;
    const pending=new Set(labels);
    do {
      await verify();
      for (const label of pending) {
        if (matchesVisible(label,readCrop(win,sources[label]??label))) pending.delete(label);
      }
      if (pending.size) await sleep(40);
    } while (pending.size&&performance.now()<deadline);
    if (pending.size) throw new VisibleProbeError("expected-owned-window-appearance",[...pending]);
  }
  async function activate(column,row) {
    await verify();
    if (!focused()) fail("owned-window-focus-lost");
    execute("owned-window-pointer-input-failed","mousemove","--window",win,String(column),String(row),"click","1");
  }
  async function keys(...names) {
    await verify();
    if (!focused()) fail("owned-window-focus-lost");
    execute("owned-window-key-input-failed","key","--clearmodifiers",...names);
  }

  return {
    dimensions:{width,height},
    initial:()=>requireVisible(["navigation","runtime","overview"]),
    async workload() {
      let verifiedRoutes=0,verifiedFilters=0;
      for (let i=0;i<4;i++) {
        await activate(...points.components);
        await requireVisible(["components","searchEmpty","rowsAll"]);
        verifiedRoutes++;
        await activate(...points.search);
        await keys("r","o","c","m");
        await requireVisible(["searchFiltered","rowsFiltered"]);
        verifiedFilters++;
        await keys("ctrl+a","BackSpace");
        await requireVisible(["searchEmpty","rowsAll"]);
        verifiedFilters++;
        await activate(...points.workspace);
        await requireVisible(["overview"]);
        verifiedRoutes++;
      }
      return {verifiedRoutes,verifiedFilters,nativeInputSource:"private-X11-XTest",
        observation:"owned-window-crop-text-not-DOM-or-frame-presentation"};
    }
  };
}
