// Private X11 diagnostic only; never used to score the product frame gate.
import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {setTimeout as sleep} from "node:timers/promises";

const width=1600,height=960;
const crops=Object.freeze({
  rail:"175x100+20+132",
  runtime:"120x50+1452+0",
  overview:"485x151+274+151",
  components:"740x85+242+109",
  search:"450x51+248+271",
  cards:"1100x74+248+388"
});
const rocmCards=text=>/\brocm\b/.test(text)&&/\brocm smi\b/.test(text);
const headline={
  rail:text=>/\boverview\b/.test(text)&&/\bcomponents\b/.test(text),
  runtime:text=>/\bcli detected\b/.test(text),
  overview:text=>/\byour ml workstation\b/.test(text),
  components:text=>/\bexplore components\b/.test(text),
  searchEmpty:text=>/\bfor example,? pytorch\b/.test(text),
  searchFiltered:text=>/\brocm\b/.test(text)&&!text.includes("pytorch"),
  cardsAll:text=>rocmCards(text)&&/\bpytorch\b/.test(text)&&/\btriton\b/.test(text),
  cardsFiltered:text=>rocmCards(text)&&!/\b(?:pytorch|triton)\b/.test(text)
};
const sources={searchEmpty:"search",searchFiltered:"search",cardsAll:"cards",cardsFiltered:"cards"};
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
      "-limit","disk","0","-window",win,"-crop",crops[kind],"+repage","-resize","180%",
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

function parseGeometry(win) {
  return Object.fromEntries(x("getwindowgeometry","--shell",win).split("\n").map(line=>line.split("=",2)));
}

export async function openOwnedWindow(pid, appMatches) {
  assert.match(process.env.DISPLAY??"",/^:\d+(?:\.0)?$/);
  const win=x("search","--all","--onlyvisible","--pid",String(pid),"--name","^Rusty Stack$");
  assert.match(win,/^\d+$/);
  const verify=async (inBounds=true)=>{
    assert.ok(await appMatches(pid));
    assert.equal(x("getwindowpid",win),String(pid));
    const rect=parseGeometry(win);
    assert.equal(rect.WINDOW,win);
    if (inBounds) {
      assert.equal(Number(rect.WIDTH),width);
      assert.equal(Number(rect.HEIGHT),height);
      assert.ok(Number(rect.X)>=0&&Number(rect.X)+width<=1920&&Number(rect.Y)>=0&&Number(rect.Y)+height<=1080);
    }
  };
  await verify(false);
  x("windowmove",win,"16","16");
  x("windowsize",win,String(width),String(height));
  x("windowfocus","--sync",win);
  await verify();
  assert.equal(x("getwindowfocus"),win);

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
    assert.equal(x("getwindowfocus"),win);
    x("mousemove","--window",win,String(column),String(row),"click","1");
  }
  async function keys(...names) {
    await verify();
    assert.equal(x("getwindowfocus"),win);
    x("key","--clearmodifiers",...names);
  }

  return {
    dimensions:{width,height},
    initial:()=>requireVisible(["rail","runtime","overview"]),
    async workload() {
      let verifiedRoutes=0,verifiedFilters=0;
      for (let i=0;i<4;i++) {
        await activate(95,202);
        await requireVisible(["components","searchEmpty","cardsAll"]);
        verifiedRoutes++;
        await activate(359,295);
        await keys("r","o","c","m");
        await requireVisible(["searchFiltered","cardsFiltered"]);
        verifiedFilters++;
        await keys("ctrl+a","BackSpace");
        await requireVisible(["searchEmpty","cardsAll"]);
        verifiedFilters++;
        await activate(92,159);
        await requireVisible(["overview"]);
        verifiedRoutes++;
      }
      return {verifiedRoutes,verifiedFilters,nativeInputSource:"private-X11-XTest",
        observation:"owned-window-crop-text-not-DOM-or-frame-presentation"};
    }
  };
}
