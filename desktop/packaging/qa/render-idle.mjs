import {setTimeout as sleep} from "node:timers/promises";
import {idleSample} from "./process-tree.mjs";

const inspect = String.raw`
return {
  visibility:document.visibilityState,
  animations:document.getAnimations().map(a => ({state:a.playState,transition:a.transitionProperty,animation:a.animationName})),
  canvasCount:document.querySelectorAll("canvas").length,
  videoCount:document.querySelectorAll("video").length,
  chrome:(() => {
    const el=document.querySelector(".chrome");
    if (!el) return null;
    const css=getComputedStyle(el);
    return {position:css.position,filter:css.backdropFilter||css.webkitBackdropFilter||"unsupported"};
  })(),
  paintEntries:performance.getEntriesByType("paint").map(p => ({name:p.name,atMs:p.startTime}))
};
`;

export async function measureIdle(pid,execute) {
  await sleep(1250); // leave startup, size, focus, hover and navigation work outside the sample
  const before = await execute(inspect);
  await execute(String.raw`
    const apiNames=["requestAnimationFrame","setTimeout","setInterval"];
    const originals={};
    const calls={};
    for (const name of apiNames) {
      originals[name]=window[name];
      calls[name]=0;
      window[name]=function(...args) { ++calls[name]; return originals[name].apply(this,args); };
    }
    window.__rustyQaIdle={originals,calls};
  `);
  let metric;
  let activity;
  try {
    // No driver, native input, snapshots or timers injected by the harness in this interval.
    metric = await idleSample(pid,5000);
  } finally {
    activity = await execute(String.raw`
      const {originals,calls}=window.__rustyQaIdle;
      for (const name of Object.keys(originals)) window[name]=originals[name];
      delete window.__rustyQaIdle;
      return calls;
    `);
  }
  return {...metric,contentsBefore:before,contentsAfter:await execute(inspect),scheduledDomCallbacks:activity};
}

export function summarizeIdle(sample) {
  return {elapsedMs:sample.elapsedMs,cpuPercentOfOneCore:sample.cpuPercentOfOneCore,
    rssKiB:sample.after.totalRssKiB,pssKiB:sample.after.totalPssKiB,
    processes:sample.processCpuPercentOfOneCore,domCallbacks:sample.scheduledDomCallbacks,
    visibleAnimations:sample.contentsAfter.animations.length,chrome:sample.contentsAfter.chrome};
}
