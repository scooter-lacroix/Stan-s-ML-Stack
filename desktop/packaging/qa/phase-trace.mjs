// Injected only by the disposable WebDriver harness; never bundled with the UI.
export const startRecorder = String.raw`
const ready=arguments[0];
const t = {frames:[],events:[],listeners:[],previous:null,handle:null,start:performance.now(),finish:null,done:false};
const listen=(target,type,labelFor)=>{
  const record=event=>{
    const phase=labelFor(event);
    if(phase) t.events.push({phase,at:performance.now()});
  };
  target.addEventListener(type,record,{capture:true,passive:true});
  t.listeners.push([target,type,record]);
};
listen(document,"click",event=>{
  const link=event.target?.closest?.("[data-route]");
  return link ? "navigation-click:"+link.dataset.route : null;
});
listen(window,"hashchange",()=>location.hash === "#overview" ? "overview-reentry" : "hashchange");
listen(document,"beforeinput",event=>event.target?.id === "catalog-search" ? "beforeinput" : null);
listen(document,"input",event=>event.target?.id === "catalog-search" ? "input" : null);
function next(at) {
  if (t.previous!==null) t.frames.push({at,delta:at-t.previous});
  t.previous=at;
  if (t.finish!==null && t.frames.length>=180 && at>=t.finish+17) {
    t.done=true;
    t.onDone?.();
    return;
  }
  t.handle=requestAnimationFrame(next);
}
// Start the same trusted workload only after one actual complete interval.
t.handle=requestAnimationFrame(firstAt=>{
  t.previous=firstAt;
  t.handle=requestAnimationFrame(secondAt=>{
    next(secondAt);
    ready(true);
  });
});
window.__rustyQaTrace=t;
`;
export const finishWorkload = "window.__rustyQaTrace.finish=performance.now();";
export const takeRecorder = String.raw`
const t=window.__rustyQaTrace;
const done=arguments[0];
const complete=()=>done({frames:t.frames,events:t.events,start:t.start,finish:t.finish});
if(t.done)complete(); else t.onDone=complete;
`;
export const cleanupRecorder = String.raw`
const t=window.__rustyQaTrace;
if(t) {
  cancelAnimationFrame(t.handle);
  for(const [target,type,record] of t.listeners)target.removeEventListener(type,record,true);
  delete window.__rustyQaTrace;
}
`;

export function frameStats(frames) {
  if (!frames.length) return null;
  const sorted = frames.map(frame => frame.delta).sort((a,b) => a-b);
  const q = p => sorted[Math.ceil(p * sorted.length) - 1];
  let aboveOne60HzInterval=0, aboveTwo60HzIntervals=0, above20Ms=0, above34Ms=0;
  for (const ms of sorted) {
    if (ms > 1000/60) aboveOne60HzInterval++;
    if (ms > 2000/60) aboveTwo60HzIntervals++;
    if (ms > 20) above20Ms++;
    if (ms > 34) above34Ms++;
  }
  return {count:sorted.length, percentilesMs:{p50:q(.5),p95:q(.95),p99:q(.99),max:sorted.at(-1)},
    aboveOne60HzInterval,aboveTwo60HzIntervals,above20Ms,above34Ms};
}

export function associateTrace(t) {
  const fixed = t.frames.slice(0,180);
  const fixedStart = fixed[0].at - fixed[0].delta;
  const fixedEnd = fixed.at(-1).at;
  const activeStart = t.events[0]?.at ?? t.start;
  const activeEnd = t.finish;
  const covered = Math.max(0,Math.min(activeEnd,fixedEnd) - Math.max(activeStart,fixedStart));
  const complete = t.frames.filter(frame => frame.at>=activeStart && frame.at-frame.delta<=activeEnd);
  const phases = new Map();
  let cursor=0;
  for(const frame of complete) {
    const labels=new Set();
    const start=frame.at-frame.delta;
    while(cursor<t.events.length && t.events[cursor].at<=frame.at) {
      const event=t.events[cursor++];
      if(event.at>start) labels.add(event.phase);
    }
    if(!labels.size)labels.add("no-observed-input-or-navigation");
    for(const label of labels) {
      if(!phases.has(label))phases.set(label,[]);
      phases.get(label).push(frame);
    }
  }
  return {
    // Relative to the WebView's performance clock, not host wall time.
    activeFrameBoundariesMs:{first:fixedStart,workloadStart:activeStart,
      workloadEnd:activeEnd,last:t.frames.at(-1).at},
    observedWorkloadMs:activeEnd-activeStart, first180FrameMs:fixedEnd-fixedStart,
    first180TimeCoverage:covered/(activeEnd-activeStart),
    first180EventCoverage:t.events.length ? t.events.filter(event => event.at>=fixedStart && event.at<=fixedEnd).length/t.events.length : null,
    fullWorkload:frameStats(complete),
    perEventAdjacentIntervals:Object.fromEntries(Array.from(phases,([label,frames])=>[label,frameStats(frames)])),
    note:"Events are captured passively at entry; association means the event was in that rAF interval, not that it caused the interval or was actually painted."
  };
}

export const installSimpleInteractivePage = String.raw`
document.body.innerHTML='<nav><a href="#overview" data-route="overview">Workspace</a> <a href="#components" data-route="components">Components</a></nav><main id="view" tabindex="-1"><h1 id="page-title">Control room</h1><input id="catalog-search" aria-label="Search components" hidden></main>';
document.body.style.background='#0e0d10';
document.body.style.color='#f7f0f2';
for(const el of document.querySelectorAll("nav a"))el.style.color='#ff8580';
window.addEventListener("hashchange",()=>{
  const open=location.hash==="#components";
  document.getElementById("page-title").textContent=open?"Component library":"Control room";
  document.getElementById("catalog-search").hidden=!open;
  document.getElementById("view").focus({preventScroll:true});
});
`;
