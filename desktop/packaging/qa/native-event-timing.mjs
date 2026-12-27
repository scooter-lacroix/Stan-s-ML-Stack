// Optional same-engine diagnostic. Never loaded in the stock frame sample.
// The Event Timing API's end is a pre-paint rendering-update timestamp in
// WebKitGTK 2.54.5, not presentation or a per-phase CPU measurement.
import {open,rename,unlink} from "node:fs/promises";
import {startRecorder,finishWorkload,cleanupRecorder} from "./phase-trace.mjs";

const MAX_ROWS=20,MAX_FRAMES=4096;
const CLOCK_SLACK=1,RENDER_ROUNDING=4,CYCLE_COUNT=4;
const phases=["navigation-click:components","hashchange",
  ...Array.from({length:5},()=>["beforeinput","input"]).flat(),
  "navigation-click:overview","overview-reentry"];
const scope="Optional installed WebKit Event Timing diagnostic only; stock frame gate unchanged.";
const limitations="Event Timing timestamps are coarse; duration is rounded to 8 ms and entries below threshold can be absent. The end denotes a pre-paint rendering update, not physical presentation or exclusive layout, paint, JS or CPU work. Missing or ambiguous evidence is incomplete, not zero cost.";
const finite=value=>typeof value==="number"&&Number.isFinite(value)&&value>=0&&value<=600000;
const whole=value=>Number.isInteger(value)&&finite(value);
const fixed=(value,keys)=>value!==null&&typeof value==="object"&&!Array.isArray(value)&&
  Object.keys(value).length===keys.length&&keys.every(key=>Object.hasOwn(value,key));
const inputFields=["startTime","processingStart","processingEnd","duration"];

// Install only on the already-owned disposable product/minimal WebView and
// before arming the unchanged stock rAF/input recorder. Never read entry.target,
// interactionId, event payload, or any field/text from the DOM.
export const installEventTiming = String.raw`
if(typeof PerformanceObserver!=="function"||
    !Array.isArray(PerformanceObserver.supportedEntryTypes)||
    !PerformanceObserver.supportedEntryTypes.includes("event"))return false;
if(window.__rustyQaEventTiming)return false;
const state={rows:[],invalid:false,overflow:false,observer:null};
const record=entries=>{
  if(!window.__rustyQaTrace)return;
  if(entries.length>256){state.overflow=true;return;}
  for(const entry of entries){
    if(entry.entryType!=="event"||entry.name!=="input")continue;
    if(state.rows.length>=${MAX_ROWS}){state.overflow=true;return;}
    const row={startTime:entry.startTime,processingStart:entry.processingStart,
      processingEnd:entry.processingEnd,duration:entry.duration};
    if(!Object.values(row).every(Number.isFinite)){state.invalid=true;continue;}
    state.rows.push(row);
  }
};
try{
  state.observer=new PerformanceObserver(list=>record(list.getEntries()));
  state.flush=()=>record(state.observer.takeRecords());
  state.observer.observe({type:"event",durationThreshold:16,buffered:false});
  window.__rustyQaEventTiming=state;
  return true;
}catch{
  state.observer?.disconnect();
  return false;
}
`;

export const takeEventTiming = String.raw`
const state=window.__rustyQaEventTiming,t=window.__rustyQaTrace;
const done=arguments[0];
const complete=()=>{
  let timing=null;
  if(state){
    try{state.flush();state.observer.disconnect();}catch{state.invalid=true;}
    timing={rows:state.rows,invalid:state.invalid,overflow:state.overflow};
  }
  const c=t?.correlation;
  // No wall-clock origin, raw events, target, DOM, host commands or paths.
  done(c?{start:t.start,finish:t.finish,first:c.first,frames:c.frames,
    events:c.events,overflow:c.overflow,timing}:null);
};
if(t?.done)complete();else if(t)t.onDone=complete;else done(null);
`;

export const cleanupEventTiming = String.raw`
{const state=window.__rustyQaEventTiming;
if(state){state.observer.disconnect();delete window.__rustyQaEventTiming;}}
`;

function validFrame(frame){
  return fixed(frame,["stamp","entry"])&&finite(frame.stamp)&&finite(frame.entry)&&frame.entry>=frame.stamp-CLOCK_SLACK;
}

function validateTrace(trace){
  if(!fixed(trace,["start","finish","first","frames","events","overflow","timing"])||
     !finite(trace.start)||!finite(trace.finish)||trace.finish<=trace.start||trace.overflow!==false||
     !validFrame(trace.first)||trace.first.entry<trace.start||
     !Array.isArray(trace.frames)||trace.frames.length<180||trace.frames.length>MAX_FRAMES||
     !Array.isArray(trace.events)||trace.events.length!==CYCLE_COUNT*phases.length)
    return "recorder-shape";
  const frames=[trace.first,...trace.frames];
  for(let i=1;i<frames.length;i++){
    const f=frames[i],p=frames[i-1];
    if(!validFrame(f)||f.stamp<=p.stamp||f.entry<p.entry||p.entry>f.stamp+CLOCK_SLACK)
      return "frame-clock";
  }
  if(frames[1].entry>trace.events[0]?.capture||frames.at(-1).stamp<trace.finish+17)
    return "frame-coverage";
  let last=trace.start;
  for(const [i,e] of trace.events.entries()){
    if(!fixed(e,["phase","capture","stamp","post"])||e.phase!==phases[i%phases.length]||
       !finite(e.capture)||!finite(e.stamp)||!finite(e.post)||e.capture<last||
       e.stamp<trace.start-CLOCK_SLACK||e.stamp>e.capture+CLOCK_SLACK||
       e.post<e.capture||e.post>trace.finish)return "fixture-event-clock";
    last=e.capture;
  }
  const timing=trace.timing;
  if(!fixed(timing,["rows","invalid","overflow"])||timing.invalid!==false||timing.overflow!==false||
     !Array.isArray(timing.rows)||timing.rows.length>MAX_ROWS)return "observer-shape";
  for(const row of timing.rows){
    if(!fixed(row,inputFields)||!inputFields.every(key=>finite(row[key]))||
       !whole(row.duration)||row.duration<16||row.duration%8!==0||
       row.processingStart<row.startTime-CLOCK_SLACK||row.processingEnd<row.processingStart||
       row.startTime<trace.start-CLOCK_SLACK||row.processingEnd>trace.finish+CLOCK_SLACK)
      return "observer-clock";
  }
  return null;
}

function matchInput(row,event){
  return Math.abs(row.startTime-event.stamp)<=CLOCK_SLACK&&
    row.processingStart<=event.capture+CLOCK_SLACK&&
    row.processingEnd>=event.post-CLOCK_SLACK;
}

function framePair(frames,event){
  // Avoid quantized boundary ties instead of assigning a phase by guess.
  const index=frames.findIndex(f=>f.stamp>event.capture);
  if(index<1||index+1>=frames.length)return null;
  const previous=frames[index-1],first=frames[index],next=frames[index+1];
  if(event.capture-previous.stamp<=CLOCK_SLACK||event.capture-previous.entry<=CLOCK_SLACK||
     first.stamp-event.post<=CLOCK_SLACK)
    return null;
  return {previous,first,next};
}

function clearCycle(cycle,event,ownedEntries,frames){
  const pair=framePair(frames,event);
  if(!pair)return {cycle,status:"incomplete",reason:"frame-boundary-ambiguous"};
  const {first,next}=pair;
  const cadence={nextRafIntervalMs:next.stamp-first.stamp,
    captureToFirstRafMs:first.stamp-event.capture,dispatchEnvelopeMs:event.post-event.capture};
  const refusal=reason=>({cycle,status:"incomplete",reason,...cadence});
  const row=ownedEntries.get(event);
  if(!row)return refusal("no-qualified-event-entry");
  if(row.processingEnd>=first.stamp-CLOCK_SLACK)
    return refusal("processing-frame-ambiguous");
  // The exact engine rounds duration, using the same reduced-resolution
  // startTime in both its computation and the emitted entry. Conservatively
  // add clock slack to its nearest-8-ms endpoint; another clock slack is
  // applied when subtracting the rAF stamp/entry.
  const end=row.startTime+row.duration,margin=RENDER_ROUNDING+CLOCK_SLACK;
  const low=end-margin,high=end+margin;
  // The entire conservative endpoint window must be strictly between this
  // rAF entry and the next rAF stamp. A boundary overlap could belong to a
  // different update; do not prove a short phase by clipping uncertainty.
  if(low<=first.entry+CLOCK_SLACK||high>=next.stamp-CLOCK_SLACK)
    return refusal("render-update-ambiguous");
  const afterRaf=[Math.max(0,low-first.entry-CLOCK_SLACK),Math.max(0,high-first.entry+CLOCK_SLACK)];
  const beforeNext=[Math.max(0,next.stamp-high-CLOCK_SLACK),next.stamp-low+CLOCK_SLACK];
  return {cycle,status:"observed",...cadence,durationRoundedMs:row.duration,
    processingSpanMs:row.processingEnd-row.processingStart,processingEndToFirstRafMs:first.stamp-row.processingEnd,
    prepaintFinalizationAfterRafEntryMs:afterRaf,prepaintFinalizationToNextRafMs:beforeNext};
}

export function summarizeEventTiming(trace){
  const reason=validateTrace(trace);
  if(reason)return {status:"incomplete",reason,cycles:[]};
  const frames=[trace.first,...trace.frames],inputs=trace.events.filter(e=>e.phase==="input");
  // Every observed entry, including non-clear inputs, must have exactly one
  // fixture owner, and no two entries may claim the same input. An ambiguous
  // observation invalidates the surface, not merely the selected clear cycle.
  const ownedEntries=new Map();
  for(const row of trace.timing.rows){
    const matches=inputs.filter(event=>matchInput(row,event));
    if(!matches.length)return {status:"incomplete",reason:"observer-entry-outside-fixture",cycles:[]};
    if(matches.length!==1||ownedEntries.has(matches[0]))
      return {status:"incomplete",reason:"event-entry-ambiguous",cycles:[]};
    ownedEntries.set(matches[0],row);
  }
  const cycles=Array.from({length:CYCLE_COUNT},(_,i)=>clearCycle(i+1,
    trace.events[i*phases.length+11],ownedEntries,frames));
  return {status:cycles.every(c=>c.status==="observed")?"observed":"incomplete",cycles,
    observedInputEvents:inputs.length,qualifiedClearCycles:cycles.filter(c=>c.status==="observed").length};
}

// The job prewrites an incomplete receipt. Never truncate that sentinel:
// stage only our own fresh adjacent file, close it, then replace atomically.
// An interrupted write leaves the sentinel and no staging file is uploaded.
export async function publishEventTimingReceipt(output,report,ops={open,rename,unlink}){
  const pending=output+".pending";
  let handle,committed=false;
  try{
    handle=await ops.open(pending,"wx",0o600);
    try{await handle.writeFile(JSON.stringify(report,null,2)+"\n","utf8");}
    finally{await handle.close();}
    await ops.rename(pending,output);
    committed=true;
  }finally{
    if(handle&&!committed)await ops.unlink(pending).catch(error=>{
      if(error.code!=="ENOENT")throw error;
    });
  }
}

const sameViewport=(a,b)=>a&&b&&a.width===b.width&&a.height===b.height;
const viewport=value=>fixed(value,["width","height"])&&whole(value.width)&&whole(value.height)&&
  Math.abs(value.width-1600)<=8&&Math.abs(value.height-960)<=48;

export async function runNativeEventTimingDiagnostic({open,close,prepare,execute,executeAsync,workload}){
  const surfaces={};
  let expectedViewport=null;
  for(const surface of ["product","control"]){
    let started=false;
    try{
      const session=await open();
      const bounds=await prepare(surface,session);
      if(!viewport(bounds)||expectedViewport&&!sameViewport(expectedViewport,bounds)){
        surfaces[surface]={status:"incomplete",reason:"viewport-mismatch",cycles:[]};
      }else{
        expectedViewport=bounds;
        if(await execute(installEventTiming)!==true){
          surfaces[surface]={status:"incomplete",reason:"event-timing-unavailable",cycles:[]};
        }else{
          started=true;
          if(await executeAsync(startRecorder,[true])!==true)throw Error("recorder");
          await workload();
          await execute(finishWorkload);
          surfaces[surface]={...summarizeEventTiming(await executeAsync(takeEventTiming,[])),viewport:bounds};
        }
      }
    }catch{
      surfaces[surface]={status:"incomplete",reason:"diagnostic-failed",cycles:[]};
    }finally{
      try{
        if(started)await execute(cleanupEventTiming+cleanupRecorder);
      }catch{
        surfaces[surface]={status:"incomplete",reason:"recorder-cleanup-unconfirmed",cycles:[]};
      }
      try{await close();}
      catch{surfaces[surface]={status:"incomplete",reason:"session-close-unconfirmed",cycles:[]};}
    }
    // Stop on unsupported capability or session failure; do not change a
    // setting, retry a failed guard, or launch another unnecessary sample.
    if(!surfaces[surface].viewport)break;
  }
  const complete=surfaces.product?.status==="observed"&&surfaces.control?.status==="observed";
  const pattern=complete&&surfaces.product.cycles.filter(c=>c.nextRafIntervalMs>17).length>=3&&
    surfaces.control.cycles.filter(c=>c.nextRafIntervalMs<=17).length>=3;
  return {schema:1,scope,limitations,status:complete&&pattern?"observed":"incomplete",
    cadencePatternReproduced:complete?pattern:null,surfaces};
}
