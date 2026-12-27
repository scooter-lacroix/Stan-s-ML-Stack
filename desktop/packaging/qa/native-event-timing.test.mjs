import assert from "node:assert/strict";
import test from "node:test";
import {open,rename,unlink,mkdtemp,readFile,writeFile,rm,readdir} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {installEventTiming,takeEventTiming,cleanupEventTiming,summarizeEventTiming,runNativeEventTimingDiagnostic,
  publishEventTimingReceipt} from "./native-event-timing.mjs";
import {startRecorder,finishWorkload,cleanupRecorder} from "./phase-trace.mjs";

function fixture(product=true){
  const first={stamp:84,entry:84},frames=[{stamp:100,entry:100}],events=[],rows=[];
  const frame=stamp=>frames.push({stamp,entry:stamp});
  function event(phase,capture){events.push({phase,capture,stamp:capture,post:capture});}
  for(let i=0;i<4;i++){
    const base=100+i*200;
    for(const offset of [16,32,48,64,80,...(product?[120,136,152,168,184,200]:[96,112,128,144,160,176,192,200])])
      frame(base+offset);
    event("navigation-click:components",base+5);event("hashchange",base+6);
    for(let j=0;j<4;j++){
      event("beforeinput",base+20+j*2);event("input",base+21+j*2);
    }
    const clearOffset=product?66:72;
    event("beforeinput",base+clearOffset-1);event("input",base+clearOffset);
    event("navigation-click:overview",base+(product?110:90));event("overview-reentry",base+(product?111:91));
    rows.push({startTime:base+clearOffset,processingStart:base+clearOffset,processingEnd:base+clearOffset+1,duration:product?40:16});
  }
  const finish=899;
  while(frames.length<180)frame(frames.at(-1).stamp+16);
  return {start:79,finish,first,frames,events,overflow:false,timing:{rows,overflow:false,invalid:false}};
}

test("bounded clear phase math accounts for 8ms rounding, coarse clocks and subsequent rAF",()=>{
  const prod=summarizeEventTiming(fixture()),ctrl=summarizeEventTiming(fixture(false));
  assert.equal(prod.status,"observed");assert.equal(ctrl.status,"observed");
  assert.equal(prod.observedInputEvents,20);assert.equal(prod.qualifiedClearCycles,4);
  for(const [i,c] of prod.cycles.entries()){
    assert.deepEqual(c,{cycle:i+1,status:"observed",nextRafIntervalMs:40,captureToFirstRafMs:14,
      dispatchEnvelopeMs:0,durationRoundedMs:40,processingSpanMs:1,processingEndToFirstRafMs:13,
      prepaintFinalizationAfterRafEntryMs:[20,32],prepaintFinalizationToNextRafMs:[8,20]});
  }
  for(const c of ctrl.cycles){
    assert.equal(c.nextRafIntervalMs,16);
    assert.deepEqual(c.prepaintFinalizationAfterRafEntryMs,[2,14]);
    assert.deepEqual(c.prepaintFinalizationToNextRafMs,[2,14]);
  }
  assert.doesNotMatch(JSON.stringify(prod),/startTime|target|interactionId|user|text|outerHTML|\/tmp\//);
});

test("missing threshold entries, duplicate matches, ambiguous updates or boundary ties never become zero-cost readings",()=>{
  const missing=fixture();missing.timing.rows.splice(1,1);
  const incomplete=summarizeEventTiming(missing);
  assert.equal(incomplete.status,"incomplete");assert.equal(incomplete.qualifiedClearCycles,3);
  assert.deepEqual(incomplete.cycles[1],{cycle:2,status:"incomplete",reason:"no-qualified-event-entry",
    nextRafIntervalMs:40,captureToFirstRafMs:14,dispatchEnvelopeMs:0});
  const none=fixture();none.timing.rows=[];
  assert.equal(summarizeEventTiming(none).qualifiedClearCycles,0);
  assert.ok(summarizeEventTiming(none).cycles.every(c=>c.reason==="no-qualified-event-entry"));
  const duplicate=fixture();duplicate.timing.rows.push({...duplicate.timing.rows[0]});
  assert.deepEqual(summarizeEventTiming(duplicate),{status:"incomplete",reason:"event-entry-ambiguous",cycles:[]});
  const ambiguous=fixture();
  ambiguous.events[8]={phase:"beforeinput",capture:164,stamp:164,post:164};
  ambiguous.events[9]={phase:"input",capture:165,stamp:165,post:165};
  assert.deepEqual(summarizeEventTiming(ambiguous),{status:"incomplete",reason:"event-entry-ambiguous",cycles:[]});
  const tooEarly=fixture();tooEarly.timing.rows[0].duration=16;
  assert.equal(summarizeEventTiming(tooEarly).cycles[0].reason,"render-update-ambiguous");
  const next=fixture();next.timing.rows[0].duration=56;
  assert.equal(summarizeEventTiming(next).cycles[0].reason,"render-update-ambiguous");
  const first=fixture();first.timing.rows[0].processingEnd=180;
  assert.equal(summarizeEventTiming(first).cycles[0].reason,"processing-frame-ambiguous");
  const tie=fixture();tie.events[10]={phase:"beforeinput",stamp:179,capture:179,post:179};
  tie.events[11]={phase:"input",stamp:179,capture:179,post:179};
  tie.timing.rows[0]={startTime:179,processingStart:179,processingEnd:179,duration:24};
  assert.equal(summarizeEventTiming(tie).cycles[0].reason,"frame-boundary-ambiguous");
});

test("previous rAF callback entry must precede clear capture outside coarse-clock slack",()=>{
  for(const entry of [165,165.5,166,170]){
    const raw=fixture();raw.frames.find(f=>f.stamp===164).entry=entry;
    const result=summarizeEventTiming(raw);
    assert.equal(result.status,"incomplete");
    assert.deepEqual(result.cycles[0],{cycle:1,status:"incomplete",reason:"frame-boundary-ambiguous"});
    assert.equal(result.qualifiedClearCycles,3);
  }
  for(const entry of [164,164.5]){
    const raw=fixture();raw.frames.find(f=>f.stamp===164).entry=entry;
    assert.equal(summarizeEventTiming(raw).status,"observed");
  }
});

test("all observed entries require one-to-one fixture ownership, even nonclear inputs",()=>{
  const ambiguous=fixture();
  ambiguous.timing.rows.push({startTime:122,processingStart:121,processingEnd:124,duration:16});
  assert.deepEqual(summarizeEventTiming(ambiguous),{status:"incomplete",reason:"event-entry-ambiguous",cycles:[]});
  const good={startTime:121,processingStart:121,processingEnd:122,duration:16};
  const duplicate=fixture();duplicate.timing.rows.push(good,{...good});
  assert.deepEqual(summarizeEventTiming(duplicate),{status:"incomplete",reason:"event-entry-ambiguous",cycles:[]});
  const distinct=fixture();distinct.timing.rows.push(good,{...good,startTime:123,processingStart:123,processingEnd:124});
  assert.equal(summarizeEventTiming(distinct).status,"observed");
  assert.equal(summarizeEventTiming(distinct).qualifiedClearCycles,4);
  // Delivery order is not evidence of ownership; only the scalar match is.
  distinct.timing.rows.reverse();
  assert.deepEqual(summarizeEventTiming(distinct),summarizeEventTiming(fixture()));
});

test("fixture provenance, bounded scalar data and monotonic clocks refuse malformed observations",()=>{
  const controls=[
    [x=>x.overflow=true,"recorder-shape"],[x=>x.frames.pop(),"recorder-shape"],
    [x=>x.frames[2].stamp=x.frames[1].stamp,"frame-clock"],
    [x=>x.events[0].phase="different","fixture-event-clock"],
    [x=>x.events[11].post=null,"fixture-event-clock"],
    [x=>x.timing.overflow=true,"observer-shape"],[x=>x.timing.invalid=true,"observer-shape"],
    [x=>x.timing.rows[0].duration=15,"observer-clock"],
    [x=>x.timing.rows[0].duration=17,"observer-clock"],
    [x=>x.timing.rows[0].processingEnd=-1,"observer-clock"],
    [x=>x.timing.rows[0].target="private","observer-clock"],
    [x=>{x.timing.rows[0]={startTime:140,processingStart:140,processingEnd:140,duration:16}},"observer-entry-outside-fixture"],
    [x=>x.timing.rows=Array.from({length:21},()=>x.timing.rows[0]),"observer-shape"],
  ];
  for(const [edit,reason] of controls){const raw=fixture();edit(raw);assert.deepEqual(summarizeEventTiming(raw),{status:"incomplete",reason,cycles:[]});}
});

function browserStatement(source,window,Observer){
  return new Function("window","PerformanceObserver",source)(window,Observer);
}

test("disposable Event Timing script feature-detects, only reads scalar input entries, flushes and disconnects",()=>{
  let observer;
  class MockObserver{
    static supportedEntryTypes=["event"];
    constructor(callback){this.callback=callback;this.disconnected=0;observer=this;}
    observe(options){assert.deepEqual(options,{type:"event",durationThreshold:16,buffered:false});}
    takeRecords(){return this.pending??[];}
    disconnect(){this.disconnected++;}
  }
  const window={};
  assert.equal(browserStatement(installEventTiming,window,undefined),false);
  assert.equal(browserStatement(installEventTiming,window,class {static supportedEntryTypes=["mark"]}),false);
  assert.equal(browserStatement(installEventTiming,window,MockObserver),true);
  const entry={entryType:"event",name:"input",startTime:166,processingStart:166,processingEnd:167,duration:40,
    get target(){throw Error("must not read target");},get interactionId(){throw Error("must not read interaction");}};
  // Ignore events outside the armed stock RAF/input recorder, or other event names.
  observer.callback({getEntries:()=>[entry]});assert.equal(window.__rustyQaEventTiming.rows.length,0);
  const raw=fixture();
  window.__rustyQaTrace={start:raw.start,finish:raw.finish,done:true,correlation:{
    first:raw.first,frames:raw.frames,events:raw.events,overflow:false,origin:999999}};
  observer.callback({getEntries:()=>[{entryType:"event",name:"click"},entry]});
  observer.pending=[entry];
  let result;
  new Function("window","return function(){"+takeEventTiming+"};")(window)(value=>result=value);
  assert.deepEqual(result.timing.rows,[{startTime:166,processingStart:166,processingEnd:167,duration:40},
    {startTime:166,processingStart:166,processingEnd:167,duration:40}]);
  assert.equal(observer.disconnected,1);
  assert.equal(Object.hasOwn(result,"origin"),false);
  assert.equal(Object.hasOwn(result.timing.rows[0],"target"),false);
  browserStatement(cleanupEventTiming,window,MockObserver);assert.equal(observer.disconnected,2);
  assert.equal(Object.hasOwn(window,"__rustyQaEventTiming"),false);
  for(const script of [installEventTiming,takeEventTiming,cleanupEventTiming+cleanupRecorder,startRecorder])new Function(script);
});

function adapter({unsupported=false,mismatch=false,failed=false,cleanupFailed=false}={}){
  const calls=[];let surface;
  return {calls,open:async()=>{calls.push("open");return {};},close:async()=>{calls.push("close");},
    prepare:async(value)=>{surface=value;calls.push(value);return {width:mismatch&&surface==="control"?1599:1600,height:960};},
    execute:async script=>{
      if(script===installEventTiming){calls.push("detect");return !unsupported;}
      if(script===finishWorkload){calls.push("finish");return;}
      assert.equal(script,cleanupEventTiming+cleanupRecorder);calls.push("cleanup");if(cleanupFailed)throw Error("private cleanup");
    },
    executeAsync:async(script,args)=>{
      if(script===startRecorder){assert.deepEqual(args,[true]);calls.push("start-stock");return true;}
      assert.equal(script,takeEventTiming);assert.deepEqual(args,[]);calls.push("take");return fixture(surface==="product");
    },
    workload:async()=>{calls.push("stock-workload");if(failed)throw Error("private workload");}};
}

test("one isolated pair retains the exact stock recorder/workload but does not affect the gate",async()=>{
  const a=adapter();const report=await runNativeEventTimingDiagnostic(a);
  assert.equal(report.status,"observed");assert.equal(report.cadencePatternReproduced,true);
  assert.deepEqual(a.calls,["open","product","detect","start-stock","stock-workload","finish","take","cleanup","close",
    "open","control","detect","start-stock","stock-workload","finish","take","cleanup","close"]);
  assert.ok(report.limitations.includes("not physical presentation"));
  assert.equal(report.surfaces.product.viewport.width,1600);
});

test("unsupported API, viewport mismatch, failures and cleanup refusal are bounded incomplete, never retried",async()=>{
  for(const [options,expected,reason] of [
    [{unsupported:true},["open","product","detect","close"],"event-timing-unavailable"],
    [{failed:true},["open","product","detect","start-stock","stock-workload","cleanup","close"],"diagnostic-failed"],
    [{cleanupFailed:true},["open","product","detect","start-stock","stock-workload","finish","take","cleanup","close"],"recorder-cleanup-unconfirmed"],
  ]){
    const a=adapter(options),report=await runNativeEventTimingDiagnostic(a);
    assert.equal(report.status,"incomplete");assert.equal(report.cadencePatternReproduced,null);
    assert.deepEqual(a.calls,expected);assert.equal(report.surfaces.product.reason,reason);
    assert.doesNotMatch(JSON.stringify(report),/private cleanup|private workload/);
  }
  const a=adapter({mismatch:true}),report=await runNativeEventTimingDiagnostic(a);
  assert.equal(report.status,"incomplete");assert.equal(report.surfaces.control.reason,"viewport-mismatch");
  assert.equal(a.calls.filter(k=>k==="stock-workload").length,1);
});

test("receipt publication preserves the incomplete sentinel on partial write, failed rename or occupied staging",async()=>{
  const owned=await mkdtemp(path.join(os.tmpdir(),"rusty-event-timing-receipt-"));
  const output=path.join(owned,"native-event-timing.json"),pending=output+".pending";
  const sentinel='{"schema":1,"status":"incomplete","reason":"diagnostic-not-completed"}\n';
  const report={schema:1,status:"observed"};
  try{
    await writeFile(output,sentinel);
    // A real partial file followed by a synthetic write error models the
    // interruption without modifying host permissions or using a live app.
    const partialWrite={open:async(...args)=>{
      const handle=await open(...args);
      return {writeFile:async()=>{await handle.writeFile("partial");throw Error("synthetic write failure");},
        close:()=>handle.close()};
    },rename:async()=>assert.fail("partial receipt must not be renamed"),unlink};
    await assert.rejects(publishEventTimingReceipt(output,report,partialWrite),/synthetic write failure/);
    assert.equal(await readFile(output,"utf8"),sentinel);
    assert.deepEqual(await readdir(owned),[path.basename(output)]);
    await assert.rejects(publishEventTimingReceipt(output,report,{open,unlink,
      rename:async()=>{assert.equal(await readFile(pending,"utf8"),JSON.stringify(report,null,2)+"\n");
        throw Error("synthetic rename failure");}}),/synthetic rename failure/);
    assert.equal(await readFile(output,"utf8"),sentinel);
    assert.deepEqual(await readdir(owned),[path.basename(output)]);
    await writeFile(pending,"not owned by this attempt");
    await assert.rejects(publishEventTimingReceipt(output,report),{code:"EEXIST"});
    assert.equal(await readFile(pending,"utf8"),"not owned by this attempt");
    assert.equal(await readFile(output,"utf8"),sentinel);
    await unlink(pending);
    await publishEventTimingReceipt(output,report);
    assert.equal(await readFile(output,"utf8"),JSON.stringify(report,null,2)+"\n");
    assert.deepEqual(await readdir(owned),[path.basename(output)]);
  }finally{await rm(owned,{recursive:true,force:true});}
});
