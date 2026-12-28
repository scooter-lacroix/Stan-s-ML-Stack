import assert from "node:assert/strict";
import test from "node:test";
import vm from "node:vm";
import {pacedRouteWork,parseHost,parseTrace,compareSamples,classify,order,startRouteRecorder} from "./native-route-ablation.mjs";

const phases=["components","type","clear","overview"];
function host(mode) {
  return Array.from({length:4},(_,i)=>[0,85,165,190].map((at,j)=>({
    kind:phases[j],source:mode==="route-only"&&[1,2].includes(j)?"empty":"native",at:at+i*300
  }))).flat();
}
function trace(mode,slow=[]) {
  const events=Array.from({length:4},(_,i)=>{
    const t=100+i*300;
    return [{kind:"click-components",at:t},{kind:"arrive-components",at:t+4},
      ...(mode==="full"?[{kind:"search-focus",at:t+85},...[0,1,2,3].map(k=>({kind:"input-"+k,at:t+86+k})),{kind:"input-4",at:t+165}]:[]),
      {kind:"click-overview",at:t+190},{kind:"arrive-overview",at:t+194}];
  }).flat();
  const delays=events.filter(e=>slow.includes(e.kind)).map(e=>e.at);
  const frames=[];let at=0;
  while(at<events.at(-1).at+100){
    const delta=delays.some(t=>t>at&&t<=at+16)?25:16;
    at+=delta;frames.push({at,delta});
  }
  return {mode,events,frames,bad:false,end:true,finish:events.at(-1).at+20};
}
function sample(mode,slow=[]) {
  const parsed=parseTrace(trace(mode,slow),mode),h=parseHost(host(mode),mode);
  assert.ok(parsed&&h,"valid matched raw sample");
  return {status:"observed",mode,viewport:{width:1600,height:960,dpr:1},host:h,trace:parsed};
}
function groups({routeSlow=[],fullSlow=[]}={}) {
  return order.map(g=>({surface:g.surface,order:g.arms,status:"observed",samples:g.arms.map(mode=>sample(mode,
    g.surface==="product"?(mode==="full"?fullSlow:routeSlow):[]))}));
}
test("fixed native inputs only; no type, focus, clear or extra route event in omitted slots",async()=>{
  for(const mode of ["full","route-only"]){
    let ns=0n;const calls=[];
    const rows=await pacedRouteWork({mode,clock:()=>ns,pause:ms=>{ns+=BigInt(ms)*1000000n;},
      native:{act:kind=>{calls.push(kind);return kind==="type"?[{kind:"focus",ns},{kind:"type",ns:ns+=1000000n}]:[{kind,ns}];}}});
    const parsed=parseHost(rows,mode);
    assert.ok(parsed);
    const expected=mode==="full"?phases:["components","overview"];
    assert.deepEqual(calls,Array.from({length:4},()=>expected).flat());
    assert.deepEqual(parsed.cadence.typeToClear,[80,80,80,80]);
    assert.deepEqual(parsed.cadence.clearToOverview,[25,25,25,25]);
    assert.deepEqual(parsed.cadence.nextComponents,[110,110,110]);
    assert.deepEqual(parsed.cadence.componentsToType,Array(4).fill(mode==="full"?86:85));
  }
});
test("host schedule refuses omitted-action fraud, compressed slots, malformed and excessive receipts",()=>{
  for(const change of [
    r=>r[1].source="native",
    r=>r[1].at=20,
    r=>r[4].at=191,
    r=>r[3].kind="clear",
    r=>r[1].at=Infinity,
    r=>r.pop(),
    r=>r[15].at=10000,
  ]){const r=host("route-only");change(r);assert.equal(parseHost(r,"route-only"),null);}
});
test("trusted arrival windows contain exact interval and next two callbacks; separate full clear; no idle pooling",()=>{
  const raw=trace("full",["input-4"]),result=parseTrace(raw,"full");
  assert.ok(result);
  assert.deepEqual(Object.keys(result.windows),["arrive-components","arrive-overview","input-4"]);
  for(const kind of Object.keys(result.windows)){
    const windows=result.windows[kind];
    assert.equal(windows.arrivals.length,4);
    for(const occurrence of windows.arrivals){
      assert.equal(occurrence.intervals.length,3);
      const [a,b,c]=occurrence.intervals;
      assert.ok(a.fromArrivalMs<0&&a.toArrivalMs>=0);
      assert.equal(a.toArrivalMs,b.fromArrivalMs);
      assert.equal(b.toArrivalMs,c.fromArrivalMs);
    }
    assert.ok(windows.uniqueIntervals.count<=12);
  }
  assert.equal(result.windows["input-4"].slowArrivals,4);
  assert.ok(result.windows["input-4"].uniqueIntervals.count<raw.frames.length);
  const route=parseTrace(trace("route-only"),"route-only");
  assert.deepEqual(Object.keys(route.windows),["arrive-components","arrive-overview"]);
});
test("cannot qualify untrusted, extra, reordered, cropped, discontinuous or malformed event observations",()=>{
  for(const change of [
    r=>r.bad=true,r=>r.end=false,r=>r.mode="route-only",r=>r.events.pop(),
    r=>r.events.splice(1,0,{kind:"input-0",at:r.events[0].at}),
    r=>r.events[1].at=r.events[0].at-1,r=>r.frames.splice(3,1),
    r=>r.frames=r.frames.filter(f=>f.at<r.events.at(-1).at+17),
    r=>r.frames[0].delta=0,r=>r.finish=null
  ]){const r=trace("full");change(r);assert.equal(parseTrace(r,"full"),null);}
});
test("route-only repeat in both reverse groups chooses reattachment; full-only overlap stays distinct",()=>{
  const route=classify(groups({routeSlow:["arrive-components"],fullSlow:["arrive-components"]}));
  assert.equal(route.status,"route-reattachment-next");
  assert.ok(route.routeRepeated.includes("arrive-components"));
  assert.equal(route.comparisons.length,8);
  const burst=classify(groups({fullSlow:["input-4"]}));
  assert.equal(burst.status,"full-only-burst-or-overlap-next");
  assert.ok(burst.fullRepeated.includes("input-4"));
  assert.equal(classify(groups()).status,"inconclusive");
  const oneOrder=groups();
  oneOrder[0].samples[1]=sample("route-only",["arrive-components"]);
  assert.equal(classify(oneOrder).status,"inconclusive");
});
test("every matched host and browser phase matters; no attribution after cadence miss",()=>{
  const g=groups({routeSlow:["arrive-components"]});
  // One phase in one cycle outside both the 8ms absolute allowance and
  // the 20ms/0.8..1.25 conjunctive bound invalidates the whole attribution.
  g[0].samples[1].host.cadence.componentsToType[2]+=21;
  assert.equal(classify(g).status,"inconclusive-cadence");
  const b=groups({fullSlow:["input-4"]});
  b[2].samples[0].trace.cadence.typeToClear[1]+=21;
  assert.equal(classify(b).status,"inconclusive-cadence");
  const a=sample("route-only"),other=sample("full");
  other.host.cadence.clearToOverview[2]+=8;
  assert.equal(compareSamples(a,other).matched,true);
  other.host.cadence.clearToOverview[2]+=1; // 9 ms and ratio 1.36
  assert.equal(compareSamples(a,other).matched,false);
  const missing=groups();missing[0].samples.pop();assert.equal(classify(missing).status,"incomplete");
});
test("actual recorder logic arms on the first full interval and refuses an untrusted click",()=>{
  const callbacks=[],ready=[],listeners=new Map();
  const window={addEventListener(type,listener){listeners.set(type,listener);}};
  const timers=new Map();let timer=0,time=0;
  const context=vm.createContext({window,document:{hasFocus:()=>true},
    location:{hash:"#overview"},AbortController,
    performance:{now:()=>time},
    requestAnimationFrame(fn){callbacks.push(fn);return callbacks.length;},
    cancelAnimationFrame(){},
    setTimeout(fn){timers.set(++timer,fn);return timer;},
    clearTimeout(id){timers.delete(id);}});
  vm.runInContext("("+startRouteRecorder.toString()+")",context)("route-only",v=>ready.push(v));
  callbacks.shift()(16);assert.equal(ready.length,0);
  callbacks.shift()(32);assert.deepEqual(ready,[true]);
  assert.equal(window.__rustyQaRouteTrace.frames.length,1);
  time=34;listeners.get("click")({isTrusted:false,button:0,target:{closest:()=>({dataset:{route:"components"}})}});
  assert.equal(window.__rustyQaRouteTrace.bad,true);
  assert.equal(window.__rustyQaRouteTrace.events.length,0);
  window.__rustyQaRouteTrace.end();
  assert.equal(timers.size,0);
});
