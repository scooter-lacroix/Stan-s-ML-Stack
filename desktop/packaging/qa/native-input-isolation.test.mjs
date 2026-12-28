import test from "node:test";
import assert from "node:assert/strict";
import {verifyWitness,compareArms,nativeOnlyWorkload,runNativeInputIsolation,verifyHostOnsets,compareCadence,makePacer} from "./native-input-isolation.mjs";
import {startRecorder,finishWorkload,takeRecorder,cleanupRecorder} from "./phase-trace.mjs";
const cycle=["click-components","arrive-components","search-focus","input-0","input-1","input-2","input-3","input-4","click-overview","arrive-overview"];
function witness(mode,cycles=4,spacing=20){
  return {mode,bad:false,end:true,events:Array.from({length:cycles},()=>cycle).flat().map((kind,i)=>({kind,at:10+i*spacing}))};
}
test("exact trusted effects require all nav arrivals, focus and input prefixes in order",()=>{
  for(const mode of ["driver","x11"]){
    const w=witness(mode),v=verifyWitness(w,4,mode);
    assert.equal(v.cycles,4);assert.equal(v.arrivals,8);assert.equal(v.inputs,20);
    assert.deepEqual(v.navigationArrivalMs,Array(8).fill(20));assert.deepEqual(v.clearToOverviewClickMs,Array(4).fill(20));
    for(const mutate of [
      x=>x.bad=true,x=>x.end=false,x=>x.events.pop(),
      x=>x.events[2].kind="click-overview",x=>x.events[6].kind="input-2",
      x=>x.events[7].at=0,x=>x.events[3].at=Infinity,x=>x.events.push({kind:"input-4",at:2000})
    ]){
      const changed=structuredClone(w);mutate(changed);assert.equal(verifyWitness(changed,4,mode),null);
    }
  }
});
test("pair compares identical cycles and reports unequal pacing as descriptive only",()=>{
  const host=mode=>verifyHostOnsets(Array.from({length:4},(_,i)=>["components",...(mode==="x11"?["focus"]:[]),"type","clear","overview"].map((kind)=>({kind,at:i*200+({components:0,focus:20,type:40,clear:140,overview:160}[kind])}))).flat(),mode);
  const arm=(mode,spacing)=>({mode,status:"observed",viewport:{width:1600,height:960,dpr:1},host:host(mode),
    wallWorkloadMs:39*spacing+50,witness:verifyWitness(witness(mode,4,spacing),4,mode),
    trace:{fullWorkload:{percentilesMs:{p95:mode==="driver"?25:18,p99:30,max:35}}}});
  const normal=arm("driver",20),native=arm("x11",20);
  assert.equal(compareArms([normal,native]).pacingComparable,true);
  assert.equal(compareArms([normal,native]).p95DeltaMs,-7);
  assert.equal(compareArms([native,normal]).equivalentCycles,true);
  const mismatched=compareArms([normal,arm("x11",50)]);
  assert.equal(mismatched.pacingComparable,false);
  assert.match(mismatched.interpretation,/descriptive/);
  assert.equal(compareArms([normal,{...native,viewport:{width:1400,height:960,dpr:1}}]).status,"incomplete");
  assert.equal(compareArms([normal,{...native,witness:{...native.witness,inputs:19}}]).status,"incomplete");
  // RED R1: equal total/cycle duration but 172ms instead of 20ms after Clear.
  const offsets=[0,1,2,3,4,5,6,7,179,180];
  const distorted=witness("x11");distorted.events.forEach((e,i)=>e.at=10+200*Math.floor(i/10)+offsets[i%10]);
  // Match ordinary cycle starts exactly while changing only intra-cycle pacing.
  const nominal=witness("driver");nominal.events.forEach((e,i)=>e.at=10+200*Math.floor(i/10)+20*(i%10));
  const left={...normal,witness:verifyWitness(nominal,4,"driver")};
  const right={...native,witness:verifyWitness(distorted,4,"x11")};
  assert.equal(left.witness.elapsedMs,right.witness.elapsedMs);
  const confound=compareArms([left,right]);assert.equal(confound.pacingComparable,false);
  assert.deepEqual(confound.witnessCadence.phases.clearToOverviewClick.matched,[false,false,false,false]);
  // Equal time for the whole typed word is not equal per-key rhythm.
  const keyRhythm=witness("x11"),keyOffsets=[0,20,40,60,61,62,120,140,160,180];
  keyRhythm.events.forEach((e,i)=>e.at=10+200*Math.floor(i/10)+keyOffsets[i%10]);
  const keys=compareArms([left,{...native,witness:verifyWitness(keyRhythm,4,"x11")}]);
  assert.equal(keys.pacingComparable,false);
  assert.deepEqual(keys.witnessCadence.phases.key2To3.matched,[false,false,false,false]);
  assert.deepEqual(keys.witnessCadence.phases.typeSpan.matched,[true,true,true,true]);
  // Likewise focus and first-key gap cannot cancel each other.
  const focusRhythm=witness("x11"),focusOffsets=[0,20,21,60,80,100,120,140,160,180];
  focusRhythm.events.forEach((e,i)=>e.at=10+200*Math.floor(i/10)+focusOffsets[i%10]);
  const focus=compareArms([left,{...native,witness:verifyWitness(focusRhythm,4,"x11")}]);
  assert.equal(focus.pacingComparable,false);
  assert.deepEqual(focus.witnessCadence.phases.arrivalToFocus.matched,[false,false,false,false]);
  assert.deepEqual(focus.witnessCadence.phases.arrivalToType.matched,[true,true,true,true]);
  const badHost=structuredClone(native.host);badHost.cadence.clearToOverview=[172,172,172,172];
  assert.equal(compareArms([normal,{...native,host:badHost}]).pacingComparable,false);
});
test("paced native workload sends only fixed actions and preserves actual onset order",async()=>{
  let clock=1000000000n;const calls=[];
  const pacer=makePacer({clock:()=>clock,pause:async ms=>{clock+=BigInt(Math.round(ms*1e6));}});
  const native={act:async kind=>{
    calls.push(kind);const onsets=kind==="type"?[{kind:"focus",ns:clock},{kind:"type",ns:clock+1000000n}]:[{kind,ns:clock}];
    clock+=2000000n;return onsets;
  }};
  await nativeOnlyWorkload({native,pacer,cycles:4});
  assert.deepEqual(calls,Array.from({length:4},()=>["components","type","clear","overview"]).flat());
  const h=verifyHostOnsets(pacer.rows(),"x11");assert.ok(h);
  assert.ok(h.cadence.componentsToType.every(ms=>ms>=85));
  assert.ok(h.cadence.typeToClear.every(ms=>ms>=80));
  assert.ok(h.cadence.clearToOverview.every(ms=>ms>=60));
  assert.ok(h.cadence.nextComponents.every(ms=>ms>=110));
  assert.equal(calls.length,16);
});
test("reversed paired orchestrator admits eight arms without a mid-sample WebDriver command in X11",async()=>{
  let mode,cycles,recording=false,witnessLive=false,session,opened=0;
  const observed=[],navCalls=[];
  const point={components:{x:20,y:30},overview:{x:80,y:90},search:{x:60,y:70}};
  const driverUse=kind=>{assert.ok(!recording||mode==="driver","mid-sample "+kind+" in native-only arm");if(recording)navCalls.push(kind);};
  const execute=async script=>{
    if(script.includes("function geometry")){
      driverUse("geometry");
      return {width:1600,height:960,dpr:1,...point};
    }
    if(script.includes("function armWitness")){
      assert.equal(recording,false);
      const m=script.match(/\)\((\d+),"(driver|x11)",/);
      assert.ok(m);cycles=Number(m[1]);mode=m[2];witnessLive=true;
      return true;
    }
    if(script===finishWorkload){assert.equal(recording,true);recording=false;return null;}
    if(script.includes("__rustyQaInputWitness?.finish")){
      assert.equal(recording,false);
      if(!witnessLive)return null;witnessLive=false;return witness(mode,cycles);
    }
    if(script===cleanupRecorder){assert.equal(recording,false);return null;}
    throw Error("unexpected browser command");
  };
  const executeAsync=async script=>{
    if(script===startRecorder){assert.equal(recording,false);recording=true;return true;}
    if(script===takeRecorder){
      assert.equal(recording,false);observed.push(mode);
      const frames=Array.from({length:181},(_,i)=>({at:17*(i+1),delta:17}));
      return {frames,events:[{phase:"navigation-click:components",at:10}],start:0,finish:1000};
    }
    throw Error("unexpected async browser command");
  };
  const xdo=(...args)=>{
    if(args[0]==="getwindowpid")return String(session.pid);
    if(args[0]==="getwindowfocus")return session.win;
    if(args[0]==="getwindowgeometry")return "X=16\nY=16\nWIDTH=1600\nHEIGHT=960";
    return "";
  };
  const report=await runNativeInputIsolation({open:async()=>session={pid:100+(++opened),win:String(200+opened)},
    close:async()=>{assert.equal(recording,false);session=null;},prepare:async()=>{},
    execute,executeAsync,navigate:async()=>driverUse("navigate"),driverNavigate:async(_r,_h,mark)=>{driverUse("navigate");await mark();},element:async()=>{driverUse("element");return "/field";},
    api:async()=>driverUse("value"),xdo,park:()=>{},catalogSize:22,
    nativeDriver:async()=>({act:async kind=>{const ns=process.hrtime.bigint();return kind==="type"?[{kind:"focus",ns},{kind:"type",ns}]:[{kind,ns}];},close:async()=>{}})});
  assert.equal(report.status,"observed");
  assert.deepEqual(observed,["driver","x11","x11","driver","driver","x11","x11","driver"]);
  assert.equal(navCalls.length,4*4*4); // paced driver still performs two exact navigations, element and value
  assert.equal(report.groups.length,4);
  assert.ok(report.groups.every(group=>group.comparison.equivalentCycles));
});

test("host onset exact common phases, missing/reordered action rejected; cadence bounds explicit",()=>{
 const driver=Array.from({length:4},(_,i)=>["components","type","clear","overview"].map((kind,j)=>({kind,at:i*200+j*40}))).flat();
 const host=verifyHostOnsets(driver,"driver");assert.deepEqual(host.cadence.clearToOverview,[40,40,40,40]);
 assert.equal(verifyHostOnsets(driver.slice(0,-1),"driver"),null);
 const bad=structuredClone(driver);bad[1].kind="clear";assert.equal(verifyHostOnsets(bad,"driver"),null);
 assert.equal(compareCadence({a:[40,40,40,40]},{a:[49,48,50,41]},["a"]).matched,true);
 assert.equal(compareCadence({a:[40,40,40,40]},{a:[61,40,40,40]},["a"]).matched,false);
 assert.equal(compareCadence({a:[40,40,40,40]},{a:[40,40,40]},["a"]),null);
});

test("uncertain native cleanup stops all arms even if witness cleanup also fails",async()=>{
  let opened=0,closed=0,helperClosed=0,session;
  const point={components:{x:20,y:30},overview:{x:80,y:90},search:{x:60,y:70}};
  const xdo=(...args)=>args[0]==="getwindowpid"?String(session.pid):args[0]==="getwindowfocus"?session.win:"X=16\nY=16\nWIDTH=1600\nHEIGHT=960";
  const report=await runNativeInputIsolation({open:async()=>session={pid:100+(++opened),win:String(200+opened)},
    close:async()=>{closed++;},prepare:async()=>{},navigate:async()=>{},driverNavigate:async()=>{},element:async()=>{},api:async()=>{},executeAsync:async()=>{},xdo,park:()=>{},catalogSize:22,
    execute:async script=>{
      if(script.includes("function geometry"))return {width:1600,height:960,dpr:1,...point};
      if(script.includes("function armWitness"))return true;
      if(script.includes("__rustyQaInputWitness?.finish"))throw Error("secondary browser cleanup");
      throw Error("unexpected command");
    },
    nativeDriver:async()=>({act:async()=>{throw Object.assign(new Error("refused"),{code:"native-cleanup-uncertain"});},close:async()=>{helperClosed++;}})});
  assert.equal(report.status,"incomplete");
  assert.equal(report.groups[0].reason,"native-cleanup-uncertain");
  assert.equal(opened,1);assert.equal(closed,1);assert.equal(helperClosed,1);
});
