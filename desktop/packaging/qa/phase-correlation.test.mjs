import assert from "node:assert/strict";
import test from "node:test";
import vm from "node:vm";
import {readFileSync} from "node:fs";
import {createHostCorrelation,correlateTrace,limits} from "./phase-correlation.mjs";
import {associateTrace,startRecorder,finishWorkload,takeRecorder,cleanupRecorder} from "./phase-trace.mjs";
import {runNavigationTyping} from "./native-workload.mjs";

function fixture(anchorLength=2){
  const origin=1700000000000,offset=3000;
  let t=1020;
  const commands=[],events=[],observed=[];
  function command(kind,duration,phases=[]){
    const start=t;
    const witness=/^(title|focus)-/.test(kind)?{origin,at:t+duration/2}:null;
    for(const [i,phase] of phases.entries()){
      const capture=start+1+i;
      events.push({phase,capture,stamp:capture-1,post:capture+.25});
      observed.push({phase,at:capture});
    }
    t+=duration;
    commands.push({kind,start:start+offset,end:t+offset,witness});
  }
  const route=name=>{
    command("find-"+name,6);
    command("click-"+name,6,["navigation-click:"+name,name==="overview"?"overview-reentry":"hashchange"]);
    command("title-"+name,anchorLength);
    command("focus-"+name,anchorLength);
  };
  for(let i=0;i<4;i++){
    route("components");
    command("find-search",4);
    command("type-search",12,Array.from({length:4},()=>["beforeinput","input"]).flat());
    command("clear-key",5,["beforeinput","input"]);
    route("overview");
  }
  const first={stamp:1000,entry:1000};
  const frames=Array.from({length:180},(_,i)=>({at:1016+i*16,delta:16}));
  const trace={start:990,finish:t+1,events:observed,frames,
    correlation:{origin,overflow:false,first,events,frames:frames.map(f=>({stamp:f.at,entry:f.at+.25}))}};
  return {trace,host:{commands,overflow:false}};
}

test("bounded 4-cycle witness keeps original gate, exposes ranges not single-time latency",()=>{
  const {trace,host}=fixture();
  const old={frames:trace.frames,events:trace.events,start:trace.start,finish:trace.finish};
  const gate=associateTrace(old);
  const result=correlateTrace(trace,host);
  assert.deepEqual(associateTrace(trace),gate);
  assert.equal(result.status,"observed");
  assert.equal(result.commands.length,44);
  assert.equal(result.page.frames.length,180);
  assert.equal(result.page.events.length,56);
  assert.equal(result.alignment.status,"bounded");
  assert.equal(result.alignment.anchors,16);
  assert.deepEqual(result.alignment.offsetMs,[2998,3002]);
  assert.equal(result.alignment.uncertaintyMs,4);
  assert.deepEqual(result.alignment.associations[0],{eventIndex:0,commandIndex:1,captureFromSendMs:[-1,3],captureFromReturnMs:[-7,-3]});
  assert.equal(result.page.events[0].dispatchEnvelopeMs,.25);
  assert.equal(result.page.frames[0].entryMinusStampMs,.25);
  assert.equal(result.page.frames[0].entryIntervalMs,16.25);
  assert.match(result.note,/not presentation/);
  assert.ok(!JSON.stringify(result).includes("1700000000000"),"No absolute clock origin in artifact");
});

test("separate DOM event clock and missing post don't fabricate event delay or completion",()=>{
  const {trace,host}=fixture();
  trace.correlation.events[0].stamp=trace.correlation.origin+1000;
  trace.correlation.events[0].post=null;
  trace.correlation.events[1].stamp=-1;
  trace.correlation.events[2].stamp=Infinity;
  const result=correlateTrace(trace,host);
  assert.equal(result.status,"observed");
  for(const i of [0,1,2]){
    assert.equal(result.page.events[i].eventStamp,null);
    assert.equal(result.page.events[i].captureMinusEventStampMs,null);
  }
  assert.equal(result.page.events[0].dispatchEnvelopeMs,null);
  assert.equal(result.page.events[1].dispatchEnvelopeMs,.25);
});

for(const [name,mutate,reason] of [
  ["missing recorder",x=>delete x.trace.correlation,"page-shape-or-overflow"],
  ["browser overflow",x=>x.trace.correlation.overflow=true,"page-shape-or-overflow"],
  ["duplicate frame",x=>x.trace.correlation.frames.splice(2,1,x.trace.correlation.frames[1]),"frame-clock-or-order"],
  ["null frame",x=>x.trace.correlation.frames[1]=null,"frame-clock-or-order"],
  ["fewer than 180 frames",x=>{x.trace.frames.pop();x.trace.correlation.frames.pop();},"page-shape-or-overflow"],
  ["cropped finish",x=>x.trace.finish=x.trace.frames.at(-1).at+1,"frame-clock-coverage"],
  ["different frame stamp",x=>x.trace.correlation.frames[1].stamp+=1,"frame-clock-or-order"],
  ["entry goes backwards",x=>x.trace.correlation.frames[1].entry=0,"frame-clock-or-order"],
  ["entry clock after workload begins",x=>{x.trace.correlation.first.entry=1700000001000;x.trace.correlation.frames.forEach(f=>f.entry+=1700000000000);},"frame-clock-coverage"],
  ["first frame mismatch",x=>x.trace.correlation.first.stamp+=1,"first-frame-clock"],
  ["unknown phase not copied",x=>x.trace.correlation.events[0].phase="do not retain this arbitrary payload","event-clock-or-order"],
  ["missing event",x=>x.trace.correlation.events.pop(),"page-shape-or-overflow"],
  ["null event",x=>x.trace.correlation.events[0]=null,"event-clock-or-order"],
  ["event order",x=>{x.trace.correlation.events[1].capture=x.trace.correlation.events[0].capture-1; x.trace.events[1].at=x.trace.correlation.events[1].capture;},"event-clock-or-order"],
  ["post before capture",x=>x.trace.correlation.events[0].post=x.trace.correlation.events[0].capture-1,"event-clock-or-order"],
  ["boolean clock",x=>x.trace.correlation.frames[1].entry=true,"frame-clock-or-order"]
]){
  test("diagnostic refuses "+name,()=>{
    const x=fixture();
    mutate(x);
    const result=correlateTrace(x.trace,x.host);
    assert.deepEqual(result,{status:"unavailable",reason});
  });
}
for(const [name,mutate,reason] of [
  ["host overflow",x=>x.host.overflow=true,"host-shape-or-overflow"],
  ["null host row",x=>x.host.commands[0]=null,"host-command-clock-or-order"],
  ["host command reordered",x=>[x.host.commands[0],x.host.commands[1]]=[x.host.commands[1],x.host.commands[0]],"host-command-clock-or-order"],
  ["unknown host label",x=>x.host.commands[0].kind="do not retain this arbitrary payload","host-command-clock-or-order"],
  ["missing clear",x=>x.host.commands.splice(6,1),"host-workload-order"],
  ["wrong route command",x=>x.host.commands[0].kind="find-overview","host-workload-order"],
  ["missing anchor",x=>x.host.commands[2].witness=null,"page-anchor-domain-or-order"],
  ["changed page origin",x=>x.host.commands[2].witness.origin++,"page-anchor-domain-or-order"],
  ["host anchor on wrong command",x=>x.host.commands[0].witness=x.host.commands[2].witness,"unexpected-page-anchor"],
  ["backwards page anchor",x=>x.host.commands[3].witness.at=x.host.commands[2].witness.at-1,"page-anchor-domain-or-order"],
  ["inconsistent offsets",x=>x.host.commands[2].witness.at-=10,"clock-offset-inconsistent"],
  ["event before its command",x=>{
    const raw=x.trace.correlation.events[0]; const at=x.host.commands[1].start-3000-4;
    raw.capture=at;raw.stamp=at;raw.post=at;x.trace.events[0].at=at;
  },"event-command-contradiction"]
]){
  test("diagnostic retains page-only evidence for "+name,()=>{
    const x=fixture();
    mutate(x);
    const result=correlateTrace(x.trace,x.host);
    assert.equal(result.status,"partial");
    assert.equal(result.alignment.status,"unavailable");
    assert.equal(result.alignment.reason,reason);
    assert.equal(result.alignment.associations,undefined);
    assert.equal(result.page.events.length,56);
    assert.ok(!JSON.stringify(result).includes("arbitrary payload"));
  });
}
test("wide offset is unavailable, never converted to precise delivery latency",()=>{
  const {trace,host}=fixture(20);
  const result=correlateTrace(trace,host);
  assert.equal(result.status,"partial");
  assert.equal(result.alignment.reason,"clock-offset-too-wide");
});
test("ordinary repeated title poll retains exact anchors and command order",()=>{
  const {trace,host}=fixture();
  const c=host.commands[2];
  host.commands.splice(2,0,{...c,end:c.start+1,witness:{...c.witness,at:c.witness.at-.5}});
  c.start+=1;
  const result=correlateTrace(trace,host);
  assert.equal(result.status,"observed");
  assert.equal(result.alignment.anchors,17);
  assert.equal(result.commands.length,45);
});
test("command observer preserves results, original errors, extra values not retained, and hard bound",async()=>{
  let time=0;
  const observer=createHostCorrelation(()=>++time);
  const result=await observer.observe("title-components",async()=>({value:"expected",at:7,origin:8,unused:"secret fixture"}),true);
  assert.equal(result,"expected");
  const wrong=await observer.observe("focus-components",async()=>"view",true);
  assert.equal(wrong,"view");
  assert.equal(await observer.observe("type-search",async()=>({ignored:"not retained"})).then(x=>x.ignored),"not retained");
  const error=new Error("ordinary fixture failure");
  await assert.rejects(observer.observe("find-search",()=>{throw error;}),e=>e===error);
  assert.throws(()=>observer.sync("clear-key",()=>{throw error;}),e=>e===error);
  while(!observer.snapshot().overflow)observer.sync("clear-key",()=>true);
  assert.equal(observer.snapshot().commands.length,limits.commands);
  assert.equal(observer.snapshot().commands[0].witness.at,7);
  assert.ok(!JSON.stringify(observer.snapshot()).includes("not retained"));
  assert.ok(!JSON.stringify(observer.snapshot()).includes("secret fixture"));
});

function pageTarget(){
  const entries=[];
  return {entries,addEventListener(type,fn,options){entries.push({type,fn,options});},
    removeEventListener(type,fn,capture){const i=entries.findIndex(e=>e.type===type&&e.fn===fn&&e.options.capture===capture);assert.notEqual(i,-1);entries.splice(i,1);}};
}
function recorder(correlate) {
  let time=990,nextId=0,ready=[],completed=[],location={hash:"#components"};
  const callbacks=new Map(),window=pageTarget(),document=pageTarget();
  const context=vm.createContext({window,document,location,
    requestAnimationFrame(fn){const id=++nextId;callbacks.set(id,fn);return id;},
    cancelAnimationFrame(id){callbacks.delete(id);},
    performance:{now:()=>time,timeOrigin:1700000000000}});
  const run=script=>vm.runInContext("(function(){"+script+"})",context);
  run(startRecorder)(...(correlate?[true]:[]),value=>ready.push(value));
  const raf=at=>{time=at;const [id,fn]=callbacks.entries().next().value;callbacks.delete(id);fn(at);};
  const dispatch=(target,type,event,at,post=true)=>{
    time=at;
    for(const row of target.entries.filter(e=>e.type===type&&e.options.capture))row.fn(event);
    time=at+.5;
    if(post)for(const row of target.entries.filter(e=>e.type===type&&!e.options.capture))row.fn(event);
  };
  raf(1000);assert.deepEqual(ready,[]);
  raf(1016);assert.deepEqual(ready,[true]);
  const target={id:"catalog-search"};
  dispatch(document,"input",{target,timeStamp:1019},1020);
  dispatch(document,"input",{target,timeStamp:1021},1022,false);
  // A distinct event must not complete the missing prior dispatch.
  time=1024;
  for(const row of document.entries.filter(e=>e.type==="input"&&!e.options.capture))row.fn({target,timeStamp:1021});
  raf(1032);
  time=1033;run(finishWorkload)();
  run(takeRecorder)(v=>completed.push(JSON.parse(JSON.stringify(v))));
  for(let i=2;i<180;i++)raf(1016+i*16);
  assert.equal(completed.length,1);
  const result=completed[0];
  run(cleanupRecorder)();
  assert.equal(document.entries.length,0);
  assert.equal(window.entries.length,0);
  assert.equal(callbacks.size,0);
  assert.ok(!Object.hasOwn(window,"__rustyQaTrace"));
  return result;
}
test("actual recorder scripts retain identical gate fields and no additional rAF, remove both listeners",()=>{
  const plain=recorder(false),correlated=recorder(true);
  const {correlation,...rest}=correlated;
  assert.deepEqual(plain,rest);
  assert.deepEqual(correlation.first,{stamp:1000,entry:1000});
  assert.equal(correlation.frames.length,180);
  assert.equal(correlation.events.length,2);
  assert.equal(correlation.events[0].post,1020.5);
  assert.equal(correlation.events[1].post,null);
  assert.equal(correlation.overflow,false);
});

test("actual stock navigation function issues identical ordered ordinary calls with and without observer",async()=>{
  const source=readFileSync(new URL("./native-ui.mjs",import.meta.url),"utf8");
  const navigateCode=source.slice(source.indexOf("async function navigate("),source.indexOf("const dimensions"));
  // Exact function source, not a rewritten copy; same stock workload below.
  async function exercise(correlate){
    let time=0,route="overview",calls=[];
    const element=async selector=>{calls.push(["element",selector]);return selector;};
    const api=async(method,path,body)=>{
      calls.push(["api",method,path,body]);
      if(path.includes('data-route="components"'))route="components";
      if(path.includes('data-route="overview"'))route="overview";
      return null;
    };
    const click=async selector=>api("POST",(await element(selector))+"/click",{});
    const title=()=>route==="components"?"Component library":"Control room";
    const readTitle=async()=>{calls.push(["title"]);return title();};
    const execution=async script=>{
      if(script.includes("page-title")){
        calls.push(["title"]);return {value:title(),origin:1,at:time};
      }
      calls.push(["focus"]);
      return script.includes("performance.now")?{value:"view",origin:1,at:time}:"view";
    };
    const until=async(check,label)=>{assert.equal(await check(),true,label);};
    const xdo=(...args)=>{calls.push(["xdo",...args]);return "same";};
    const navigate=vm.runInContext("("+navigateCode.trim()+")",vm.createContext({element,api,click,until,readTitle,execution,assert}));
    const observer=correlate?createHostCorrelation(()=>++time):null;
    await runNavigationTyping(observer?{
      navigate:(route,heading)=>navigate(route,heading,observer),
      element:selector=>observer.observe("find-search",()=>element(selector)),
      api:(method,route,body)=>observer.observe("type-search",()=>api(method,route,body)),
      xdo:(...args)=>observer.sync("clear-key",()=>xdo(...args))
    }:{navigate,element,api,xdo});
    return {calls,observer};
  }
  const old=await exercise(false),next=await exercise(true);
  assert.equal(JSON.stringify(next.calls),JSON.stringify(old.calls));
  assert.equal(next.calls.length,44);
  assert.equal(next.observer.snapshot().commands.length,44);
  assert.equal((source.match(/observeMemory:false,correlate:true/g)||[]).length,2);
});

test("actual recorder caps only supplemental observations; original gate stays complete",()=>{
  let time=0,id=0;
  const callbacks=new Map(),window=pageTarget(),document=pageTarget();
  const context=vm.createContext({window,document,location:{hash:"#overview"},
    requestAnimationFrame(fn){callbacks.set(++id,fn);return id;},
    cancelAnimationFrame(id){callbacks.delete(id);},
    performance:{now:()=>time,timeOrigin:10000}});
  const run=script=>vm.runInContext("(function(){"+script+"})",context);
  run(startRecorder)(true,()=>{});
  for(let i=0;i<limits.frames+2;i++){
    time=16*(i+1);
    const [key,fn]=callbacks.entries().next().value;callbacks.delete(key);fn(time);
  }
  const t=window.__rustyQaTrace;
  assert.equal(t.correlation.frames.length,limits.frames);
  assert.equal(t.frames.length,limits.frames+1);
  const capture=document.entries.find(e=>e.type==="input"&&e.options.capture);
  const post=document.entries.find(e=>e.type==="input"&&!e.options.capture);
  for(let i=0;i<limits.events+1;i++){
    const event={target:{id:"catalog-search"},timeStamp:time};
    capture.fn(event);post.fn(event);time++;
  }
  assert.equal(t.correlation.events.length,limits.events);
  assert.equal(t.events.length,limits.events+1);
  assert.equal(t.correlation.overflow,true);
  run(cleanupRecorder)();
  assert.equal(callbacks.size,0);
  assert.equal(document.entries.length+window.entries.length,0);
});

test("actual nativeFrameSample returns optional data separately and does not change gate on invalid witness",async()=>{
  const source=readFileSync(new URL("./native-ui.mjs",import.meta.url),"utf8");
  const bodyStart=source.indexOf("async function nativeFrameSample(");
  const fnCode=source.slice(bodyStart,source.indexOf("\n}\n\ntry {",bodyStart)+2);
  const {trace}=fixture();
  // Intentionally invalid supplemental data. Stock gate must still see every
  // original observation; no extra start/finish/take/cancel requests.
  trace.correlation.overflow=true;
  async function exercise(correlate){
    const calls=[];
    let tick=0;
    const api=async(method,path,body)=>{
      if(body?.script===startRecorder){calls.push(["start",body.args]);return true;}
      if(body?.script===takeRecorder){calls.push(["take"]);return trace;}
      calls.push(["api",method,path,body]);return true;
    };
    const execution=async script=>{calls.push([script===finishWorkload?"finish":script===cleanupRecorder?"cleanup":"unexpected"]);};
    const navigate=async (route,heading)=>{calls.push(["navigate",route,heading]);};
    const element=async selector=>{calls.push(["element",selector]);return selector;};
    const xdo=(...args)=>calls.push(["xdo",...args]);
    const nativeFrameSample=vm.runInContext("("+fnCode+")",vm.createContext({id:"fixture",api,execution,navigate,element,xdo,
      assert,startRecorder,takeRecorder,finishWorkload,cleanupRecorder,associateTrace,correlateTrace,
      createHostCorrelation,runNavigationTyping,performance:{now:()=>++tick},clearInterval,
      sampleProcessTree(){throw Error("No process reads on either pure capture");}}));
    return {calls,result:await nativeFrameSample(1,{observeMemory:false,correlate})};
  }
  const plain=await exercise(false),observed=await exercise(true);
  assert.equal(JSON.stringify(observed.calls.slice(1)),JSON.stringify(plain.calls.slice(1)));
  assert.equal(JSON.stringify(plain.calls[0]),JSON.stringify(["start",[]]));
  assert.equal(JSON.stringify(observed.calls[0]),JSON.stringify(["start",[true]]));
  const {correlation,...oldFields}=observed.result;
  assert.equal(JSON.stringify(oldFields),JSON.stringify(plain.result));
  assert.deepEqual(correlation,{status:"unavailable",reason:"page-shape-or-overflow"});
  assert.equal(plain.result.frameTimesMs.length,180);
});

// Frozen independent review REDs: the original R1 accepted both controls.
test("independent RED: late nonfirst callback enters a different clock domain",()=>{
  const x=fixture();
  for(let i=1;i<x.trace.correlation.frames.length;i++)x.trace.correlation.frames[i].entry+=1e12;
  const result=correlateTrace(x.trace,x.host);
  assert.equal(result.status,"unavailable");
  assert.equal(result.reason,"frame-clock-or-order");
});
function moveRouteAfterAnchor(x,eventIndex,anchorIndex,delta=3){
  const at=x.host.commands[anchorIndex].witness.at+delta;
  for(const offset of [0,1]){
    const event=x.trace.correlation.events[eventIndex+offset];
    event.capture=at+offset;event.stamp=at+offset-1;event.post=at+offset+.25;
    x.trace.events[eventIndex+offset].at=event.capture;
  }
}
for(const [name,eventIndex,focusIndex] of [["Components",0,3],["Overview",12,10]]){
  test("independent RED: "+name+" click/hash captured after successful focus witness",()=>{
    const x=fixture();
    moveRouteAfterAnchor(x,eventIndex,focusIndex);
    const result=correlateTrace(x.trace,x.host);
    assert.equal(result.status,"partial");
    assert.equal(result.alignment.status,"unavailable");
    assert.equal(result.alignment.reason,"route-anchor-contradiction");
    assert.equal(result.alignment.associations,undefined);
  });
}
test("a route cannot have its ordinary hash arrival after the successful final title read",()=>{
  const x=fixture();
  const at=x.host.commands[2].witness.at+1.5;
  const e=x.trace.correlation.events[1];
  e.capture=at;e.stamp=at-1;e.post=at+.25;x.trace.events[1].at=at;
  assert.ok(at<x.host.commands[3].witness.at,"Arrival is still before focus");
  const result=correlateTrace(x.trace,x.host);
  assert.equal(result.status,"partial");
  assert.equal(result.alignment.reason,"route-anchor-contradiction");
});
test("quantized prior-entry/next-stamp boundary is admitted without requiring zero lag",()=>{
  const x=fixture();
  const frames=x.trace.correlation.frames;
  frames[1].entry=frames[2].stamp+1;
  frames[2].entry=frames[1].entry;
  assert.equal(correlateTrace(x.trace,x.host).status,"observed");
});
test("same-clock route arrival at final title plus allowed one-ms quantization remains observable",()=>{
  const x=fixture();
  // The final successful title bounds both observed captures; earlier failed
  // title polls are not treated as successful route witnesses.
  const title=x.host.commands[2];
  const firstPoll={...title,end:title.start+1,witness:{...title.witness,at:title.witness.at-.5}};
  x.host.commands.splice(2,0,firstPoll);
  title.start+=1;
  const finalTitle=title.witness.at;
  for(const [i,at] of [[0,finalTitle],[1,finalTitle+1]]){
    const e=x.trace.correlation.events[i];
    e.capture=at;e.stamp=at-1;e.post=at+.25;x.trace.events[i].at=at;
  }
  const result=correlateTrace(x.trace,x.host);
  assert.equal(result.status,"observed");
  assert.equal(result.alignment.anchors,17);
});
