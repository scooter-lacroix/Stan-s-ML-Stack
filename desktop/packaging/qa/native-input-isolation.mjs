// Optional exact-package input delivery diagnostic. Never enters the frame gate.
import assert from "node:assert/strict";
import {performance} from "node:perf_hooks";
import {setTimeout as sleep} from "node:timers/promises";
import {openNativeXTest} from "./native-input-xtest.mjs";
import {associateTrace,cleanupRecorder,finishWorkload,startRecorder,takeRecorder} from "./phase-trace.mjs";

const orders=[
  {surface:"product",arms:["driver","x11"]},
  {surface:"simple",arms:["x11","driver"]},
  {surface:"simple",arms:["driver","x11"]},
  {surface:"product",arms:["x11","driver"]}
];
const inject=(fn,...args)=>"return ("+fn.toString()+")("+args.map(a=>JSON.stringify(a)).join(",")+");";
const routes={components:"Component library",overview:"Control room"};
const steps=["r","ro","roc","rocm",""];
// Fixed minimum phase onsets for BOTH optional arms, not the stock gate.
// Above the observed stock driver's largest phase gap, without the Xdo sleep.
const paceMs={components:85,type:80,clear:60,overview:110};

export function geometry(components) {
  function point(selector) {
    const nodes=document.querySelectorAll(selector);
    if(nodes.length!==1)return null;
    const node=nodes[0],r=node.getBoundingClientRect();
    const x=Math.floor(r.x+r.width/2),y=Math.floor(r.y+r.height/2);
    const hit=document.elementFromPoint(x,y);
    if(!hit||!node.contains(hit)||x<0||y<0||x>=innerWidth||y>=innerHeight||
        r.width<2||r.height<2||node.closest("[hidden],[inert]"))return null;
    return {x,y};
  }
  if(!document.hasFocus()||document.querySelector("dialog[open]")||document.getElementById("page-title")?.textContent!==(components?"Component library":"Control room")||
      document.activeElement.id!=="view")return null;
  if(components&&(document.getElementById("catalog-search")?.value!==""||
    (document.getElementById("catalog-category")?.value??"")!==""||
    document.querySelector("#catalog-list input[type=checkbox]:checked,#catalog-list [data-library-open][aria-expanded=true]")))return null;
  return {width:innerWidth,height:innerHeight,dpr:devicePixelRatio,
    components:point('[data-route="components"]'),overview:point('[data-route="overview"]'),
    search:components?point("#catalog-search"):null};
}

// Runs only on the disposable owned QA document. No text or DOM identities
// leave the browser; the sequence comprises fixed synthetic event buckets.
function armWitness(cycles,mode,catalogSize) {
  if(window.__rustyQaInputWitness)return false;
  const stop=new AbortController(),events=[];
  let bad=false;
  function put(kind) {
    if(events.length>=cycles*12){bad=true;return;}
    events.push({kind,at:performance.now()});
  }
  function click(event) {
    const link=event.target?.closest?.("[data-route]");
    if(link){
      if(!event.isTrusted||event.button!==0||!["components","overview"].includes(link.dataset.route))bad=true;
      else put("click-"+link.dataset.route);
    } else bad=true;
  }
  function focused(event) {
    if(event.target?.id!=="catalog-search")return;
    if(!event.isTrusted||location.hash!=="#components"||document.activeElement!==event.target)bad=true;
    else put("search-focus");
  }
  function arrived(event) {
    const route=location.hash.slice(1);
    const title=route==="components"?"Component library":route==="overview"?"Control room":"";
    if(!event.isTrusted||!document.hasFocus()||!title||document.activeElement.id!=="view"||
       document.getElementById("page-title")?.textContent!==title)bad=true;
    else put("arrive-"+route);
  }
  function typed(event) {
    const field=event.target;
    if(!event.isTrusted||!document.hasFocus()||field?.id!=="catalog-search"||
       document.activeElement!==field||location.hash!=="#components"||
       !document.getElementById("view")?.contains(field)) {bad=true;return;}
    const index=["r","ro","roc","rocm",""].indexOf(field.value);
    if(index<0){bad=true;return;}
    if(catalogSize!==null&&(index===3||index===4)&&
       document.querySelectorAll("#catalog-list .component:not([hidden])").length!==(index===3?2:catalogSize))bad=true;
    put("input-"+index);
  }
  window.addEventListener("click",click,{passive:true,signal:stop.signal});
  window.addEventListener("focusin",focused,{passive:true,signal:stop.signal});
  window.addEventListener("hashchange",arrived,{passive:true,signal:stop.signal});
  window.addEventListener("input",typed,{passive:true,signal:stop.signal});
  window.__rustyQaInputWitness={finish(){stop.abort();delete window.__rustyQaInputWitness;
    return {mode,events,bad,end:location.hash==="#overview"&&document.activeElement.id==="view"&&
      document.getElementById("page-title")?.textContent==="Control room"};}};
  return true;
}
const finishWitness="return window.__rustyQaInputWitness?.finish()??null;";

export function verifyWitness(witness,cycles,mode) {
  if(![1,4].includes(cycles)||!["driver","x11"].includes(mode))return null;
  const one=["click-components","arrive-components","search-focus",
    ...steps.map((_,i)=>"input-"+i),"click-overview","arrive-overview"];
  const expected=Array.from({length:cycles},()=>one).flat();
  if(!witness||witness.bad!==false||witness.end!==true||witness.mode!==mode||
     !Array.isArray(witness.events)||witness.events.length!==expected.length)return null;
  if(witness.events.some((e,i)=>e.kind!==expected[i]||!Number.isFinite(e.at)||
     e.at<0||(i&&e.at<witness.events[i-1].at)))return null;
  const times=witness.events.map(e=>e.at);
  const cycleMs=Array.from({length:cycles},(_,i)=>times[(i+1)*one.length-1]-times[i*one.length]);
  const gaps=times.slice(1).map((at,i)=>at-times[i]);
  const perCycle=(fn)=>Array.from({length:cycles},(_,i)=>fn(i*one.length,i));
  const navigationArrivalMs=perCycle(o=>[times[o+1]-times[o],times[o+one.length-1]-times[o+one.length-2]]).flat();
  const clearToOverviewClickMs=perCycle(o=>times[o+8]-times[o+7]);
  const cadence={arrivalToFocus:perCycle(o=>times[o+2]-times[o+1]),focusToType:perCycle(o=>times[o+3]-times[o+2]),
    arrivalToType:perCycle(o=>times[o+3]-times[o+1]),key0To1:perCycle(o=>times[o+4]-times[o+3]),
    key1To2:perCycle(o=>times[o+5]-times[o+4]),key2To3:perCycle(o=>times[o+6]-times[o+5]),typeSpan:perCycle(o=>times[o+6]-times[o+3]),
    typeToClear:perCycle(o=>times[o+7]-times[o+6]),clearToOverviewClick:clearToOverviewClickMs,
    nextComponents:times.filter((_,i)=>i%one.length===0&&i!==0).map((at,i)=>at-times[(i+1)*one.length-1])};
  if(!cycleMs.every(v=>v>0))return null;
  return {cycles,inputs:cycles*5,navClicks:cycles*2,arrivals:cycles*2,navigationArrivalMs,clearToOverviewClickMs,cadence,
    searchFocus:cycles,first:times[0],last:times.at(-1),
    elapsedMs:times.at(-1)-times[0],cycleMs,gapMs:gaps};
}

export function sameViewport(a,b) {
  return a&&b&&a.width===b.width&&a.height===b.height&&a.dpr===b.dpr;
}
export function samePoint(a,b){return a&&b&&a.x===b.x&&a.y===b.y;}
async function points(execute,navigate) {
  await navigate("components",routes.components);
  const comps=await execute(inject(geometry,true));
  await navigate("overview",routes.overview);
  const over=await execute(inject(geometry,false));
  assert.ok(sameViewport(comps,over)&&samePoint(comps.components,over.components)&&
    samePoint(comps.overview,over.overview)&&comps.search,"Native points are not visible and stable in both routes");
  return {viewport:{width:over.width,height:over.height,dpr:over.dpr},
    components:over.components,overview:over.overview,search:comps.search};
}
function assertOwner(xdo,{pid,win}) {
  assert.match(String(win),/^[0-9]+$/);
  assert.ok(Number.isInteger(pid)&&pid>0);
  assert.equal(xdo("getwindowpid",win),String(pid),"owned input window changed");
  assert.equal(xdo("getwindowfocus"),win,"owned input window lost focus");
}
export function nativeGeometry(xdo,session) {
  assertOwner(xdo,session);
  const shell=xdo("getwindowgeometry","--shell",session.win);
  const values=Object.fromEntries(shell.split("\n").map(line=>line.split("=")));
  const result=["X","Y","WIDTH","HEIGHT"].map(key=>Number(values[key]));
  assert.ok(result.every(Number.isSafeInteger)&&result[2]>0&&result[3]>0,"native geometry unavailable");
  return result;
}
// This is an intentionally paced diagnostic. Actual host action onsets
// and browser witnesses still decide comparability; scheduling cannot make
// a late action or arrival look timely.
export function makePacer({clock=()=>process.hrtime.bigint(),pause=sleep}={}) {
  const start=clock(),onsets=[];
  let previous=null;
  return {
    async wait(kind){
      if(previous){
        const next={components:"type",type:"clear",clear:"overview",overview:"components"}[previous.kind];
        assert.equal(kind,next);
        const target=previous.ns+BigInt(paceMs[previous.kind])*1000000n;
        const remaining=target-clock();
        if(remaining>0n)await pause(Math.ceil(Number(remaining)/1e6));
      }else assert.equal(kind,"components");
    },
    record(values){
      for(const value of values){
        assert.ok(typeof value.ns==="bigint"&&value.ns>=start&&
          (!onsets.length||value.ns>=onsets.at(-1).ns));
        onsets.push(value);
        if(value.kind!=="focus")previous=value;
      }
    },
    mark(kind){this.record([{kind,ns:clock()}]);},
    rows(){return onsets.map(value=>({kind:value.kind,at:Number(value.ns-start)/1e6}));}
  };
}
export async function nativeOnlyWorkload({native,pacer,cycles}) {
  assert.ok([1,4].includes(cycles));
  for(let i=0;i<cycles;i++){
    for(const kind of ["components","type","clear","overview"]){
      await pacer.wait(kind);
      pacer.record(await native.act(kind));
    }
  }
}
async function pacedDriverWorkload({driverNavigate,element,api,native,pacer}) {
  for(let i=0;i<4;i++){
    await driverNavigate("components",routes.components,async()=>{await pacer.wait("components");pacer.mark("components");});
    const field=await element("#catalog-search");
    await pacer.wait("type");
    pacer.mark("type");
    await api("POST",field+"/value",{text:"rocm"});
    await pacer.wait("clear");
    pacer.record(await native.act("clear"));
    await driverNavigate("overview",routes.overview,async()=>{await pacer.wait("overview");pacer.mark("overview");});
  }
}
async function preflight({execute,navigate,xdo,session,catalogSize,park,nativeDriver}) {
  const p=await points(execute,navigate);
  const before=nativeGeometry(xdo,session);
  assert.ok(p.viewport.width<=before[2]+8&&p.viewport.height<=before[3]+8,"WebView/native dimensions diverge");
  const native=await nativeDriver({session,points:p,nativeBounds:before});
  let checked,primary;
  try {
    assert.equal(await execute(inject(armWitness,1,"x11",catalogSize)),true);
    await nativeOnlyWorkload({native,pacer:makePacer(),cycles:1});
    await sleep(25); // untimed preflight arrival only
    checked=verifyWitness(await execute(finishWitness),1,"x11");
  } catch(error){primary=error;throw error;}
  finally {
    try{await execute(finishWitness);}catch(error){if(!primary)throw error;}
    finally{try{await native.close();}catch(error){if(!primary)throw error;}}
  }
  assert.ok(checked,"Physical preflight did not prove exact native navigation, search, clear and return");
  const after=await execute(inject(geometry,false));
  assert.ok(sameViewport(after,p.viewport)&&samePoint(after.components,p.components)&&samePoint(after.overview,p.overview),
    "Native arrival changed the calibrated geometry");
  assert.deepEqual(nativeGeometry(xdo,session),before);
  park();
  return p;
}
// All setup/geometry/focus queries occur before recorder start. X11 arm
// performs only native OS inputs/owner checks until finishWorkload.
async function capture({execute,executeAsync,driverNavigate,element,api,xdo,session,points,mode,catalogSize,park,nativeDriver}) {
  const before=nativeGeometry(xdo,session);
  const native=await nativeDriver({session,points,nativeBounds:before});
  let witness,trace,wallWorkloadMs,onsets,primary;
  try {
    assert.equal(await execute(inject(armWitness,4,mode,catalogSize)),true);
    assert.equal(await executeAsync(startRecorder),true);
    const start=performance.now(),pacer=makePacer();
    if(mode==="x11") await nativeOnlyWorkload({native,pacer,cycles:4});
    else await pacedDriverWorkload({driverNavigate,element,api,native,pacer});
    wallWorkloadMs=performance.now()-start;
    onsets=pacer.rows();
    // Identical trailing observation in both arms; never hides/censors the
    // final arrival, and its actual timestamp remains in the witness.
    await sleep(25);
    await execute(finishWorkload);
    trace=await executeAsync(takeRecorder);
    witness=verifyWitness(await execute(finishWitness),4,mode);
  } catch(error){primary=error;throw error;}
  finally {
    try{await execute(finishWitness);await execute(cleanupRecorder);}catch(error){if(!primary)throw error;}
    finally{try{await native.close();}catch(error){if(!primary)throw error;}}
  }
  assert.ok(witness,"exact trusted workload not witnessed");
  assert.ok(Number.isFinite(wallWorkloadMs)&&wallWorkloadMs>0);
  assert.deepEqual(nativeGeometry(xdo,session),before,"native window geometry changed during measurement");
  const after=await execute(inject(geometry,false));
  assert.ok(sameViewport(after,points.viewport)&&samePoint(after.components,points.components)&&samePoint(after.overview,points.overview),
    "post-workload viewport or route did not match");
  assert.ok(Array.isArray(trace.frames)&&trace.frames.length>=180&&trace.frames.length<=1800&&trace.frames.every((f,i)=>Number.isFinite(f.at)&&Number.isFinite(f.delta)&&f.delta>0&&(!i||f.at>trace.frames[i-1].at)),"bounded monotonic native frame trace required");
  const phases=associateTrace(trace);
  const b=phases.activeFrameBoundariesMs;
  assert.ok(b.first<=witness.first&&witness.last<=b.workloadEnd&&b.last>=b.workloadEnd,
    "Frame recorder did not cover complete witnessed native workload");
  assert.ok(phases.fullWorkload?.count>=2);
  park();
  // Fixed synthetic witness output has no HWND, process ID, raw coordinates,
  // keystroke contents or arbitrary named controls.
  const {first,last,...summary}=witness;
  const host=verifyHostOnsets(onsets,mode);
  assert.ok(host,"exact host action onset sequence unavailable");
  return {mode,delivery:mode==="driver"?"paced-driver-shared-XTest-clear":"paced-persistent-XTest",status:"observed",viewport:points.viewport,wallWorkloadMs,witness:summary,host,
    trace:phases,frameTimesMs:trace.frames.filter(f=>f.at>=b.workloadStart&&f.at-f.delta<=b.workloadEnd).map(f=>f.delta)};
}
// Host onset is recorded immediately before the actual click/value or X11
// delivery call, after the selector/ownership preflight. It is not the same
// clock as WebKit's event timestamps; compare intervals within each clock.
export function verifyHostOnsets(onsets,mode) {
  if(!["driver","x11"].includes(mode)||!Array.isArray(onsets))return null;
  const one=["components",...(mode==="x11"?["focus"]:[]),"type","clear","overview"];
  const expected=Array.from({length:4},()=>one).flat();
  if(onsets.length!==expected.length||onsets.some((e,i)=>e.kind!==expected[i]||!Number.isFinite(e.at)||
    e.at<0||(i&&e.at<onsets[i-1].at)))return null;
  const at=Object.fromEntries(["components","type","clear","overview"].map(kind=>[kind,onsets.filter(e=>e.kind===kind).map(e=>e.at)]));
  const diff=(a,b)=>a.map((v,i)=>b[i]-v);
  return {onsets,cadence:{componentsToType:diff(at.components,at.type),typeToClear:diff(at.type,at.clear),
    clearToOverview:diff(at.clear,at.overview),nextComponents:diff(at.overview.slice(0,-1),at.components.slice(1))}};
}
// Absolute 8ms handles timestamp quantization/near-zero gaps. For larger
// intervals require BOTH <=20ms absolute difference and ratio 0.8..1.25.
// Every corresponding phase in every cycle must qualify, not just averages.
export function compareCadence(driver,x11,keys) {
  const phases={};
  for(const key of keys){
    const a=driver?.[key],b=x11?.[key];
    if(!Array.isArray(a)||!Array.isArray(b)||a.length!==b.length||a.length!==(key==="nextComponents"?3:4)||
       [...a,...b].some(v=>!Number.isFinite(v)||v<0))return null;
    const matched=a.map((v,i)=>{
      const other=b[i],diff=Math.abs(other-v),ratio=v===0?Infinity:other/v;
      return diff<=8||(diff<=20&&ratio>=0.8&&ratio<=1.25);
    });
    phases[key]={driverMs:a,x11Ms:b,matched};
  }
  return {matched:Object.values(phases).every(p=>p.matched.every(Boolean)),phases};
}
export function compareArms(arms) {
  const d=arms.find(a=>a.mode==="driver"),x=arms.find(a=>a.mode==="x11");
  if(d?.status!=="observed"||x?.status!=="observed"||!sameViewport(d.viewport,x.viewport)||
     d.witness.cycles!==4||x.witness.cycles!==4||d.witness.inputs!==20||x.witness.inputs!==20||
     d.witness.arrivals!==8||x.witness.arrivals!==8||d.witness.searchFocus!==4||x.witness.searchFocus!==4)return {status:"incomplete"};
  const dm=d.trace?.fullWorkload?.percentilesMs,xm=x.trace?.fullWorkload?.percentilesMs;
  if(![dm?.p95,dm?.p99,dm?.max,xm?.p95,xm?.p99,xm?.max,d.wallWorkloadMs,x.wallWorkloadMs].every(v=>Number.isFinite(v)&&v>0)||dm.p95>dm.p99||dm.p99>dm.max||xm.p95>xm.p99||xm.p99>xm.max||!Array.isArray(d.witness.cycleMs)||!Array.isArray(x.witness.cycleMs)||d.witness.cycleMs.length!==4||x.witness.cycleMs.length!==4)return {status:"incomplete"};
  const ratio=x.witness.elapsedMs/d.witness.elapsedMs;
  const cycleRatios=x.witness.cycleMs.map((ms,i)=>ms/d.witness.cycleMs[i]);
  const hostRatio=x.wallWorkloadMs/d.wallWorkloadMs;
  // Pacing is descriptive and no tuning of this threshold changes the stock gate.
  const witnessCadence=compareCadence(d.witness.cadence,x.witness.cadence,["arrivalToFocus","focusToType","arrivalToType","key0To1","key1To2","key2To3","typeSpan","typeToClear","clearToOverviewClick","nextComponents"]);
  const hostCadence=compareCadence(d.host?.cadence,x.host?.cadence,["componentsToType","typeToClear","clearToOverview","nextComponents"]);
  if(!witnessCadence||!hostCadence)return {status:"incomplete"};
  const comparable=witnessCadence.matched&&hostCadence.matched&&Number.isFinite(ratio)&&ratio>=0.8&&ratio<=1.25&&hostRatio>=0.8&&hostRatio<=1.25&&cycleRatios.every(v=>Number.isFinite(v)&&v>=0.67&&v<=1.5);
  return {status:"observed",equivalentCycles:true,pacingComparable:comparable,elapsedRatio:ratio,hostElapsedRatio:hostRatio,cycleRatios,witnessCadence,hostCadence,
    p95DeltaMs:xm.p95-dm.p95,p99DeltaMs:xm.p99-dm.p99,maxDeltaMs:xm.max-dm.max,
    interpretation:comparable?"Comparable witnessed input cycles and approximate pacing; delivery attribution still not a product gate.":
      "Equivalent input effects but differing elapsed/pacing; frame deltas are descriptive, not isolated driver-cost attribution."};
}
export async function runNativeInputIsolation({open,close,prepare,execute,executeAsync,navigate,driverNavigate,element,api,xdo,park,catalogSize,nativeDriver=openNativeXTest}) {
  const groups=[];
  let viewport;
  const deadline=performance.now()+180000;
  for(const {surface,arms} of orders){
    if(performance.now()>deadline)break;
    const group={surface,order:arms,samples:[],comparison:{status:"incomplete"}};
    let session;
    try {
      session=await open();
      await prepare(surface,session);
      for(const mode of arms){
        if(performance.now()>deadline)break;
        const size=surface==="product"?catalogSize:null;
        const calibrated=await preflight({execute,navigate,xdo,session,catalogSize:size,park,nativeDriver});
        if(viewport)assert.ok(sameViewport(viewport,calibrated.viewport),"matched viewport required");
        else viewport=calibrated.viewport;
        try {
          group.samples.push(await capture({execute,executeAsync,driverNavigate,element,api,xdo,session,
            points:calibrated,mode,catalogSize:size,park,nativeDriver}));
        }catch(error){group.samples.push({mode,status:"incomplete",reason:error?.code==="native-cleanup-uncertain"?"native-cleanup-uncertain":"unqualified"});group.status="incomplete";break;}
      }
      group.comparison=compareArms(group.samples);
    }catch(error){group.status="incomplete";group.reason=error?.code==="native-cleanup-uncertain"?"native-cleanup-uncertain":"unqualified";}
    finally{if(session)try{await close();}catch{group.status="incomplete";}}
    groups.push(group);
    // No subsequent arm after failed close: cannot guarantee session ownership.
    if(group.status==="incomplete")break;
  }
  return {schemaVersion:1,status:groups.length===orders.length&&groups.every(g=>g.status!=="incomplete"&&g.comparison.status==="observed")?"observed":"incomplete",
    groups,plannedMinimumPhaseMs:paceMs,note:"Optional intentionally paced driver versus persistent XTest with common native clear; neither arm is stock timing. Actual phase cadence must match for attribution. Native timestamps are WebKit rAF, not physical display/production frame acceptance; stock workload and frame gate are unchanged."};
}
