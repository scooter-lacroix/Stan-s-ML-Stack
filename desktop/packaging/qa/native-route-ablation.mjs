// Prospectively isolate route work from search/clear at a matched native
// cadence. This is never the stock active-frame gate or physical display proof.
import assert from "node:assert/strict";
import {performance} from "node:perf_hooks";
import {setTimeout as sleep} from "node:timers/promises";
import {openNativeXTest} from "./native-input-xtest.mjs";
import {compareCadence,geometry,samePoint,sameViewport,nativeGeometry} from "./native-input-isolation.mjs";
import {frameStats} from "./phase-trace.mjs";

const inject=(fn,...args)=>"return ("+fn.toString()+")("+args.map(a=>JSON.stringify(a)).join(",")+");";
const cycles=4;
const routes={components:"Component library",overview:"Control room"};
export const order=[
  {surface:"product",arms:["full","route-only"]},
  {surface:"simple",arms:["route-only","full"]},
  {surface:"simple",arms:["full","route-only"]},
  {surface:"product",arms:["route-only","full"]}
];
export const paceMs={components:85,type:80,clear:25,overview:110};
const phases=["components","type","clear","overview"];
const routeEvents=["click-components","arrive-components","click-overview","arrive-overview"];
const fullEvents=["click-components","arrive-components","search-focus",
  "input-0","input-1","input-2","input-3","input-4","click-overview","arrive-overview"];
const eventOrder=mode=>mode==="full"?fullEvents:mode==="route-only"?routeEvents:null;

// Only the identical untimed warm cycles are used to witness retention,
// clear filters/selection, stable root geometry and normal focus. These
// temporary references are released before any timed recorder starts.
function warmMark(surface,route,verify) {
  const view=document.getElementById("view");
  const nodes=route==="components"?(surface==="product"?[view.querySelector(".component-library")]:[view.querySelector("#catalog-search")]):Array.from(view.childNodes);
  if(!nodes.length||nodes.some(n=>!n||!n.isConnected)||!document.hasFocus()||
    document.activeElement!==view||document.querySelector("dialog[open]"))return false;
  if(route==="components"&&(document.getElementById("catalog-search")?.value!==""||
    (document.getElementById("catalog-category")?.value??"")!==""||
    document.querySelector("#catalog-list input[type=checkbox]:checked,#catalog-list [data-library-open][aria-expanded=true]")))return false;
  const pane=document.querySelector(".workbench-scroll");
  if(window.scrollX!==0||window.scrollY!==0||(pane&&(pane.scrollTop!==0||pane.scrollLeft!==0)))return false;
  if(!verify){
    (window.__rustyQaRouteWarm??={})[route]=nodes;
    return true;
  }
  const earlier=window.__rustyQaRouteWarm?.[route];
  return earlier?.length===nodes.length&&nodes.every((node,i)=>node===earlier[i]);
}
const cleanupWarm="delete window.__rustyQaRouteWarm;";
async function warm({surface,execute,navigate,park}) {
  let comp,over;
  try{
    for(const verify of [false,true]){
      await navigate("components",routes.components);
      assert.equal(await execute(inject(warmMark,surface,"components",verify)),true,"catalog warm root/filter/focus mismatch");
      const c=await execute(inject(geometry,true));
      await navigate("overview",routes.overview);
      assert.equal(await execute(inject(warmMark,surface,"overview",verify)),true,"overview warm root/focus mismatch");
      const o=await execute(inject(geometry,false));
      assert.ok(sameViewport(c,o)&&samePoint(c.components,o.components)&&samePoint(c.overview,o.overview)&&c.search,"warm geometry mismatch");
      if(verify)assert.ok(sameViewport(comp,c)&&samePoint(comp.components,c.components)&&samePoint(comp.overview,c.overview)&&samePoint(comp.search,c.search)&&sameViewport(over,o),"warm geometry changed");
      comp=c;over=o;
    }
  }finally{await execute(cleanupWarm);}
  park();
  return {viewport:{width:over.width,height:over.height,dpr:over.dpr},components:over.components,overview:over.overview,search:comp.search};
}

// The installed app is never instrumented beyond passive event/rAF
// witnesses. No geometry, layout, process or WebDriver IPC occurs
// between arming and the last host action. A hard bounded witness refuses
// incomplete events rather than sampling additional cycles.
export function startRouteRecorder(mode,ready) {
  if(window.__rustyQaRouteTrace){ready(false);return;}
  const full=mode==="full",expected=full?40:16;
  const trace={mode,events:[],frames:[],bad:false,finish:null,previous:null,handle:null,done:false,
    abort:new AbortController(),wait:null,deadline:null,start:performance.now()};
  window.__rustyQaRouteTrace=trace;
  const listen=(type,listener)=>window.addEventListener(type,listener,{passive:true,signal:trace.abort.signal});
  const put=kind=>{
    if(trace.events.length>=expected){trace.bad=true;return;}
    trace.events.push({kind,at:performance.now()});
  };
  listen("click",event=>{
    const link=event.target?.closest?.("[data-route]");
    if(!event.isTrusted||event.button!==0||!document.hasFocus()||!["components","overview"].includes(link?.dataset.route))trace.bad=true;
    else put("click-"+link.dataset.route);
  });
  listen("hashchange",event=>{
    const route=location.hash.slice(1);
    const title=route==="components"?"Component library":route==="overview"?"Control room":"";
    if(!event.isTrusted||!title||!document.hasFocus()||document.activeElement?.id!=="view"||
       document.getElementById("page-title")?.textContent!==title||
       (route==="components"&&document.getElementById("catalog-search")?.value!==""))trace.bad=true;
    else put("arrive-"+route);
  });
  listen("focusin",event=>{
    if(event.target?.id!=="catalog-search")return;
    if(!full||!event.isTrusted||location.hash!=="#components"||document.activeElement!==event.target||!document.hasFocus())trace.bad=true;
    else put("search-focus");
  });
  listen("input",event=>{
    const field=event.target;
    const index=["r","ro","roc","rocm",""].indexOf(field?.value);
    if(!full||!event.isTrusted||!document.hasFocus()||location.hash!=="#components"||
       field?.id!=="catalog-search"||field!==document.activeElement||index<0)trace.bad=true;
    else put("input-"+index);
  });
  function done(){
    if(trace.done)return;
    trace.done=true;trace.abort.abort();cancelAnimationFrame(trace.handle);clearTimeout(trace.deadline);
    trace.wait?.();
  }
  trace.end=done;
  const check=at=>{
    if(trace.previous!==null){
      trace.frames.push({at,delta:at-trace.previous});
      if(trace.frames.length>=720){trace.bad=true;done();return;}
    }
    trace.previous=at;
    if(trace.finish!==null&&trace.events.length===expected){
      const last=trace.events.at(-1).at;
      const i=trace.frames.findIndex(f=>last>f.at-f.delta&&last<=f.at);
      if(i>=0&&trace.frames.length>=i+3){done();return;}
    }
    trace.handle=requestAnimationFrame(check);
  };
  let armed=false;
  trace.deadline=setTimeout(()=>{trace.bad=true;done();if(!armed)ready(false);},15000);
  trace.handle=requestAnimationFrame(at=>{
    trace.previous=at;
    trace.handle=requestAnimationFrame(second=>{
      check(second);
      armed=true;ready(true);
    });
  });
}
export const finishRouteWork = String.raw`
const t=window.__rustyQaRouteTrace;
if(!t||t.done)return false;
t.finish=performance.now();
return true;
`;
export const takeRouteRecorder = String.raw`
const t=window.__rustyQaRouteTrace, done=arguments[0];
if(!t){done(null);return;}
const result=()=>done({mode:t.mode,events:t.events,frames:t.frames,bad:t.bad,finish:t.finish,
  end:location.hash==="#overview"&&document.activeElement?.id==="view"&&document.hasFocus()});
if(t.done)result();else {t.wait=result;setTimeout(()=>{if(!t.done){t.bad=true;t.end();}},1500);}
`;
export const cleanupRouteRecorder = String.raw`
const t=window.__rustyQaRouteTrace;
if(t){t.end();delete window.__rustyQaRouteTrace;}
`;

// Actual native onset in a full arm; actual monotonic empty slot in the
// route-only arm. Fixed minimum gaps reference the previous actual slot,
// never an optimistic nominal schedule or XTest/DOM cross-clock timestamp.
export async function pacedRouteWork({mode,native,clock=()=>process.hrtime.bigint(),pause=sleep}) {
  assert.ok(eventOrder(mode));
  const start=clock(),rows=[];
  let prior=null;
  for(let i=0;i<cycles;i++)for(const kind of phases){
    if(prior){
      const remain=prior.ns+BigInt(paceMs[prior.kind])*1000000n-clock();
      if(remain>0n)await pause(Math.ceil(Number(remain)/1e6));
    }
    const omitted=mode==="route-only"&&["type","clear"].includes(kind);
    let marks;
    if(omitted)marks=[{kind,ns:clock()}];
    else marks=await native.act(kind);
    assert.ok(Array.isArray(marks)&&marks.length===(kind==="type"&&!omitted?2:1)&&
      marks.every((m,i)=>m.kind===(kind==="type"&&!omitted&&i===0?"focus":kind)&&
        typeof m.ns==="bigint"&&m.ns>=start&&(!i||m.ns>=marks[i-1].ns)),"actual fixed-action onsets unavailable");
    const mark=marks.at(-1);
    assert.ok(!prior||mark.ns>=prior.ns);
    rows.push({kind,source:omitted?"empty":"native",at:Number(mark.ns-start)/1e6});
    prior=mark;
  }
  return rows;
}
const finite=x=>Number.isFinite(x)&&x>=0;
export function parseHost(rows,mode) {
  if(!eventOrder(mode)||!Array.isArray(rows)||rows.length!==16)return null;
  for(let i=0;i<rows.length;i++){
    const r=rows[i],kind=phases[i%4],omitted=mode==="route-only"&&["type","clear"].includes(kind);
    if(r?.kind!==kind||r.source!==(omitted?"empty":"native")||!finite(r.at)||
       (i&&r.at-rows[i-1].at<paceMs[rows[i-1].kind]-1))return null;
  }
  if(rows.at(-1).at-rows[0].at>6000)return null;
  const diff=offset=>Array.from({length:offset===3?3:4},(_,i)=>rows[i*4+offset+1].at-rows[i*4+offset].at);
  return {onsets:rows,cadence:{componentsToType:diff(0),typeToClear:diff(1),clearToOverview:diff(2),nextComponents:diff(3)}};
}

const slot=17; // same quantized interval as stock gate, diagnostic only
function adjacent(frames,at) {
  const index=frames.findIndex(f=>at>f.at-f.delta&&at<=f.at);
  if(index<0||index+2>=frames.length)return null;
  return {index,intervals:frames.slice(index,index+3).map(f=>({fromArrivalMs:f.at-f.delta-at,toArrivalMs:f.at-at,deltaMs:f.delta}))};
}
export function parseTrace(raw,mode) {
  const one=eventOrder(mode);
  if(!one||raw?.mode!==mode||raw.bad!==false||raw.end!==true||!Array.isArray(raw.events)||
    raw.events.length!==cycles*one.length||!Array.isArray(raw.frames)||raw.frames.length<3||raw.frames.length>720||
    !finite(raw.finish))return null;
  const events=raw.events,frames=raw.frames;
  if(events.some((e,i)=>e.kind!==one[i%one.length]||!finite(e.at)||(i&&e.at<events[i-1].at)||e.at>raw.finish+1500))return null;
  if(frames.some((f,i)=>!finite(f.at)||!Number.isFinite(f.delta)||f.delta<=0||
    (i&&(f.at<=frames[i-1].at||Math.abs((f.at-f.delta)-frames[i-1].at)>0.01))))return null;
  if(frames[0].at-frames[0].delta<0||frames[0].at-frames[0].delta>=events[0].at||frames.at(-1).at<events.at(-1).at||
     events.at(-1).at-events[0].at>6000||raw.finish<events[0].at)return null;
  const per=(kind,i)=>events[i*one.length+one.indexOf(kind)].at;
  const between=(a,b,count=4)=>Array.from({length:count},(_,i)=>per(b,i+(count===3?1:0))-per(a,i));
  const cadence={
    componentsClickToArrival:between("click-components","arrive-components"),
    overviewClickToArrival:between("click-overview","arrive-overview"),
    componentsToOverviewClick:between("click-components","click-overview"),
    componentsArrivalToOverview:between("arrive-components","click-overview"),
    nextComponents:between("arrive-overview","click-components",3)
  };
  if(mode==="full")Object.assign(cadence,{
    arrivalToFocus:between("arrive-components","search-focus"),
    focusToType:between("search-focus","input-0"),
    typeSpan:between("input-0","input-3"),
    typeToClear:between("input-3","input-4"),
    clearToOverview:between("input-4","click-overview")
  });
  const anchors=mode==="full"?["arrive-components","arrive-overview","input-4"]:["arrive-components","arrive-overview"];
  const windows={};
  for(const kind of anchors){
    const unique=new Set(),arrivals=[];
    for(let i=0;i<cycles;i++){
      const found=adjacent(frames,per(kind,i));
      if(!found)return null;
      for(let k=0;k<3;k++)unique.add(found.index+k);
      arrivals.push({cycle:i+1,intervals:found.intervals,missed:found.intervals.some(f=>f.deltaMs>slot)});
    }
    windows[kind]={arrivals,slowArrivals:arrivals.filter(r=>r.missed).length,
      uniqueIntervals:frameStats([...unique].map(i=>frames[i]))};
  }
  return {cadence,windows,elapsedMs:events.at(-1).at-events[0].at};
}
const common=["componentsClickToArrival","overviewClickToArrival","componentsToOverviewClick","componentsArrivalToOverview","nextComponents"];
const fullKeys=["arrivalToFocus","focusToType","typeSpan","typeToClear","clearToOverview"];
const hostKeys=["componentsToType","typeToClear","clearToOverview","nextComponents"];
export function compareSamples(a,b) {
  if(a?.status!=="observed"||b?.status!=="observed"||!eventOrder(a.mode)||!eventOrder(b.mode)||!sameViewport(a.viewport,b.viewport)||
    !Number.isFinite(a.trace?.elapsedMs)||a.trace.elapsedMs<=0||!Number.isFinite(b.trace?.elapsedMs)||b.trace.elapsedMs<=0)return {matched:false};
  const host=compareCadence(a.host?.cadence,b.host?.cadence,hostKeys);
  const browser=compareCadence(a.trace?.cadence,b.trace?.cadence,[...common,...(a.mode==="full"&&b.mode==="full"?fullKeys:[])]);
  const ratio=b.trace.elapsedMs/a.trace.elapsedMs;
  return {matched:Boolean(host?.matched&&browser?.matched&&Number.isFinite(ratio)&&ratio>=0.8&&ratio<=1.25),host,browser,browserElapsedRatio:ratio};
}
export function classify(groups) {
  if(groups.length!==order.length||groups.some((g,i)=>g.surface!==order[i].surface||
    JSON.stringify(g.order)!==JSON.stringify(order[i].arms)||g.samples?.length!==2||
    g.samples.some((s,j)=>s.mode!==g.order[j]||s.status!=="observed"||
      (s.mode==="full"?["arrive-components","arrive-overview","input-4"]:["arrive-components","arrive-overview"]).some(a=>
        !Number.isInteger(s.trace?.windows?.[a]?.slowArrivals)||s.trace.windows[a].slowArrivals<0||s.trace.windows[a].slowArrivals>4))||g.status==="incomplete"))return {status:"incomplete"};
  const comparisons=[];
  const join=(a,b,label)=>comparisons.push({label,...compareSamples(a,b)});
  const sample=(g,m)=>groups[g].samples.find(s=>s.mode===m);
  for(let i=0;i<4;i++)join(groups[i].samples[0],groups[i].samples[1],"within-"+i);
  const pairs=[[0,2],[3,1]];
  for(const [p,c] of pairs)for(const mode of ["full","route-only"])join(sample(p,mode),sample(c,mode),"cross-"+p+"-"+c+"-"+mode);
  if(comparisons.some(c=>!c.matched))return {status:"inconclusive-cadence",comparisons};
  // Repetition is required in both reversible orders and across at least two
  // of four arrivals IN EACH product arm, with no corresponding repeated
  // slow windows in its matched minimal control. This is attribution
  // guidance, not another p95/p99 release threshold.
  const repeated=(mode,anchor)=>pairs.every(([p,c])=>sample(p,mode).trace.windows[anchor].slowArrivals>=2&&
    sample(c,mode).trace.windows[anchor].slowArrivals<=1);
  const routeAnchors=["arrive-components","arrive-overview"];
  const routeRepeated=routeAnchors.filter(a=>repeated("route-only",a));
  const fullRepeated=[...routeAnchors,"input-4"].filter(a=>repeated("full",a));
  const routeQuiet=pairs.every(([p,c])=>routeAnchors.every(a=>sample(p,"route-only").trace.windows[a].slowArrivals<=1&&sample(c,"route-only").trace.windows[a].slowArrivals<=1));
  const status=routeRepeated.length?"route-reattachment-next":routeQuiet&&fullRepeated.length?"full-only-burst-or-overlap-next":"inconclusive";
  return {status,comparisons,routeRepeated,fullRepeated,routeQuiet};
}

async function capture({session,surface,mode,execute,executeAsync,navigate,park,xdo,provenance,nativeDriver}) {
  const points=await warm({surface,execute,navigate,park});
  assert.deepEqual([points.viewport.width,points.viewport.height],provenance.matched.viewport,"stock viewport mismatch");
  assert.equal(await execute("return navigator.userAgent;"),provenance.matched.userAgent,"stock browser agent mismatch");
  const before=nativeGeometry(xdo,session),security=provenance.observe(session);
  assert.ok(points.viewport.width<=before[2]+8&&points.viewport.height<=before[3]+8,"WebView/native dimensions diverge");
  const native=await nativeDriver({session,points,nativeBounds:before});
  let raw,onsets,primary;
  try{
    const start="("+startRouteRecorder.toString()+")("+JSON.stringify(mode)+",arguments[0]);";
    assert.equal(await executeAsync(start),true,"route recorder not armed");
    onsets=await pacedRouteWork({mode,native});
    assert.equal(await execute(finishRouteWork),true,"route recorder ended before host workload");
    raw=await executeAsync(takeRouteRecorder);
  }catch(error){primary=error;throw error;}
  finally{
    try{await execute(cleanupRouteRecorder);}catch(error){if(!primary)throw error;}
    finally{try{await native.close();}catch(error){if(!primary)throw error;}}
  }
  assert.deepEqual(nativeGeometry(xdo,session),before,"native geometry changed");
  assert.deepEqual(provenance.observe(session),security,"renderer role or confinement changed during measurement");
  const after=await execute(inject(geometry,false));
  assert.ok(sameViewport(after,points.viewport)&&samePoint(after.components,points.components)&&samePoint(after.overview,points.overview),"post-workload viewport or focus changed");
  assert.equal(await execute("return navigator.userAgent;"),provenance.matched.userAgent,"browser identity changed");
  park();
  const trace=parseTrace(raw,mode),host=parseHost(onsets,mode);
  assert.ok(trace&&host,"trusted workload, cadence or adjacent frames not qualified");
  return {status:"observed",mode,viewport:points.viewport,security:security.shape,host,trace};
}
export async function runNativeRouteAblation({open,close,prepare,execute,executeAsync,navigate,park,xdo,provenance,nativeDriver=openNativeXTest}) {
  const groups=[],deadline=performance.now()+130000;
  let shared;
  for(const {surface,arms} of order){
    if(performance.now()>deadline-10000)break;
    const group={surface,order:arms,samples:[],status:"incomplete"};
    let session;
    try{
      session=await open();
      await prepare(surface,session);
      for(const mode of arms){
        if(performance.now()>deadline-5000)break;
        const sample=await capture({session,surface,mode,execute,executeAsync,navigate,park,xdo,provenance,nativeDriver});
        const next={viewport:sample.viewport,security:sample.security};
        if(shared)assert.deepEqual(next,shared,"host renderer/viewport comparison not matched");
        else shared=next;
        group.samples.push(sample);
      }
      if(group.samples.length===2)group.status="observed";
    }catch(error){
      group.reason=error?.code&&error.code!=="ERR_ASSERTION"?
        "Ordinary witness unavailable ("+String(error.code).slice(0,40)+").":String(error?.message??error).slice(0,300);
    }finally{
      if(session)try{await close();}catch{group.status="incomplete";group.reason="owned session did not close";}
    }
    groups.push(group);
    // No retry, extra sample or next group after an unqualified run.
    if(group.status!=="observed")break;
  }
  const disposition=classify(groups);
  provenance.finish();
  return {schemaVersion:1,scope:"diagnostic only; stock gate unchanged",...provenance.receipt,groupOrder:order,plannedMinimumPhaseMs:paceMs,
    groups,disposition,status:disposition.status,
    note:"Relative rAF interval containing each trusted route arrival and its next two callbacks; full clear is separate. No idle sample pooling, no physical presentation claim. Match actual host and browser phase cadence before choosing the next investigation."};
}
