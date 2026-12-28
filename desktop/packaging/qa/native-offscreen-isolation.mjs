import assert from "node:assert/strict";
import {inject,catalogState,qualifyBaseline,installRules,restoreRules,assertParity,proveCandidate,comparePng} from "./offscreen-rows.mjs";
import {observeTrustedWork} from "./native-render-isolation.mjs";

const orders=[["normal","offscreen"],["offscreen","normal"]];
export const parityViewports=[
  {name:"compact",width:600,height:480},
  {name:"before-desktop",width:790,height:700},
  {name:"desktop",width:791,height:700},
  {name:"before-dock",width:1149,height:780},
  {name:"dock",width:1150,height:780},
  {name:"wide",width:1600,height:960}
];
const rowButton=id=>'#catalog-list [data-library-open="'+id+'"]';
const checkbox=id=>'#catalog-list input[data-component="'+id+'"]';
const waitFor=async (check,label)=>{
  for(let i=0;i<80;i++){const value=await check();if(value)return value;await new Promise(resolve=>setTimeout(resolve,50));}
  throw Error("Timed out: "+label);
};
const getState=execute=>execute(inject(catalogState));
const resetScroll=execute=>execute("window.scrollTo(0,0);document.querySelector('.workbench-scroll').scrollTo(0,0);return true;");
const focused=execute=>execute("return document.activeElement.id||document.activeElement.dataset.component||'';");
const clearSearch=async adapter=>{await adapter.click("#catalog-search");await adapter.key("Control+a");await adapter.key("Backspace");};
const openNeutral=async adapter=>{
  if(await adapter.execute("return location.hash;")!=="#overview")await adapter.navigate("overview","Control room");
  await adapter.navigate("components","Component library");
  await waitFor(()=>adapter.execute("return !!document.querySelector('#catalog-list > .library-row');"),"actual mounted catalog");
  await resetScroll(adapter.execute);await adapter.settle();
};
async function activeFocus(adapter,expected) {
  await waitFor(async()=>await focused(adapter.execute)===expected&&await adapter.execute(`
    const el=document.activeElement,r=el.getBoundingClientRect(),pane=document.querySelector(".workbench-scroll");
    const sc= ["auto","scroll"].includes(getComputedStyle(pane).overflowY)?pane.getBoundingClientRect():{top:0,bottom:innerHeight,left:0,right:innerWidth};
    return r.width>0&&r.height>0&&r.bottom>sc.top&&r.top<sc.bottom&&r.right>sc.left&&r.left<sc.right;
  `),"actual keyboard focus in viewport "+expected);
}
function startParityWitness() {
  if(window.__rustyQaOffscreenParity)return false;
  const controller=new AbortController(),keys={},counts={input:0,wheel:0,click:0};
  let untrusted=0;
  const listener=event=>{
    if(!event.isTrusted){untrusted++;return;}
    if(event.type==="keydown")keys[event.key]=(keys[event.key]??0)+1;
    else if(event.type==="input"&&event.target.id==="catalog-search")counts.input++;
    else if(event.type==="wheel")counts.wheel++;
    else if(event.type==="click")counts.click++;
  };
  for(const type of ["keydown","input","wheel","click"])window.addEventListener(type,listener,{capture:true,passive:true,signal:controller.signal});
  window.__rustyQaOffscreenParity={stop(){controller.abort();delete window.__rustyQaOffscreenParity;return {keys,counts,untrusted};}};
  return true;
}

// Full feature checks are outside timing. A selected hidden row is revealed
// again, and no install/review action is executed. The same trusted input
// adapter runs in WebDriver and Chromium. Screenshot proof retains exact
// raw pixels; if the renderer differs, the result is a failed parity trial.
export async function parityJourney(adapter,ids,prefix) {
  const snapshots={},images={},ax={};
  const {execute}=adapter;
  async function record(name,pixels=false) {
    await adapter.settle();
    const state=await getState(execute);assert.ok(state);
    assert.deepEqual(state.rows.map(r=>r.id),ids);
    assert.equal(state.dialogOpen,false);
    snapshots[name]=state;
    if(pixels)images[name]=await adapter.screenshot(prefix+"-"+name);
    if(adapter.ax&&["all","inspector","selected-hidden","selected-reveal","reentry"].includes(name))ax[name]=await adapter.ax(state);
  }
  await openNeutral(adapter);
  await record("all",true);
  assert.equal(await execute(inject(startParityWitness)),true);
  assert.equal(snapshots.all.rows.filter(r=>!r.hidden).length,ids.length);
  // Programmatic focus as test setup only, then every actual Tab/Shift-Tab
  // proves focusable row controls across already-offscreen content.
  const first=ids[0];
  assert.ok(await execute("document.querySelector("+JSON.stringify(rowButton(first))+").focus();return true;"));
  await activeFocus(adapter,"library-row-"+first);
  let count=0;
  for(let i=0;i<ids.length;i++){
    if(i>0){await adapter.key("Tab");await activeFocus(adapter,"library-row-"+ids[i]);count++;}
    const state=snapshots.all.rows[i];
    if(state.checkbox){await adapter.key("Tab");await activeFocus(adapter,ids[i]);count++;}
  }
  assert.ok(count>=ids.length-1,"all original row controls traversed");
  // Probe a far-down normal manifest row, not an installer/runtime action.
  const target=ids.includes("wandb")?"wandb":ids.at(-2);
  const targetRow=snapshots.all.rows.find(r=>r.id===target);
  assert.ok(targetRow?.checkbox,"selection fixture must expose real checkbox");
  // Scroll naturally through all rows; ensure actual last row reachable.
  await record("last-focus");
  assert.ok(snapshots["last-focus"].scroll.top>0);
  // A trusted Enter activates an already existing component inspector.
  await execute("document.querySelector("+JSON.stringify(rowButton(target))+").focus();return true;");
  await activeFocus(adapter,"library-row-"+target);
  await adapter.key("Enter");
  await waitFor(async()=>await focused(execute)==="library-inspector-title","inspector focus");
  await record("inspector",true);
  const opened=snapshots.inspector;
  assert.equal(opened.rows.find(r=>r.id===target).expanded,"true");
  assert.ok(opened.inspector?.title&&opened.inspector.text.length>0);
  assert.equal(opened.inspector.parent,opened.width>=1150?"library-inspector-dock":target);
  await adapter.key("Escape");await activeFocus(adapter,"library-row-"+target);
  await adapter.key("Tab");await activeFocus(adapter,target);
  await adapter.key("Space");
  await waitFor(async()=>!!(await getState(execute))?.rows.find(r=>r.id===target).selected,"selected component");
  await adapter.click("#catalog-search");await adapter.type("rocm");
  await waitFor(async()=>{const s=await getState(execute);return s?.query==="rocm"&&s.rows.filter(r=>!r.hidden).length===2;},"filtered catalog");
  await record("selected-hidden");
  assert.ok(snapshots["selected-hidden"].rows.find(r=>r.id===target).hidden&&snapshots["selected-hidden"].rows.find(r=>r.id===target).selected);
  assert.ok(snapshots["selected-hidden"].hiddenSelected.trim());
  await clearSearch(adapter);
  await waitFor(async()=>{const s=await getState(execute);return s?.query===""&&s.rows.filter(r=>!r.hidden).length===ids.length;},"restored catalog");
  await record("selected-reveal");
  assert.ok(snapshots["selected-reveal"].rows.find(r=>r.id===target).selected);
  await execute("document.querySelector("+JSON.stringify(checkbox(target))+").focus();return true;");
  await activeFocus(adapter,target);await adapter.key("Space");
  await waitFor(async()=>!(await getState(execute))?.rows.find(r=>r.id===target).selected,"cleared selection");
  await openNeutral(adapter);
  // Start with an actual component in view, even at the compact breakpoint
  // where introductory controls occupy the whole initial viewport.
  await execute("document.querySelector("+JSON.stringify(rowButton(first))+").focus();return true;");
  await activeFocus(adapter,"library-row-"+first);
  await record("wheel-start");
  const beforeWheel=snapshots["wheel-start"];
  await adapter.wheel();
  await waitFor(async()=>{const s=await getState(execute);return s?.scroll.top>beforeWheel.scroll.top;},"actual wheel scrolling");
  // Let a native smooth-scroll gesture finish; no forced position changes.
  let stable=0,last=-1;
  await waitFor(async()=>{
    const top=(await getState(execute))?.scroll.top;
    stable=top===last?stable+1:0;last=top;
    return stable>=4;
  },"wheel settled without a scroll jump");
  await record("wheel");
  assert.notDeepEqual(snapshots.wheel.viewportRows,beforeWheel.viewportRows,"real wheel changed visible catalog rows");
  await openNeutral(adapter);
  await record("reentry",true);
  assert.equal(snapshots.reentry.scroll.top,0);
  assert.equal(snapshots.reentry.focus,"view");
  const trusted=await execute("return window.__rustyQaOffscreenParity?.stop()??null;");
  assert.ok(trusted&&trusted.untrusted===0&&trusted.keys.Tab>=count&&trusted.keys.Enter>=1&&trusted.keys.Escape>=1&&
    trusted.counts.input>=2&&trusted.counts.wheel>0&&trusted.counts.click>0,"complete trusted parity actions");
  return {snapshots,images,ax,trusted,keyboardRowControls:count};
}

function compareJourney(old,next) {
  const pixels={};
  assert.equal(old.keyboardRowControls,next.keyboardRowControls);
  assert.deepEqual(Object.keys(old.snapshots),Object.keys(next.snapshots));
  for(const key of Object.keys(old.snapshots)) {
    assertParity(old.snapshots[key],next.snapshots[key]);
    proveCandidate(next.snapshots[key]);
  }
  for(const key of Object.keys(old.images)){
    pixels[key]=comparePng(old.images[key],next.images[key]);
    assert.equal(pixels[key].changedPixels,0,"native or browser screenshot differs: "+key);
  }
  assert.deepEqual(old.ax,next.ax,"accessible role/name/state tree changed");
  const accessibilityQualified=Object.keys(next.ax).length===5&&Object.values(next.ax).every(row=>row.supported);
  return {pixels,keyboardRowControls:next.keyboardRowControls,trusted:{normal:old.trusted,offscreen:next.trusted},accessibilityQualified,accessibility:next.ax,scope:"all row state, exact settled geometry, real wheel and keyboard; pixel equality"};
}

export async function runParityCase(adapter,ids,name) {
  let stage="baseline";const result={name,status:"incomplete",stage};
  try{
    const original=await parityJourney(adapter,ids,name+"-normal");
    const baseline=await getState(adapter.execute);
    const rules=qualifyBaseline(baseline,ids);
    stage="install";assert.equal(await adapter.execute(inject(installRules,rules)),true);
    await adapter.settle();
    assertParity(baseline,await getState(adapter.execute));
    const skip=proveCandidate(await getState(adapter.execute));
    stage="candidate";
    const candidate=await parityJourney(adapter,ids,name+"-offscreen");
    stage="compare";
    if(adapter.audit)await adapter.audit();
    return {...result,status:"observed",stage:undefined,skip,...compareJourney(original,candidate)};
  }catch(error){return {...result,status:"incomplete",stage,reason:String(error?.message??error).slice(0,1500)};}
  finally {
    // A partial installation or parity failure must not retain styles.
    await adapter.execute("window.__rustyQaOffscreenParity?.stop();return true;");
    if(!await adapter.execute(inject(restoreRules)))throw Error("Offscreen parity restoration failed");
    await adapter.settle();
    const restored=await getState(adapter.execute);
    if(restored)assert.ok(restored.rows.every(row=>row.contentVisibility==="visible"),"ordinary rendering restored");
  }
}

// Same already-established quantized event-cadence tolerance as the
// installed input-isolation comparator: <=8ms absolute, or <=20ms and
// ratio 0.8..1.25. Compare every corresponding ordered event inside four
// complete unchanged driver cycles. No new scheduling/input harness.
export function compareTimingCadence(normal,candidate){
  const a=normal?.events,b=candidate?.events;
  if(!Array.isArray(a)||!Array.isArray(b)||a.length!==b.length||a.length<40)return {comparable:false,reason:"event count"};
  for(const phase of ["navigation-click:components","navigation-click:overview","overview-reentry"]){
    if(a.filter(e=>e.phase===phase).length!==4||b.filter(e=>e.phase===phase).length!==4)return {comparable:false,reason:"route cycle count"};
  }
  for(const phase of ["beforeinput","input"]){
    if(a.filter(e=>e.phase===phase).length!==20||b.filter(e=>e.phase===phase).length!==20)return {comparable:false,reason:"input cycle count"};
  }
  const elapsedA=normal.phases?.observedWorkloadMs,elapsedB=candidate.phases?.observedWorkloadMs;
  if(!Number.isFinite(elapsedA)||!Number.isFinite(elapsedB)||elapsedA<=0||elapsedB<=0)return {comparable:false,reason:"elapsed workload"};
  const elapsedRatio=elapsedB/elapsedA;
  const matched=a.slice(1).map((event,i)=>{
    const x=a[i+1].at-a[i].at,y=b[i+1].at-b[i].at,diff=Math.abs(x-y),ratio=x===0?Infinity:y/x;
    return {phase:event.phase,normalMs:x,offscreenMs:y,matched:Number.isFinite(x)&&Number.isFinite(y)&&x>=0&&y>=0&&
      a[i].phase===b[i].phase&&event.phase===b[i+1].phase&&(diff<=8||(diff<=20&&ratio>=0.8&&ratio<=1.25))};
  });
  return {comparable:elapsedRatio>=0.8&&elapsedRatio<=1.25&&matched.every(row=>row.matched),elapsedRatio,matched};
}

export function summarize(samples,order){
  const normal=samples.find(row=>row.mode==="normal"),candidate=samples.find(row=>row.mode==="offscreen");
  if(normal?.status!=="observed"||candidate?.status!=="observed")return {order,status:"incomplete"};
  const a=normal.active.percentilesMs,b=candidate.active.percentilesMs;
  const cadence=compareTimingCadence(normal,candidate);
  return {order,status:cadence.comparable?"observed":"descriptive-only",cadence,normal:normal.active,offscreen:candidate.active,
    deltaMs:{p95:b.p95-a.p95,p99:b.p99-a.p99,max:b.max-a.max},skip:candidate.skip};
}

export function directionalBenefit(nativeParity,pairs){
  return nativeParity===true&&pairs.length===orders.length&&orders.every((order,i)=>
    JSON.stringify(pairs[i]?.order)===JSON.stringify(order)&&pairs[i].status==="observed"&&
    pairs[i].deltaMs.p95<0&&pairs[i].deltaMs.p99<0&&pairs[i].deltaMs.max<=0&&pairs[i].offscreen.above34Ms===0);
}

export async function runOffscreenIsolation({open,close,adapter,ids,sample}) {
  const parity=[],samples=[],pairs=[];
  // Parity happens in separate sessions; never make scroll or screenshot
  // observations while collecting frame intervals.
  for(const viewport of parityViewports){
    let session;
    try{session=await open();const io=await adapter(session,viewport);parity.push(await runParityCase(io,ids,viewport.name));}
    catch(error){parity.push({name:viewport.name,status:"incomplete",reason:String(error?.message??error).slice(0,1500)});}
    finally{if(session)await close();}
  }
  const nativeParity=parity.length===parityViewports.length&&parity.every(row=>row.status==="observed"&&row.accessibilityQualified);
  let matching;
  // Do not time an intervention whose wide actual feature/geometry parity
  // already failed. Narrow/zoom browser parity is a distinct later gate.
  if(parity.find(row=>row.name==="wide")?.status==="observed")for(const order of orders){
    const block=[];
    for(const mode of order){
      let session,io,record={mode,status:"incomplete"},stage="prepare";
      try{
        session=await open();
        io=await adapter(session,parityViewports.at(-1));
        await openNeutral(io);
        const baseline=await getState(io.execute),rules=qualifyBaseline(baseline,ids);
        stage="setup";
        if(mode==="offscreen")assert.equal(await io.execute(inject(installRules,rules)),true);
        // The same neutral route mount/reentry occurs in both arms, and
        // before recorder attachment. Exact geometry (including all rows,
        // viewport and full scroll extent) is compared outside sampling.
        await openNeutral(io);
        const observed=await getState(io.execute);
        assertParity(baseline,observed);
        if(matching)assertParity(matching,baseline);else matching=baseline;
        const skip=mode==="offscreen"?proveCandidate(observed):null;
        if(mode==="offscreen"&&(!skip.supported||skip.skip===0)) {
          record={mode,status:"ineffective",stage:"offscreen-witness",skip};
          throw Error("actual offscreen skipping was not witnessed");
        }
        await io.navigate("overview","Control room");
        stage="timing";
        assert.equal(await io.execute(inject(observeTrustedWork,ids.length,false)),true);
        const trace=await sample(session);
        const work=await io.execute("return window.__rustyQaRenderIsolation?.stop()??null;");
        assert.ok(work?.ok&&trace.processSampleCount===0);
        const active=trace.phaseTrace?.fullWorkload;
        assert.ok(active?.count>=2&&trace.phaseTrace.first180EventCoverage===1&&trace.phaseTrace.first180TimeCoverage===1&&trace.frameTimesMs?.length===180);
        const {p50,p95,p99,max}=active.percentilesMs;
        assert.ok([p50,p95,p99,max].every(Number.isFinite)&&p50>=0&&p50<=p95&&p95<=p99&&p99<=max&&
          Number.isSafeInteger(active.above34Ms)&&active.above34Ms>=0&&active.above34Ms<=active.count);
        // Witness exact row geometry and actual skipped content again after
        // the trusted workload, never during the frame sample.
        await openNeutral(io);
        const after=await getState(io.execute);
        assertParity(baseline,after);
        if(mode==="offscreen"){
          const post=proveCandidate(after);assert.ok(post.supported&&post.skip>0,"actual skipping persisted through route and filter lifecycle");
          skip.after=post.skip;
        }
        record={mode,status:"observed",skip,workload:work.proof,active,raw:trace.frameTimesMs,events:trace.observedEvents,
          phases:trace.phaseTrace};
      }catch(error){if(record.status!=="ineffective")record={mode,status:"incomplete",stage,reason:String(error?.message??error).slice(0,1500)};}
      finally{
        if(session){
          if(io)try{
            await io.execute("window.__rustyQaRenderIsolation?.stop();return true;");
            if(!await io.execute(inject(restoreRules)))throw Error("CSSOM restore");
            await openNeutral(io);
            const restored=await getState(io.execute);
            assert.ok(restored.rows.every(row=>row.contentVisibility==="visible"));
            if(record.status==="observed")record.restored=true;
          }catch{record={mode,status:"incomplete",stage:"cleanup"};}
          await close();
        }
      }
      samples.push(record);block.push(record);
    }
    pairs.push(summarize(block,order));
  }
  const observed=pairs.length===orders.length&&pairs.every(pair=>pair.status==="observed");
  const nativeDirectionalBenefit=directionalBenefit(nativeParity,pairs);
  return {schema:1,status:nativeParity&&observed?"observed":"incomplete",scope:"diagnostic only; stock gate unaffected",
    nativeParity,observed,nativeDirectionalBenefit,parity,pairs,samples,limitations:["Native rAF intervals, not a paint or physical presentation timer.",
    "Exact intrinsic measurements apply only to the disposable manifest/viewport. No production rule.",
    "Native computed role/label evidence is a sampled witness; browser accessibility tree, forced colors, reduced motion and text scaling are separate."]};
}
