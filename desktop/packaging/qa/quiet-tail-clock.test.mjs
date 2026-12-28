import assert from "node:assert/strict";
import test from "node:test";
import vm from "node:vm";
import {runQuietTailTrial,scoreQuietTail,scoreClockEvidence,scoreMutationQualification} from "./quiet-tail-clock.mjs";
import {scoreQuietTail as acceptedR2} from "./quiet-tail-r2.mjs";
import {readFile} from "node:fs/promises";
const manifest=JSON.parse(await readFile(new URL("../../../rusty-stack/src/core/fixtures/baseline_manifest.json",import.meta.url)));
const ids=manifest.components.map(row=>row.id);
assert.deepEqual(manifest.components.filter(row=>row.category==="Foundation").map(row=>row.id),["rocm","rocm-smi"]);
const shown=["rocm","rocm-smi"], clone=structuredClone;

function fixture(opts={}) {
  const catalogScope=opts.catalogScope??"all", foundation=catalogScope==="foundation";
  const arm=opts.arm??"clear-only", surface=opts.surface??"product";
  let now=0, next=1, callbacks=new Map(), mutations=[], observers=0, observerCreated=0, mutationReader=null;
  const listeners=[], events=[], location={hash:"#components"};
  let rows=ids.map(id=>({dataset:{libraryRow:id},hidden:!shown.includes(id)}));
  if(opts.wrongVisible) {rows[0].hidden=true;rows[2].hidden=false;}
  const field={value:"rocm",type:surface==="minimal"?"text":"search",hidden:false};
  const view={}, category={value:foundation?"Foundation":""}, tally={textContent:"2 of 22 shown",contains:node=>node===tally};
  const title={textContent:"Component library"}, list={};
  if(opts.wrongCategory)category.value="Core";
  const objects={"catalog-search":field,"catalog-category":category,"library-results-count":tally,"page-title":title,"catalog-list":list,view};
  function target(name) {return {
    addEventListener(type,callback,options){listeners.push({name,type,callback,capture:!!options?.capture});},
    removeEventListener(type,callback,capture){const index=listeners.findIndex(l=>l.name===name&&l.type===type&&l.callback===callback&&l.capture===capture);assert.ok(index>=0);listeners.splice(index,1);}
  };}
  const document=Object.assign(target("document"),{
    getElementById:id=>objects[id],activeElement:field,hidden:false,
    querySelector:()=>null,querySelectorAll:()=>rows.slice()
  });
  const window=target("window");
  const context=vm.createContext({window,document,performance:{now:()=>now},location,
    cancelAnimationFrame:id=>callbacks.delete(id),requestAnimationFrame:fn=>{callbacks.set(next,fn);return next++;},
    setTimeout:()=>1,clearTimeout:()=>{},
    MutationObserver:class {constructor(read){this.read=read;mutationReader=read;observers++;observerCreated++;}
      observe(){} takeRecords(){return mutations.splice(0);} disconnect(){observers--;}
    }});
  function dispatch(name,type,event,capture=true){for(const l of listeners.slice()) if(l.name===name&&l.type===type&&l.capture===capture) l.callback(event);}
  function frame(stamp,entry) {const first=callbacks.entries().next().value;if(!first)return;callbacks.delete(first[0]);now=entry;first[1](stamp);}
  const exec=script=>vm.runInContext("(function(){"+script+"})()",context);
  async function execAsync(script){
    const done=new Promise(resolve=>{context.done=resolve;vm.runInContext("(function(){"+script+"})(done)",context);});
    if(callbacks.size&&now===0){frame(0,0);frame(16,16);}
    return done;
  }
  function restoreRows(){
    if(surface==="product"&&!foundation){
      for(const row of rows) if(row.hidden){row.hidden=false;mutations.push({type:"attributes",target:row});}
      if(tally.textContent!=="22 of 22 shown"){tally.textContent="22 of 22 shown";mutations.push({type:"childList",target:tally});}
    }
  }
  const clear=async()=>{
    now=20;
    if(opts.preClearMutation){restoreRows();if(opts.preClearDelivered)mutationReader(mutations.splice(0));}
    if(opts.earlyCommit)dispatch("document","change",{isTrusted:true,target:field});
    field.value="";
    const event={isTrusted:true,target:field};
    dispatch("document","input",event);
    if(!opts.postClearMutation)restoreRows();
    if(opts.swapRow)rows=rows.map(row=>({...row}));
    if(opts.badMutation)mutations.push({type:"childList",target:list});
    now=opts.sameClock?20:22;
    if(!opts.missingBubble)dispatch("window","input",opts.wrongEvent?{...event}:event,false);
    if(opts.postClearMutation)restoreRows();
    if(opts.wrongCommit)dispatch("document","change",{isTrusted:true,target:category});
    if(arm==="clear-only")after();
  };
  function after(){
    for(let stamp=32;stamp<=160;stamp+=16) {
      const entry=stamp===32?40:stamp===48?49:stamp;
      frame(stamp,entry);
    }
  }
  const openOverview=async()=>{
    now=34;
    dispatch("document","change",{isTrusted:true,target:field});
    if(opts.duplicateCommit)dispatch("document","change",{isTrusted:true,target:field});
    now=35;
    dispatch("document","click",{isTrusted:true,target:{closest:()=>({dataset:{route:"overview"}})}});
    location.hash="#overview";now=36;title.textContent="Control room";document.activeElement=view;
    if(surface==="minimal")field.hidden=true;
    dispatch("window","hashchange",{isTrusted:true});after();
  };
  return {args:{owner:"offline-"+catalogScope,arm,surface,catalogScope,qualifyMutations:!!opts.qualifyMutations,
    prepare:async()=>{},execute:exec,executeAsync:execAsync,clear,openOverview},
    get cleanup(){return {listeners:listeners.length,callbacks:callbacks.size,observers,token:!!window.__rustyQaClearQuietTail}},
    get active(){return observers},get observerCreated(){return observerCreated}};
}
async function run(opts){
  const f=fixture(opts);
  const r=await runQuietTailTrial(f.args);
  assert.deepEqual(f.cleanup,{listeners:0,callbacks:0,observers:0,token:false});
  assert.equal(f.observerCreated,opts.qualifyMutations?1:0);
  return r;
}
const reports={};
for(const catalogScope of ["all","foundation"]){
  test("serialized exact "+catalogScope+" clock receipt",async()=>{
    const r=await run({catalogScope});assert.equal(r.tail.status,"qualified");
    assert.equal(r.clockEvidence.status,"qualified");assert.equal(r.clockEvidence.eventEnvelopeMs,2);
    assert.equal(r.clockEvidence.maxEntryGapMs,24);assert.equal(r.clockEvidence.maxStampGapMs,16);
    assert.equal(r.clockEvidence.firstCallbackAfterExitMs,18);
    assert.equal(r.trace.mutationCounts,null);assert.equal(r.mutationQualification,null);
    assert.equal(r.tail.actionCompletion,catalogScope==="all"?"clear-restored-catalog":"clear-unchanged-foundation");
    if(catalogScope==="all"){
      const old=acceptedR2(r.trace);assert.equal(old.status,"qualified");assert.equal(old.maxMs,r.tail.maxMs);
    }
    reports[catalogScope]=clone(r.trace);
  });
  test("separate "+catalogScope+" mutation qualification, no timing score",async()=>{
    const r=await run({catalogScope,qualifyMutations:true});assert.equal(r.tail,null);assert.equal(r.clockEvidence,null);
    assert.equal(r.mutationQualification.status,"qualified");
    assert.equal(r.mutationQualification.hiddenTransitions,catalogScope==="all"?20:0);
    assert.equal(r.mutationQualification.tallyTransitions,catalogScope==="all"?1:0);
  });
}
test("accepted R2 clear-and-Overview scope stays truthful",async()=>{
  const r=await run({arm:"clear-overview"});
  assert.equal(r.tail.status,"qualified");assert.equal(r.tail.actionCompletion,"overview-with-clear-input-only");
  assert.equal(r.clockEvidence.status,"qualified");assert.equal(acceptedR2(r.trace).maxMs,r.tail.maxMs);
});
test("accepted minimal control still records original field",async()=>{
  const r=await run({surface:"minimal"});assert.equal(r.tail.status,"qualified");
  assert.equal(r.tail.actionCompletion,"clear-retained-field");assert.equal(acceptedR2(r.trace).maxMs,r.tail.maxMs);
});
for(const [name,opts] of [["wrong initial visible rows",{wrongVisible:true}],
  ["wrong category",{wrongCategory:true}],["replacement row object",{swapRow:true}],["before-clear commit",{earlyCommit:true}],
  ["unexpected category commit",{wrongCommit:true}],["duplicate search commit",{arm:"clear-overview",duplicateCommit:true}]]){
  test(name,async()=>{const r=await run(opts);assert.equal(r.tail.status,"unqualified");assert.equal(r.clockEvidence.status,"unqualified");});
}
for(const [name,opts] of [["missing downstream bubble",{missingBubble:true}],["different event object",{wrongEvent:true}]]){
  test(name,async()=>{const r=await run(opts);assert.equal(r.tail.status,"qualified");assert.equal(r.clockEvidence.status,"unqualified");});
}
test("same-millisecond entry/bubble accepted by exact dispatch order",async()=>{
  const r=await run({sameClock:true});assert.equal(r.clockEvidence.status,"qualified");assert.equal(r.clockEvidence.eventEnvelopeMs,0);
});
test("unexpected mutation fails separate qualifier",async()=>{
  const r=await run({qualifyMutations:true,badMutation:true});assert.equal(r.mutationQualification.status,"unqualified");
  assert.equal(r.clockEvidence,null);
});
for(const [label,options] of [["pending mutation records before clear",{preClearMutation:true}],
  ["already delivered records before clear",{preClearMutation:true,preClearDelivered:true}],
  ["post-bubble mutations",{postClearMutation:true}]]){
  test("no false credit for "+label,async()=>{
    const r=await run({...options,qualifyMutations:true});
    assert.equal(r.trace.outcome.visibleCount,22);
    assert.equal(r.mutationQualification.status,"unqualified");
    assert.equal(r.clockEvidence,null);
  });
}
test("Foundation cannot be used for Overview paired arm",async()=>{
  const f=fixture({catalogScope:"foundation",arm:"clear-overview"});
  await assert.rejects(runQuietTailTrial(f.args),TypeError);
});
test("offline malformed replay controls refuse clock or action proof",()=>{
  const base=reports.all;assert.ok(base);
  for(const corrupt of [
    t=>t.callbackEntries.pop(),t=>t.callbackEntries[3]=10,t=>t.clearExitAt=null,
    t=>t.clearExitIndex++,t=>t.clearEntryIndex=1,t=>t.clearExitAt=t.outcome.at+1,t=>t.mutationCounts={},
    t=>t.callbackEntries[t.callbackEntries.length-1]=119,
    t=>t.outcome.sameRows=false,t=>t.outcome.visibleIds.pop(),t=>t.outcome.tally="2 of 22 shown",
    t=>t.outcome.fieldFocused=false,t=>t.outcome.sameTally=false,t=>t.initialVisibleIds=["rocm","pytorch"],
    t=>t.initialCategory="Foundation",t=>t.outcome.fieldType="text"
  ]) {
    const t=clone(base);corrupt(t);assert.equal(scoreClockEvidence(t).status,"unqualified");
  }
  const t=clone(reports.foundation);t.qualifyMutations=true;
  t.mutationCounts={hidden:["pytorch"],tally:0,other:0,beforeClear:0,afterClearDispatch:0};assert.equal(scoreMutationQualification(t).status,"unqualified");
});
