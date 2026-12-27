import test from "node:test";
import assert from "node:assert/strict";
import {decodeHistoryPage,createTuningHistory,historyStorageMessage} from "../../ui/tuning-history.mjs";
import {validHistoricalReport,renderHistoricalReport} from "../../ui/inference-tuning.mjs";
const digest="a".repeat(64),profile=threads=>({settings:[{parameter:"cpuThreads",value:threads}]});
const target={id:"native-"+digest,model:"fixture/model",backend:"llamaCpp",runtime:"Synthetic pinned runtime",
  device:"Synthetic device, no GPU measurement",fingerprint:{modelReceiptSha256:digest,runtimeSha256:digest,
    hardwareSha256:digest,environmentSha256:digest},maxContextTokens:1024,observedSlotContextTokens:1024,
    modelTrainingContextTokens:2048,modelFileBytes:1024,baseline:profile(8),
    parameters:[{parameter:"cpuThreads",values:[4,8]}]};
const sample={promptTokens:128,generatedTokens:64,elapsedMs:100,firstOutputMs:20,firstTokenMs:null,
  requestTokensPerSecond:640,prefillTokensPerSecond:null,decodeTokensPerSecond:null};
const distribution=v=>({count:3,min:v,median:v,max:v});
const report={id:"tuning-1",target,workload:{pattern:"prose",promptTokens:128,generateTokens:64,repeats:3},
  cancelled:false,invalidatedProfile:false,cases:[["baseline",8],["candidate",4],["baselineRepeat",8]].map(([kind,threads])=>({
    kind,profile:profile(threads),status:"completed",reason:null,samples:Array.from({length:3},()=>({...sample})),
    effectiveContextTokens:1024,summary:{elapsedMs:distribution(100),firstOutputMs:distribution(20),firstTokenMs:null,
      requestTokensPerSecond:distribution(640),prefillTokensPerSecond:null,decodeTokensPerSecond:null},
    workerPeakRssBytes:17*1048576,comparable:true
  }))};
function row(n=1){return {version:1,archiveId:"benchmark-"+String(n).padStart(20,"0")+"-"+"b".repeat(32),
  recordedMs:n,cleanupConfirmed:true,report:structuredClone(report)};}
const listing=rows=>({reports:rows,before:null,excludedReceipts:0,storedRecords:rows.length,capacity:128});
test("exact archived page is bounded, distinct and strictly validated",()=>{
  const native=listing([row(2),row(1)]);
  assert.equal(validHistoricalReport(report),true);
  assert.deepEqual(decodeHistoryPage(native,validHistoricalReport),native);
  for(const mutate of [
    x=>x.capacity=129,x=>x.storedRecords=0,x=>x.excludedReceipts=9,x=>x.before="../other",
    x=>x.reports.reverse(),x=>x.reports[1].archiveId=x.reports[0].archiveId,x=>x.reports[0].archiveId="tuning-1",
    x=>x.reports[0].recordedMs=3,x=>x.reports[0].cleanupConfirmed="true",x=>x.reports[0].report.target.parameters=[null],
    x=>x.reports[0].report.target.fingerprint.runtimeSha256="invalid",x=>x.reports[0].report.cases[1].profile=profile(2),
    x=>x.reports[0].report.target.modelTrainingContextTokens=0x80000000,
    x=>Object.assign(x.reports[0].report.cases[1],{status:"failed",reason:"workerUnavailable",comparable:false}),
    x=>x.reports[0].report.cases[1].samples[0].elapsedMs=0,x=>x.reports[0].report.cases[1].summary.elapsedMs.median=999,
    x=>x.reports[0].report.cases[1].samples[0].promptTokens=129,x=>x.reports[0].report.cases[1].effectiveContextTokens=128,
    x=>x.reports[0].report.cancelled=true,x=>x.reports[0].report.cases[1].samples[0].requestTokensPerSecond=17,
    x=>x.reports[0].report.arbitraryOutput="synthetic"
  ]){
    const bad=structuredClone(native);mutate(bad);assert.equal(decodeHistoryPage(bad,validHistoricalReport),null);
  }
  const corrupt=listing([]);corrupt.excludedReceipts=1;corrupt.storedRecords=1;
  assert.deepEqual(decodeHistoryPage(corrupt,validHistoricalReport),corrupt);
});
test("history keeps valid partial and bounded-context neighbors after native excludes corrupt entries",()=>{
  const boundary=row(1);boundary.report.target.modelTrainingContextTokens=0x7fffffff;
  const missing=row(2);missing.report.target.modelTrainingContextTokens=null;
  const continued=row(3);
  Object.assign(continued.report.cases[1],{status:"failed",reason:"invalidEvidence",comparable:false});
  const stopped=row(4);
  stopped.report.cases[0].comparable=false;
  Object.assign(stopped.report.cases[1],{status:"failed",reason:"workerUnavailable",comparable:false});
  Object.assign(stopped.report.cases[2],{status:"skipped",reason:"workerUnavailable",samples:[],effectiveContextTokens:null,
    summary:Object.fromEntries(Object.keys(stopped.report.cases[2].summary).map(key=>[key,null])),
    workerPeakRssBytes:null,comparable:false});
  const received=listing([stopped,continued,missing,boundary]);
  received.excludedReceipts=2;received.storedRecords=6;
  assert.deepEqual(decodeHistoryPage(received,validHistoricalReport),received);
  assert.match(renderHistoricalReport(stopped),/Not comparable/);
  assert.doesNotMatch(renderHistoricalReport(stopped),/data-tuning-action|data-tuning-profile-candidate/);
});
test("historical renderer never has live profile, save, launch or review authority",()=>{
  const saved=row();
  const html=renderHistoricalReport(saved);
  assert.match(html,/Historical benchmark details/);
  assert.match(html,/No profile can be applied from history/);
  assert.match(html,/history-tradeoffs-title/);
  assert.doesNotMatch(html,/id="tuning-tradeoffs-title"|data-tuning-action|data-tuning-profile-candidate|<button/);
  saved.cleanupConfirmed=false;
  const uncertain=renderHistoricalReport(saved);
  assert.match(uncertain,/Worker cleanup was not confirmed/);
  assert.match(uncertain,/Not comparable/);
  assert.doesNotMatch(uncertain,/data-tuning-action|data-tuning-profile-candidate/);
  assert.match(historyStorageMessage("saved"),/Saved in local/);
  assert.match(historyStorageMessage("full"),/not saved/);
  assert.match(historyStorageMessage("notSaved"),/not saved/);
  assert.match(historyStorageMessage("publicationUnconfirmed"),/could not be confirmed/);
  assert.match(historyStorageMessage(undefined),/No confirmed/);
});
test("actual history controller requires deliberate current read, and discards prior visit completion",async()=>{
  const oldLocation=globalThis.location,oldDocument=globalThis.document;
  globalThis.location={hash:"#tuning"};
  globalThis.document={activeElement:null};
  function element(){
    return {hidden:false,disabled:false,dataset:{},attrs:{},innerHTML:"",textContent:"",
      setAttribute(k,v){this.attrs[k]=v;},getAttribute(k){return this.attrs[k]??null;},
      focus(){document.activeElement=this;},replaceChildren(){this.innerHTML="";},contains(){return false;},closest(){return this;}};
  }
  function root(){
    const status=element(),load=element(),prev=element(),next=element(),list=element(),detail=element(),heading=element(),inspect=element();
    load.dataset.benchmarkHistory="load";prev.dataset.benchmarkHistory="prev";next.dataset.benchmarkHistory="next";
    inspect.dataset={benchmarkHistory:"inspect",historyIndex:"0"};
    detail.hidden=true; // The actual initial markup declares a hidden detail section.
    detail.querySelector=selector=>selector==="h3"?heading:null;
    const nodes={"[data-history-status]":status,'[data-benchmark-history="load"]':load,
      '[data-benchmark-history="prev"]':prev,'[data-benchmark-history="next"]':next,
      ".tuning-history-rows":list,"[data-history-detail]":detail};
    return {open:true,innerHTML:"",status,load,prev,next,list,detail,heading,inspect,
      querySelector:s=>nodes[s],contains:n=>[load,prev,next,inspect].includes(n),
      addEventListener(_name,handler){this.clickHandler=handler;},
      click(target,trusted=true){this.clickHandler({isTrusted:trusted,target});}};
  }
  const calls=[],pending=[];
  const history=createTuningHistory({invoke:(name,args)=>{calls.push([name,args]);return new Promise(resolve=>pending.push(resolve));},
    validateReport:validHistoricalReport,renderReport:renderHistoricalReport});
  const tick=()=>new Promise(resolve=>setImmediate(resolve));
  try{
    const a=root();history.mount(a,"native");
    assert.deepEqual(calls,[]);
    a.click(a.load,false);assert.deepEqual(calls,[]);
    a.load.focus();a.click(a.load);a.click(a.load);
    assert.deepEqual(calls,[["inference_tuning_history",{request:{before:null}}]]);
    assert.equal(document.activeElement,a.load);
    pending.shift()(listing([row()]));await tick();
    assert.match(a.list.innerHTML,/Inspect benchmark receipt 1/);
    a.click(a.inspect);assert.match(a.detail.innerHTML,/Historical benchmark details/);
    assert.equal(document.activeElement,a.heading);
    assert.doesNotMatch(a.detail.innerHTML,/data-tuning-action|data-tuning-profile-candidate/);
    a.click(a.load);history.unmount();
    const b=root();history.mount(b,"native");pending.shift()(listing([row(2)]));await tick();
    assert.equal(b.list.innerHTML,"");assert.equal(b.detail.hidden,true);
    assert.equal(calls.length,2);
    b.click(b.load);pending.shift()(listing([row(3)]));await tick();
    assert.match(b.list.innerHTML,/Inspect benchmark receipt/);
    history.update("new scope");
    assert.equal(calls.length,3);
  }finally{history.unmount();globalThis.location=oldLocation;globalThis.document=oldDocument;}
});
