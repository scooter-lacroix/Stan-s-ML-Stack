import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {decodeHistoryPage,createTuningHistory,historyStorageMessage,measuredModelReceipts} from "../../ui/tuning-history.mjs";
import {validHistoricalReport,renderHistoricalReport,renderModelHistoricalReport} from "../../ui/inference-tuning.mjs";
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
  assert.match(renderHistoricalReport(stopped,1),/Not comparable/);
  assert.doesNotMatch(renderHistoricalReport(stopped,1),/data-tuning-action|data-tuning-profile-candidate/);
});
test("saved benchmarks with identical friendly metadata have distinct named landmarks and heading IDs",()=>{
  const first=row(1),second=structuredClone(first);
  second.archiveId="benchmark-"+String(second.recordedMs).padStart(20,"0")+"-"+"c".repeat(32);
  const together=[renderHistoricalReport(first,1),renderHistoricalReport(second,2)].join("");
  const sections=[...together.matchAll(/<section class="tuning-tradeoffs" aria-labelledby="([^"]+)"><h3 id="([^"]+)">([^<]+)<\/h3>/g)];
  assert.deepEqual(sections.map(match=>match.slice(1)),[
    ["history-tradeoffs-title-"+first.archiveId,"history-tradeoffs-title-"+first.archiveId,"Measured tradeoffs for saved benchmark receipt 1"],
    ["history-tradeoffs-title-"+second.archiveId,"history-tradeoffs-title-"+second.archiveId,"Measured tradeoffs for saved benchmark receipt 2"]
  ]);
  assert.equal(new Set(sections.map(match=>match[1])).size,2);
  assert.equal(new Set(sections.map(match=>match[3])).size,2);
  assert.equal((together.match(/Median output rate/g)||[]).length,first.report.cases.length+second.report.cases.length);
  assert.doesNotMatch(together,/data-tuning-action|data-tuning-profile-candidate/);
});
test("historical renderer never has live profile, save, launch or review authority",()=>{
  const saved=row();
  const html=renderHistoricalReport(saved,1);
  assert.match(html,/Historical benchmark details/);
  assert.match(html,/No profile can be applied from history/);
  assert.match(html,/history-tradeoffs-title/);
  assert.doesNotMatch(html,/id="tuning-tradeoffs-title"|data-tuning-action|data-tuning-profile-candidate|<button/);
  saved.cleanupConfirmed=false;
  const uncertain=renderHistoricalReport(saved,1);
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
    const status=element(),load=element(),prev=element(),next=element(),list=element(),detail=element(),heading=element(),inspect=element(),secondInspect=element();
    load.dataset.benchmarkHistory="load";prev.dataset.benchmarkHistory="prev";next.dataset.benchmarkHistory="next";
    inspect.dataset={benchmarkHistory:"inspect",historyIndex:"0"};
    secondInspect.dataset={benchmarkHistory:"inspect",historyIndex:"1"};
    detail.hidden=true; // The actual initial markup declares a hidden detail section.
    detail.querySelector=selector=>selector==="h3"?heading:null;
    const nodes={"[data-history-status]":status,'[data-benchmark-history="load"]':load,
      '[data-benchmark-history="prev"]':prev,'[data-benchmark-history="next"]':next,
      ".tuning-history-rows":list,"[data-history-detail]":detail};
    return {open:true,innerHTML:"",status,load,prev,next,list,detail,heading,inspect,secondInspect,
      closest(){return this;},
      querySelector:s=>nodes[s],contains:n=>[load,prev,next,inspect,secondInspect].includes(n),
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
    pending.shift()(listing([row(2),row(1)]));await tick();
    assert.match(a.list.innerHTML,/Inspect benchmark receipt 1/);
    a.click(a.inspect);assert.match(a.detail.innerHTML,/Historical benchmark details/);
    assert.equal(document.activeElement,a.heading);
    assert.doesNotMatch(a.detail.innerHTML,/data-tuning-action|data-tuning-profile-candidate/);
    assert.match(a.detail.innerHTML,/Measured tradeoffs for saved benchmark receipt 1/);
    a.click(a.secondInspect);
    assert.match(a.detail.innerHTML,/Measured tradeoffs for saved benchmark receipt 2/);
    assert.doesNotMatch(a.detail.innerHTML,/Measured tradeoffs for saved benchmark receipt 1/);
    assert.equal(document.activeElement,a.heading);
    a.click(a.load);history.unmount();
    const b=root();history.mount(b,"native");pending.shift()(listing([row(2)]));await tick();
    assert.equal(b.list.innerHTML,"");assert.equal(b.detail.hidden,true);
    assert.equal(calls.length,2);
    b.click(b.load);pending.shift()(listing([row(3)]));await tick();
    assert.match(b.list.innerHTML,/Inspect benchmark receipt/);
    history.update("new scope");
    assert.equal(calls.length,3);
    history.unmount();
    // The same controller reads exact-file observations in the Model route.
    // A new verification or discarded route invalidates the previous visit.
    location.hash="#models";
    let live=true;
    const modelHistory=createTuningHistory({invoke:(name,args)=>{calls.push([name,args]);return new Promise(resolve=>pending.push(resolve));},
      validateReport:validHistoricalReport,renderReport:renderModelHistoricalReport,
      model:{handle:"gguf-"+digest,bytes:1024},ownsView:()=>live});
    try{
      const c=root();modelHistory.mount(c,"model");
      c.click(c.load,false);assert.equal(calls.length,3);
      c.click(c.load);c.click(c.load);assert.equal(calls.length,4);
      const other=row(5);other.report.target.fingerprint.modelReceiptSha256="f".repeat(64);
      const match=row(4);
      pending.shift()(listing([other,match]));await tick();
      assert.match(c.status.textContent,/1 matching measured receipts on this page/);
      assert.match(c.list.innerHTML,/Inspect measured receipt 1/);
      assert.doesNotMatch(c.list.innerHTML,/Inspect measured receipt 2/);
      c.click(c.inspect);assert.match(c.detail.innerHTML,/Past measurements for these files/);
      c.click(c.load);assert.equal(calls.length,5);assert.equal(c.detail.hidden,true);
      live=false;pending.shift()(listing([row(1)]));await tick();
      assert.equal(c.list.innerHTML,"");assert.equal(c.detail.hidden,true);
      c.click(c.load);assert.equal(calls.length,5);
      live=true;const d=root();modelHistory.mount(d,"new verified model",true);
      assert.equal(calls.length,6);
      pending.shift()(listing([other]));await tick();
      assert.match(d.status.textContent,/No completed comparable measurements of these exact files on this page/);
      assert.equal(d.list.innerHTML,"");
      d.click(d.load);assert.equal(calls.length,7);
      const malformed=listing([row(1)]);malformed.reports[0].report.cases[0].summary.elapsedMs.median=999;
      pending.shift()(malformed);await tick();
      assert.match(d.status.textContent,/could not be read/);assert.equal(d.detail.hidden,true);
    }finally{modelHistory.unmount();}
  }finally{history.unmount();globalThis.location=oldLocation;globalThis.document=oldDocument;}
});

test("model evidence requires exact verified manifest and bytes, completed comparable samples and cleanup",()=>{
  const model={handle:"gguf-"+digest,bytes:1024};
  const same=row(8);same.report.target.model="display label is not identity";
  const different=row(7);different.report.target.fingerprint.modelReceiptSha256="d".repeat(64);
  const size=row(6);size.report.target.modelFileBytes=1025;
  const cleanup=row(5);cleanup.cleanupConfirmed=false;
  const notComparable=row(4);notComparable.report.cases.forEach(c=>c.comparable=false);
  const canceled=row(3);canceled.report.cancelled=true;canceled.report.cases.forEach(c=>c.comparable=false);
  const failed=row(2);Object.assign(failed.report.cases[1],{status:"failed",reason:"invalidEvidence",comparable:false});
  const empty=row(1);empty.report.cases[1].samples[0].generatedTokens=63;
  empty.report.cases[1].samples[0].requestTokensPerSecond=630;
  empty.report.cases[1].summary.requestTokensPerSecond.min=630;empty.report.cases[1].comparable=false;
  const raw=listing([same,different,size,cleanup,notComparable,canceled,failed,empty]);
  const page=decodeHistoryPage(raw,validHistoricalReport);
  assert.ok(page,"all excluded neighbors are individually valid historic observations");
  assert.deepEqual(measuredModelReceipts(page,model),[same]);
  for(const bad of [{handle:"gguf-"+digest,bytes:1025.5},{handle:"gguf-"+digest,bytes:0},
    {handle:digest,bytes:1024},{handle:["gguf-"+digest],bytes:1024},{handle:"gguf-"+"e".repeat(64),bytes:1024}])
    assert.deepEqual(measuredModelReceipts(page,bad),[]);
  const malformed=structuredClone(raw);malformed.reports[0].report.cases[0].summary.elapsedMs.median=101;
  assert.equal(decodeHistoryPage(malformed,validHistoricalReport),null);
  const html=renderModelHistoricalReport(same);
  assert.match(html,/Past measurements for these files/);
  assert.match(html,/neither has been matched to the current setup/);
  assert.match(html,/must not be added to the illustrative CPU budget/);
  assert.match(html,/640 tok\/s/);
  assert.match(html,/17 MiB/);
  assert.match(html,/Worker-reported context per slot/);
  assert.match(html,/CPU threads: 4/);
  assert.match(html,/Attributed VRAM<\/dt><dd>Not measured/);
  assert.doesNotMatch(html,/data-tuning-action|data-model-action|data-tuning-profile-candidate|<button/);
});

test("actual catalog measurement ownership rejects retired proof, model, route and busy state",()=>{
  const catalog=readFileSync(new URL("../../ui/model-catalog.mjs",import.meta.url),"utf8");
  const start=catalog.indexOf("  function ownsMeasure("),end=catalog.indexOf("  async function readModelHistory(",start);
  assert.ok(start>=0&&end>start);
  const make=new Function(`
    const item={handle:"gguf-"+"a".repeat(64)},proof={},root={isConnected:true,closest:()=>({dataset:{modelOwned:item.handle}})};
    const visit={item,proof,root,mount:{}};
    let measureVisit=visit,mounted=visit.mount,mountOwned=true,historyAvailable=true,refresh=false,busy=false,shown=item,checked=proof;
    const ownsMount=()=>mountOwned,refreshingInstalled=()=>refresh,transferBusy=()=>busy;
    const visibleOwnedModel=()=>shown,modelProof=()=>checked;
    ${catalog.slice(start,end)}
    return {owns:()=>ownsMeasure(visit),change(kind){
      if(kind==="visit")measureVisit={};if(kind==="mount")mounted={};if(kind==="route")mountOwned=false;
      if(kind==="unsupported")historyAvailable=false;if(kind==="refresh")refresh=true;if(kind==="busy")busy=true;
      if(kind==="removed")root.isConnected=false;if(kind==="item")shown={...item};
      if(kind==="proof")checked={...proof};if(kind==="row")root.closest=()=>({dataset:{modelOwned:"other"}});
    }};
  `);
  assert.equal(make().owns(),true);
  for(const reason of ["visit","mount","route","unsupported","refresh","busy","removed","item","proof","row"]){
    const control=make();control.change(reason);assert.equal(control.owns(),false,reason);
  }
});
