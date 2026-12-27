import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {decodeHistoryPage,createTuningHistory,historyStorageMessage,measuredModelReceipts} from "../../ui/tuning-history.mjs";
import {validHistoricalReport,renderHistoricalReport,renderModelHistoricalReport,compareSavedBenchmarks,renderSavedBenchmarkComparison} from "../../ui/inference-tuning.mjs";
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

function summarizeReadings(values){
  const sorted=[...values].filter(v=>v!==null).sort((a,b)=>a-b);
  if(!sorted.length)return null;
  const mid=Math.floor(sorted.length/2);
  return {count:sorted.length,min:sorted[0],max:sorted.at(-1),median:sorted.length%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2};
}
function resetCaseReadings(entry,times,{generated=64,firstToken=[null,4,null],firstOutput=[11,null,13]}={}){
  entry.samples=times.map((elapsedMs,i)=>({promptTokens:128,generatedTokens:generated,elapsedMs,
    firstOutputMs:firstOutput[i]??null,firstTokenMs:firstToken[i]??null,
    requestTokensPerSecond:generated*1000/elapsedMs,prefillTokensPerSecond:null,decodeTokensPerSecond:null}));
  entry.summary=Object.fromEntries(Object.keys(entry.summary).map(key=>[key,summarizeReadings(entry.samples.map(s=>s[key]))]));
}
function pairedRow(n,offset=0){
  const result=row(n),r=result.report;
  for(const p of [r.target.baseline,...r.cases.map(c=>c.profile)])p.settings.push({parameter:"gpuLayers",value:0});
  r.cases.forEach((c,index)=>resetCaseReadings(c,[100+offset+index,110+offset+index,90+offset+index]));
  return result;
}
test("saved comparison pairs complete distinct exact archive observations in selection order, not live run ID",()=>{
  const a=pairedRow(4,0),b=pairedRow(3,7);
  b.report.target.id="native-"+"c".repeat(64);
  b.report.cases[1].workerPeakRssBytes=null;
  assert.equal(validHistoricalReport(a.report),true);assert.equal(validHistoricalReport(b.report),true);
  const pair=compareSavedBenchmarks(b,a);
  assert.equal(pair.state,"recordedMatch");
  assert.deepEqual(pair.receipts.map(r=>r.archiveId),[b.archiveId,a.archiveId]);
  assert.equal(a.report.id,b.report.id,"Native run identity may repeat across saved records.");
  assert.equal(pair.sameGeneration,false);assert.equal(pair.effectiveContextTokens,1024);
  assert.deepEqual(pair.pairs.map(p=>p.kind),["baseline","candidate","baselineRepeat"]);
  assert.deepEqual(pair.pairs[0].observed[0].output,summarizeReadings(b.report.cases[0].samples.map(s=>s.generatedTokens*1000/s.elapsedMs)));
  assert.deepEqual(pair.pairs[0].observed[0].firstToken,{count:1,median:4,min:4,max:4});
  assert.deepEqual(pair.pairs[0].observed[0].firstText,{count:2,median:12,min:11,max:13});
  assert.equal(pair.pairs[1].observed[0].workerPeakRssBytes,null);
  const markup=renderSavedBenchmarkComparison(b,a);
  assert.match(markup,/Matching recorded conditions only; separate historical observations/);
  assert.match(markup,/Different stopped-service generations/);
  assert.match(markup,/Fixed input digests, benchmark code revision, boot\/thermal state and current scope were not established/);
  assert.match(markup,/1 observed samples/);assert.match(markup,/2 observed samples/);
  assert.match(markup,/Worker peak RSS<\/dt><dd>Not measured/);
  assert.match(markup,/Attributed VRAM<\/dt><dd>Not measured/);
  assert.match(markup,/No controlled speedup, statistical confidence, rank, recommendation, current model fit or hardware qualification follows/);
  for(const id of [a.archiveId,b.archiveId])assert.ok(markup.includes(id));
  assert.doesNotMatch(markup,/data-tuning-action|data-tuning-profile-candidate|data-model-action|<button|<form/);
  assert.equal((markup.match(/tuning-history-paired-case/g)||[]).length,3);
  const exactTies=pairedRow(5);
  assert.deepEqual(compareSavedBenchmarks(a,exactTies).pairs[0].observed.map(x=>x.output),[
    compareSavedBenchmarks(a,exactTies).pairs[0].observed[0].output,compareSavedBenchmarks(a,exactTies).pairs[0].observed[0].output]);
  assert.match(renderSavedBenchmarkComparison(a,exactTies),/equal displayed values are not evidence of equivalence/);
});
test("saved pairing fails closed on valid-but-different records, incomplete/unknown readings and malformed input",()=>{
  const good=pairedRow(5),other=pairedRow(4);
  const compare=(mutate,reason)=>{
    const b=structuredClone(other);mutate(b);
    const r=compareSavedBenchmarks(good,b);
    assert.equal(r.state,"unavailable",reason);assert.ok(r.reasons.includes(reason),JSON.stringify(r.reasons));
    assert.equal(r.pairs,undefined,reason);
    assert.doesNotMatch(renderSavedBenchmarkComparison(good,b),/tuning-history-paired-case|End-to-end request output<\/dt>/,reason);
  };
  compare(b=>b.cleanupConfirmed=false,"cleanup");
  compare(b=>{b.report.target.baseline.settings.pop();b.report.cases.forEach(c=>c.profile.settings.pop());},"unknownProfile");
  compare(b=>b.report.invalidatedProfile=true,"retiredProfile");
  compare(b=>{b.report.cancelled=true;b.report.cases.forEach(c=>c.comparable=false);},"incomplete");
  compare(b=>Object.assign(b.report.cases[1],{status:"failed",reason:"invalidEvidence",comparable:false}),"incomplete");
  compare(b=>{const c=b.report.cases[1];c.samples[0].generatedTokens=63;c.samples[0].requestTokensPerSecond=63*1000/c.samples[0].elapsedMs;
    c.summary.requestTokensPerSecond=summarizeReadings(c.samples.map(s=>s.requestTokensPerSecond));c.comparable=false;},"incomplete");
  compare(b=>b.report.target.fingerprint.modelReceiptSha256="f".repeat(64),"model");
  compare(b=>b.report.target.modelFileBytes++,"model");
  compare(b=>b.report.target.fingerprint.runtimeSha256="f".repeat(64),"runtime");
  compare(b=>b.report.target.fingerprint.hardwareSha256="f".repeat(64),"hardware");
  compare(b=>b.report.target.fingerprint.environmentSha256="f".repeat(64),"environment");
  compare(b=>b.report.target.device="Changed recorded device caption","captions");
  compare(b=>b.report.target.maxContextTokens=4096,"context");
  compare(b=>{b.report.target.observedSlotContextTokens=null;b.report.cases.forEach(c=>c.effectiveContextTokens=512);},"context");
  compare(b=>b.report.target.modelTrainingContextTokens=null,"context");
  compare(b=>b.report.workload.pattern="code","workload");
  compare(b=>{b.report.target.parameters[0].values=[2,4,8];},"roster");
  compare(b=>{b.report.target.parameters[0].values=[2,8];b.report.cases[1].profile.settings[0].value=2;},"roster");
  compare(b=>b.report.cases.splice(1,2),"roster");
  compare(b=>{b.report.cases[0].summary.requestTokensPerSecond.max+=1;},"invalidReceipt");
  compare(b=>{b.report.target.fingerprint.extra="forged";},"invalidReceipt");
  compare(b=>{b.report.target.baseline.settings[0].value=-1;b.report.cases[0].profile.settings[0].value=-1;
    b.report.cases[2].profile.settings[0].value=-1;b.report.target.parameters[0].values=[4,-1];},"invalidReceipt");
  compare(b=>{b.archiveId=good.archiveId;b.recordedMs=good.recordedMs;},"invalidReceipt");
  compare(b=>{b.archiveId="tuning-1";},"invalidReceipt");
  compare(b=>{b.archiveId+="\n";},"invalidReceipt");
  compare(b=>{b.report.id="tuning-1\n";},"invalidReceipt");
  compare(b=>{b.report.id="tuning-18446744073709551616";},"invalidReceipt");
  compare(b=>{b.report.historyStorage="saved";},"invalidReceipt");
  compare(b=>{b.cleanupConfirmed="true";},"invalidReceipt");
});
test("drift, one-token workload, baseline-only and absent timing remain separate observed facts",()=>{
  const a=pairedRow(2),b=pairedRow(1);
  resetCaseReadings(b.report.cases[2],[220,230,240]);
  const pair=compareSavedBenchmarks(a,b);assert.equal(pair.state,"recordedMatch");assert.deepEqual(pair.drift,[false,true]);
  assert.match(renderSavedBenchmarkComparison(a,b),/Baseline drift:<\/strong> Receipt B/);
  for(const r of [a.report,b.report]){
    r.workload.generateTokens=1;r.cases.splice(1);
    resetCaseReadings(r.cases[0],[100,110,90],{generated:1,firstToken:[null,null,null],firstOutput:[null,null,null]});
    r.cases[0].workerPeakRssBytes=null;
  }
  const baseline=compareSavedBenchmarks(a,b);assert.equal(baseline.state,"recordedMatch");assert.deepEqual(baseline.drift,[null,null]);
  assert.equal(baseline.pairs[0].observed[0].firstToken,null);
  assert.equal(baseline.pairs[0].observed[0].workerPeakRssBytes,null);
  a.report.target.observedSlotContextTokens=b.report.target.observedSlotContextTokens=null;
  a.report.target.modelTrainingContextTokens=b.report.target.modelTrainingContextTokens=null;
  const html=renderSavedBenchmarkComparison(a,b);
  assert.match(html,/Recorded prior worker slot<\/dt><dd>Not recorded/);
  assert.match(html,/Recorded GGUF training context<\/dt><dd>Not recorded/);
  assert.match(html,/Baseline-only receipts; no repeat baseline/);assert.match(html,/One-token requests do not measure sustained throughput/);
  assert.match(html,/Time to first observed token<\/dt><dd>Not observed/);
});
test("actual two-archive controller uses trusted distinct current-page rows, retires on refresh, scope, pending failure and disclosure closure",async()=>{
  const oldLocation=globalThis.location,oldDocument=globalThis.document;
  globalThis.location={hash:"#tuning"};globalThis.document={activeElement:null,body:{}};
  function element(){
    return {hidden:false,disabled:false,isConnected:true,dataset:{},attrs:{},innerHTML:"",textContent:"",
      setAttribute(k,v){this.attrs[k]=v;},getAttribute(k){return this.attrs[k]??null;},
      focus(){document.activeElement=this;},replaceChildren(){this.innerHTML="";},contains(){return false;},closest(){return this;}};
  }
  function root(){
    const status=element(),load=element(),prev=element(),next=element(),list=element(),detail=element(),
      compareControls=element(),compareStatus=element(),compare=element(),compareResult=element(),comparisonHeading=element(),
      inspectHeading=element(),summary=element(),outside=element(),listeners=new Map();
    for(const [node,name] of [[load,"load"],[prev,"prev"],[next,"next"],[compare,"compare-selected"]])node.dataset.benchmarkHistory=name;
    summary.closest=()=>null;summary.contains=n=>n===summary;
    detail.hidden=compareControls.hidden=compareResult.hidden=true;
    detail.querySelector=selector=>selector==="h3"?inspectHeading:null;
    compareResult.querySelector=selector=>selector==="h3"?comparisonHeading:null;
    compareResult.contains=n=>n===comparisonHeading&&!compareResult.hidden;
    compareControls.contains=n=>n===compare||n===comparisonHeading&&!compareResult.hidden;
    list.buttons=[];list.inspect=[];let listText="";
    Object.defineProperty(list,"innerHTML",{get:()=>listText,set(value){
      for(const n of [...list.buttons,...list.inspect])n.isConnected=false;
      listText=value;list.buttons=[...value.matchAll(/data-benchmark-history="select-compare" data-history-archive="([^"]+)" data-history-index="([^"]+)"/g)].map(m=>{
        const button=element();button.dataset={benchmarkHistory:"select-compare",historyArchive:m[1],historyIndex:m[2]};return button;
      });
      list.inspect=[...value.matchAll(/data-benchmark-history="inspect" data-history-index="([^"]+)"/g)].map(m=>{
        const button=element();button.dataset={benchmarkHistory:"inspect",historyIndex:m[1]};return button;
      });
    }});
    list.querySelectorAll=()=>list.buttons;
    list.contains=n=>list.buttons.includes(n)||list.inspect.includes(n);
    const nodes={"summary":summary,"[data-history-status]":status,'[data-benchmark-history="load"]':load,
      '[data-benchmark-history="prev"]':prev,'[data-benchmark-history="next"]':next,
      ".tuning-history-rows":list,"[data-history-detail]":detail,"[data-history-compare-controls]":compareControls,
      "[data-history-compare-status]":compareStatus,'[data-benchmark-history="compare-selected"]':compare,
      "[data-history-compare-result]":compareResult};
    let rootText="";
    const node={open:true,status,load,prev,next,list,detail,compare,compareStatus,compareControls,compareResult,comparisonHeading,inspectHeading,summary,outside,
      closest(){return this;},querySelector:selector=>nodes[selector],
      contains(n){return [load,prev,next,compare,comparisonHeading,inspectHeading,summary].includes(n)||list.contains(n);},
      addEventListener(name,handler,options){if(!listeners.has(name))listeners.set(name,[]);
        listeners.get(name).push({handler,signal:options.signal});},
      fire(name,event={}){for(const current of listeners.get(name)??[])if(!current.signal.aborted)current.handler(event);},
      click(target,trusted=true){this.fire("click",{isTrusted:trusted,target});}};
    Object.defineProperty(node,"innerHTML",{get:()=>rootText,set(value){rootText=value;list.innerHTML="";
      detail.innerHTML="";detail.hidden=true;compareResult.innerHTML="";compareResult.hidden=true;}});
    return node;
  }
  const calls=[],pending=[],history=createTuningHistory({invoke:(name,args)=>{calls.push([name,args]);return new Promise((resolve,reject)=>pending.push({resolve,reject}));},
    validateReport:validHistoricalReport,renderReport:renderHistoricalReport,renderComparison:renderSavedBenchmarkComparison});
  const tick=()=>new Promise(resolve=>setImmediate(resolve));
  const first=Array.from({length:8},(_,i)=>pairedRow(10-i,i));
  const page={...listing(first),before:first.at(-1).archiveId,storedRecords:9};
  const second={...listing([pairedRow(2)]),storedRecords:9};
  function selection(v,index){return v.list.buttons[index];}
  function choose(v){v.click(selection(v,0));v.click(selection(v,1));}
  try{
    const a=root();history.mount(a,"native");
    assert.equal(a.compareControls.hidden,true);assert.deepEqual(calls,[]);
    a.click(a.load);pending.shift().resolve(page);await tick();
    assert.equal(a.compareControls.hidden,false);assert.equal(a.list.buttons.length,8);
    assert.equal(a.compare.getAttribute("aria-disabled"),"true");
    a.click(selection(a,0),false);assert.match(a.compareStatus.textContent,/Choose two distinct/);
    selection(a,0).focus();a.click(selection(a,0));
    assert.equal(document.activeElement,selection(a,0));assert.match(a.compareStatus.textContent,/A: receipt 1/);
    a.click(selection(a,1));assert.equal(selection(a,2).getAttribute("aria-disabled"),"true");
    a.click(selection(a,2));assert.match(a.compareStatus.textContent,/B: receipt 2/);
    a.click(a.compare,false);assert.equal(a.compareResult.hidden,true);
    a.click(a.compare);assert.equal(a.compareResult.hidden,false);assert.match(a.compareResult.innerHTML,/Matching recorded conditions/);
    assert.equal(document.activeElement,a.comparisonHeading);
    assert.equal(calls.length,1,"Selection and rendering cannot invoke IPC");
    a.click(a.list.inspect[2]);assert.match(a.detail.innerHTML,/Historical benchmark details/);
    assert.equal(a.compareResult.hidden,false,"Existing inspector is independent");
    a.click(selection(a,1));assert.equal(a.compareResult.hidden,true);
    assert.equal(a.compare.getAttribute("aria-disabled"),"true");
    a.click(selection(a,1));a.click(a.compare);
    a.summary.focus();a.click(a.summary);a.open=false;a.fire("toggle");
    assert.equal(a.compareResult.hidden,true);a.open=true;a.fire("toggle");
    assert.match(a.compareStatus.textContent,/Choose two distinct/);
    choose(a);a.click(a.compare);a.next.focus();a.click(a.next);
    assert.equal(a.compareResult.hidden,true);assert.equal(a.compare.getAttribute("aria-disabled"),"true");
    a.compare.focus();pending.shift().resolve(second);await tick();
    assert.equal(a.compareControls.hidden,true);assert.equal(document.activeElement,a.load);
    a.click(a.prev);pending.shift().resolve(page);await tick();
    assert.equal(a.compare.getAttribute("aria-disabled"),"true");
    const detached=selection(a,0);choose(a);a.click(a.compare);a.outside.focus();
    a.click(a.load);assert.equal(document.activeElement,a.outside);assert.equal(a.compareResult.hidden,true);
    pending.shift().reject(Error("Read failed"));await tick();
    assert.equal(a.compare.getAttribute("aria-disabled"),"true");
    a.click(selection(a,0));a.click(selection(a,1));a.click(a.compare);
    assert.equal(a.compareResult.hidden,true,"Failed refresh does not restore comparison");
    a.click(a.load);pending.shift().resolve(page);await tick();
    a.click(detached);assert.match(a.compareStatus.textContent,/Choose two distinct/);
    choose(a);a.click(a.compare);a.click(a.load);const old=pending.shift();
    history.update("another scope");history.update("native");
    old.resolve(page);await tick();assert.equal(a.compareControls.hidden,true);assert.equal(a.compareResult.hidden,true);
    a.click(a.load);pending.shift().resolve(page);await tick();choose(a);a.click(a.compare);
    location.hash="#services";a.click(a.compare);history.unmount();
    location.hash="#tuning";const b=root();history.mount(b,"native");
    assert.equal(b.compareControls.hidden,true);assert.equal(b.compareResult.hidden,true);
    assert.ok(calls.every(([name])=>name==="inference_tuning_history"),JSON.stringify(calls));
  }finally{history.unmount();globalThis.location=oldLocation;globalThis.document=oldDocument;}
});
