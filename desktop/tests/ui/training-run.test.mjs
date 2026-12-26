import assert from "node:assert/strict";
import {test} from "node:test";
import {createTrainingRun,validTrainingJob} from "../../ui/training-run.mjs";
const ids=["a","b","c","d","e","f"].map(x=>x.repeat(32));
const facts={schema:"rusty-training-text-jsonl/v1",bytes:80,records:4,longestLineBytes:20,sha256:"a".repeat(64)};
const data=(id=ids[0],over={})=>({id,rechecked:false,...facts,...over});
const plan=(resume=false)=>({id:ids[1],jobId:ids[2],attemptId:resume?ids[4]:ids[3],datasetId:resume?ids[5]:ids[0],dataset:facts,recipe:"smollm2-cpu-v1",steps:2,resumeStep:resume?1:0});
const job=(over={})=>({jobId:ids[2],attemptId:ids[3],revision:1,phase:"preparing",steps:2,step:0,dataset:facts,loss:null,tokens:null,
  checkpointReceiptSha256:null,stateSha256:null,resultReceiptSha256:null,adapterSha256:null,error:null,priorPause:null,...over});
const flush=()=>new Promise(resolve=>setImmediate(resolve));
class Control{
  constructor(doc,container=null){this.ownerDocument=doc;this.container=container;this.hidden=false;this.textContent="";this.attrs=new Map();this.value="2";}
  setAttribute(k,v){this.attrs.set(k,v);}
  getAttribute(k){return this.attrs.get(k)??null;}
  closest(selector){assert.equal(selector,"[hidden]");return this.hidden?this:this.container?.hidden?this.container:null;}
  focus(){this.ownerDocument.activeElement=this;}
}
function dom(){
  const doc={activeElement:null},n={};
  for(const k of ["setup-plan","setup-progress","plan","job","config"])n[k]=new Control(doc);
  for(const k of ["availability","refresh","setup-review","setup-facts","setup-start","setup-discard","setup-meter","setup-detail","setup-cancel","steps","review","resume","plan-facts","start","discard","phase","progress","metrics","result","resume-note","pause","stop","status"]){
    const parent=["setup-facts","setup-start","setup-discard"].includes(k)?n["setup-plan"]:["setup-meter","setup-detail","setup-cancel"].includes(k)?n["setup-progress"]:["plan-facts","start","discard"].includes(k)?n.plan:["phase","progress","metrics","result","resume-note","pause","stop"].includes(k)?n.job:n.config;
    n[k]=new Control(doc,parent);
  }
  return {n,slot:{ownerDocument:doc,isConnected:true,innerHTML:"",querySelector(s){return n[s.slice("[data-run-".length,-1)];}}};
}
function fixture(initial="readyForReview",initialJob=null){
  const calls=[],work=[],consumed=[];
  let current=null,available=initial,observed=initialJob;
  const controller=createTrainingRun({owns:x=>x===current,channel:()=>({}),consumeDataset:id=>{consumed.push(id);controller.setDataset(null);},
    invoke:(command,args)=>{
      calls.push([command,args]);
      if(command==="training_run_status")return Promise.resolve({availability:available,job:observed});
      if(command.endsWith("_discard"))return Promise.resolve(true);
      if(command==="training_setup_cancel")return Promise.resolve(true);
      return new Promise((resolve,reject)=>work.push({command,args,resolve,reject}));
    }});
  return {calls,work,consumed,controller,attach(d){current=d?.slot??null;controller.attach(current);},
    status(a,j){available=a;observed=j;},click(d,k,trusted=true){d.n[k].focus();d.n[k].onclick({isTrusted:trusted});}};
}
test("strict job facts and verified terminal evidence",()=>{
  assert.equal(validTrainingJob(job()),true);
  for(const x of [{path:"secret"},{loss:NaN},{step:3},{phase:"completed"},{phase:"paused"},{dataset:{...facts,text:"private"}},{phase:"unknown"}])
    assert.equal(validTrainingJob(job(x)),false);
  assert.equal(validTrainingJob(job({phase:"completed",step:2,resultReceiptSha256:"d".repeat(64),adapterSha256:"e".repeat(64),stateSha256:"f".repeat(64)})),true);
});
test("one deliberate training review and start, exact progress, pause and reselection-bound resume",async()=>{
  const f=fixture(),d=dom();f.attach(d);await flush();f.controller.setDataset(data());
  f.click(d,"review",false);assert.equal(f.work.length,0);
  f.click(d,"review");assert.equal(f.work[0].command,"training_run_review");
  assert.deepEqual(f.work[0].args,{datasetId:ids[0],steps:2,resumeJobId:null});
  f.work[0].resolve(plan());await flush();
  assert.equal(d.n.plan.hidden,false);assert.equal(f.work.length,1);
  f.click(d,"start");assert.equal(f.work[1].command,"training_run_start");
  const events=f.work[1].args.events;events.onmessage(job({revision:3,phase:"training",step:1,loss:1.2,tokens:16}));
  f.work[1].resolve(job());await flush();
  assert.deepEqual(f.consumed,[ids[0]]);assert.equal(d.n.progress.value,1);
  events.onmessage(job({attemptId:ids[4],revision:99,phase:"training",step:2}));assert.equal(d.n.progress.value,1);
  f.click(d,"pause");assert.deepEqual(f.work[2].args,{jobId:ids[2],attemptId:ids[3]});
  f.work[2].resolve(job({revision:4,phase:"pausing",step:1}));await flush();
  assert.match(d.n.phase.textContent,/Pause requested/);
  const paused=job({revision:5,phase:"paused",step:1,checkpointReceiptSha256:"d".repeat(64),stateSha256:"e".repeat(64)});
  events.onmessage(paused);assert.match(d.n.phase.textContent,/verified checkpoint/);
  f.controller.setDataset(data(ids[5],{sha256:"b".repeat(64)}));f.click(d,"resume");assert.equal(f.work.length,3);
  f.controller.setDataset(data(ids[5]));f.click(d,"resume");
  assert.deepEqual(f.work[3].args,{datasetId:ids[5],steps:2,resumeJobId:ids[2]});
  f.work[3].resolve(plan(true));await flush();f.click(d,"start");
  const newEvents=f.work[4].args.events;
  newEvents.onmessage(job({attemptId:ids[4],revision:2,phase:"training",step:1}));
  f.work[4].resolve(job({attemptId:ids[4],step:1}));await flush();
  events.onmessage(job({revision:99,phase:"completed",step:2,resultReceiptSha256:"d".repeat(64),adapterSha256:"e".repeat(64),stateSha256:"f".repeat(64)}));
  assert.equal(d.n.progress.value,1);
  f.click(d,"stop");assert.deepEqual(f.work[5].args,{jobId:ids[2],attemptId:ids[4]});
  f.work[5].resolve(job({attemptId:ids[4],revision:3,phase:"stopping",step:1}));await flush();
  assert.match(d.n.phase.textContent,/Stop requested/);
  newEvents.onmessage(job({attemptId:ids[4],revision:4,phase:"stopped",step:1}));
  assert.match(d.n.phase.textContent,/worker stopped/);
});
test("unavailable cache exposes explicit review and download; cancel is not completion",async()=>{
  const f=fixture("cacheUnavailable"),d=dom();f.attach(d);await flush();f.controller.setDataset(data());
  f.click(d,"review");assert.equal(f.work.length,0);
  f.click(d,"setup-review");assert.equal(f.work[0].command,"training_setup_review");
  f.work[0].resolve({id:ids[1],facts:{state:"canPrepare",recipe:"fixed",base:"SmolLM2",runtimeLockSha256:"d".repeat(64),transferBytes:100,expandedWheelBytes:200,fileCount:49}});
  await flush();assert.equal(d.n["setup-plan"].hidden,false);
  f.click(d,"setup-start");assert.equal(f.work[1].command,"training_setup_prepare");
  f.work[1].args.events.onmessage({phase:"downloading",transferredBytes:50,totalBytes:100,completedFiles:12,totalFiles:49});
  assert.equal(d.n["setup-meter"].value,50);
  f.click(d,"setup-cancel");await flush();
  assert.match(d.n.status.textContent,/Waiting for download cleanup/);
  assert.equal(d.n["setup-progress"].hidden,false);
  f.work[1].resolve("stopped");await flush();
  assert.equal(d.n["setup-progress"].hidden,true);
  assert.equal(d.n.review.getAttribute("aria-disabled"),"true");
});
test("old review after leaving route is discarded, no stale start",async()=>{
  const f=fixture(),d=dom(),b=dom();f.attach(d);await flush();f.controller.setDataset(data());
  f.click(d,"review");f.attach(null);f.attach(b);
  f.work[0].resolve(plan());await flush();
  assert.equal(b.n.plan.hidden,true);
  assert.ok(f.calls.some(([name,args])=>name==="training_run_discard"&&args.id===ids[1]));
  f.click(b,"start");assert.equal(f.work.length,1);
});

test("uncertain cache publication needs explicit recheck, no automatic download retry",async()=>{
  const f=fixture("cacheUnavailable"),d=dom();f.attach(d);await flush();f.controller.setDataset(data());
  f.click(d,"setup-review");
  const setup={state:"canPrepare",recipe:"fixed",base:"SmolLM2",runtimeLockSha256:"d".repeat(64),transferBytes:100,expandedWheelBytes:200,fileCount:49};
  f.work[0].resolve({id:ids[1],facts:setup});await flush();f.click(d,"setup-start");
  f.work[1].resolve("publishedUnverified");await flush();
  assert.match(d.n.status.textContent,/not fully verified/);
  assert.equal(f.calls.filter(([name])=>name==="training_run_status").length,1);
  f.status("readyForReview",null);f.click(d,"refresh");await flush();
  assert.equal(d.n.review.getAttribute("aria-disabled"),"true");
  f.click(d,"setup-review");f.work[2].resolve({id:null,facts:{...setup,state:"verifiedCache"}});await flush();
  assert.equal(d.n.review.getAttribute("aria-disabled"),"false");
});

test("peer busy and unverified outcome reject every new job; exact refresh can reconcile",async()=>{
  const f=fixture("busy"),d=dom();f.attach(d);await flush();f.controller.setDataset(data());
  f.click(d,"review");assert.equal(f.work.length,0);
  assert.match(d.n.availability.textContent,/Another Desktop instance/);
  const verified=job({phase:"completed",revision:4,step:2,resultReceiptSha256:"d".repeat(64),adapterSha256:"e".repeat(64),stateSha256:"f".repeat(64)});
  f.status("recheckRequired",{...verified,phase:"failed",revision:5,error:"recordUnavailable"});f.click(d,"refresh");await flush();
  assert.match(d.n.phase.textContent,/durably confirmed/);
  f.click(d,"review");assert.equal(f.work.length,0);
  f.status("readyForReview",verified);f.click(d,"refresh");await flush();
  assert.match(d.n.phase.textContent,/completed with a verified result/);
  assert.equal(d.n.review.getAttribute("aria-disabled"),"false");
  f.status("recheckRequired",job({attemptId:ids[4],phase:"interrupted",revision:2,step:1,error:"publicationUncertain",priorPause:{producerAttemptId:ids[3],step:1,receiptSha256:"d".repeat(64),stateSha256:"e".repeat(64)}}));f.click(d,"refresh");await flush();
  assert.match(d.n["resume-note"].textContent,/Prior checkpoint SHA-256/);
  f.click(d,"review");assert.equal(f.work.length,0);
});

test("Stop refused after publication admission does not claim Stop",async()=>{
  const f=fixture("readyForReview",job({phase:"publishing",step:2})),d=dom();f.attach(d);await flush();
  f.click(d,"stop");assert.equal(f.work[0].command,"training_run_stop");
  f.work[0].reject("trainingStopNotAccepted");await flush();
  assert.match(d.n.phase.textContent,/publishing/);
  assert.match(d.n.status.textContent,/was not accepted/);
  assert.doesNotMatch(d.n.phase.textContent,/Stop requested/);
});

test("verified checkpoint remains visible even if cleanup is uncertain; cannot retire or resume",async()=>{
  const f=fixture("recheckRequired",job({phase:"paused",step:1,checkpointReceiptSha256:"d".repeat(64),stateSha256:"e".repeat(64),error:"cleanupUncertain"})),d=dom();f.attach(d);await flush();f.controller.setDataset(data());
  assert.match(d.n.result.textContent,/Checkpoint SHA-256/);
  assert.match(d.n["resume-note"].textContent,/cleanup could not be verified/);
  f.click(d,"resume");f.click(d,"stop");f.click(d,"review");assert.equal(f.work.length,0);
});

test("native status adoption of a different job retires prior channel and pending review",async()=>{
  const f=fixture(),d=dom();f.attach(d);await flush();f.controller.setDataset(data());
  f.click(d,"review");f.work[0].resolve(plan());await flush();f.click(d,"start");
  const old=f.work[1].args.events;
  old.onmessage(job({revision:2,phase:"training",step:1}));
  f.work[1].resolve(job());await flush();
  const newer=job({jobId:ids[4],attemptId:ids[5],revision:4,phase:"completed",step:2,resultReceiptSha256:"a".repeat(64),adapterSha256:"b".repeat(64),stateSha256:"c".repeat(64)});
  f.status("readyForReview",newer);f.click(d,"refresh");await flush();
  assert.match(d.n.result.textContent,/Adapter SHA-256 b{64}/);
  old.onmessage(job({revision:3,phase:"paused",step:1,checkpointReceiptSha256:"d".repeat(64),stateSha256:"e".repeat(64)}));
  assert.match(d.n.result.textContent,/Adapter SHA-256 b{64}/);
});


test("native readiness refusals prevent download and training, including changed admission",async()=>{
  for(const reason of ["checking","isolationUnavailable","isolationCleanupUncertain","spaceUnavailable","storageUnavailable"]){
    const f=fixture(reason),d=dom();f.attach(d);await flush();f.controller.setDataset(data());
    f.click(d,"setup-review");f.click(d,"review");assert.equal(f.work.length,0);
  }
  const f=fixture("cacheUnavailable"),d=dom();f.attach(d);await flush();
  f.click(d,"setup-review");f.work[0].resolve({id:ids[1],facts:{state:"canPrepare",recipe:"fixed",base:"SmolLM2",runtimeLockSha256:"d".repeat(64),transferBytes:535881881,expandedWheelBytes:943864533,fileCount:49}});
  await flush();assert.match(d.n["setup-facts"].textContent,/2[,\s\u202f]?254[,\s\u202f]?703[,\s\u202f]?623/);
  f.click(d,"setup-start");f.work[1].reject("isolationUnavailable");await flush();
  assert.match(d.n.status.textContent,/isolated worker environment/);
  f.click(d,"setup-review");f.click(d,"review");assert.equal(f.work.length,2);
});
