import assert from "node:assert/strict";
import test from "node:test";
import {runSearchClearIsolation} from "./native-search-clear-isolation.mjs";

function driver({rejectMutation=false,mismatched=false,rejectResult=false,failClose=false}={}) {
  const calls=[];
  let opened=0,closed=0;
  const result={status:"qualified"};
  return {calls, counts:()=>[opened,closed], options:{
    open:async()=>({number:++opened}),close:async()=>{closed++; if (failClose) throw Error("close failed");},
    prepare:async(session,scope)=>({category:scope==="all"?"":"Foundation",query:"rocm",focused:true,tally:"2 of 22 shown",
      selectedOrExpanded:false,rows:Array.from({length:22},(_,i)=>String(i)),visibleIds:["rocm","rocm-smi"],
      viewport:[1600,960],scroll:[0,0,0,0],fieldRect:[0,0,100,40],rowRects:[[10,10,200,35],[10,mismatched&&scope==="foundation"?46:45,200,35]]}),
    trial:async opts=>{
      calls.push([opts.qualifyMutations?"mutation":"clock",opts.catalogScope]);
      try{await opts.prepare();}catch(error){return {clockEvidence:{status:"unqualified",reason:String(error)},mutationQualification:{status:"unqualified",reason:String(error)}}}
      return opts.qualifyMutations?{mutationQualification:rejectMutation?{status:"unqualified",reason:"unexpected mutations"}:result}:
        {clockEvidence:rejectResult?{status:"unqualified",reason:"missing bubble"}:result};
    },
    baseline:async opts=>{calls.push(["baseline",opts.catalogScope]);await opts.prepare();return {tail:result};},
  }};
}

test("two mutation qualifications, baseline R2, matched ABBA/BAAB, baseline R2",async()=>{
  const d=driver();const report=await runSearchClearIsolation(d.options);
  assert.equal(report.status,"qualified");assert.deepEqual(d.counts(),[12,12]);
  assert.deepEqual(d.calls,[
    ["mutation","all"],["mutation","foundation"],["baseline","all"],
    ["clock","all"],["clock","foundation"],["clock","foundation"],["clock","all"],
    ["clock","foundation"],["clock","all"],["clock","all"],["clock","foundation"],
    ["baseline","all"]]);
});
test("mutation failure never starts timed trials",async()=>{
  const d=driver({rejectMutation:true});const report=await runSearchClearIsolation(d.options);
  assert.equal(report.status,"unqualified");assert.deepEqual(d.counts(),[1,1]);
  assert.equal(report.receipts[0].reason,"unexpected mutations");
});
test("mismatched row geometry refuses timed trials",async()=>{
  const d=driver({mismatched:true});const report=await runSearchClearIsolation(d.options);
  assert.equal(report.status,"unqualified");assert.deepEqual(d.counts(),[2,2]);
  assert.equal(report.receipts[1].setupQualified,false);
});
test("clock failures preserve all raw diagnostic receipts without qualifying",async()=>{
  const d=driver({rejectResult:true});const report=await runSearchClearIsolation(d.options);
  assert.equal(report.status,"unqualified");assert.deepEqual(d.counts(),[12,12]);
  assert.equal(report.receipts.filter(r=>r.reason==="missing bubble").length,8);
});
test("cleanup failure stops instead of reusing a potentially live session",async()=>{
  const d=driver({failClose:true});const report=await runSearchClearIsolation(d.options);
  assert.equal(report.status,"unqualified");assert.deepEqual(d.counts(),[1,1]);
  assert.match(report.receipts[0].reason,/session-cleanup-error/);
});
