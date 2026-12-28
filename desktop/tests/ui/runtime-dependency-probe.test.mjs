import assert from "node:assert/strict";
import test from "node:test";
import {mapDependencyReceipt,makeDependencyProbe} from "../../ui/runtime-dependency-probe.mjs";
const tick=()=>new Promise(resolve=>setImmediate(resolve));
function fixture(){
 const calls=[],events={};let complete,fail;
 const run=new Promise((r,j)=>{complete=r;fail=j;});
 const invoke=(name,args)=>{calls.push([name,args]);return name==="inference_runtime_dependencies"?run:Promise.resolve(true);};
 return {calls,events,complete,fail,probe:makeDependencyProbe({invoke,channel:()=>events})};
}
test("only typed loader results qualify; no path or contradictory result crosses the bridge",()=>{
 assert.deepEqual(mapDependencyReceipt({state:"resolvedAtCheck",missingDependency:null}),{kind:"resolved"});
 for(const raw of [null,[],{state:"available"},{state:"resolvedAtCheck",stdout:"ok"},
  {state:"resolvedAtCheck",missingDependency:"libhipblas.so.3"},{state:"missingRocmDependency",missingDependency:"/home/secret.so"}]){
  assert.deepEqual(mapDependencyReceipt(raw),{kind:"unconfirmed"});
 }
 assert.deepEqual(mapDependencyReceipt({state:"missingRocmDependency",missingDependency:"librocsolver.so.0"}),{kind:"missingRocm",soname:"librocsolver.so.0"});
 assert.deepEqual(mapDependencyReceipt({state:"abiVersionRejected"}),{kind:"abiRejected"});
 assert.deepEqual(mapDependencyReceipt({state:"unverified",missingDependency:null}),{kind:"abiUnknown"});
 assert.deepEqual(mapDependencyReceipt({state:"missingRocmDependency",missingDependency:null}),{kind:"missingRocm"});
 for(const soname of ["libhipblas.so.3","librocblas.so.5","libamdhip64.so.7","librocsolver.so.0","libhipblaslt.so.1","librocprofiler-register.so.0","libhsa-runtime64.so.1","libroctx64.so.4","librocroller.so.1","libamd_comgr.so.3"]){
   assert.deepEqual(mapDependencyReceipt({state:"missingRocmDependency",missingDependency:soname}),{kind:"missingRocm",soname});
 }
});
test("stop before the native id never targets other work and a late success is not accepted",async()=>{
 const f=fixture(),abort=new AbortController(),pending=f.probe(abort.signal);
 assert.equal(f.calls.length,1);assert.deepEqual(Object.keys(f.calls[0][1]),["events"]);
 abort.abort();await tick();assert.equal(f.calls.length,1);
 f.events.onmessage({id:"bad"});f.events.onmessage({id:"a".repeat(32)});f.events.onmessage({id:"b".repeat(32)});
 await tick();assert.deepEqual(f.calls.slice(1),[["inference_runtime_dependencies_cancel",{id:"a".repeat(32)}]]);
 f.complete({state:"resolvedAtCheck"});assert.deepEqual(await pending,{kind:"unconfirmed"});
 f.events.onmessage({id:"c".repeat(32)});assert.equal(f.calls.length,2);
});
test("only a confirmed native cancellation is reported as stopped",async()=>{
 for(const [error,result] of [["dependencyCheckCanceled","stopped"],["lost","unconfirmed"],["dependencyCheckBusy","busy"]]){
  const f=fixture(),a=new AbortController(),job=f.probe(a.signal);f.fail(error);
  assert.deepEqual(await job,{kind:result});
 }
 const f=fixture(),a=new AbortController();a.abort();assert.deepEqual(await f.probe(a.signal),{kind:"unconfirmed"});assert.deepEqual(f.calls,[]);
});
