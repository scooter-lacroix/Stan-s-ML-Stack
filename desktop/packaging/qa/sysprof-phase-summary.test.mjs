import assert from "node:assert/strict";
import test from "node:test";
import {summarizeRendererPhases,timedProfileStatus} from "./sysprof-phase-summary.mjs";

const group="WebKit (Web)/";
const line=(phase,ns)=>"WebKit (Web)\t"+phase+"\t"+ns+"\n";
const profile=tsv=>({profiled:true,...summarizeRendererPhases(tsv)});
const off={profiled:false,marks:null,zeroDurationMarks:null};
const signedOrder=(first,second)=>[off,first,second,off];

test("same-phase zero-duration fallback is a marker, never timed proof or a 0 ms phase",()=>{
  const zero=profile(line("PerformLayout",0)+line("PerformLayout",0));
  assert.deepEqual(zero.marks,{});
  assert.deepEqual(zero.zeroDurationMarks,{[group+"PerformLayout"]:2});
  assert.equal(timedProfileStatus(signedOrder(zero,zero),true),"untimed-markers-only");
  assert.equal(timedProfileStatus(signedOrder(zero,profile("")),true),"untimed-markers-only");
});

test("positive timings retain even sub-microsecond work; marker-only groups do not become timings",()=>{
  const mixed=profile(line("PerformLayout",0)+line("StyleRecalc",0)+line("PerformLayout",1)+line("PerformLayout",8));
  assert.deepEqual(mixed.marks,{[group+"PerformLayout"]:{count:2,p50Ms:.000001,p95Ms:.000008,p99Ms:.000008,maxMs:.000008}});
  assert.deepEqual(mixed.zeroDurationMarks,{[group+"PerformLayout"]:1,[group+"StyleRecalc"]:1});
  const otherArm=profile(line("PerformLayout",2000000));
  assert.equal(timedProfileStatus(signedOrder(mixed,otherArm),true),"observed");
});

test("one timed attempt and one untimed attempt are explicitly incomplete",()=>{
  const mixed=profile(line("RenderTreeLayout",13000000));
  const zero=profile(line("RenderTreeLayout",0));
  assert.equal(timedProfileStatus(signedOrder(mixed,zero),true),"incomplete-marks");
  assert.equal(timedProfileStatus(signedOrder(zero,mixed),true),"incomplete-marks");
});

test("no scoped rows and unknown engine maps stay distinct",()=>{
  const empty=profile("");
  assert.equal(timedProfileStatus(signedOrder(empty,empty),true),"no-allowed-marks");
  assert.equal(timedProfileStatus(signedOrder(empty,empty),false),"unsupported-phase-map");
  assert.throws(()=>timedProfileStatus([off],true),/No profiled/);
});

test("foreign class, malformed or extra fields, negative and unsafe durations are not accepted",()=>{
  for(const row of ["WebKit (UI)\tPerformLayout\t900\n","WebKit (Web)\tPerformLayout\t-1\n",
    "WebKit (Web)\tPerform Layout\t1\n","WebKit (Web)\tPerformLayout\t1\tmessage\n",
    line("PerformLayout","9007199254740992"),line("PerformLayout","00")]) {
    assert.throws(()=>summarizeRendererPhases(row),/Invalid scoped WebKit mark/);
  }
});
