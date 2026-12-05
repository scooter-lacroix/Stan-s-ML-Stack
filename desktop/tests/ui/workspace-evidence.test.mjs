import assert from "node:assert/strict";
import test from "node:test";
import {scopeTarget,sameHost} from "../../ui/host-plan.mjs";
import {parseCheckReport,parseCheckResult} from "../../ui/reports.mjs";
import {observedCheck} from "../../ui/workbench.mjs";

const row={label:"Example",installed:true}, parsed={kind:"verify",detected:1,missing:0,items:[row]};
const partial={...parsed,missing:1,items:[row,{label:"Second",installed:false}]};
const seen=(outcome,report,mode="core")=>observedCheck("Verification",outcome,mode,report).inventory;
test("workspace inventory requires exact compatible command, verdict and exit status",()=>{
  assert.equal(seen({ok:true,exitCode:0},parsed).total,1);
  assert.equal(seen({ok:false,exitCode:1},partial,"enhanced").detected,1);
  for (const [outcome,report,mode] of [
    [{ok:true,exitCode:1},partial],[{ok:true,exitCode:0},partial],[{ok:false,exitCode:1},parsed],
    [{ok:false,exitCode:3},partial],[{ok:true},parsed],[{ok:true,exitCode:0,outputTruncated:true},parsed],
    [{ok:true,exitCode:0,cancelled:true},parsed],[{ok:false,exitCode:1,error:{kind:"timeout"}},partial],
    [{ok:true,exitCode:0},parsed,"build"],[{ok:true,exitCode:0},{kind:"verify",items:[],detected:0,missing:0}],
    [{ok:true,exitCode:0},{kind:"scan"}],[{ok:false,exitCode:1},null],
  ]) assert.equal(seen(outcome,report,mode),null);
});

test("duplicate or unidentified rows never become component counts or update recommendations",()=>{
  const item={component_id:"rocm",label:"ROCm",installed:true};
  const report=rows=>parseCheckReport("verify",JSON.stringify({mode:"full",items:rows,passed:rows.length,failed:0,total:rows.length,all_passed:true}));
  assert.equal(report([item,{...item,component_id:"another"}]).detected,2);
  for (const rows of [[item,item],[{...item,component_id:null}],[{...item,component_id:" rocm"}],[{...item,label:"  "}]]) assert.equal(report(rows),null);
  const update={component_id:"rocm",current_version:"1",proposed_version:"2",rationale:"Upgrade",classification:"safe",visible:true};
  const plan=rows=>parseCheckReport("scan",JSON.stringify({apply:null,summary:{status:"scan_only",scan_only:true},
    plan:{summary:{total:rows.length,safe:rows.length,guarded:0,candidate:0,experimental:0,blocked:0},plan:rows}}));
  assert.equal(plan([update]).items.length,1);
  assert.equal(plan([update,{...update,visible:false}]),null);
});

test("preserve the exact resolved host identity, never guess/truncate it or cross host scopes",()=>{
  assert.deepEqual(scopeTarget({kind:"linux"},"linux"),{kind:"linux"});
  assert.deepEqual(scopeTarget({kind:"flatpakHost"},"flatpak-host"),{kind:"flatpakHost"});
  const distro=distribution=>({kind:"wsl2",distribution});
  for (const name of ["Studio β","研究室  Work #2","é".repeat(512)]) assert.deepEqual(scopeTarget(distro(name),"wsl2"),distro(name));
  for (const raw of [null,{kind:"linux"},{kind:"wsl2"},distro(" B"),distro("A\nB"),distro("é".repeat(513)),{...distro("A"),other:"B"}]) assert.equal(scopeTarget(raw,"wsl2"),null);
  assert.equal(scopeTarget(distro("A"),"linux"),null);
  assert.equal(sameHost(distro("A"),distro("a")),false);
});

test("structured results require the real CLI exit contract",()=>{
  const verify=missing=>JSON.stringify({mode:"full",items:[{component_id:"rocm",label:"ROCm",installed:!missing}],
    total:1,passed:missing?0:1,failed:missing?1:0,all_passed:!missing});
  const scan=JSON.stringify({summary:{status:"scan_only",scan_only:true},apply:null,
    plan:{summary:{total:0,safe:0,guarded:0,candidate:0,experimental:0,blocked:0},plan:[]}});
  const benchmark=success=>JSON.stringify({name:"gpu-capability",success,execution_time_ms:0,results:{},errors:success?[]:["Unavailable"]});
  const result=(kind,code,output,expected,extra={})=>parseCheckResult(kind,{ok:code===0,exitCode:code,output,...extra},expected);
  assert.equal(result("verify",0,verify(false)).detected,1);
  assert.equal(result("verify",1,verify(true)).missing,1);
  assert.equal(result("scan",0,scan).total,0);
  assert.equal(result("benchmark",0,benchmark(true),"gpu-capability").success,true);
  assert.deepEqual(result("benchmark",1,benchmark(false),"gpu-capability").errors,["Unavailable"]);
  for (const denied of [
    result("verify",127,verify(false)),result("verify",0,verify(true)),result("verify",1,verify(false)),
    result("verify",1,verify(true),undefined,{ok:null}),result("verify",0,verify(false),"enhanced"),
    result("verify",0,verify(false),undefined,{outputTruncated:true}),
    result("verify",1,verify(true),undefined,{cancelled:true}),
    result("verify",1,verify(true),undefined,{error:{kind:"timeout"}}),
    result("scan",1,scan), result("scan",0,scan,undefined,{ok:false}),
    result("benchmark",0,benchmark(false),"gpu-capability"),result("benchmark",1,benchmark(true),"gpu-capability"),
    result("benchmark",1,benchmark(false),"tensor-core"),result("benchmark",7,benchmark(false),"gpu-capability")
  ]) assert.equal(denied,null);
});
