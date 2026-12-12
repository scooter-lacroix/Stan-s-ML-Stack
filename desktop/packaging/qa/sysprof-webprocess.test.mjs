import assert from "node:assert/strict";
import {test} from "node:test";
import {parseBwrapInfo,resolveWebProcess} from "./sysprof-webprocess.mjs";

const good=()=>{
  const reaper={pid:70,parent:69,comm:"bwrap",nspid:[70,1]};
  const web={pid:71,parent:70,comm:"WebKitWebProces",nspid:[71,2],seccomp:2,filters:2,
    startTicks:"1111",exeVisible:true,exeMatched:true,exeDenied:false,mount:21,pidNS:22};
  const evidence={parent:{exeMatched:true,mapsVisible:true,mapsPinnedEngine:true,seccomp:2,filters:1},
    rows:new Map([[70,reaper],[71,web]]),outer:{mount:11,pidNS:12},onlyBundledHelper:true,
    receipts:[{child:70,mount:21,pidNS:22}]};
  return {evidence,web,reaper};
};
const opaque=row=>Object.assign(row,{exeVisible:false,exeMatched:false,exeDenied:true,mount:null,pidNS:null});

test("accepts exact owned exe only with independent nested mount, PID and seccomp",()=>{
  const {evidence,web}=good();
  evidence.receipts=[];
  const actual=resolveWebProcess(evidence);
  assert.equal(actual.identity.identityMethod,"native-proc");
  assert.notEqual(actual.identity.outerPid,actual.identity.collectorPid);
  assert.equal(actual.identity.collectorPid,2);
  assert.equal(actual.diagnostics.roleSeccompAdded,1);
  web.filters=1;
  const inheritedOnly=resolveWebProcess(evidence);
  assert.equal(inheritedOnly.identity,null);
  assert.equal(inheritedOnly.diagnostics.roleSeccompVisible,1);
  assert.equal(inheritedOnly.diagnostics.roleSeccompAdded,0);
});

test("denied proc links require the exact owned bwrap PID-1 child and only packaged helper",()=>{
  let {evidence,web}=good();
  opaque(web);
  const proof=resolveWebProcess(evidence);
  assert.equal(proof.identity.identityMethod,"webkit-bwrap-info");
  assert.equal(proof.diagnostics.roleExeDenied,1);
  for(const update of [
    e=>e.onlyBundledHelper=false,
    e=>e.receipts[0].mount=11,
    e=>e.receipts[0].child=69,
    e=>e.receipts.push({...e.receipts[0]}),
    e=>e.rows.get(70).nspid=[70,4],
    e=>e.rows.get(71).mount=23,
    e=>e.rows.get(71).exeDenied=false,
    e=>e.parent.mapsPinnedEngine=false
  ]){
    ({evidence,web}=good());
    opaque(web); update(evidence);
    assert.equal(resolveWebProcess(evidence).identity,null);
  }
});

test("an explicit wrong exe cannot become valid through receipt, seccomp or process name",()=>{
  const {evidence,web}=good();
  web.exeMatched=false;
  assert.equal(resolveWebProcess(evidence).identity,null);
});

test("role collision and absent nested namespaces retain sanitized rejection counts",()=>{
  const {evidence,web}=good();
  evidence.rows.set(72,{...web,pid:72,nspid:[72,2]});
  const collision=resolveWebProcess(evidence);
  assert.equal(collision.identity,null);
  assert.equal(collision.diagnostics.ownedRoleCount,2);
  evidence.rows.delete(72);
  Object.assign(web,{nspid:[71],mount:11,pidNS:12});
  const noNest=resolveWebProcess(evidence);
  assert.equal(noNest.identity,null);
  assert.equal(noNest.diagnostics.roleExeMatched,1);
  assert.equal(noNest.diagnostics.roleMaxNSpidDepth,1);
  assert.equal(noNest.diagnostics.roleNestedMount,0);
  assert.ok(Object.values(noNest.diagnostics).every(value=>["number","boolean"].includes(typeof value)));
});

test("reads only the documented bounded bubblewrap JSON identity",()=>{
  assert.deepEqual(parseBwrapInfo('{"child-pid":70,"mnt-namespace":21,"pid-namespace":22,"unrelated":"ignore"}'),
    {child:70,mount:21,pidNS:22});
  for(const text of ['[]','null','{"child-pid":70}', '{"child-pid":0,"mnt-namespace":21,"pid-namespace":22}',
    '{"child-pid":"70","mnt-namespace":21,"pid-namespace":22}'," ".repeat(5000)])
    assert.equal(parseBwrapInfo(text),null);
});
