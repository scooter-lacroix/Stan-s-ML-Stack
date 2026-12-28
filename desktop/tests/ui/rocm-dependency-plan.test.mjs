import assert from "node:assert/strict";
import test from "node:test";
import {createHash} from "node:crypto";
import {readFile} from "node:fs/promises";
import {readRocmReview,makeRocmReviewProbe,readRocmPreparation,makeRocmPreparationProbe} from "../../ui/rocm-dependency-plan.mjs";

const manifestBytes=await readFile(new URL("../../packaging/qa/owner-cpu-manifest.json",import.meta.url));
const manifest=JSON.parse(manifestBytes);
function fixture(){
  const packages=manifest.packages.map(([base,v,downloadBytes,installedKib,sha256])=>{
    const name=base+"-rpath7.2.1",version=v+".70201-81~24.04";
    return {pin:{name,version,architecture:"amd64",downloadBytes,installedKib,sha256,filename:"pool/main/"+base[0]+"/"+name+"/"+name+"_"+version+"_amd64.deb"},existing:"missing",observed:[]};
  });
  return {installation:"exactTransactionBrokerUnavailable",dependencies:{state:"transactionObserved",scope:"localUbuntuNobleAmd64OsNamespaceOwnerRocm721DependenciesOnly",
    ownerManifestSha256:createHash("sha256").update(manifestBytes).digest("hex"),requiredLibraryRoot:"/opt/rocm-7.2.1/lib",
    signedCatalogVerified:true,nativeResolverObserved:true,installationAuthorized:false,packages,legacyPackagesNeedingReview:[],
    proposedAmdDownloadBytes:packages.reduce((a,p)=>a+p.pin.downloadBytes,0),proposedAmdInstalledKib:packages.reduce((a,p)=>a+p.pin.installedKib,0),
    additionalPackagesNeedingReview:[],targetFreeBytes:20*1024**3,packageCacheFreeBytes:20*1024**3,sharedVolume:true}};
}
test("native review receipt remains a read-only exact plan",()=>{
  const sample=fixture(),parsed=readRocmReview(sample);
  assert.equal(parsed.packages.length,11);
  assert.equal(parsed.installationAuthorized,false);
  assert.equal(parsed.proposedAmdDownloadBytes,2598492624);
  for(const mutate of [
    r=>{r.installation="installReady";},r=>{r.dependencies.installationAuthorized=true;},
    r=>{r.dependencies.packages[0].pin.filename="/tmp/alternate.deb";},
    r=>{r.dependencies.packages[0].pin.name="unreviewed-package";},
    r=>{r.dependencies.packages[0].pin.sha256="bad";},
    r=>{r.dependencies.packages[1]=r.dependencies.packages[0];},
    r=>{r.dependencies.scope="physicalAmdHost";},r=>{r.dependencies.state="installed";},
    r=>{r.dependencies.state=["transactionObserved"];},r=>{r.dependencies.state={state:"transactionObserved"};},
    r=>{r.dependencies.proposedAmdDownloadBytes++;},
    r=>{r.dependencies.nativeResolverObserved=false;},
    r=>{r.dependencies.additionalPackagesNeedingReview=[{name:"libc6",version:"3",architecture:"amd64"}];},
    r=>{r.dependencies.command="install";},r=>{r.dependencies.signedCatalogVerified=false;},
    r=>{r.dependencies.packages[0].pin.installedKib=Number.MAX_SAFE_INTEGER;},
    r=>{r.dependencies.packages[0].observed=[{name:r.dependencies.packages[0].pin.name,architecture:"amd64",version:"old",configured:true}];}
  ]){const bad=fixture();mutate(bad);assert.equal(readRocmReview(bad),null);}
  const stock=fixture();stock.dependencies.state="additionalPackagesNeedReview";
  stock.dependencies.additionalPackagesNeedingReview=[{name:"pciutils",version:"1",architecture:"amd64"}];
  assert.equal(readRocmReview(stock).state,"additionalPackagesNeedReview");
});
const mutateAndReject=mutate=>{const sample=fixture();mutate(sample.dependencies);assert.equal(readRocmReview(sample),null);};
test("every fixed pin field agrees with the exact manifest, not merely its shape or adjusted totals",()=>{
  const sample=fixture();
  assert.equal(readRocmReview(sample).packages.length,manifest.packages.length);
  for(let i=0;i<manifest.packages.length;i++){
    mutateAndReject(d=>{d.packages[i].pin.sha256="f".repeat(64);});
    mutateAndReject(d=>{const p=d.packages[i].pin;p.version="99.99.70201-81~24.04";p.filename="pool/main/"+p.name[0]+"/"+p.name+"/"+p.name+"_"+p.version+"_amd64.deb";});
    mutateAndReject(d=>{d.packages[i].pin.downloadBytes--;d.proposedAmdDownloadBytes--;});
    mutateAndReject(d=>{d.packages[i].pin.installedKib--;d.proposedAmdInstalledKib--;});
  }
});
test("native disk tuple is all-or-none and an observed transaction meets the exact volume budget",()=>{
  mutateAndReject(d=>{d.targetFreeBytes=null;d.packageCacheFreeBytes=null;d.sharedVolume=null;});
  mutateAndReject(d=>{d.targetFreeBytes=0;d.packageCacheFreeBytes=0;});
  for(const field of ["targetFreeBytes","packageCacheFreeBytes","sharedVolume"]){
    mutateAndReject(d=>{d[field]=null;});
  }
  const shared=fixture(),d=shared.dependencies;
  const required=Math.max(manifest.minimumFreeBytes,d.proposedAmdInstalledKib*1024+d.proposedAmdDownloadBytes);
  d.targetFreeBytes=d.packageCacheFreeBytes=required;
  assert.ok(readRocmReview(shared));
  d.packageCacheFreeBytes--;
  assert.equal(readRocmReview(shared),null);
  const split=fixture(),v=split.dependencies;
  v.sharedVolume=false;v.targetFreeBytes=v.proposedAmdInstalledKib*1024;v.packageCacheFreeBytes=v.proposedAmdDownloadBytes;
  assert.ok(readRocmReview(split));
  v.targetFreeBytes--;
  assert.equal(readRocmReview(split),null);
  v.state="insufficientDisk";v.nativeResolverObserved=false;
  assert.equal(readRocmReview(split).state,"insufficientDisk");
  v.targetFreeBytes++;
  assert.equal(readRocmReview(split),null);
  v.state="transactionObserved";v.nativeResolverObserved=true;v.packageCacheFreeBytes--;
  assert.equal(readRocmReview(split),null);
  const partial=fixture(),p=partial.dependencies,first=p.packages[0];
  first.existing="exactPackage";first.observed=[{name:first.pin.name,architecture:"amd64",version:first.pin.version,configured:true}];
  p.proposedAmdDownloadBytes-=first.pin.downloadBytes;p.proposedAmdInstalledKib-=first.pin.installedKib;
  p.targetFreeBytes=p.packageCacheFreeBytes=manifest.minimumFreeBytes;
  assert.ok(readRocmReview(partial));
  p.targetFreeBytes--;
  assert.equal(readRocmReview(partial),null);
});
test("native package disposition follows the actual inventory and no early state claims a plan",()=>{
  mutateAndReject(d=>{d.state="existingConflict";d.nativeResolverObserved=false;d.packages[0].existing="conflict";d.targetFreeBytes=d.packageCacheFreeBytes=null;d.sharedVolume=null;});
  mutateAndReject(d=>{d.state="existingConflict";d.nativeResolverObserved=false;const row=d.packages[0];row.existing="conflict";row.observed=[{name:row.pin.name,architecture:"amd64",version:row.pin.version,configured:true}];d.targetFreeBytes=d.packageCacheFreeBytes=null;d.sharedVolume=null;});
  const present=fixture(),d=present.dependencies;
  for(const row of d.packages){row.existing="exactPackage";row.observed=[{name:row.pin.name,architecture:"amd64",version:row.pin.version,configured:true}];}
  d.proposedAmdDownloadBytes=d.proposedAmdInstalledKib=0;d.state="presentNeedsLoaderCheck";d.nativeResolverObserved=false;
  d.targetFreeBytes=d.packageCacheFreeBytes=d.sharedVolume=null;
  assert.ok(readRocmReview(present));
  d.targetFreeBytes=d.packageCacheFreeBytes=1;d.sharedVolume=true;
  assert.equal(readRocmReview(present),null);
});
test("valid early and late native failure dispositions remain truthful and readable",()=>{
  const early=["unsupportedHost","hostEvidenceUnavailable","canceled","catalogUnavailable","catalogRejected","inventoryUnavailable","snapshotChanged"];
  for(const state of early){
    const r=fixture(),d=r.dependencies;
    Object.assign(d,{state,signedCatalogVerified:false,nativeResolverObserved:false,packages:[],proposedAmdDownloadBytes:0,
      proposedAmdInstalledKib:0,targetFreeBytes:null,packageCacheFreeBytes:null,sharedVolume:null});
    assert.equal(readRocmReview(r).state,state);
  }
  for(const state of ["catalogRejected","inventoryUnavailable","snapshotChanged","resolverUnavailable","localCatalogMismatch","existingConflict"]){
    const r=fixture();r.dependencies.state=state;r.dependencies.nativeResolverObserved=false;
    assert.equal(readRocmReview(r).state,state);
  }
  for(const state of ["existingTreeNeedsReview","hostEvidenceUnavailable"]){
    const r=fixture();Object.assign(r.dependencies,{state,nativeResolverObserved:false,targetFreeBytes:null,packageCacheFreeBytes:null,sharedVolume:null});
    assert.equal(readRocmReview(r).state,state);
  }
  const conflict=fixture(),d=conflict.dependencies,row=d.packages[0];
  row.existing="conflict";row.observed=[{name:row.pin.name,architecture:"amd64",version:"0.0.1",configured:true}];
  Object.assign(d,{state:"existingConflict",nativeResolverObserved:false,targetFreeBytes:null,packageCacheFreeBytes:null,sharedVolume:null,
    proposedAmdInstalledKib:d.proposedAmdInstalledKib-row.pin.installedKib,proposedAmdDownloadBytes:d.proposedAmdDownloadBytes-row.pin.downloadBytes});
  assert.equal(readRocmReview(conflict).state,"existingConflict");
});
function defer(){let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b;});return {promise,resolve,reject};}
const tick=()=>new Promise(resolve=>setImmediate(resolve));
test("abort before native ID, exactly one stop request, late success suppressed",async()=>{
  const call=defer(),requests=[],start=new AbortController();
  let events;
  const probe=makeRocmReviewProbe({channel:()=>({}),invoke:(cmd,args)=>{
    requests.push([cmd,args]);
    if(cmd==="inference_rocm_dependency_review"){events=args.events;return call.promise;}
    return Promise.resolve(true);
  }});
  const pending=probe(start.signal);
  start.abort();await tick();
  assert.equal(requests.length,1);assert.deepEqual(Object.keys(requests[0][1]),["events"]);
  const id="ab".repeat(16);
  events.onmessage({id:"invalid"});events.onmessage({id,extra:"invalid"});await tick();assert.equal(requests.length,1);
  events.onmessage({id});events.onmessage({id});await tick();
  assert.deepEqual(requests.slice(1),[["inference_rocm_dependency_review_cancel",{id}]]);
  call.resolve(fixture());assert.deepEqual(await pending,{kind:"unconfirmed"});
  await tick();assert.equal(requests.length,2);
});
test("reported native Stop is distinct from acknowledgment and stale receipts",async()=>{
  const request=defer(),cancel=new AbortController();
  let events;const calls=[];
  const probe=makeRocmReviewProbe({channel:()=>({}),invoke:(cmd,args)=>{
    calls.push([cmd,args]);if(cmd==="inference_rocm_dependency_review"){events=args.events;return request.promise;}
    return Promise.resolve(true);
  }});
  const pending=probe(cancel.signal);events.onmessage({id:"cd".repeat(16)});cancel.abort();await tick();
  let settled=false;pending.then(()=>{settled=true;});await tick();assert.equal(settled,false);
  request.reject("rocmReviewCanceled");assert.deepEqual(await pending,{kind:"stopped"});
  const next=makeRocmReviewProbe({channel:()=>({}),invoke:async(cmd,args)=>{
    assert.equal(cmd,"inference_rocm_dependency_review");assert.deepEqual(Object.keys(args),["events"]);
    return fixture();
  }});
  assert.equal((await next(new AbortController().signal)).kind,"receipt");
});

test("only an exact transaction receipt can expose a one-use preparation ID",()=>{
  const ready=fixture();ready.installation="exactArchivePreparationAvailable";ready.preparationId="a".repeat(32);
  assert.equal(readRocmReview(ready).installationAuthorized,false);
  for(const mutate of [
    r=>delete r.preparationId,r=>r.preparationId="wrong",r=>r.installation="exactTransactionBrokerUnavailable",
    r=>r.dependencies.installationAuthorized=true,
    r=>{r.dependencies.state="additionalPackagesNeedReview";r.dependencies.additionalPackagesNeedingReview=[{name:"pciutils",version:"1",architecture:"amd64"}];},
    r=>r.command="pkexec",r=>r.preparationId="/tmp/helper"
  ]){const bad=structuredClone(ready);mutate(bad);assert.equal(readRocmReview(bad),null);}
});
test("preparation outcomes cannot claim installation or unknown success",()=>{
  const verified={result:"exactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled",installed:false};
  assert.equal(readRocmPreparation(verified),verified.result);
  assert.equal(readRocmPreparation({result:"completedBeforeStop",installed:false}),"completedBeforeStop");
  for(const v of [{...verified,installed:true},{...verified,command:"install"},{...verified,result:[verified.result]},{...verified,result:{result:verified.result}},{result:"installed",installed:false},null]){
    assert.equal(readRocmPreparation(v),null);
  }
});
test("Stop submits only same native review ID and waits for actual result",async()=>{
  const id="e".repeat(32),calls=[];
  let release;const held=new Promise(r=>{release=r;});
  const probe=makeRocmPreparationProbe({invoke:(cmd,args)=>{
    calls.push([cmd,args]);
    if(cmd==="inference_rocm_dependency_prepare")return held;
    return Promise.resolve(true);
  }});
  const stop=new AbortController();let settled=false;
  const job=probe(id,stop.signal).then(r=>{settled=true;return r;});
  stop.abort();await Promise.resolve();await Promise.resolve();
  assert.equal(settled,false);
  assert.deepEqual(calls,[["inference_rocm_dependency_prepare",{id}],["inference_rocm_dependency_prepare_cancel",{id}]]);
  release({result:"archiveStageCleanupUncertain",installed:false});
  assert.deepEqual(await job,{kind:"preparation",result:"archiveStageCleanupUncertain"});
});
test("late success after requested Stop is explicitly completed-before-Stop",async()=>{
  const id="b".repeat(32);let release;const held=new Promise(r=>{release=r;});
  const stop=new AbortController();
  const probe=makeRocmPreparationProbe({invoke:cmd=>cmd==="inference_rocm_dependency_prepare"?held:Promise.resolve(true)});
  const job=probe(id,stop.signal);stop.abort();
  release({result:"exactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled",installed:false});
  assert.deepEqual(await job,{kind:"preparation",result:"completedBeforeStop"});
});
test("abandoned read-only review discards an acquired but never displayed preparation ID",async()=>{
  const id="c".repeat(32),ready=fixture();ready.installation="exactArchivePreparationAvailable";ready.preparationId=id;
  let release;const held=new Promise(r=>{release=r;});const calls=[];
  const probe=makeRocmReviewProbe({channel:()=>({}),invoke:(cmd,args)=>{
    calls.push([cmd,args]);return cmd==="inference_rocm_dependency_review"?held:Promise.resolve(true);
  }});
  const stop=new AbortController(),job=probe(stop.signal);stop.abort();release(ready);
  assert.deepEqual(await job,{kind:"unconfirmed"});await Promise.resolve();
  assert.deepEqual(calls.slice(1),[["inference_rocm_dependency_prepare_discard",{id}]]);
});
