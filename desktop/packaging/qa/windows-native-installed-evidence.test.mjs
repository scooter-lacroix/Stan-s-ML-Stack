import assert from "node:assert/strict";
import test from "node:test";
import {projectNativeModelLibrary,requiredNativeRecipes,validateNativeDefault,validateNativeReadOnly,validateNativeStoreSnapshots} from "./windows-native-installed-evidence.mjs";

const defaultView = () => ({route:"NativeDefault",target:"Windows (this PC)",selectionMethod:"SelectionPattern",
  status:"Ready to check this PC",readOnly:true,nativeKeys:[]});
const reviews = () => ({route:"NativeReadOnly",target:"Windows (this PC)",selectionMethod:"ValuePattern",
  discovery:"Native discovery complete",typedFilter:"rocm",clearedFilter:true,legacyManifestPresent:false,
  installExecuted:false,optionalWslExercised:false,reviews:requiredNativeRecipes.map(({id,name,category,source})=>({
    id,name,category,source,status:"Not installed",review:"opened",cancel:"Escape",confirmed:false
  }))});
const snapshots = () => {
  const sample={rootPresent:false,componentsPresent:false,userPath:{present:false},
    machinePath:{present:true,kind:"ExpandString",sha256:"0".repeat(64)}};
  return Object.fromEntries(["beforeLaunch","beforeActions","afterActions"].map(key=>[key,structuredClone(sample)]));
};

test("installed native default requires an actual selector observation and no user input",()=>{
  validateNativeDefault(defaultView());
  assert.throws(()=>validateNativeDefault({...defaultView(),target:"Existing WSL 2"}));
  assert.throws(()=>validateNativeDefault({...defaultView(),selectionMethod:"inferred"}));
  assert.throws(()=>validateNativeDefault({...defaultView(),nativeKeys:["Enter"]}));
});

test("native read-only qualification needs actual typing and exact canceled sources across all three categories",()=>{
  validateNativeReadOnly(reviews());
  for (const edit of [
    x=>{x.legacyManifestPresent=true;},x=>{x.typedFilter="";},x=>{x.clearedFilter=false;},
    x=>{x.installExecuted=true;},x=>{x.optionalWslExercised=true;},
    x=>{x.reviews[0].source="https://example.invalid/";},x=>{x.reviews.pop();},
    x=>{x.reviews[1].confirmed=true;},x=>{x.reviews[2].status="Verified";}
  ]) {
    const candidate=reviews(); edit(candidate);
    assert.throws(()=>validateNativeReadOnly(candidate));
  }
});

test("compares hashed user/machine PATH and refuses pre-existing or modified managed store",()=>{
  validateNativeStoreSnapshots(snapshots());
  for (const edit of [
    x=>{x.beforeLaunch.componentsPresent=true;},x=>{x.afterActions.rootPresent=true;},
    x=>{x.beforeActions.machinePath.sha256="1".repeat(64);},
    x=>{x.afterActions.userPath={present:true,kind:"String",sha256:"2".repeat(64)};},
    x=>{x.afterActions.machinePath.sha256="raw secret path";}, x=>{delete x.beforeActions;}
  ]) {
    const candidate=snapshots(); edit(candidate);
    assert.throws(()=>validateNativeStoreSnapshots(candidate));
  }
});

const emptyModelView=()=>({route:true,index:true,indexMethod:"named-region",refresh:"ready",storage:"exact-name",empty:"exact-name",zero:"readonly-text",paired:true});
const modelReceipt=()=>({schema:1,route:"ModelsOnly",status:"verified",stage:"complete",menu:"owned-native-input",
  storageScope:"known-folder-windows-local-app-data",initialEmptyBeforeMarker:true,challengeLeaf:"model-directory",
  expectedStoreReadRefused:true,recoveredEmptyCount:0,storeCreatedOnRead:false,
  marketplace:"form-present-no-search-submitted",modelDownload:false,selectedWslTested:false,inference:false,
  emptyWitness:{initial:emptyModelView(),retry:emptyModelView(),return:emptyModelView()}});
test("installed model qualification requires simultaneous real empty and zero on first, retry, and return",()=>{
  assert.equal(projectNativeModelLibrary(modelReceipt()).status,"verified");
  for(const edit of [
    x=>{delete x.emptyWitness.return;},x=>{x.emptyWitness.retry.paired=false;},x=>{x.emptyWitness.initial.route=false;},
    x=>{x.emptyWitness.retry.refresh="offscreen";},x=>{x.emptyWitness.return.indexMethod="generic-ancestor";},
    x=>{x.emptyWitness.retry.empty="unseen";},x=>{x.emptyWitness.return.zero="unseen";},
    x=>{x.emptyWitness.initial.storage="unseen";},x=>{x.emptyWitness.initial.zero="guessed";},
    x=>{x.modelDownload=true;},x=>{x.selectedWslTested=true;},x=>{x.inference=true;}
  ]){
    const candidate=modelReceipt(); edit(candidate);
    assert.throws(()=>projectNativeModelLibrary(candidate));
  }
});
test("blocked Models output retains only fixed phase and scoped witness flags, never raw status or paths",()=>{
  const candidate=modelReceipt();
  candidate.status="blocked"; candidate.stage="initial-zero-status";candidate.raw="private path";
  candidate.emptyWitness={initial:{...emptyModelView(),zero:"private path",indexMethod:"private path",refresh:"private path",paired:false,raw:"private path"},arbitrary:"private path"};
  const report=projectNativeModelLibrary(candidate);
  assert.equal(report.status,"blocked");
  assert.equal(report.stage,"initial-zero-status");
  assert.deepEqual(report.emptyWitness,{initial:{...emptyModelView(),zero:"unseen",indexMethod:"unseen",refresh:"unseen",paired:false}});
  assert.doesNotMatch(JSON.stringify(report),/private path/);
  for(const [stage,refresh] of [["initial-refresh-action","offscreen"],["initial-store-read-error","missing"],
    ["initial-store-loading","missing"],["initial-unpaired-retry","missing"]]) {
    candidate.stage=stage; candidate.emptyWitness.initial.refresh=refresh;
    assert.equal(projectNativeModelLibrary(candidate).emptyWitness.initial.refresh,refresh);
  }
  candidate.stage="private path";
  assert.throws(()=>projectNativeModelLibrary(candidate));
});
