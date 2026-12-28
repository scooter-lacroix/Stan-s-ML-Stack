import assert from "node:assert/strict";
import test from "node:test";
import {freshModelShellProved,modelsFixtureHosted,nativeReadOnlyFailureReason,projectModelShellDiagnostic,projectNativeConsentFailure,projectNativeModelLibrary,qualifyNativeReadOnlyStore,requiredNativeRecipes,selectOrdinaryModelProfile,validateNativeDefault,validateNativeReadOnly,validateNativeStoreSnapshots} from "./windows-native-installed-evidence.mjs";

const defaultView = () => ({route:"NativeDefault",target:"Windows (this PC)",selectionMethod:"SelectionPattern",
  status:"Ready to check this PC",readOnly:true,nativeKeys:[]});
const reviews = () => ({route:"NativeReadOnly",target:"Windows (this PC)",selectionMethod:"ValuePattern",
  discovery:"Native discovery complete",typedFilter:"rocm",clearedFilter:true,legacyManifestPresent:false,
  installExecuted:false,optionalWslExercised:false,reviews:requiredNativeRecipes.map(({id,name,category,source,installUnavailable})=>({
    id,name,category,source,status:"Not installed",confirmed:false,
    ...(installUnavailable
      ? {review:"unavailable",reason:installUnavailable,installControlPresent:false,closeControlObserved:true}
      : {review:"opened",cancel:"Escape"})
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

test("native read-only qualification distinguishes canceled consent from the unavailable exact Gaming install",()=>{
  validateNativeReadOnly(reviews());
  for (const edit of [
    x=>{x.legacyManifestPresent=true;},x=>{x.typedFilter="";},x=>{x.clearedFilter=false;},
    x=>{x.installExecuted=true;},x=>{x.optionalWslExercised=true;},
    x=>{x.reviews[0].source="https://example.invalid/";},x=>{x.reviews.pop();},
    x=>{x.reviews[1].confirmed=true;},x=>{x.reviews[2].status="Verified";},
    x=>{x.reviews[2].review="opened";},x=>{x.reviews[2].installControlPresent=true;},
    x=>{x.reviews[2].reason="generic";},x=>{x.reviews[2].closeControlObserved=false;}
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

function nativeStoreScenario({before,after,operationError,postSnapshotError,beforeSnapshotError}={}) {
  const baseline=snapshots();
  const receipt={store:{beforeLaunch:baseline.beforeLaunch}};
  const actions=[];
  let sampled=false;
  const snapshot=async()=>{
    if (!sampled) {
      sampled=true; actions.push("preflight");
      if (beforeSnapshotError) throw beforeSnapshotError;
      return before??baseline.beforeActions;
    }
    actions.push("postflight");
    if (postSnapshotError) throw postSnapshotError;
    return after??baseline.afterActions;
  };
  const observed=reviews();
  const observe=async()=>{
    actions.push("native-read-only");
    if (operationError) throw operationError;
    return observed;
  };
  return {receipt,observed,actions,start:()=>qualifyNativeReadOnlyStore(receipt,{snapshot,observe})};
}

test("a changed startup PATH or managed root refuses any native input",async()=>{
  for (const change of [
    state=>{state.machinePath.sha256="1".repeat(64);},
    state=>{state.rootPresent=true;},
    state=>{state.componentsPresent=true;}
  ]) {
    const before=snapshots().beforeActions;change(before);
    const probe=nativeStoreScenario({before});
    await assert.rejects(probe.start());
    assert.deepEqual(probe.actions,["preflight"]);
    assert.deepEqual(probe.receipt.storeAudit,{preflight:"invalid-or-changed",postflight:"not-attempted"});
    assert.equal(Object.hasOwn(probe.receipt.store,"afterActions"),false);
  }
});

test("a failed initial snapshot cannot send native input",async()=>{
  const beforeSnapshotError=new Error("Initial store snapshot unavailable.");
  const probe=nativeStoreScenario({beforeSnapshotError});
  await assert.rejects(probe.start(),error=>error===beforeSnapshotError);
  assert.deepEqual(probe.actions,["preflight"]);
  assert.deepEqual(probe.receipt.storeAudit,{preflight:"unavailable",postflight:"not-attempted"});
});

test("an unobserved consent still verifies unchanged store/PATH, without inventing a UI result",async()=>{
  const operationError=new Error("Consent was not observed.");
  operationError.stderr="The exact owned consent dialog was not observed.";
  const probe=nativeStoreScenario({operationError});
  await assert.rejects(probe.start(),error=>error===operationError);
  assert.deepEqual(probe.actions,["preflight","native-read-only","postflight"]);
  assert.deepEqual(probe.receipt.storeAudit,{preflight:"unchanged",postflight:"unchanged"});
  assert.equal(Object.hasOwn(probe.receipt,"readOnly"),false);
  assert.equal(nativeReadOnlyFailureReason(operationError),operationError.stderr);
});

test("consent and store/PATH failures remain separately visible and the safety failure comes first",async()=>{
  const operationError=new Error("Consent was not observed.");
  const after=snapshots().afterActions;
  after.userPath={present:true,kind:"String",sha256:"1".repeat(64)};
  const probe=nativeStoreScenario({after,operationError});
  await assert.rejects(probe.start(),error=>{
    assert.ok(error instanceof AggregateError);
    assert.equal(error.errors.length,2);
    assert.match(error.errors[0].message,/changed the observed store or PATH/);
    assert.equal(error.errors[1],operationError);
    const rendered=nativeReadOnlyFailureReason(error);
    assert.match(rendered,/^Store\/PATH: /);
    assert.match(rendered,/\nConsent observation: Consent was not observed\./);
    assert.ok(rendered.length<=2000);
    error.errors[0].stderr="Oversized store response. "+"x".repeat(2100);
    const bounded=nativeReadOnlyFailureReason(error);
    assert.ok(bounded.length<=2000);
    assert.match(bounded,/\nConsent observation: Consent was not observed\./);
    return true;
  });
  assert.deepEqual(probe.actions,["preflight","native-read-only","postflight"]);
  assert.deepEqual(probe.receipt.storeAudit,{preflight:"unchanged",postflight:"invalid-or-changed"});
});

test("missing after-input evidence does not mask the UIA failure or imply unchanged state",async()=>{
  const operationError=new Error("Consent timed out.");
  const postSnapshotError=new Error("After-input snapshot was unavailable.");
  const probe=nativeStoreScenario({operationError,postSnapshotError});
  await assert.rejects(probe.start(),error=>{
    assert.deepEqual(error.errors,[postSnapshotError,operationError]);
    assert.equal(nativeReadOnlyFailureReason(error),"Store/PATH: After-input snapshot was unavailable.\nConsent observation: Consent timed out.");
    return true;
  });
  assert.deepEqual(probe.actions,["preflight","native-read-only","postflight"]);
  assert.equal(Object.hasOwn(probe.receipt.store,"afterActions"),false);
  assert.equal(probe.receipt.storeAudit.postflight,"unavailable");
});

test("a successful consent observation still needs positive unchanged-state proof",async()=>{
  const good=nativeStoreScenario();
  await good.start();
  assert.equal(good.receipt.readOnly,good.observed);
  assert.deepEqual(good.receipt.storeAudit,{preflight:"unchanged",postflight:"unchanged"});

  const postSnapshotError=new Error("No after-input receipt.");
  const missing=nativeStoreScenario({postSnapshotError});
  await assert.rejects(missing.start(),error=>error===postSnapshotError);
  assert.equal(missing.receipt.readOnly,missing.observed);
  assert.equal(missing.receipt.storeAudit.postflight,"unavailable");

  const after=snapshots().afterActions;after.rootPresent=true;
  const mutated=nativeStoreScenario({after});
  await assert.rejects(mutated.start(),/changed the observed store or PATH/);
  assert.equal(mutated.receipt.readOnly,mutated.observed);
  assert.equal(mutated.receipt.storeAudit.postflight,"invalid-or-changed");
});

test("blank child stderr cannot hide the original UIA reason",async()=>{
  const operationError=new Error("Original consent error.");
  operationError.stderr=" \r\n ";
  assert.equal(nativeReadOnlyFailureReason(operationError),"Original consent error.");
  const probe=nativeStoreScenario({operationError,postSnapshotError:new Error("Store read refused.")});
  await assert.rejects(probe.start(),error=>{
    assert.equal(nativeReadOnlyFailureReason(error),"Store/PATH: Store read refused.\nConsent observation: Original consent error.");
    return true;
  });
});

const consentFailure=()=>({schema:1,route:"NativeReadOnly",status:"consent-observation-failed",recipeId:"mpi4py",
  activationPhase:"observe-exact-dialog",enterDispatch:"os-queued",lastScopeSample:"title-without-owned-child"});
test("the bounded native consent side receipt distinguishes dispatch from the exact owned scope",()=>{
  const failure=consentFailure();
  assert.deepEqual(projectNativeConsentFailure("\uFEFF "+JSON.stringify(failure)+"\r\n"),failure);
  for(const lastScopeSample of ["not-observed","exact-title-not-observed","exact-scope-with-child","ambiguous-exact-scope"]) {
    const sample={...failure,lastScopeSample};
    assert.deepEqual(projectNativeConsentFailure(JSON.stringify(sample)),sample);
  }
  for(const activationPhase of ["reveal-review","foreground-check","request-focus","observe-focus","dispatch-enter"]) {
    const sample={...failure,activationPhase,lastScopeSample:"not-observed",
      enterDispatch:activationPhase==="dispatch-enter"?"unconfirmed":"not-attempted"};
    assert.deepEqual(projectNativeConsentFailure(JSON.stringify(sample)),sample);
  }
});

test("partial, overlong, inconsistent or unsafe native receipts cannot supply a diagnostic",()=>{
  const failure=consentFailure();
  for(const raw of [undefined,{}, " ".repeat(601), "[", JSON.stringify(failure)+"\nunknown output", JSON.stringify([failure]), JSON.stringify(reviews())]) {
    assert.equal(projectNativeConsentFailure(raw),null);
  }
  for(const edit of [
    x=>{x.schema=2;},x=>{x.route="CompactGuide";},x=>{x.status="verified";},x=>{x.recipeId="amd-nr-launcher";},
    x=>{x.recipeId="other";},x=>{x.enterDispatch="accepted";},x=>{x.enterDispatch="not-attempted";},
    x=>{x.activationPhase="observe-focus";x.enterDispatch="not-attempted";},
    x=>{delete x.lastScopeSample;},x=>{x.lastScopeSample="visible";},x=>{x.rawName="Another window title";}]) {
    const candidate={...failure};edit(candidate);
    assert.equal(projectNativeConsentFailure(JSON.stringify(candidate)),null);
  }
});

const emptyModelView=()=>({route:true,index:true,indexMethod:"named-region",refresh:"ready",storage:"exact-name",empty:"exact-name",zero:"readonly-text",paired:true});
const freshShell=()=>({status:"observed",knownAncestors:"plain-directory-chain",appDirectory:"plain-directory",
  modelDirectory:"missing",appOwner:"current-account",descriptor:"readable",
  appGrants:"trusted-grants-only",appFreshAcl:"protected-explicit-owner-grant"});
const modelReceipt=()=>({schema:1,route:"ModelsOnly",status:"verified",stage:"complete",menu:"owned-native-input",
  storageScope:"known-folder-windows-local-app-data",initialEmptyBeforeMarker:true,challengeLeaf:"model-directory",
  expectedStoreReadRefused:true,recoveredEmptyCount:0,storeCreatedOnRead:false,markerBytesUnchanged:true,
  initialStorageDiagnostic:freshShell(),preMarkerStorageDiagnostic:freshShell(),
  postMarkerStorageDiagnostic:freshShell(),finalStorageDiagnostic:freshShell(),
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


test("ordinary Models requires one owned browser with a fixed profile category and no reported raw path",()=>{
  const report={parentPid:42,browserPid:57,ownerStartTicks:"12345678901234567",
    browserStartTicks:"12345678901234568",defaultLocation:"app-root-ebwebview"};
  assert.deepEqual(selectOrdinaryModelProfile([{...report,unrelatedDetail:"ignored"}],42),report);
  for(const rows of [
    [],[report,report],[{...report,parentPid:43}],[{...report,browserPid:42}],
    [{...report,browserStartTicks:""}],[{...report,browserStartTicks:"12345678901234566"}],
    [{...report,defaultLocation:"other"}],
    [{...report,dataDir:"C:\\private\\model-temp"}]
  ]) assert.equal(selectOrdinaryModelProfile(rows,42),null);
});

test("diagnosis reports only owned shell failure categories, never identifiers or provider data",()=>{
  const native={schema:1,route:"ModelsOnly",status:"blocked",stage:"initial-store-read-error",initialStorageDiagnostic:{
    status:"observed",productElevation:"elevated",productDefaultOwner:"administrators",
    appDirectory:"plain-directory",modelDirectory:"missing",descriptor:"readable",appOwner:"administrators",
    appGrants:"outside-grant",sid:"private sentinel",path:"private sentinel",raw:"private sentinel"
  }};
  const projected=projectNativeModelLibrary(native);
  assert.equal(projected.status,"blocked");
  assert.deepEqual(projected.initialStorageDiagnostic,{
    status:"observed",productElevation:"elevated",productDefaultOwner:"administrators",
    appDirectory:"plain-directory",modelDirectory:"missing",descriptor:"readable",appOwner:"administrators",
    appGrants:"outside-grant"
  });
  assert.doesNotMatch(JSON.stringify(projected),/private sentinel/);
  assert.deepEqual(projectModelShellDiagnostic({status:"unavailable",appOwner:"private sentinel"}),{status:"unavailable"});
});


test("legacy trusted ACL, missing proof and denied absence cannot qualify a fresh shell",()=>{
  const fresh=freshShell();
  assert.equal(freshModelShellProved(fresh),true);
  for(const partial of [
    {appFreshAcl:"unprotected"},{appFreshAcl:"wrong-explicit-grant"},{appFreshAcl:undefined},
    {modelDirectory:"access-denied"},{modelDirectory:"plain-directory"},{descriptor:"open-denied"},
    {knownAncestors:"redirected"}
  ])assert.equal(freshModelShellProved({...fresh,...partial}),false);
  for(const edit of [
    x=>{x.initialStorageDiagnostic.appFreshAcl="unprotected";},
    x=>{delete x.preMarkerStorageDiagnostic;},
    x=>{x.postMarkerStorageDiagnostic.modelDirectory="access-denied";},
    x=>{x.finalStorageDiagnostic.modelDirectory="wrong-type";},
    x=>{x.challengeLeaf="app-directory";},
    x=>{x.markerBytesUnchanged=false;}
  ]){
    const candidate=modelReceipt(); edit(candidate);
    assert.throws(()=>projectNativeModelLibrary(candidate));
  }
});

test("self-hosted Windows, a fork, another job and wrong runner OS cannot arm a known-folder canary",()=>{
  const env={GITHUB_ACTIONS:"true",RUNNER_ENVIRONMENT:"github-hosted",RUNNER_OS:"Windows",
    GITHUB_REPOSITORY:"scooter-lacroix/Stan-s-ML-Stack",GITHUB_JOB:"windows-native-ui",
    RUSTY_QA_MODEL_LIBRARY:"1",RUNNER_TEMP:"synthetic runner temp"};
  assert.equal(modelsFixtureHosted(env,"win32"),true);
  assert.equal(modelsFixtureHosted(env,"linux"),false);
  for(const values of [
    {RUNNER_ENVIRONMENT:"self-hosted"},{RUNNER_ENVIRONMENT:undefined},{RUNNER_OS:"Linux"},
    {GITHUB_REPOSITORY:"fork/Stan-s-ML-Stack"},{GITHUB_JOB:"general-ci"},
    {GITHUB_ACTIONS:"false"},{RUSTY_QA_MODEL_LIBRARY:"0"},{RUNNER_TEMP:""}
  ])assert.equal(modelsFixtureHosted({...env,...values},"win32"),false);
});
