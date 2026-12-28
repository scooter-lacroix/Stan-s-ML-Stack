import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";

export const requiredNativeRecipes=JSON.parse(await readFile(new URL("./windows-native-expected.json",import.meta.url),"utf8"));
assert.deepEqual(new Set(requiredNativeRecipes.map(item=>item.category)),new Set(["Foundation","Core","Gaming"]));
assert.equal(new Set(requiredNativeRecipes.map(item=>item.id)).size,requiredNativeRecipes.length);

export function validateNativeDefault(observed) {
  assert.equal(observed.route,"NativeDefault");
  assert.equal(observed.target,"Windows (this PC)");
  assert.equal(observed.status,"Ready to check this PC");
  assert.ok(["SelectionPattern","ValuePattern"].includes(observed.selectionMethod),"Native default must be witnessed by an owned target selector.");
  assert.equal(observed.readOnly,true);
  assert.deepEqual(observed.nativeKeys,[],"Native default must be observed before interaction.");
}

export function validateNativeReadOnly(observed) {
  assert.equal(observed.route,"NativeReadOnly");
  assert.equal(observed.target,"Windows (this PC)");
  assert.ok(["SelectionPattern","ValuePattern"].includes(observed.selectionMethod));
  assert.equal(observed.discovery,"Native discovery complete");
  assert.equal(observed.typedFilter,"rocm");
  assert.equal(observed.clearedFilter,true);
  assert.equal(observed.legacyManifestPresent,false);
  assert.equal(observed.installExecuted,false);
  assert.equal(observed.optionalWslExercised,false);
  assert.deepEqual(observed.reviews,requiredNativeRecipes.map(recipe=>({
    id:recipe.id,name:recipe.name,category:recipe.category,source:recipe.source,
    status:"Not installed",confirmed:false,
    ...(recipe.installUnavailable
      ? {review:"unavailable",reason:recipe.installUnavailable,installControlPresent:false,closeControlObserved:true}
      : {review:"opened",cancel:"Escape"})
  })), "Exact native recipes must show their source, cancel available reviews, and expose no install action for the stale Gaming pin.");
}

function validateNativeStoreState(state,label) {
  assert.ok(typeof state?.rootPresent==="boolean" && state.componentsPresent===false,
    "Ordinary native Windows QA requires an untouched absent managed component store ("+label+").");
  for (const path of [state.userPath,state.machinePath]) {
    assert.ok(path?.present===false || (path?.present===true && ["String","ExpandString"].includes(path.kind) &&
      /^[0-9a-f]{64}$/.test(path.sha256)),"Expected only a read-only fingerprint of the exact PATH value.");
  }
}

function validateNativeStoreBeforeActions(snapshots) {
  validateNativeStoreState(snapshots?.beforeLaunch,"beforeLaunch");
  validateNativeStoreState(snapshots?.beforeActions,"beforeActions");
  assert.deepEqual(snapshots.beforeActions,snapshots.beforeLaunch,"Native startup/measurement changed the production store or PATH.");
}

function validateNativeStoreAfterActions(snapshots) {
  validateNativeStoreState(snapshots.afterActions,"afterActions");
  assert.deepEqual(snapshots.afterActions,snapshots.beforeActions,"Discovery or canceled native review changed the observed store or PATH.");
}

export function validateNativeStoreSnapshots(snapshots) {
  validateNativeStoreBeforeActions(snapshots);
  validateNativeStoreAfterActions(snapshots);
}

class NativeReadOnlyStoreFailure extends AggregateError {}

export async function qualifyNativeReadOnlyStore(receipt,{snapshot,observe}) {
  const audit=receipt.storeAudit={preflight:"unavailable",postflight:"not-attempted"};
  receipt.store.beforeActions=await snapshot();
  audit.preflight="invalid-or-changed";
  validateNativeStoreBeforeActions(receipt.store);
  audit.preflight="unchanged";
  // An observation failure must not skip the independent state check.
  // Conversely, a failed snapshot must not hide the original UIA error.
  const failures=[];
  try { receipt.readOnly=await observe(); }
  catch (error) { failures.push(error); }
  audit.postflight="unavailable";
  try {
    receipt.store.afterActions=await snapshot();
    audit.postflight="invalid-or-changed";
    validateNativeStoreSnapshots(receipt.store);
    audit.postflight="unchanged";
  } catch (error) { failures.unshift(error); }
  if (failures.length===2) throw new NativeReadOnlyStoreFailure(failures,"Both the after-input state check and the consent observation failed.");
  if (failures.length) throw failures[0];
}

export function nativeReadOnlyFailureReason(error) {
  const describe=(failure,max)=>{
    const diagnostics=typeof failure?.stderr==="string"?failure.stderr.trim():"";
    const detail=typeof failure?.message==="string"?failure.message.trim():"";
    return (diagnostics || detail || (typeof failure==="string"?failure.trim():"") || "No error detail was returned.").slice(0,max);
  };
  if (error instanceof NativeReadOnlyStoreFailure) return "Store/PATH: "+describe(error.errors[0],930)
    +"\nConsent observation: "+describe(error.errors[1],930);
  return describe(error,2000);
}

// A NativeReadOnly child can fail with a bounded diagnostic on stdout.
// It never contributes to a passed consent qualification.
const consentActivationPhases=new Set(["reveal-review","foreground-check","request-focus","observe-focus","dispatch-enter","observe-exact-dialog"]);
const consentScopeSamples=new Set(["not-observed","exact-title-not-observed","title-without-owned-child","exact-scope-with-child","ambiguous-exact-scope"]);
const consentFailureFields=["activationPhase","enterDispatch","lastScopeSample","recipeId","route","schema","status"];

export function projectNativeConsentFailure(raw) {
  if (typeof raw!=="string" || raw.length>600) return null;
  let witness;
  try { witness=JSON.parse(raw.replace(/^\uFEFF/,"").trim()); }
  catch { return null; }
  if (!witness || Object.keys(witness).sort().join("|")!==consentFailureFields.join("|") ||
      witness.schema!==1 || witness.route!=="NativeReadOnly" || witness.status!=="consent-observation-failed" ||
      !requiredNativeRecipes.some(recipe=>recipe.id===witness.recipeId && !recipe.installUnavailable) ||
      !consentActivationPhases.has(witness.activationPhase) || !consentScopeSamples.has(witness.lastScopeSample)) return null;
  const observing=witness.activationPhase==="observe-exact-dialog";
  const dispatch=observing?"os-queued":witness.activationPhase==="dispatch-enter"?"unconfirmed":"not-attempted";
  if (witness.enterDispatch!==dispatch || (!observing && witness.lastScopeSample!=="not-observed")) return null;
  return witness;
}

const modelWitnessMoments=["initial","retry","return"];
const modelWitnessParts=["owned-route","native-storage","refresh-action","unpaired-retry","store-loading","store-read-error","installed-index","empty-copy","zero-status","paired-empty"];
const modelMatchMethods=["exact-name","readonly-text"];
const modelIndexMethods=["named-region","source-class-title"];
const modelRefreshStates=["missing","offscreen","disabled","ready"];
const modelShellStages=["hosted-private-account","native-known-folder","disposable-known-folder-challenge",
  "installed-inference-menu","installed-model-link","installed-model-library-route",
  "real-private-store-error","real-private-empty-retry","installed-model-marketplace-route",
  "native-marketplace-no-search","initial-fresh-shell-unverified","pre-marker-fresh-shell-unverified",
  "post-marker-fresh-shell-unverified","final-fresh-shell-unverified","complete"];
// The passive Windows diagnosis owns a fixed handful of field/value pairs.
const modelShellDiagnostic={
  status:["unavailable","owned-foreground-lost","observed"],
  knownAncestors:["plain-directory-chain","unproved-local-disk","over-bound","missing","wrong-type","redirected","access-denied","unavailable"],
  productElevation:["elevated","not-elevated","unavailable"],
  productDefaultOwner:["current-account","administrators","system","other","unavailable"],
  appDirectory:["plain-directory","missing","wrong-type","redirected","access-denied","unavailable"],
  modelDirectory:["plain-directory","missing","wrong-type","redirected","access-denied","unavailable"],
  descriptor:["open-denied","open-unavailable","unverified-directory","over-bound","unreadable","unsupported-record","readable"],
  appOwner:["current-account","administrators","system","other","unavailable"],
  appGrants:["trusted-grants-only","outside-grant","no-grant","unsupported"],
  appFreshAcl:["protected-explicit-owner-grant","different-owner","unprotected","wrong-explicit-grant"]
};
export function projectModelShellDiagnostic(raw) {
  return Object.fromEntries(Object.entries(modelShellDiagnostic).flatMap(([key,values])=>
    values.includes(raw?.[key])?[[key,raw[key]]]:[]));
}

export function modelsFixtureHosted(env,platform) {
  return platform==="win32" && env.GITHUB_ACTIONS==="true" && env.RUNNER_ENVIRONMENT==="github-hosted" &&
    env.RUNNER_OS==="Windows" && env.GITHUB_REPOSITORY?.toLowerCase()==="scooter-lacroix/stan-s-ml-stack" &&
    env.GITHUB_JOB==="windows-native-ui" && env.RUSTY_QA_MODEL_LIBRARY==="1" && Boolean(env.RUNNER_TEMP);
}

export function freshModelShellProved(shell) {
  return shell?.status==="observed" && shell.knownAncestors==="plain-directory-chain" &&
    shell.appDirectory==="plain-directory" && shell.modelDirectory==="missing" &&
    shell.descriptor==="readable" && shell.appOwner==="current-account" &&
    shell.appGrants==="trusted-grants-only" && shell.appFreshAcl==="protected-explicit-owner-grant";
}
const modelShellMoments=["initialStorageDiagnostic","preMarkerStorageDiagnostic",
  "postMarkerStorageDiagnostic","finalStorageDiagnostic"];

export function selectOrdinaryModelProfile(rows,pid) {
  if(!Array.isArray(rows)||rows.length!==1)return null;
  const {parentPid,browserPid,ownerStartTicks,browserStartTicks,defaultLocation}=rows[0]??{};
  const ticks=value=>typeof value==="string"&&/^[1-9]\d{16,17}$/.test(value);
  if(!Number.isInteger(pid)||pid<1||parentPid!==pid||!Number.isInteger(browserPid)||browserPid<1
    ||browserPid===pid||!ticks(ownerStartTicks)||!ticks(browserStartTicks)
    ||BigInt(browserStartTicks)<BigInt(ownerStartTicks)
    ||!["app-root","app-root-ebwebview"].includes(defaultLocation)||Object.hasOwn(rows[0],"dataDir"))return null;
  return {parentPid,browserPid,ownerStartTicks,browserStartTicks,defaultLocation};
}

export function projectNativeModelLibrary(receipt) {
  assert.equal(receipt.schema,1);
  assert.equal(receipt.route,"ModelsOnly");
  assert.ok(["blocked","verified"].includes(receipt.status));
  const stage=receipt.stage;
  assert.ok(modelShellStages.includes(stage)||modelWitnessMoments.some(moment=>modelWitnessParts.some(part=>stage===moment+"-"+part)),
    "Unknown installed Models observation stage.");
  // Never spread a native receipt or persist provider strings/paths.
  const emptyWitness=Object.fromEntries(modelWitnessMoments.flatMap(moment=>{
    const view=receipt.emptyWitness?.[moment];
    if(!view)return [];
    const allowed=(key,values=modelMatchMethods)=>values.includes(view[key])?view[key]:"unseen";
    return [[moment,{route:view.route===true,index:view.index===true,storage:allowed("storage"),
      indexMethod:allowed("indexMethod",modelIndexMethods),refresh:allowed("refresh",modelRefreshStates),
      empty:allowed("empty"),zero:allowed("zero"),paired:view.paired===true}]];
  }));
  const common={schema:1,route:"ModelsOnly",status:receipt.status,stage,
    modelDownload:false,selectedWslTested:false,inference:false,emptyWitness};
  for(const moment of modelShellMoments){
    if(receipt[moment])common[moment]=projectModelShellDiagnostic(receipt[moment]);
  }
  if(receipt.status==="blocked")return common;
  assert.ok(stage==="complete"&&receipt.menu==="owned-native-input"&&
    receipt.storageScope==="known-folder-windows-local-app-data"&&
    receipt.initialEmptyBeforeMarker===true&&receipt.challengeLeaf==="model-directory"&&
    receipt.markerBytesUnchanged===true&&modelShellMoments.every(moment=>freshModelShellProved(common[moment]))&&
    receipt.expectedStoreReadRefused===true&&receipt.recoveredEmptyCount===0&&receipt.storeCreatedOnRead===false&&
    receipt.marketplace==="form-present-no-search-submitted"&&receipt.modelDownload===false&&
    receipt.selectedWslTested===false&&receipt.inference===false);
  for(const moment of modelWitnessMoments){
    const view=emptyWitness[moment];
    assert.ok(view?.route&&view.index&&view.paired&&view.refresh==="ready"&&
      ["storage","indexMethod","empty","zero"].every(key=>view[key]!=="unseen"),
      "Missing simultaneous owned empty-state evidence for "+moment+".");
  }
  return {...common,menu:"owned-native-input",storageScope:"known-folder-windows-local-app-data",initialEmptyBeforeMarker:true,
    challengeLeaf:"model-directory",markerBytesUnchanged:true,expectedStoreReadRefused:true,recoveredEmptyCount:0,storeCreatedOnRead:false,
    marketplace:"form-present-no-search-submitted"};
}
