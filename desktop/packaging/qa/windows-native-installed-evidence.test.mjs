import assert from "node:assert/strict";
import test from "node:test";
import {requiredNativeRecipes,validateNativeDefault,validateNativeReadOnly,validateNativeStoreSnapshots} from "./windows-native-installed-evidence.mjs";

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
