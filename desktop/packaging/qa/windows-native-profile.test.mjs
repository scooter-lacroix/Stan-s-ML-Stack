import assert from "node:assert/strict";
import test from "node:test";
import {classifyOwnedProfile,validateProfileProof} from "./windows-native-profile.mjs";

const root=String.raw`D:\runner temp\isolated package\qa-profile`;
test("matches only the fully qualified allocated path or exact EBWebView child",()=>{
  assert.equal(classifyOwnedProfile(root,root.toUpperCase()),"root");
  assert.equal(classifyOwnedProfile(root,root+"\\EBWebView\\"),"EBWebView");
  assert.equal(classifyOwnedProfile(root,String.raw`\\?\D:\runner temp\isolated package\qa-profile\EBWebView`),"EBWebView");
  assert.equal(classifyOwnedProfile(String.raw`\\host\share\new`,String.raw`\\?\UNC\host\share\new\EBWebView`),"EBWebView");
  for (const other of [
    root+"-other", root+"\\EBWebView2", root+"\\Profile 1", root+"\\EBWebView\\User",root+"\\..\\other",
    root+"\\unverified-alias\\..\\EBWebView", "C:/Users/runner/AppData/Local/Edge/EBWebView", "EBWebView", "\\EBWebView", "D:qa-profile",
    '"'+root+'"' // CommandLineToArgvW, not this function, owns quote parsing.
  ]) assert.equal(classifyOwnedProfile(root,other),null,other);
});

function fresh() {
  const profile={parentPid:240,browserPid:431,browserStartTicks:"639792000000000369",ownerStartTicks:"639792000000000123",
    location:"EBWebView",localStateBytes:5594,localStateBirthMs:12400};
  return {allocatedAtMs:12000,before:{...profile,checkedAtMs:13300},after:{...profile,checkedAtMs:21800}};
}

test("requires newly created metadata at both edges of one stable owned browser",()=>{
  assert.doesNotThrow(()=>validateProfileProof(fresh(),240));
  for (const [edit,reason] of [
    [p=>p.before.localStateBirthMs=10000,/fresh private profile/],
    [p=>p.after.localStateBirthMs=21900,/fresh private profile/],
    [p=>p.before.location="outside",/fresh private profile/],
    [p=>p.after.localStateBytes=0,/fresh private profile/],
    [p=>p.before.parentPid=2400,/fresh private profile/],
    [p=>p.after.browserPid=432,/identity changed/],
    [p=>p.after.browserStartTicks="639792000000000521",/identity changed/],
    [p=>p.after.ownerStartTicks="639792000000000568",/identity changed/],
    [p=>p.after.location="root",/identity changed/],
    [p=>p.after.checkedAtMs=p.before.checkedAtMs,/identity changed/]
  ]) {
    const proof=fresh();
    edit(proof);
    assert.throws(()=>validateProfileProof(proof,240),reason);
  }
});
