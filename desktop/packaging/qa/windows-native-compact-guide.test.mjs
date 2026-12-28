import assert from "node:assert/strict";
import test from "node:test";
import {compactGuideEvidence,isCompactGuideClient} from "./windows-native-compact-guide.mjs";

const windowSample=()=>({identity:{pid:18,hwnd:"0xAB",title:"Rusty Stack"},withinWorkArea:true,
  clientX:-115,clientY:30,clientWidth:750,clientHeight:600,dpi:120});
const owned=()=>({route:"CompactGuide",schema:1,status:"verified-native-client",stage:"complete",
  viewport:{width:750,height:600,dpi:120},targetSelection:"SelectionPattern",stepNavigation:true,
  pauseResume:"verified",pauseResumeStage:"complete",
  controls:Object.fromEntries(["title","body","stepPicker","executionTarget","continueButton"].map((name,i)=>
    [name,{left:14,top:i*32+40,right:286,bottom:i*32+68}]))});

test("a matching physical client and exact UIA bounds verify independently of CSS",()=>{
  const before=windowSample();
  const raw=owned();
  raw.data="private fixture; not evidence";
  raw.controls.title.extra="not evidence";
  const ordinary=compactGuideEvidence(raw,before,before,18);
  assert.equal(ordinary.status,"verified-native-client");
  assert.deepEqual(ordinary.nativeClient,{physicalWidth:750,physicalHeight:600,dpi:120,widthDip:600,heightDip:480});
  assert.equal(ordinary.cssLayoutViewport,null);
  assert.equal(ordinary.pauseResume,"verified");
  assert.equal(ordinary.pauseResumeStage,"complete");
  assert.equal(ordinary.stepSelectedByKeyboard,true);
  assert.doesNotMatch(JSON.stringify(ordinary),/0xAB|private|extra|-115/);
  const css=compactGuideEvidence(raw,before,before,18,{clientWidth:585,clientHeight:480,private:"discard"});
  assert.deepEqual(css.cssLayoutViewport,{width:585,height:480,near600By480:false});
  assert.equal(compactGuideEvidence(raw,before,before,18,{clientWidth:600,clientHeight:480}).cssLayoutViewport.near600By480,true);
});

test("refuses guessed, moved, clipped, wrong-window or non-native geometry",()=>{
  const before=windowSample();
  const chromeOnly={...before,outerWidth:750,outerHeight:600,clientHeight:555};
  assert.equal(isCompactGuideClient(chromeOnly,18),false);
  for (const after of [chromeOnly,{...before,clientY:31},{...before,withinWorkArea:false},
    {...before,identity:{...before.identity,pid:19}},{...before,identity:{...before.identity,hwnd:"0xBC"}}]) {
    assert.equal(compactGuideEvidence(owned(),before,after,18).status,"unverified");
  }
  for (const mutate of [raw=>raw.controls.body.bottom=601,raw=>raw.controls.continueButton.left=-1,
    raw=>raw.controls.title.top=Infinity,raw=>delete raw.controls.stepPicker,
    raw=>raw.viewport.dpi=96,raw=>raw.targetSelection="unsupported",raw=>raw.stepNavigation=false]) {
    const raw=owned();
    mutate(raw);
    assert.equal(compactGuideEvidence(raw,before,before,18).stage,"invalid-uia-receipt");
  }
});

test("reports bounded missing-provider evidence without changing timing or claiming resume",()=>{
  const before=windowSample();
  assert.equal(compactGuideEvidence(null,before,before,18).stage,"owned-uia-unavailable");
  const raw={...owned(),status:"unverified",stage:"first-step",reason:"C:/private"};
  const failed=compactGuideEvidence(raw,before,before,18);
  assert.equal(failed.stage,"first-step");
  assert.equal(failed.stepSelectedByKeyboard,false);
  assert.equal(failed.pauseResume,"not-attempted");
  assert.equal(failed.pauseResumeStage,"not-attempted");
  assert.equal(failed.controls,null);
  assert.doesNotMatch(JSON.stringify(failed),/private/);
  raw.stage="C:/private";
  assert.equal(compactGuideEvidence(raw,before,before,18).stage,"owned-uia-unavailable");
});

test("keeps each allowlisted Pause/Resume failure independent of the verified compact gate",()=>{
  const before=windowSample();
  for (const stage of ["pause-control","pause-activation","workspace-route",
    "checkpoint-scope","resume-link","resume-activation","resumed-lesson"]) {
    const raw={...owned(),pauseResume:"unverified",pauseResumeStage:stage};
    const report=compactGuideEvidence(raw,before,before,18);
    assert.equal(report.status,"verified-native-client");
    assert.equal(report.stepSelectedByKeyboard,true);
    assert.deepEqual(report.controls,raw.controls);
    assert.equal(report.pauseResume,"unverified");
    assert.equal(report.pauseResumeStage,stage);
  }
});

test("missing, conflicting and unbounded Pause/Resume stages cannot claim a roundtrip or export raw text",()=>{
  const before=windowSample();
  for (const [status,stage] of [
    ["verified",undefined],["verified","checkpoint-scope"],["unverified","complete"],
    ["unverified","not-attempted"],["unverified","C:/private/provider-message"],
    ["verified",{stage:"complete",private:"do not copy"}]
  ]) {
    const raw={...owned(),pauseResume:status,pauseResumeStage:stage};
    const report=compactGuideEvidence(raw,before,before,18);
    assert.equal(report.status,"verified-native-client");
    assert.equal(report.pauseResume,"unverified");
    assert.equal(report.pauseResumeStage,"invalid-uia-receipt");
    assert.doesNotMatch(JSON.stringify(report),/private|provider-message/);
  }
  const mismatched=compactGuideEvidence(owned(),before,{...before,clientY:31},18);
  assert.equal(mismatched.pauseResume,"not-attempted");
  assert.equal(mismatched.pauseResumeStage,"not-attempted");
});

test("keeps observed clipping separate from absent or mismatched provider data",()=>{
  const before=windowSample();
  const raw={...owned(),status:"observed-clipping",stage:"client-geometry",clippedControl:"continueButton"};
  const clipped=compactGuideEvidence(raw,before,before,18);
  assert.equal(clipped.status,"observed-clipping");
  assert.equal(clipped.clippedControl,"continueButton");
  assert.equal(clipped.controls,null);
  raw.clippedControl="C:/private";
  assert.equal(compactGuideEvidence(raw,before,before,18).stage,"invalid-uia-receipt");
});

test("projects only the scoped Resume lookup and observed unique-link eligibility",()=>{
  const before=windowSample();
  for (const [lookup,eligibility] of [
    ["zero","unknown"],["one","unknown"],["ambiguous","unknown"],["unknown","unknown"],
    ["one","disabled"],["one","not-focusable"]
  ]) {
    const raw={...owned(),pauseResume:"unverified",pauseResumeStage:"resume-link",
      pauseResumeLink:{lookup,eligibility,providerName:"private fixture",runtimeId:"private ID"}};
    const report=compactGuideEvidence(raw,before,before,18);
    assert.equal(report.status,"verified-native-client");
    assert.equal(report.stepSelectedByKeyboard,true);
    assert.equal(report.pauseResume,"unverified");
    assert.equal(report.pauseResumeStage,"resume-link");
    assert.deepEqual(report.pauseResumeLink,{lookup,eligibility});
    assert.doesNotMatch(JSON.stringify(report),/private|providerName|runtimeId/);
  }
});

test("ambiguous, stale, legacy or malformed evidence never invents eligibility or changes gate status",()=>{
  const before=windowSample();
  for (const pauseResumeLink of [undefined,null,[],{},
    {lookup:"provider-stale",eligibility:"foreground-lost"},
    {lookup:"zero",eligibility:"disabled"},
    {lookup:"ambiguous",eligibility:"not-focusable"},
    {lookup:"one",eligibility:"eligible"},
    {lookup:{private:"do not copy"},eligibility:"not-focusable"}
  ]) {
    const report=compactGuideEvidence({...owned(),pauseResume:"unverified",pauseResumeStage:"resume-link",
      pauseResumeLink},before,before,18);
    assert.equal(report.status,"verified-native-client");
    assert.equal(report.pauseResume,"unverified");
    assert.deepEqual(report.pauseResumeLink,{lookup:"unknown",eligibility:"unknown"});
  }
});

test("does not project Resume lookup diagnostics out of their failure phase or without owned geometry",()=>{
  const before=windowSample(), pauseResumeLink={lookup:"one",eligibility:"disabled"};
  for (const [raw,after] of [
    [{...owned(),pauseResumeLink},before],
    [{...owned(),pauseResume:"unverified",pauseResumeStage:"resume-activation",pauseResumeLink},before],
    [{...owned(),pauseResume:"unverified",pauseResumeStage:"resume-link",pauseResumeLink},{...before,clientY:31}],
    [{...owned(),status:"unverified",stage:"first-step",pauseResumeLink},before],
  ]) {
    assert.equal(Object.hasOwn(compactGuideEvidence(raw,before,after,18),"pauseResumeLink"),false);
  }
});

test("projects only the attempted phase of a verified compact client's unverified Pause activation",()=>{
  const before=windowSample();
  for (const phase of ["foreground-check","request-focus","observe-focus","dispatch-enter"]) {
    const raw={...owned(),pauseResume:"unverified",pauseResumeStage:"pause-activation",
      pauseActivationPhase:phase,providerError:"private-data",runtimeId:"private-data"};
    const report=compactGuideEvidence(raw,before,before,18);
    assert.equal(report.status,"verified-native-client");
    assert.equal(report.stepSelectedByKeyboard,true);
    assert.equal(report.pauseResume,"unverified");
    assert.equal(report.pauseResumeStage,"pause-activation");
    assert.equal(report.pauseActivationPhase,phase);
    assert.doesNotMatch(JSON.stringify(report),/private-data|providerError|runtimeId/);
  }
});

test("does not project malformed or unsupported Pause activation phases",()=>{
  const before=windowSample();
  for (const phase of [undefined,null,["observe-focus"],{phase:"observe-focus",private:"raw-data"},
    "raw-data","focus-timeout","foreground-lost","dispatch-accepted","observe-focus\n","OBSERVE-FOCUS"]) {
    const raw={...owned(),pauseResume:"unverified",pauseResumeStage:"pause-activation",pauseActivationPhase:phase};
    const report=compactGuideEvidence(raw,before,before,18);
    assert.equal(report.stage,"complete");
    assert.equal(report.pauseResume,"unverified");
    assert.equal(report.pauseResumeStage,"pause-activation");
    assert.equal(Object.hasOwn(report,"pauseActivationPhase"),false);
    assert.doesNotMatch(JSON.stringify(report),/raw-data/);
  }
});

test("does not export an activation phase outside a valid failed Pause activation",()=>{
  const before=windowSample();
  const raw={...owned(),pauseResume:"unverified",pauseResumeStage:"pause-activation",pauseActivationPhase:"dispatch-enter"};
  for (const [partial,after] of [
    [{pauseResume:"verified",pauseResumeStage:"complete"},before],
    [{pauseResume:"verified"},before],
    ...["pause-control","workspace-route","checkpoint-scope","resume-link","resume-activation","resumed-lesson"].map(
      pauseResumeStage=>[{pauseResumeStage},before]),
    [{status:"unverified",stage:"first-step"},before],
    [{status:"observed-clipping",stage:"client-geometry",clippedControl:"continueButton"},before],
    [{viewport:{...raw.viewport,dpi:96}},before],
    [{schema:2},before],
    [{route:"Guide"},before],
    [{}, {...before,clientX:before.clientX+1}],
    [{}, {...before,identity:{...before.identity,pid:19}}],
    [{}, {...before,identity:{...before.identity,hwnd:"0xBA"}}],
    [{}, {...before,withinWorkArea:false}],
  ]) assert.equal(Object.hasOwn(compactGuideEvidence({...raw,...partial},before,after,18),"pauseActivationPhase"),false);
});
