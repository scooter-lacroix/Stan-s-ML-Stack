import test from "node:test";
import assert from "node:assert/strict";
import {access,readFile} from "node:fs/promises";
import {observeCatalogScroll} from "./windows-native-catalog-scroll.mjs";

function witness({before={},after={},route={},scroll={},fault}={}) {
  const calls=[];
  const viewport={withinWorkArea:true,identity:{pid:41,title:"Rusty Stack",hwnd:"0xABCD"}};
  const expectedRoute={route:"Catalog",heading:"Component library",nativeKeys:["Tab","Enter"]};
  const motion={route:"Scroll",foregroundVerified:true,windowPid:41,hwnd:"0xabcd",
    observedMovement:true,presses:57,elapsedMs:4501,providerPath:"do not export"};
  let windowQueries=0;
  const failure=stage=>{if(stage===fault) throw Error("private provider path");};
  return {calls,result:observeCatalogScroll({pid:41,async inspectWindow(){
    const key=++windowQueries===1?"before-window":"after-window";
    calls.push(key);
    failure(key);
    return {...viewport,...(key==="before-window"?before:after)};
  },async uiAutomation(which){
    calls.push(which);
    failure(which);
    return which==="Catalog"?{...expectedRoute,...route}:{...motion,...scroll};
  }})};
}

test("records real-route ownership predicates as functional movement only, without identity or provider values",async()=>{
  const run=witness();
  assert.deepEqual(await run.result,{verified:true,source:"owned-native-catalog-keyboard-scroll",
    observedMovement:true,presses:57,elapsedMs:4501});
  assert.deepEqual(run.calls,["before-window","Catalog","Scroll","after-window"]);
});

test("foreign, invisible, or unproved Catalog windows never receive scroll input",async()=>{
  for(const [options,count,reason] of [
    [{before:{withinWorkArea:false}},1,"owned-window-unverified"],
    [{before:{identity:{pid:42,title:"Rusty Stack",hwnd:"0xABCD"}}},1,"owned-window-unverified"],
    [{before:{identity:{pid:41,title:"Different app",hwnd:"0xABCD"}}},1,"owned-window-unverified"],
    [{route:{heading:"Control room"}},2,"owned-catalog-unverified"],
    [{route:{nativeKeys:{0:"Tab",1:"Enter",length:2}}},2,"owned-catalog-unverified"],
  ]) {
    const run=witness(options);
    assert.deepEqual(await run.result,{verified:false,reason});
    assert.equal(run.calls.length,count);
  }
});

test("rejects stale HWND, foreground loss, wrong PID, missing movement, and impossible measurements",async()=>{
  for(const motion of [{windowPid:42},{hwnd:"0xDEAD"},{foregroundVerified:false},{route:"Other"}])
    assert.equal((await witness({scroll:motion}).result).reason,"owned-scroll-identity-unverified");
  for(const motion of [{observedMovement:false},{presses:19},{presses:101},{elapsedMs:4499},{elapsedMs:15001}])
    assert.equal((await witness({scroll:motion}).result).reason,"owned-scroll-movement-unverified");
  assert.equal((await witness({after:{identity:{pid:41,title:"Rusty Stack",hwnd:"0xDEAD"}}}).result).reason,
    "owned-window-changed");
});

test("native failures expose only fixed stage codes",async()=>{
  for(const [fault,reason] of [
    ["before-window","before-window-unavailable"],["Catalog","catalog-navigation-unavailable"],
    ["Scroll","catalog-scroll-unavailable"],["after-window","after-window-unavailable"],
  ]) assert.deepEqual(await witness({fault}).result,{verified:false,reason});
});

test("ordinary workflow has no collector download, native harness has no collector launch, and both retain independent scroll",async()=>{
  const load=name=>readFile(new URL(name,import.meta.url),"utf8");
  const [workflow,harness,win32,ui]=await Promise.all([
    load("../../../.github/workflows/desktop.yml"),load("./windows-native.mjs"),
    load("./windows-native-win32.ps1"),load("./windows-native-uia.ps1"),
  ]);
  const step=workflow.slice(workflow.indexOf("id: native-windows-ui"),
    workflow.indexOf("name: rusty-stack-desktop-native-windows-qa-"));
  assert.match(step,/verify-nsis\.ps1 .* -NativeQaOutput/);
  assert.doesNotMatch(step,/presentmon|Invoke-WebRequest|Invoke-RestMethod|curl\.exe/i);
  assert.doesNotMatch(harness+"\n"+win32,/presentmon|webview-roles/i);
  await assert.rejects(access(new URL("./windows-native-presentmon.mjs",import.meta.url)),{code:"ENOENT"});
  assert.match(harness,/evidence\.uiaFrame = await optionalUiaFrames\(\);\s*await recordCatalogScroll\(\);/);
  assert.match(harness,/evidence\.interaction = \{[^}]+framesMs:frames\};\s*await recordCatalogScroll\(\);/);
  const scroll=ui.slice(ui.indexOf("if ($Route -eq 'Scroll')"));
  assert.match(scroll,/\$baseline\.IsOffscreen -or \$baseline\.BoundingRectangle\.IsEmpty/);
  assert.match(scroll,/::Press\(\$window, \$key\)/);
  assert.match(scroll,/::AssertForeground\(\$window\)\s*if \(-not \$moved\)/);
  assert.doesNotMatch(scroll,/qpc|etw/i);
});
