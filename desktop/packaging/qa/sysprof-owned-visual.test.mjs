import assert from "node:assert/strict";
import {test} from "node:test";
import {matchesVisible,nativeWindowDiagnostic,openOwnedWindow,OwnedWindowError,VisibleProbeError} from "./sysprof-owned-visual.mjs";

test("bounded observed UI distinguishes each submission and actor state",()=>{
  assert.equal(matchesVisible("overview","Control\nroom"),true);
  assert.equal(matchesVisible("overview","Linux ML workstation"),false);
  assert.equal(matchesVisible("components","WORKSPACE / LIBRARY\nComponent library\nFind components in the bundled manifest."),true);
  assert.equal(matchesVisible("components","Explore another app"),false);
  assert.equal(matchesVisible("navigation","Rusty Stack Workspace Components Checks"),true);
  assert.equal(matchesVisible("navigation","Rusty Stack Workspace Checks"),false);
  assert.equal(matchesVisible("runtime","© CLI detected"),true);
  assert.equal(matchesVisible("runtime","CLI not detected"),false);
  assert.equal(matchesVisible("searchEmpty","Name, ID or category"),true);
  assert.equal(matchesVisible("searchEmpty","Q rocm"),false);
  assert.equal(matchesVisible("searchFiltered","Q rocm"),true);
  assert.equal(matchesVisible("searchFiltered","Q roc"),false);
  assert.equal(matchesVisible("rowsAll","ROCm Foundation ROCm SMI Foundation PyTorch Triton"),true);
  assert.equal(matchesVisible("rowsFiltered","ROCm Foundation ROCm SMI Foundation PyTorch Triton"),false);
  assert.equal(matchesVisible("rowsFiltered","ROCm Foundation ROCm SMI Foundation"),true);
  assert.equal(matchesVisible("rowsFiltered","ROCm SMI Foundation"),false);
  assert.equal(matchesVisible("rowsFiltered",""),false);
});


test("only fixed marker names survive a blocked appearance receipt",()=>{
  const error=new VisibleProbeError("expected-owned-window-appearance",["overview","a fixture private string"]);
  assert.equal(error.reason,"expected-owned-window-appearance");
  assert.deepEqual(error.missing,["overview"]);
});

const pid=305;
const id="2097168";
function fixture(overrides={}) {
  let clock=0;
  const calls=[];
  const handlers={
    getdisplaygeometry:()=>"1920 1080",
    search:()=>id,
    getwindowpid:()=>String(pid),
    windowmove:()=>"",
    windowsize:()=>"",
    getwindowgeometry:()=>geometry(1600,960),
    windowfocus:()=>"",
    getwindowfocus:(flag)=>{
      assert.equal(flag,"-f","Require exact raw X focus, never the normalized top-level guess");
      return id;
    },
    ...overrides
  };
  const command=(name,...args)=>{
    calls.push([name,...args]);
    assert.ok(handlers[name],"No input may be sent to an unconfirmed fixture window");
    return handlers[name](...args);
  };
  return {calls,options:{command,display:":99",now:()=>clock,readinessMs:300,
    pause:async ms=>{clock+=ms;}}};
}

function geometry(width,height) {
  return `WINDOW=${id}\nX=16\nY=16\nWIDTH=${width}\nHEIGHT=${height}\nSCREEN=0`;
}
function missing({status,stdout="",stderr="private-process-error"}={}) {
  return Object.assign(new Error("not for receipt"),{status,stdout,stderr});
}
function proveReason(expected,check={}) {
  return error=>{
    assert.ok(error instanceof OwnedWindowError);
    const receipt=nativeWindowDiagnostic(error,"running");
    assert.deepEqual(receipt,{reason:expected,...check,launcherProcess:"running"});
    const rendered=JSON.stringify(receipt);
    for (const sensitive of [id,String(pid),":99","private-process-error","not for receipt"]) {
      assert.ok(!rendered.includes(sensitive));
    }
    return true;
  };
}
const matchesApp=async matched=>matched===pid;

test("a mapped app can resize and focus asynchronously without duplicate state-changing X requests",async()=>{
  const render=[geometry(1280,720),geometry(1280,720),geometry(1600,960)];
  const focus=["1291",id];
  const f=fixture({
    getwindowgeometry:()=>render.shift(),
    getwindowfocus:(flag)=>{assert.equal(flag,"-f");return focus.shift();}
  });
  const window=await openOwnedWindow(pid,matchesApp,f.options);
  assert.deepEqual(window.dimensions,{width:1600,height:960});
  for (const name of ["windowmove","windowsize","windowfocus"]) {
    assert.equal(f.calls.filter(([command])=>command===name).length,1);
  }
  assert.equal(f.calls.filter(([name])=>name==="getwindowgeometry").length,3);
  assert.equal(f.calls.filter(([name])=>name==="getwindowfocus").length,2);
  assert.deepEqual(f.calls.find(([name])=>name==="windowfocus"),["windowfocus",id]);
});

test("a still-private display with no owned mapped window is not a failed display",async()=>{
  const f=fixture({search:()=>{throw missing({status:1});}});
  await assert.rejects(openOwnedWindow(pid,matchesApp,f.options),proveReason("owned-window-not-mapped"));
  assert.ok(f.calls.filter(([name])=>name==="search").length>1);
  assert.ok(!f.calls.some(([name])=>name==="windowmove"||name==="windowfocus"));
});

test("a lost private X display and dead app are distinct from a missing window",async()=>{
  let queries=0;
  const f=fixture({
    getdisplaygeometry:()=>{if (++queries>1) throw missing({status:1});return "1920 1080";},
    search:()=>{throw missing({status:1});}
  });
  await assert.rejects(openOwnedWindow(pid,matchesApp,f.options),proveReason("private-x-display-unavailable",
    {commandState:"unsuccessful-exit"}));
  await assert.rejects(openOwnedWindow(pid,async()=>false,fixture().options),proveReason("app-identity-lost-before-window"));
});

test("wrong owner or more than one matching window never triggers a move or any input",async()=>{
  for (const [overrides,reason] of [
    [{getwindowpid:()=>"401"},"owned-window-owner-mismatch"],
    [{search:()=>`${id}\n2097172`},"owned-window-ambiguous"],
    [{search:()=>"unknown title from test"},"owned-window-result-invalid"]
  ]) {
    const f=fixture(overrides);
    await assert.rejects(openOwnedWindow(pid,matchesApp,f.options),proveReason(reason));
    assert.ok(!f.calls.some(([name])=>name==="windowmove"||name==="windowfocus"));
  }
});

test("window never settling and focus lost during use fail without input",async()=>{
  let f=fixture({getwindowgeometry:()=>geometry(1280,720)});
  await assert.rejects(openOwnedWindow(pid,matchesApp,f.options),proveReason("owned-window-geometry-unsettled"));
  assert.equal(f.calls.filter(([name])=>name==="windowsize").length,1);
  f=fixture({getwindowfocus:()=>"1291"});
  await assert.rejects(openOwnedWindow(pid,matchesApp,f.options),proveReason("owned-window-focus-unsettled"));
  assert.equal(f.calls.filter(([name])=>name==="windowfocus").length,1);
  let first=true;
  f=fixture({getwindowfocus:()=>{if (!first) return "1291";first=false;return id;}});
  const window=await openOwnedWindow(pid,matchesApp,f.options);
  await assert.rejects(window.workload(),proveReason("owned-window-focus-lost"));
  assert.ok(!f.calls.some(([name])=>name==="mousemove"||name==="key"));
});

test("diagnostic emission cannot include an untrusted error, status or process name",()=>{
  const error=new OwnedWindowError("secret-window-title","secret command output");
  error.commandState="unrecognized private name";
  assert.deepEqual(nativeWindowDiagnostic(error,"secret process name"),{
    reason:"unclassified-owned-window-failure"
  });
  assert.equal(nativeWindowDiagnostic(new Error("private stdout"),"running"),undefined);
});
