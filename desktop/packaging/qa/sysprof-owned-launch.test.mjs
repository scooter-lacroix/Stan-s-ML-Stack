import assert from "node:assert/strict";
import test from "node:test";
import {EventEmitter} from "node:events";
import {PassThrough} from "node:stream";
import {appProfilePaths,observeOwnedStartup,watchOwnedStartup} from "./sysprof-owned-launch.mjs";

test("each same-package arm has distinct private writable state and runtime",()=>{
  const dirs=Array.from({length:4},(_,i)=>appProfilePaths(i));
  const all=dirs.flatMap(row=>Object.values(row.environment));
  assert.equal(all.length,20);
  assert.equal(new Set(all).size,20);
  for(const [i,{root,environment:row}] of dirs.entries()){
    assert.equal(root,"/work/sample-"+i);
    assert.equal(row.XDG_RUNTIME_DIR,"/run/user/sample-"+i);
    for(const p of [row.HOME,row.XDG_CONFIG_HOME,row.XDG_CACHE_HOME,row.XDG_DATA_HOME])
      assert.ok(p.startsWith("/work/sample-"+i+"/"));
  }
  for(const i of [4,-1,"0","../home",1.5])assert.throws(()=>appProfilePaths(i),/distinct native probe arm/);
});

test("fragmented owned failure is a redacted bounded category, not raw application output",()=>{
  const w=observeOwnedStartup();
  for(const chunk of ["private /work/unrelated fixture\nWebKit: Failed to fully launch dbus-","proxy\nbwrap: setting up uid",
    " map: Permission denied\n", "Failed to fully launch dbus-proxy\n"])
    w.add(Buffer.from(chunk));
  assert.deepEqual(w.summary({code:null,signal:"SIGTRAP"}),{
    exitCode:null,signal:"SIGTRAP",reasons:["sandboxed-dbus-proxy-failed","uid-map-denied"],scanBudgetReached:false});
  const out=JSON.stringify(w.summary({code:null,signal:"private-unrecognized"}));
  assert.doesNotMatch(out,/private-unrecognized|unrelated|\/work/);
});

test("no classification is invented for absent details or text past the scanner bound",()=>{
  const w=observeOwnedStartup();
  w.add(Buffer.alloc(100000,65));
  w.add(Buffer.from("Failed to fully launch dbus-proxy"));
  assert.deepEqual(w.summary(),{exitCode:null,signal:null,reasons:[],scanBudgetReached:true});
  assert.equal(w.summary({code:127}).exitCode,127);
  assert.equal(w.summary({code:512}).exitCode,null);
});

test("waiting for process and pipe observes a sanitized final substring lost by exit-only evidence",async()=>{
  const child=new EventEmitter();
  child.stderr=new PassThrough();
  let awaited;
  const watcher=watchOwnedStartup(child,{settle:async progress=>{awaited=progress;await progress;}});
  child.stderr.write("before\nFailed to fully launch dbus-");
  child.emit("exit",null,"SIGTRAP");
  const collected=watcher.evidence();
  assert.ok(awaited);
  child.stderr.end("proxy\n");
  assert.deepEqual(await collected,{exitCode:null,signal:"SIGTRAP",reasons:["sandboxed-dbus-proxy-failed"],
    scanBudgetReached:false,outcomeObserved:true,stderrComplete:true});
  watcher.finish();
  assert.equal(await watcher.evidence(),null,"Later renderer loss must not reuse a startup snapshot");
});

test("failure deadline does not invent a terminal state when a descendant still owns the pipe",async()=>{
  const child=new EventEmitter();
  child.stderr=new PassThrough();
  let called=0;
  const witness=watchOwnedStartup(child,{settle:async()=>{called++;}});
  assert.deepEqual(await witness.evidence(),{exitCode:null,signal:null,reasons:[],
    scanBudgetReached:false,outcomeObserved:false,stderrComplete:false});
  assert.equal(called,1);
  child.stderr.destroy();
  child.emit("exit",127,null);
  const truncated=await witness.evidence();
  assert.equal(truncated.exitCode,127);
  assert.equal(truncated.outcomeObserved,true);
  assert.equal(truncated.stderrComplete,false,"Early pipe close is not a complete scan");
});
