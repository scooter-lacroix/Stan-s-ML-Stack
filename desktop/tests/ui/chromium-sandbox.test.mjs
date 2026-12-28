import {test} from "node:test";
import assert from "node:assert/strict";
import {fixtureBrowserOptions,fixtureBrowserPids,fixtureBrowserProgram,inspectOwnedSandbox,processStartTicks} from "./chromium-sandbox.mjs";

const caller = {uid:1001,pid:415};
const ids = [
  {type:"browser",id:420}, {type:"renderer",id:425}, {type:"GPU",id:426},
];
function status(pid,parent,fields={}) {
  return Object.entries({Pid:pid,PPid:parent,NSpid:String(pid),Uid:"1001 1001 1001 1001",
    Seccomp:"2",Seccomp_filters:"1",NoNewPrivs:"0",CapEff:"0000000000000000",...fields})
    .map(([k,v])=>k+":\t"+v).join("\n")+"\n";
}
const renderer = override=>status(425,422,{NSpid:"425 6 7",Seccomp_filters:"2",NoNewPrivs:"1",...override});
function snapshots(overrides = {}) {
  const entries = {420:status(420,415), 421:status(421,420), 422:status(422,421), 425:renderer(),...overrides};
  const read=[];
  return {read,run:()=>inspectOwnedSandbox(fixtureBrowserPids(ids),caller,async pid=>{
    read.push(pid);
    return entries[pid] ?? assert.fail("Unexpected inspection of PID "+pid);
  })};
}

test("verifies the owned renderer under two nested zygotes, not an unrelated GPU process", async () => {
  const {run,read}=snapshots();
  assert.deepEqual(await run(),[{pidNamespaceDepth:2,seccompFilters:1}]);
  assert.deepEqual(read,[420,425,422,421]);
});
test("accepts exactly one namespace level and zero browser filters on a bare stock runner", async () => {
  const {run}=snapshots({420:status(420,415,{Seccomp:"0",Seccomp_filters:"0"}),
    425:renderer({NSpid:"425 6",Seccomp_filters:"1"})});
  assert.deepEqual(await run(),[{pidNamespaceDepth:1,seccompFilters:1}]);
});
test("rejects an unrelated browser before looking at a renderer",async()=>{
  const {run,read}=snapshots({420:status(420,404)});
  await assert.rejects(run(),/not a direct child/);
  assert.deepEqual(read,[420]);
});
test("rejects reused, foreign and detached renderer pids",async()=>{
  for(const override of [{Pid:909},{NSpid:"909 6"},{Uid:"1000 1000 1000 1000"},{PPid:415},{PPid:425}])
    await assert.rejects(snapshots({425:renderer(override)}).run(),/identity|ancestry/);
});
test("rejects an outer-sandbox-only renderer or any missing kernel control",async()=>{
  for(const override of [{NSpid:"425"},{NSpid:"425 0"},{Seccomp_filters:"1"},{Seccomp_filters:""},
    {Seccomp:"0"},{NoNewPrivs:"0"},{CapEff:"0000000000000001"}])
    await assert.rejects(snapshots({425:renderer(override)}).run(),/isolation|identity/);
});
test("cannot pass with missing, shared, unsafe or excessive renderer IDs",()=>{
  const browser=ids.slice(0,1);
  for(const proc of [[],browser,[...ids,ids[0]],[...ids,ids[1]],
    [...browser,{type:"renderer",id:"425"}],[...browser,{type:"renderer",id:1}],
    [...browser,...Array.from({length:9},(_,i)=>({type:"renderer",id:430+i}))]])
    assert.throws(()=>fixtureBrowserPids(proc),/browser and its first fixture renderers/);
});


test("normalizes active POSIX Chromium switch prefixes and recognizes the terminator",()=>{
  const exe="/fixture/chrome-headless-shell";
  assert.equal(fixtureBrowserProgram([exe,"--remote-debugging-pipe","--","-no-sandbox"]),exe);
  assert.equal(fixtureBrowserProgram([exe,"-remote-debugging-pipe"]),exe);
  for(const argv of [[exe,"--","--remote-debugging-pipe"],
     [exe,"--remote-debugging-pipe","-disable-seccomp-filter-sandbox"],
     [exe,"--remote-debugging-pipe","-remote-debugging-port=1"],
     [exe,"--remote-debugging-pipe","--no-sandbox"]])
    assert.throws(()=>fixtureBrowserProgram(argv), /private DevTools pipe/);
});

test("extracts field 22 after a process name with parentheses, preserving exact large tick identity",()=>{
  const suffix = "S "+Array(18).fill("0").join(" ")+" 1234567890987654321 0";
  assert.equal(processStartTicks("420 (name ) remains) "+suffix,420),"1234567890987654321");
  assert.throws(()=>processStartTicks("421 (wrong pid) "+suffix,420),/process generation/);
  assert.throws(()=>processStartTicks("420 (too short) S 123",420),/process generation/);
});


test("all Chromium fixture callers get the same sandbox requirement without changing other engines",()=>{
  const stock = {executablePath:undefined, chromiumSandbox:true,args:["--disable-dev-shm-usage"]};
  assert.deepEqual(fixtureBrowserOptions("chromium",""),stock);
  assert.deepEqual(fixtureBrowserOptions("chromium","/approved/browser"),{...stock,executablePath:"/approved/browser"});
  assert.deepEqual(fixtureBrowserOptions("webkit","/approved/browser"),{});
  assert.deepEqual(fixtureBrowserOptions("firefox","/approved/browser"),{});
  assert.notEqual(fixtureBrowserOptions("chromium","").args,fixtureBrowserOptions("chromium","").args);
});
