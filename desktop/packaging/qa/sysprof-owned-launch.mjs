// Private Sysprof probe only. Separate the writable app state of every arm
// and record only allowlisted launch error categories, never stderr text.
import assert from "node:assert/strict";

const reasons=new Map([
  ["bwrap: setting up uid map: Permission denied","uid-map-denied"],
  ["bwrap: Unable to create new namespace: Operation not permitted","namespace-denied"],
  ["bwrap: loopback: Failed RTM_NEWADDR","private-loopback-denied"],
  ["Failed to fully launch dbus-proxy","sandboxed-dbus-proxy-failed"],
  ["cannot open display:","private-display-unavailable"],
]);
const longest=Math.max(...Array.from(reasons.keys(),value=>value.length));
const byteBudget=32*1024;
const signals=new Set(["SIGABRT","SIGBUS","SIGILL","SIGKILL","SIGSEGV","SIGTERM","SIGTRAP"]);

export function appProfilePaths(index) {
  assert.ok(Number.isSafeInteger(index)&&index>=0&&index<4,"Expected a distinct native probe arm");
  const root="/work/sample-"+index;
  return {root, environment:{HOME:root+"/home",XDG_CONFIG_HOME:root+"/config",XDG_CACHE_HOME:root+"/cache",
    XDG_DATA_HOME:root+"/data",XDG_RUNTIME_DIR:"/run/user/sample-"+index}};
}

export function observeOwnedStartup() {
  const observed=new Set();
  let tail="", bytes=0, truncated=false;
  return {
    add(chunk) {
      const n=Math.min(chunk.length,byteBudget-bytes);
      if(n<chunk.length)truncated=true;
      if(!n)return;
      const text=tail+chunk.toString("latin1",0,n);
      bytes+=n;
      for(const [value,category] of reasons) if(text.includes(value)) observed.add(category);
      tail=text.slice(-longest+1);
    },
    summary(result) {
      const code=result?.code;
      const signal=result?.signal;
      return {exitCode:Number.isInteger(code)&&code>=0&&code<=255?code:null,
        signal:signal?(signals.has(signal)?signal:"other"):null,
        reasons:[...observed].sort(),scanBudgetReached:truncated};
    },
  };
}

async function settleStartup(progress) {
  let timer;
  try {
    await Promise.race([progress,new Promise(resolve=>{timer=setTimeout(resolve,250);})]);
  } finally { clearTimeout(timer); }
}

export function watchOwnedStartup(child,{settle=settleStartup}={}) {
  const observer=observeOwnedStartup();
  let capture=true, outcome, outcomeObserved=false, stderrComplete=false;
  const finished=new Promise(resolve=>{
    child.once("exit",(code,signal)=>{
      outcome={code,signal};
      outcomeObserved=true;
      resolve();
    });
    child.once("error",()=>{
      outcomeObserved=true;
      resolve();
    });
  });
  const drained=child.stderr ? new Promise(resolve=>{
    child.stderr.once("end",()=>{
      stderrComplete=true;
      resolve();
    });
    child.stderr.once("close",resolve);
  }) : Promise.resolve();
  child.stderr?.on("data",observer.add);
  const progress=Promise.all([finished,drained]);
  return {
    finish(){
      capture=false;
      child.stderr?.removeListener("data",observer.add).resume();
    },
    async evidence(){
      if (!capture) return null;
      // Node exit may precede the last pipe bytes. Never delay the next
      // cleanup indefinitely if a child or its descendants hold the pipe.
      if (!outcomeObserved||!stderrComplete) await settle(progress);
      return {...observer.summary(outcome),outcomeObserved,stderrComplete};
    },
  };
}
