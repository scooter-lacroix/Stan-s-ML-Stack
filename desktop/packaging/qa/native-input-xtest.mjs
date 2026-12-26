// One private fixed-action XTest subprocess per diagnostic sample.
// Python reports actual monotonic onset immediately before each XTest action.
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {fileURLToPath} from "node:url";

const script=fileURLToPath(new URL("native-input-xtest.py",import.meta.url));
const allowed=new Set(["components","type","clear","overview"]);
const integer=x=>Number.isSafeInteger(x)&&x>=0;
const ns=x=>typeof x==="string"&&/^\d{1,20}$/.test(x)?BigInt(x):null;
const refused=(uncertain=false)=>Object.assign(new Error(uncertain?"native XTest cleanup uncertain":"native XTest helper refused"),{code:uncertain?"native-cleanup-uncertain":"native-refused"});

export async function openNativeXTest({session,points,nativeBounds}) {
  assert.ok(Number.isSafeInteger(session.pid)&&session.pid>0&&/^[1-9]\d{0,9}$/.test(session.win));
  const [,,width,height]=nativeBounds;
  const args=[session.pid,session.win,width,height,points.components.x,points.components.y,points.overview.x,points.overview.y];
  assert.ok(args.every(x=>integer(Number(x))));
  const start=process.hrtime.bigint();
  const child=spawn("python3",[script,...args.map(String)],{stdio:["pipe","pipe","ignore"]});
  let buffer="",pending=null,failed=false,closed=false;
  const fail=()=>{
    failed=true;
    if(pending){const p=pending;pending=null;clearTimeout(p.timer);p.reject(refused(p.input));}
    child.kill();
  };
  child.once("error",fail);
  const ended=new Promise(resolve=>child.once("close",()=>{closed=true;if(pending)fail();resolve();}));
  child.stdin.on("error",fail);
  child.stdout.setEncoding("utf8");
  child.stdout.on("data",chunk=>{
    if(failed)return;
    buffer+=chunk;
    if(buffer.length>2048){fail();return;}
    const end=buffer.indexOf("\n");
    if(end===-1)return;
    if(!pending||buffer.slice(end+1).length){fail();return;}
    const p=pending;pending=null;clearTimeout(p.timer);
    let value;
    try{value=JSON.parse(buffer.slice(0,end));}catch{p.reject(refused(p.input));fail();return;}
    buffer="";
    if(value?.cleanupUncertain===true){p.reject(refused(true));fail();return;}
    if(value?.refused===true){p.reject(refused(false));fail();return;}
    p.resolve(value);
  });
  function receive(write){
    assert.ok(!pending&&!failed&&!closed,"native XTest helper unavailable");
    return new Promise((resolve,reject)=>{
      const timer=setTimeout(fail,2500);
      pending={resolve,reject,timer,input:allowed.has(write)};
      if(write)child.stdin.write(write+"\n",error=>{if(error)fail();});
    });
  }
  try{
    const ready=await receive();
    const clock=ns(ready?.clockNs);
    const end=process.hrtime.bigint();
    assert.ok(ready?.ready===true&&clock!==null&&clock>=start&&clock<=end+1000000n,
      "helper and Node host monotonic clocks not aligned");
  }catch(error){fail();throw error;}
  return {
    async act(kind){
      assert.ok(allowed.has(kind),"not a fixed synthetic XTest action");
      const before=process.hrtime.bigint();
      const result=await receive(kind),after=process.hrtime.bigint();
      const wanted=kind==="type"?["focus","type"]:[kind];
      if(!(Array.isArray(result?.onsets)&&result.onsets.length===wanted.length&&
        result.onsets.every((onset,i)=>onset.kind===wanted[i]&&ns(onset.ns)!==null&&
          ns(onset.ns)>=before&&ns(onset.ns)<=after&&(!i||ns(onset.ns)>=ns(result.onsets[i-1].ns))))) {fail();throw refused(true); }
      return result.onsets.map(onset=>({kind:onset.kind,ns:ns(onset.ns)}));
    },
    async close(){
      let timer;
      try{if(!failed&&!closed)assert.equal((await receive("quit"))?.closed,true);}
      finally{
        child.stdin.end();
        if(failed)child.kill();
        await Promise.race([ended,new Promise(resolve=>{timer=setTimeout(()=>{child.kill();resolve();},1000);})]);
        clearTimeout(timer);
      }
    }
  };
}
