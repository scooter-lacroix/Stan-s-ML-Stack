// Test actual UI module with a minimal inert DOM and IPC fixture. These tests
// do NOT provide browser event provenance, layout, GTK or native IPC proof.
import assert from "node:assert/strict";
import {test} from "node:test";
import {createTrainingData,validDatasetReceipt} from "../../ui/training-data.mjs";
const ids=["a","b","c"].map(c=>c.repeat(32));
const data=(id=ids[0],rechecked=false)=>({id,rechecked,schema:"rusty-training-text-jsonl/v1",bytes:37,records:1,longestLineBytes:36,sha256:"d".repeat(64)});
const flush=()=>new Promise(resolve=>setImmediate(resolve));
class Control{
  constructor(doc,container=null){this.ownerDocument=doc;this.container=container;this.hidden=false;this.textContent="";this.attrs=new Map();}
  setAttribute(key,value){this.attrs.set(key,value);}
  getAttribute(key){return this.attrs.get(key)??null;}
  closest(selector){assert.equal(selector,"[hidden]");return this.hidden?this:this.container?.hidden?this.container:null;}
  focus(){this.ownerDocument.activeElement=this;}
}
function dom(){
  const doc={activeElement:null},review=new Control(doc),n={review};
  for(const k of ["choose","stop","status","facts","digest","recheck","discard"])n[k]=new Control(doc,["facts","digest","recheck","discard"].includes(k)?review:null);
  const slot={ownerDocument:doc,isConnected:true,innerHTML:"",querySelector(selector){return n[selector.slice("[data-dataset-".length,-1)];}};
  return {slot,n};
}
function fixture(){
  const calls=[],work=[];
  let current=null,cancelReply=true;
  const controller=createTrainingData({
    owns:slot=>slot===current,channel:()=>({}),invoke:(command,args)=>{
      calls.push([command,command==="training_data_cancel"?{id:args.id}:command==="training_data_recheck"?{id:args.id,events:true}:{events:true}]);
      if(command==="training_data_cancel")return cancelReply;
      return new Promise((resolve,reject)=>work.push({command,args,resolve,reject}));
    }
  });
  return {calls,work,attach(d){current=d?.slot??null;controller.attach(current);},ack(value){cancelReply=value;},click(n,key,trusted=true){n[key].focus();n[key].onclick({isTrusted:trusted});},
    stage(index,id,stage){work[index].args.events.onmessage({id,stage});}};
}
async function select(f,d,{index=0,id=ids[0],receipt=data(id)}={}){
  f.click(d.n,"choose");
  f.stage(index,id,"checking");f.work[index].resolve(receipt);await flush();
}
test("strict scalar receipt schema and bounds",()=>{
  assert.equal(validDatasetReceipt(data(),false),true);
  for(const extra of [{path:"hidden"},{text:"private"},{records:100001},{bytes:64*1024*1024+1},{longestLineBytes:0},{longestLineBytes:38},{sha256:"z".repeat(64)},{rechecked:true},{id:"short"}])
    assert.equal(validDatasetReceipt({...data(),...extra},false),false);
});
test("actual view select, intentional receipt, exact new recheck, discard",async()=>{
  const f=fixture(),d=dom();f.attach(d);
  f.click(d.n,"choose",false);assert.equal(f.work.length,0);
  await select(f,d);
  assert.equal(d.n.review.hidden,false);
  assert.equal(d.n.digest.textContent,data().sha256);
  f.click(d.n,"recheck");
  assert.deepEqual(f.calls.at(-1),["training_data_recheck",{id:ids[0],events:true}]);
  assert.equal(d.n.review.hidden,true);assert.equal(d.n.digest.textContent,"");
  f.stage(1,ids[1],"rechecking");f.work[1].resolve(data(ids[1],true));await flush();
  assert.equal(d.n.status.textContent,"The exact file identity and SHA-256 still match.");
  f.click(d.n,"discard");await flush();
  assert.deepEqual(f.calls.at(-1),["training_data_cancel",{id:ids[1]}]);
  assert.equal(d.n.review.hidden,true);assert.equal(d.n.digest.textContent,"");
});
test("recheck rejects changed digest, counts, bytes and reused ID even with valid wire types",async()=>{
  for(const variant of [{sha256:"e".repeat(64)},{records:2},{bytes:38},{longestLineBytes:35},{id:ids[0]}]){
    const f=fixture(),d=dom();f.attach(d);await select(f,d);f.click(d.n,"recheck");
    const raw={...data(ids[1],true),...variant};f.stage(1,raw.id,"rechecking");f.work[1].resolve(raw);await flush();
    assert.equal(d.n.review.hidden,true);assert.equal(d.n.digest.textContent,"");
    assert.match(d.n.status.textContent,/unverified dataset receipt/);
  }
});
test("cancel overtakes delayed operation ID and late completion cannot restore receipt",async()=>{
  const f=fixture(),d=dom();f.attach(d);f.click(d.n,"choose");
  f.click(d.n,"stop");assert.equal(f.calls.length,1);
  f.stage(0,ids[0],"checking");await flush();
  assert.deepEqual(f.calls[1],["training_data_cancel",{id:ids[0]}]);
  assert.match(d.n.status.textContent,/Waiting for validation to stop/);
  f.work[0].resolve(data());await flush();
  assert.equal(d.n.review.hidden,true);assert.equal(d.n.digest.textContent,"");
  assert.match(d.n.status.textContent,/Selection no longer shown/);
  assert.deepEqual(f.calls[2],["training_data_cancel",{id:ids[0]}]);
});
test("departed pending read stays excluded after return and no late digest/focus",async()=>{
  const f=fixture(),a=dom(),b=dom();f.attach(a);f.click(a.n,"choose");
  f.attach(null);f.stage(0,ids[0],"checking");await flush();f.attach(b);
  f.click(b.n,"choose");assert.equal(f.work.length,1);
  f.work[0].resolve(data());await flush();
  assert.equal(b.n.review.hidden,true);assert.equal(b.n.digest.textContent,"");
  assert.equal(b.n.choose.getAttribute("aria-disabled"),"false");
  f.click(b.n,"choose");f.stage(1,ids[1],"checking");f.work[1].resolve(data(ids[1]));await flush();
  assert.equal(b.n.review.hidden,false);
  a.n.choose.onclick({isTrusted:true});assert.equal(f.work.length,2);
});
test("lost cancel reply permits another exact cancel, never a second chooser",async()=>{
  const f=fixture(),d=dom();f.attach(d);f.click(d.n,"choose");f.stage(0,ids[0],"checking");
  f.ack(Promise.reject(new Error("fixture transport loss")));f.click(d.n,"stop");await flush();
  assert.match(d.n.status.textContent,/Cancel was not confirmed/);
  f.click(d.n,"choose");assert.equal(f.work.length,1);
  f.ack(true);f.click(d.n,"stop");await flush();
  assert.deepEqual(f.calls.slice(1),Array(2).fill(["training_data_cancel",{id:ids[0]}]));
  f.work[0].reject({kind:"canceled"});await flush();
  assert.match(d.n.status.textContent,/Validation canceled/);
  assert.equal(d.n.review.hidden,true);
});
test("malformed path-bearing receipt rejected, parser error reveals only line number",async()=>{
  const f=fixture(),d=dom();f.attach(d);
  await select(f,d,{receipt:{...data(),path:"PRIVATE_FILENAME"}});
  assert.match(d.n.status.textContent,/unverified dataset receipt/);
  assert.equal(d.n.review.hidden,true);assert.equal(d.n.digest.textContent,"");
  f.click(d.n,"choose");f.stage(1,ids[1],"checking");f.work[1].reject({kind:"dataset",error:{kind:"invalidRecord",line:4,path:"PRIVATE_FILENAME",text:"PRIVATE_CORPUS"}});await flush();
  assert.equal(d.n.status.textContent,"Row 4 must contain exactly one JSON string field named text. Choose a corrected file to review.");
});
