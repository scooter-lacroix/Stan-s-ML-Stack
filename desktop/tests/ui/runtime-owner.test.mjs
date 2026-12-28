import assert from "node:assert/strict";
import test from "node:test";
import {createOwnerInstaller,validOffer} from "../../ui/runtime-owner.mjs";

const id="a".repeat(32);
const offer=(state="ready",key=id)=>({state,destination:"/private/home/.mlstack/components/llama-cpp",
  archiveBytes:44_403_219,installedBytes:203_835_146,requiredBytes:248_400_000,availableBytes:340_000_000,
  sourceRevision:"8317454b64456fd372b21f6218f435376578b49c",id:state==="ready"?key:null});
function deferred(){let resolve,reject;const promise=new Promise((y,n)=>{resolve=y;reject=n;});return {promise,resolve,reject};}
const turn=()=>new Promise(r=>setImmediate(r));
function surface(doc){
  const nodes=new Map(),nested=new Map();
  function element(){
    const attrs=new Map();
    return Object.assign(new EventTarget(),{ownerDocument:doc,isConnected:true,textContent:"",hidden:false,disabled:false,
      focus(){doc.activeElement=this;},setAttribute(k,v){attrs.set(k,v);},getAttribute(k){return attrs.get(k)??null;},
      removeAttribute(k){attrs.delete(k);}});
  }
  return {ownerDocument:doc,innerHTML:"",
    querySelector(q){
      const name=q.match(/^\[data-owner-([a-z-]+)\]$/)?.[1];
      if(!name || !this.innerHTML.includes("data-owner-"+name))return null;
      if(!nodes.has(name)){
        const node=element();
        if(name==="dependencies")node.querySelector=selector=>{
          const field=selector.match(/^\[(data-dependency-(?:check|stop|model|setup))\]$/)?.[1];
          const token=field || (selector==="#first-dependency-status"?'id="first-dependency-status"':null);
          if(!token || !this.innerHTML.includes(token))return null;
          if(!nested.has(selector))nested.set(selector,element());
          return nested.get(selector);
        };
        nodes.set(name,node);
      }
      return nodes.get(name);
    }};
}
function scene(){
  let active=null,interactive=true; const doc={activeElement:null}, calls=[], updates=[], jobs=[];
  function invoke(command,args){
    calls.push([command,args]);
    if(command==="inference_owner_install_discard")return Promise.resolve(true);
    const d=deferred();jobs.push([command,d]);return d.promise;
  }
  const api=createOwnerInstaller({invoke,channel(){const c={};updates.push(c);return c;},
    owns:node=>node===active,interactive:()=>interactive});
  const attach=()=>{active=surface(doc);api.attach(active);return active;};
  const node=(name,slot=active)=>slot.querySelector("[data-owner-"+name+"]");
  const click=(name,slot=active,trusted=true)=>node(name,slot).onclick({isTrusted:trusted});
  return {attach,node,click,calls,updates,jobs,doc,modal(v){interactive=!v;},leave(){active=null;api.attach(null);}};
}
test("receipts must describe an eligible native offer and credible byte totals",()=>{
  assert.ok(validOffer(offer()));assert.ok(validOffer(offer("existing")));
  for(const corrupt of [{id:null},{id:"path"},{state:"other"},{requiredBytes:3},{availableBytes:2},{destination:"relative"},
    {state:"existing"},{sourceRevision:"m".repeat(40)}])assert.equal(Boolean(validOffer({...offer(),...corrupt})),false);
});
test("only a trusted explicit review followed by a separate consent starts any transfer",async()=>{
  const s=scene();s.attach();assert.equal(s.calls.length,0);
  s.click("apply");s.click("check",undefined,false);assert.equal(s.calls.length,0);
  s.node("check").focus();s.click("check");assert.equal(s.doc.activeElement,s.node("check"));
  s.click("check");assert.equal(s.calls.length,1);s.jobs[0][1].resolve(offer());await turn();
  assert.match(s.node("status").textContent,/Nothing has been downloaded/);assert.equal(s.node("apply").hidden,false);
  s.node("apply").focus();s.click("apply");s.click("apply");assert.equal(s.calls.length,2);
  assert.equal(s.jobs[1][0],"inference_owner_install");assert.equal(s.calls[1][1].id,id);
  assert.equal(s.doc.activeElement,s.node("cancel"));
  s.updates[0].onmessage({phase:"downloading",bytes:1024,total:44_403_219});
  assert.equal(s.node("meter").value,1024);
  s.updates[0].onmessage({phase:"downloading",bytes:11,total:44_403_219});
  assert.equal(s.node("meter").value,1024);
  s.jobs[1][1].resolve({outcome:"installed"});await turn();
  assert.match(s.node("status").textContent,/^Installed\./);assert.equal(s.node("verify").hidden,false);
  assert.equal(s.doc.activeElement,s.node("check"));assert.equal(s.calls.length,2);
  const panel=s.node("dependencies");assert.equal(panel.hidden,false);
  assert.equal(panel.querySelector("[data-dependency-model]").getAttribute("aria-disabled"),"true");
  assert.match(panel.querySelector("#first-dependency-status").textContent,/haven’t been checked/);
});
test("mount loss retires only the late ready review, and never submits it",async()=>{
  const s=scene(),old=s.attach();s.click("check");s.leave();s.attach();s.jobs[0][1].resolve(offer());await turn();
  assert.deepEqual(s.calls.map(([c])=>c),["inference_owner_install_review","inference_owner_install_discard"]);
  s.click("apply",old);s.click("apply");assert.equal(s.calls.length,2);
  s.click("check");s.jobs[1][1].resolve(offer("existing"));await turn();assert.equal(s.node("apply").hidden,true);
  assert.match(s.node("status").textContent,/Nothing will be replaced/);assert.equal(s.node("verify").hidden,false);
  assert.equal(s.node("dependencies").hidden,false);
  assert.equal(s.node("dependencies").querySelector("[data-dependency-model]").getAttribute("aria-disabled"),"true");
});
test("dialogs do not suppress actual result or move focus; accepted Stop isn't a stopped result",async()=>{
  const s=scene();s.attach();s.click("check");s.modal(true);
  const dialogFocus={};s.doc.activeElement=dialogFocus;s.jobs[0][1].resolve(offer());await turn();
  assert.equal(s.node("apply").hidden,false);s.click("apply");assert.equal(s.calls.length,1);
  s.modal(false);s.click("apply");const first=s.updates[0];s.click("cancel");s.click("cancel");
  assert.equal(s.calls.filter(([c])=>c.endsWith("_cancel")).length,1);s.jobs[2][1].reject("lost");await turn();
  assert.match(s.node("status").textContent,/not confirmed/);
  s.click("cancel");s.jobs[3][1].resolve(true);await turn();assert.match(s.node("status").textContent,/Stop requested/);
  s.modal(true);first.onmessage({phase:"staging",bytes:2048,total:203_835_146});
  s.jobs[1][1].resolve({outcome:"rescan"});await turn();
  assert.equal(s.node("cancel").hidden,true);assert.match(s.node("status").textContent,/could not confirm the final folder sync/);
  assert.equal(s.doc.activeElement,dialogFocus);
});
test("leaving an accepted job does not cancel it; new inspector observes terminal result and no implicit retry",async()=>{
  const s=scene();s.attach();s.click("check");s.jobs[0][1].resolve(offer());await turn();s.click("apply");
  s.leave();s.attach();assert.ok(!s.node("cancel").hidden);
  s.jobs[1][1].resolve({outcome:"stopped"});await turn();
  assert.match(s.node("status").textContent,/before the files were published/);
  assert.equal(s.node("verify").hidden,true);assert.equal(s.calls.length,2);
  s.click("apply");assert.equal(s.calls.length,2);
});
