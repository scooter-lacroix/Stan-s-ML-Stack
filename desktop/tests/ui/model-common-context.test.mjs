import assert from "node:assert/strict";
import test from "node:test";
import {readFileSync} from "node:fs";
import {commonContextPlanning,commonContextMarkup,createCommonContextSelection,hypotheticalAllowance}
  from "../../ui/model-catalog.mjs";

const MiB=1024**2,contexts=[512,1024,2048,4096,8192,16384,32768],copy=structuredClone;
function entry(digit,{bytes=3072,limit=32768,kv=4096,capacity=0,ambiguous=false}={}){
  const digest=digit.repeat(64);
  const item={handle:"gguf-"+digest,repo:"fixture/Shared-name",revision:digit.repeat(40),license:"apache-2.0",
    variant:{id:"variant-"+digest,format:"gguf",label:"Shared variant",pinned:true,bytes,
      files:[{name:"model.gguf",sha256:digest,bytes}]}};
  const floor=bytes+Math.floor(bytes/5)+512*MiB;
  const choices=limit!==null&&kv!==null&&!ambiguous?contexts.filter(n=>n<=limit).map(contextTokens=>({contextTokens,
    logicalFp16KvBytes:kv*contextTokens,illustrativeCpuBudgetBytes:floor+kv*contextTokens})):[];
  const localPlanning={modelFileBytes:bytes,declaredContextTokens:limit,contextAmbiguous:ambiguous,
    logicalFp16KvBytesPerToken:kv,provisionalFileFloorBytes:floor,
    capacity:{basis:capacity===null?"unavailable":"hostAvailable",planningBytes:capacity},choices,
    largestListedWithinBudget:capacity===null?null:choices.filter(c=>c.illustrativeCpuBudgetBytes<=capacity).at(-1)?.contextTokens??null};
  return {item,proof:{status:"verified",item,localPlanning}};
}
const first=entry("1"), second=entry("2",{kv:8192,capacity:32*1024**3});
const third=entry("3",{limit:1024}), fourth=entry("4",{kv:null}), fifth=entry("5");
test("exact common-context facts are independent of old capacity readings, with no ordering or tie preference",()=>{
  const report=commonContextPlanning([second,first,third,fourth],32768,"700");
  assert.deepEqual(report.rows.map(r=>r.item.handle),[second,first,third,fourth].map(r=>r.item.handle));
  assert.deepEqual(report.rows.map(r=>r.reason),[null,null,"aboveDeclaredContext","unknownGeometry"]);
  assert.deepEqual(report.rows.map(r=>r.logicalFp16KvBytes),[8192*32768,4096*32768,null,null]);
  assert.deepEqual(report.rows.map(r=>r.illustrativeCpuBudgetBytes),
    [second.proof.localPlanning.choices.at(-1).illustrativeCpuBudgetBytes,first.proof.localPlanning.choices.at(-1).illustrativeCpuBudgetBytes,null,null]);
  assert.deepEqual(report.rows.map(r=>r.allowanceRelation),["aboveAllowance","withinAllowance",null,null]);
  const html=commonContextMarkup(report);
  assert.match(html,/Earlier memory readings are not used or compared/);
  assert.match(html,/No ranking, measured fit or runtime recommendation/);
  assert.match(html,/hypothetical allowance/);
  assert.match(html,/exceeds the declared GGUF context/);
  assert.match(html,/Complete uniform attention geometry could not be established/);
  assert.doesNotMatch(html,/Within reading|Above reading|Estimated available host RAM|<button|data-model-action|Best model|Recommended model/);
  for(const row of report.rows)assert.ok(html.includes(row.item.handle));
  const reversedCapacity=copy(second);reversedCapacity.proof.localPlanning.capacity.planningBytes=0;
  reversedCapacity.proof.localPlanning.largestListedWithinBudget=null;
  assert.deepEqual(commonContextPlanning([first,reversedCapacity],32768,"700").rows,
    commonContextPlanning([first,second],32768,"700").rows);
  const equal=entry("6"),almost=entry("7",{bytes:3073});
  const ties=commonContextPlanning([equal,first,almost],512,"");
  assert.deepEqual(ties.rows.map(r=>r.item.handle),[equal,first,almost].map(r=>r.item.handle));
  assert.equal(ties.rows[0].illustrativeCpuBudgetBytes,ties.rows[1].illustrativeCpuBudgetBytes);
  assert.notEqual(ties.rows[0].illustrativeCpuBudgetBytes,ties.rows[2].illustrativeCpuBudgetBytes);
  const tieHtml=commonContextMarkup(ties);
  for(const r of ties.rows)assert.ok(tieHtml.includes(r.illustrativeCpuBudgetBytes.toLocaleString()+" bytes"));
  assert.ok(ties.rows.every(r=>r.allowanceRelation===null));
});
test("unknown or malformed local context evidence never produces a number, beyond declared limit remains distinct",()=>{
  const malformed=copy(first);malformed.proof.localPlanning.choices[0].logicalFp16KvBytes++;
  const unavailable=copy(second);unavailable.proof.localPlanning=null;
  const conflict=entry("8",{limit:null,ambiguous:true});
  const absent=entry("9",{limit:null});
  const report=commonContextPlanning([malformed,unavailable,conflict,absent],512,"1");
  assert.deepEqual(report.rows.map(r=>r.reason),["planningUnavailable","planningUnavailable","ambiguousContext","unknownContext"]);
  assert.ok(report.rows.every(r=>r.logicalFp16KvBytes===null&&r.illustrativeCpuBudgetBytes===null&&r.allowanceRelation===null));
  assert.doesNotMatch(commonContextMarkup(report),/Logical FP16 K\/V|Illustrative CPU budget<\/dt>/);
  const noGeometry=entry("a",{limit:511,kv:null});
  assert.equal(commonContextPlanning([first,noGeometry],512,"").rows[1].reason,"aboveDeclaredContext");
  for(const mut of [
    p=>p.modelFileBytes++,p=>p.provisionalFileFloorBytes++,p=>p.declaredContextTokens=2147483648,
    p=>p.logicalFp16KvBytesPerToken="4096",p=>p.choices=[],
    p=>p.capacity={basis:"unavailable",planningBytes:1},p=>p.largestListedWithinBudget=32768
  ]){
    const bad=copy(first);mut(bad.proof.localPlanning);
    assert.equal(commonContextPlanning([bad,second],512,"").rows[0].reason,"planningUnavailable");
  }
  for(const value of [null,undefined,"512",0,513,65536,[],true])
    assert.equal(commonContextPlanning([first,second],value,""),null);
  const downloadOnly=copy(first);delete downloadOnly.proof.localPlanning;
  const stale=copy(first);stale.proof.item={...stale.item,revision:"f".repeat(40)};
  const badFile=copy(first);badFile.proof.item={...badFile.item,variant:{...badFile.item.variant,files:[{...badFile.item.variant.files[0],sha256:"c".repeat(64)}]}};
  const unverified=copy(first);unverified.proof.status="error";
  for(const entries of [[],[first],[first,first],[first,second,third,fourth,fifth],[downloadOnly,second],[stale,second],[badFile,second],[unverified,second],[null,second]])
    assert.equal(commonContextPlanning(entries,512,""),null);
});
test("manual allowance is optional, exact whole MiB and never inferred from a previous reading",()=>{
  assert.deepEqual(hypotheticalAllowance(""),{kind:"none",bytes:null});
  assert.deepEqual(hypotheticalAllowance("1"),{kind:"manual",bytes:MiB});
  assert.equal(hypotheticalAllowance("8589934591").bytes,8589934591*MiB);
  for(const bad of [null,undefined,1,[],"0","-1","+1","01","1.0","1e3"," 1","1 ","1\n","Infinity","8589934592","9999999999","10000000000"]){
    assert.deepEqual(hypotheticalAllowance(bad),{kind:"invalid",bytes:null});
    assert.ok(commonContextPlanning([first,second],1024,bad).rows.every(r=>r.allowanceRelation===null));
  }
});
test("selection is exact, bounded, manual, and retired across proof, page, scope and visit changes",()=>{
  const session=createCommonContextSelection(),entries=[first,second,third,fourth,fifth];
  assert.equal(session.reconcile(entries),true);
  assert.equal(session.snapshot().selected.size,0);
  assert.equal(session.snapshot().report,null);
  for(const row of entries.slice(0,4))assert.equal(session.toggle(row.item.handle,true),true);
  assert.equal(session.toggle(fifth.item.handle,true),false);
  assert.equal(session.toggle("gguf-"+"a".repeat(64),true),false);
  assert.equal(session.toggle(first.item.handle,"false"),false);
  assert.equal(session.chooseContext("1024"),true);session.setManual("700");
  assert.equal(session.snapshot().report.rows.length,4);
  assert.equal(session.reconcile(entries),false);
  assert.equal(session.snapshot().selected.size,4);
  for(const raw of [1024,"01024","1024\n","1025",null])assert.equal(session.chooseContext(raw),false);
  assert.equal(session.toggle(second.item.handle,false),true);
  assert.equal(session.toggle(fifth.item.handle,true),true);
  for(const next of [[copy(first),second,third,fourth,fifth],[first,second,third,fourth], [first,{item:second.item,proof:{...second.proof}},third,fourth,fifth],[]]){
    session.reconcile(next);
    assert.equal(session.snapshot().selected.size,0);
    assert.equal(session.snapshot().context,"");
    assert.equal(session.snapshot().manual,"");
    assert.equal(session.snapshot().report,null);
    session.reconcile(entries);session.toggle(first.item.handle,true);session.toggle(second.item.handle,true);
    session.chooseContext("512");session.setManual("1");
  }
  session.retire();session.reconcile(entries);
  assert.equal(session.snapshot().report,null,"A→B→A/remount does not revive selected rows");
  const onlyDownload=copy(second);delete onlyDownload.proof.localPlanning;
  session.reconcile([first,onlyDownload]);assert.deepEqual(session.snapshot().entries,[]);
  session.reconcile([first,first,second]);assert.deepEqual(session.snapshot().entries,[]);
});
const source=readFileSync(new URL("../../ui/model-catalog.mjs",import.meta.url),"utf8");
const excerpt=(start,end)=>{const i=source.indexOf(start),j=source.indexOf(end,i);assert.ok(i>=0&&j>i);return source.slice(i,j);};
// Real controller body, ordinary local synthetic DOM seam. No installed
// browser or native scope is asserted by this test.
test("actual tray controller preserves focus and rejects stale or untrusted control events",()=>{
  const make=new Function("entries","createCommonContextSelection","commonContextMarkup",String.raw
    `let scope=true,owns=true,store="ready",storeAttempt=null,libraryRefresh=null,busy=false;
    const commonAvailableGetter=()=>scope,ownsInstalled=()=>owns,transferBusy=()=>busy;
    let commonAvailable=true;
    const table=entries.map(e=>e.item),modelProof=item=>entries.find(e=>e.item===item)?.proof;
    const commonSelection=createCommonContextSelection(),commonResultMarkup=new WeakMap();
    const document={activeElement:null},nodes=new Map(),setAttr=()=>{};class Element{}
    const makeNode=(id)=>({id,hidden:false,open:false,value:"",textContent:"",innerHTML:"",attrs:new Map(),
      getAttribute(k){return this.attrs.get(k)??null;},setAttribute(k,v){this.attrs.set(k,v);},
      focus(){document.activeElement=this;}});
    const panel=makeNode("panel"),summary=makeNode("summary"),outside=makeNode("outside"),title=makeNode("title"),
      options=makeNode("options"),result=makeNode("result"),context=makeNode("context"),allowance=makeNode("allowance"),status=makeNode("status");
    const label=makeNode("label");
    panel.hidden=true;options.children=[];options.querySelectorAll=()=>options.children;
    options.contains=n=>n===label||options.children.includes(n);
    panel.contains=n=>[summary,context,allowance,label,...options.children].includes(n);
    panel.querySelector=()=>summary;
    const find=key=>nodes.get(key)??null;
    for(const [id,node] of [["#model-common-context",panel],["#model-library-title",title],["#model-common-options",options],
      ["#model-common-result",result],["#model-common-tokens",context],["#model-common-allowance",allowance],["#model-common-status",status]])nodes.set(id,node);
    const write=(selector,markup)=>{const node=find(selector);node.innerHTML=markup;
      if(node===options)node.children=[...markup.matchAll(/data-model-common-choice="([^"]+)"/g)].map(m=>
        ({...makeNode("checkbox"),dataset:{modelCommonChoice:m[1]},checked:false,disabled:false}));};
    const note=(selector,message)=>{find(selector).textContent=message;};
    const esc=String;
    `+
    excerpt("const comparisonLimit=","const allowanceMiB=")+
    excerpt("  function comparisonCurrent()","  function resultsMarkup(")+
    excerpt("  function onClick(event)","  function onSubmit(event)")+
    String.raw`
    return {panel,summary,label,outside,title,options,result,context,allowance,status,document,render:renderCommonContext,
      retire:retireCommonContext,click:onClick,change:onChange,input:onInput,snapshot:()=>commonSelection.snapshot(),
      check(key,value){if(key==="scope")commonAvailable=value;if(key==="owns")owns=value;if(key==="store")store=value;
        if(key==="read")storeAttempt=value;if(key==="refresh")libraryRefresh=value;if(key==="busy")busy=value;},
      activate(){commonAvailable=true;owns=true;store="ready";storeAttempt=null;libraryRefresh=null;busy=false;renderCommonContext();panel.open=true;}};
    `);
  const f=make([first,second,third],createCommonContextSelection,commonContextMarkup);
  const click=(target,trust=true)=>{let prevented=false;
    f.click({target,isTrusted:trust,preventDefault(){prevented=true;}});return prevented;};
  f.activate();assert.equal(f.panel.hidden,false);const old=f.options.children[0];old.checked=true;
  const canceled=click(old,false);
  // A native checkbox activation can produce trusted change after an
  // untrusted click (the actual hosted RED). Even if delivered, it must
  // never select a model. This is independent of preventDefault rollback.
  f.change({target:old,isTrusted:true});
  assert.equal(f.snapshot().selected.size,0,"Trusted follow-up of untrusted click cannot edit state");
  assert.equal(canceled,true,"Cancel synthetic activation before native default action");
  assert.equal(old.checked,false,"Notification sync restores admitted checkedness");
  assert.equal(click(f.label,false),true,"Synthetic label forwarding is canceled");
  assert.equal(click(f.label,true),false,"Genuine label default forwarding is retained");
  old.checked=true;f.change({target:old,isTrusted:false});assert.equal(f.snapshot().selected.size,0);
  assert.equal(old.checked,false);
  f.document.activeElement=old;old.checked=true;assert.equal(click(old),false);
  f.change({target:old,isTrusted:true});
  assert.equal(f.document.activeElement,old);assert.equal(f.snapshot().selected.size,1);
  const other=f.options.children[1];other.checked=true;click(other);f.change({target:other,isTrusted:true});
  assert.equal(f.snapshot().selected.size,2);
  f.context.value="1024";f.change({target:f.context,isTrusted:false});assert.equal(f.snapshot().report,null);
  f.document.activeElement=f.context;f.change({target:f.context,isTrusted:true});
  assert.equal(f.document.activeElement,f.context);assert.match(f.result.innerHTML,/Illustrative memory at/);
  f.allowance.value="700";f.input({target:f.allowance,isTrusted:false});assert.equal(f.snapshot().allowance.kind,"none");
  f.document.activeElement=f.allowance;f.input({target:f.allowance,isTrusted:true});
  assert.equal(f.document.activeElement,f.allowance);assert.equal(f.snapshot().allowance.kind,"manual");
  f.retire();assert.equal(f.document.activeElement,f.title);assert.equal(f.panel.hidden,true);
  f.activate();old.checked=true;click(old);f.change({target:old,isTrusted:true});assert.equal(f.snapshot().selected.size,0,"Detached old checkbox cannot edit current tray");
  for(const [key,value] of [["scope",false],["owns",false],["store","loading"],["read",{}],["refresh","pending"],["refresh","error"],["busy",true]]){
    f.activate();const a=f.options.children[0];a.checked=true;click(a);f.change({target:a,isTrusted:true});
    f.document.activeElement=f.outside;f.check(key,value);f.render();
    assert.equal(f.panel.hidden,true,key);assert.equal(f.document.activeElement,f.outside,key);
    f.activate();assert.equal(f.snapshot().selected.size,0,key);assert.equal(f.snapshot().context,"",key);
    assert.equal(f.result.innerHTML,"",key);
  }
  f.activate();f.panel.open=false;f.options.children[0].checked=true;
  assert.equal(click(f.options.children[0]),true);f.change({target:f.options.children[0],isTrusted:true});
  assert.equal(f.snapshot().selected.size,0,"Closed tray cannot edit");
});

test("current native route capability and settled callback retain every exact guard",()=>{
  const routes=readFileSync(new URL("../../ui/model-routes.mjs",import.meta.url),"utf8");
  const get=(a,b)=>{const i=routes.indexOf(a),j=routes.indexOf(b,i);assert.ok(i>=0&&j>i);return routes.slice(i,j);};
  const capability=get("  function localComparisonSupported(","  function loadModel(");
  const callback=get("         onActivitySettled:()=>{","         }})).catch").replace("onActivitySettled:()=>{","const settled=()=>{")+"};";
  const fixture=new Function("context",
    'let platform="linux",sandbox="native",owned=true,current=context,calls=0;const values=[],ownsLibrary=()=>owned,'+
    'launchContext=()=>current,catalog={setLocalComparisonAvailable:value=>values.push(value)},catalogActivitySettled=()=>calls++;'+
    capability+callback+
    'return {values,settled,cap:localComparisonSupported,updates:()=>calls,change(next,os="linux",box="native",owns=true){'+
    'current=next;platform=os;sandbox=box;owned=owns;}};');
  const current={scope:"linux",enabled:true,installSupported:true,blocked:false,restartRequired:false,cleanupPending:false};
  const f=fixture(current);
  assert.equal(f.cap(current),true);f.settled();assert.deepEqual(f.values,[true]);
  for(const mutation of [{scope:"flatpak"},{scope:"wsl2"},{enabled:false},{installSupported:false},{blocked:true},{restartRequired:true},{cleanupPending:true}]){
    const denied={...current,...mutation};f.change(denied);
    assert.equal(f.cap(denied),false);f.settled();assert.equal(f.values.at(-1),false);
  }
  for(const [os,box] of [["windows","native"],["linux","flatpak"],["darwin","native"]]){
    f.change(current,os,box);f.settled();assert.equal(f.values.at(-1),false);
  }
  const before=f.values.length,oldUpdates=f.updates();f.change(current,"linux","native",false);f.settled();
  assert.equal(f.values.length,before,"A departed Library cannot reenable the old tray");
  assert.equal(f.updates(),oldUpdates+1,"Existing activity settlement remains forwarded");
  f.change(current);f.settled();assert.equal(f.values.at(-1),true,"Actual current unblocked context needed after settle");
});
