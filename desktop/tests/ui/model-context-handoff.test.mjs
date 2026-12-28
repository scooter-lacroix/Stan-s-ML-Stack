import assert from "node:assert/strict";
import test from "node:test";
import {decodeContextHint,verifiedContextHint,matchesContextModel,canAdoptContext} from "../../ui/model-context-handoff.mjs";
const id="c".repeat(64),item={handle:"gguf-"+id,repo:"bartowski/Model",revision:"a".repeat(40),variant:{id:"variant-"+id}};
const model={id:item.handle,label:item.repo,revision:item.revision,variantId:item.variant.id,verified:false};
const plan={choices:[{contextTokens:512},{contextTokens:1024}]};
const hint=verifiedContextHint(item,plan,1024);
const detected={backend:"rustyLlama",state:"detected",provenance:null,options:[{key:"contextSize",min:1,max:1048576}]};
test("exact verified planning draft, not runtime or launch authority",()=>{
  assert.deepEqual(hint,{handle:item.handle,repo:item.repo,revision:item.revision,variantId:item.variant.id,contextTokens:1024});
  assert.deepEqual(decodeContextHint(hint),hint);
  assert.equal(verifiedContextHint(item,plan,2048),null);
  assert.equal(verifiedContextHint(item,null,1024),null);
  assert.equal(matchesContextModel(hint,model),true);
  assert.equal(canAdoptContext(hint,model,detected),true);
});
test("reject stale identity, malformed or invented planning values",()=>{
  for(const raw of [null,[],{...hint,contextTokens:"1024"},{...hint,contextTokens:1536},{...hint,contextTokens:NaN},{...hint,handle:"other"},{...hint,repo:"../file"},{...hint,revision:"a"},{...hint,variantId:"variant-"+"d".repeat(64)},{...hint,launch:true}])
    assert.equal(decodeContextHint(raw),null);
  for(const row of [null,{...model,id:"gguf-"+"d".repeat(64)},{...model,label:"other/Model"},{...model,revision:"b".repeat(40)},{...model,variantId:"variant-"+"d".repeat(64)}])
    assert.equal(canAdoptContext(hint,row,detected),false);
});
test("detected native option or pinned available receipt only; no invented execution or insufficient range",()=>{
  const available={...detected,state:"available",provenance:{verification:"pinnedArtifact",artifactSha256:"b".repeat(64),version:"Pinned fixture",revision:"a".repeat(40)}};
  assert.equal(canAdoptContext(hint,model,available),true);
  for(const row of [null,{...detected,backend:"vllm"},{...detected,state:"missing"},{...detected,state:"unverified"},{...detected,state:"unsupported"},
    {...detected,provenance:{}},{...available,provenance:null},{...available,provenance:{verification:"managedEnvironment",artifactSha256:"b".repeat(64)}},
    {...available,provenance:{...available.provenance,artifactSha256:"invalid"}},{...available,provenance:{...available.provenance,version:""}},{...available,provenance:{...available.provenance,revision:""}},{...detected,options:[]},
    {...detected,options:[{key:"contextSize",min:1,max:512}]},{...detected,options:[{key:"contextSize",min:"1",max:4096}]},
    {...detected,options:[{key:"contextSize",min:2048,max:4096}]},{...detected,options:[...detected.options,...detected.options]}])
    assert.equal(canAdoptContext(hint,model,row),false);
});
import {readFileSync} from "node:fs";
const source=name=>readFileSync(new URL("../../ui/"+name,import.meta.url),"utf8");
const excerpt=(text,a,b)=>{const i=text.indexOf(a),j=text.indexOf(b,i+a.length);assert(i>=0&&j>i);return text.slice(i,j);};
test("actual catalogue action binds only live verified exact-row context",()=>{
  const fn=excerpt(source("model-catalog.mjs"),"  function planContext(","  function onClick(");
  const make=new Function("verifiedContextHint",`
    let current=true,verified=true,allowed=true,busy=false,refresh=false,opened=true,sent=[];
    const item=${JSON.stringify(item)},localPlan=${JSON.stringify(plan)};
    const visibleOwnedModel=handle=>current&&handle===item.handle?item:null;
    const modelProof=()=>verified?{status:"verified",localPlanning:localPlan}:null;
    const mounted={node:{contains:()=>true}};
    const launchModel=value=>sent.push(value),announce=()=>{};
    const refreshingInstalled=()=>refresh,transferBusy=()=>busy;
    let launchAvailability=true;
    const button={hidden:false,disabled:false,dataset:{modelContext:"1024"},getAttribute:()=>allowed?"false":"true",
      closest:selector=>selector==="[data-model-owned]"?{dataset:{modelOwned:item.handle}}:{open:opened}};
    ${fn}
    return {call:()=>planContext(item.handle,button),sent,change(kind){
      if(kind==="stale")current=false;if(kind==="unverified")verified=false;if(kind==="busy")busy=true;
      if(kind==="refresh")refresh=true;if(kind==="closed")opened=false;if(kind==="disabled")allowed=false;
      if(kind==="unsupported")launchAvailability=false;if(kind==="invalid")button.dataset.modelContext="2048";
      if(kind==="noncanonical")button.dataset.modelContext="01024";
      if(kind==="wrongrow")button.closest=()=>({dataset:{modelOwned:"other"},open:true});
    }};
  `);
  const good=make(verifiedContextHint);good.call();assert.deepEqual(good.sent,[{handle:item.handle,contextHint:hint}]);
  for(const bad of ["stale","unverified","busy","refresh","closed","disabled","unsupported","invalid","noncanonical","wrongrow"]){
    const fixture=make(verifiedContextHint);fixture.change(bad);fixture.call();assert.deepEqual(fixture.sent,[],bad);
  }
});
test("actual route handoff is one-use, same target, never survives blocked target",()=>{
  const code=excerpt(source("model-routes.mjs"),"  function choose(","  function loadModel(");
  const make=new Function("decodeContextHint",`
    let active="models",selected=null,choice=null,location={hash:"#models"},next={enabled:true,scope:"linux",targetLabel:"Native Linux"};
    const ownsLibrary=()=>active==="models"&&location.hash==="#models";
    const handle=v=>/^gguf-[a-f0-9]{64}$/.test(v),launchContext=()=>next,announce=()=>{};
    const navigate=route=>{active=route;location.hash="#"+route};
    ${code}
    return {choose,takeChoice,change(value){next={...next,...value}}};
  `)(decodeContextHint);
  make.choose({handle:item.handle,contextHint:hint});assert.deepEqual(make.takeChoice(),{handle:item.handle,contextHint:hint});
  assert.equal(make.takeChoice(),null);
  const next=new Function("decodeContextHint",`
    let active="models",choice=null,location={hash:"#models"},next={enabled:true,scope:"linux",targetLabel:"Native Linux"};
    const ownsLibrary=()=>active==="models"&&location.hash==="#models",handle=v=>/^gguf-[a-f0-9]{64}$/.test(v);
    const launchContext=()=>next,announce=()=>{},navigate=route=>{active=route;location.hash="#"+route};
    ${code}
    return {choose,takeChoice,change(value){next={...next,...value}}};
  `);
  for(const [change,expected] of [[{targetLabel:"Other"},null],[{scope:"windows-native"},null],[{blocked:true},item.handle]]){
    const r=next(decodeContextHint);r.choose({handle:item.handle,contextHint:hint});r.change(change);assert.equal(r.takeChoice(),expected);
  }
});
test("actual Services offer and adoption never change drafts before explicit current action",()=>{
  const code=source("inference-services.mjs");
  const parts=[
    excerpt(code,"  function applyModelIntent(","  function subscribeService("),
    excerpt(code,"  function clearContextHint(","  function paintPresets(")
  ].join("\n");
  const create=new Function("matchesContextModel","canAdoptContext",`
    let chosen=${JSON.stringify(detected)},record=${JSON.stringify(model)},hint=${JSON.stringify(hint)};
    const binding={},visit={},context={scope:"linux",enabled:true,targetLabel:"Native Linux",models:[record],blocked:false};
    let modelIntent={handle:hint.handle,record,binding,contextHint:hint,unavailable:false},inventory=[chosen],
      contextOffer=null,modelSetupDraft=null,needs=false,cleanup=false,block=false,live=true,current=true,
      inventoryPending=false,modelsPending=false,lookupPending=false,runtimeCheck=null,presetLoad=null,review=null,
      modelsLoaded=true,modelsError="",inventoryError="",nativeSupported=true,pin=null,pickerCache=null,
      desiredModel="",requiresModelChoice=false,promptDraft=null,handoffNote="",exactChoice=null;
    const needsRestart=()=>needs,awaitsCleanup=()=>cleanup,ownsServiceView=()=>live,blocksHostActions=()=>block,
      ownsLookup=x=>current&&x===binding,retireModelHandoff=()=>{clearContextHint();modelIntent=null},
      canKeepSetupDraft=()=>true,canReviewRuntime=x=>x.state==="detected"||x.state==="available",
      compatibleModels=(rows,b)=>b?.backend==="rustyLlama"?rows:[],model=()=>desiredModel===record.id?record:null,
      backend=()=>chosen;
    const safeDraft=new Map([["rustyLlama:contextSize","2048"],["rustyLlama:gpuLayers","3"],["rustyLlama:cpuThreads","4"]]);
    const document={activeElement:null};
    const field={value:"2048",disabled:false,focus(){document.activeElement=this}};
    const nodes={options:{querySelector:()=>field},contextOffer:{hidden:true},contextOfferCopy:{},
      contextAdopt:{},settings:{open:false},serviceTitle:{focus(){document.activeElement=this}}};
    const setText=(n,v)=>n.textContent=v;
    const paintSelection=()=>paintContextOffer(chosen,block||context.blocked);
    ${parts}
    return {apply:()=>{applyModelIntent(chosen);paintSelection()},adopt:adoptContext,paint:paintSelection,
      output:()=>({offer:!nodes.contextOffer.hidden,copy:nodes.contextOfferCopy.textContent,draft:Object.fromEntries(safeDraft),
        selected:desiredModel,field:field.value,focus:document.activeElement===field,open:nodes.settings.open,note:handoffNote}),
      change(kind){if(kind==="stale")modelIntent.record={...record,revision:"b".repeat(40)};
        if(kind==="missing"){chosen={...chosen,state:"missing",options:[]};inventory=[chosen];}
        if(kind==="range")chosen.options[0].max=512;
        if(kind==="busy")context.blocked=true;
        if(kind==="departed")live=false;
        if(kind==="refreshed")current=false;
        if(kind==="locked")block=true;
        if(kind==="manual"){field.value="8192";safeDraft.set("rustyLlama:contextSize","8192");clearContextHint();}
      }};
  `);
  const make=create(matchesContextModel,canAdoptContext);
  make.apply();let state=make.output();
  assert.equal(state.offer,true);assert.equal(state.field,"2048");assert.match(state.copy,/not measured fit/);
  assert.match(state.copy,/Runtime files have not been checked/);
  make.adopt();state=make.output();
  assert.deepEqual(state.draft,{"rustyLlama:contextSize":"1024","rustyLlama:gpuLayers":"3","rustyLlama:cpuThreads":"4"});
  assert.equal(state.offer,false);assert.equal(state.open,true);assert.equal(state.focus,true);
  assert.match(state.note,/No service was started/);
  make.adopt();assert.deepEqual(make.output(),state,"one-use");
  for(const kind of ["stale","missing","range","busy"]){
    const f=create(matchesContextModel,canAdoptContext);f.change(kind);f.apply();f.adopt();
    const denied=f.output();assert.equal(denied.offer,false,kind);assert.equal(denied.field,"2048",kind);
    assert.equal(denied.draft["rustyLlama:gpuLayers"],"3");assert.equal(denied.draft["rustyLlama:cpuThreads"],"4");
  }
  for(const kind of ["departed","refreshed","locked","manual"]){
    const f=create(matchesContextModel,canAdoptContext);f.apply();assert.equal(f.output().offer,true);
    f.change(kind);f.adopt();f.paint();const denied=f.output();
    assert.equal(denied.offer,false,kind);assert.equal(denied.field,kind==="manual"?"8192":"2048",kind);
  }
});


test("actual verified planning projection and markup offer only exact listed contexts",()=>{
  const text=source("model-catalog.mjs");
  const create=new Function(`
    ${source("text.mjs").replace("export const esc","const esc")}
    ${excerpt(text,"const planningLabels=","const memoryComparisons")}
    ${excerpt(text,"const contexts =","const defaultContextTokens")}
    ${excerpt(text,"const byteCount =","const cleanText")}
    ${excerpt(text,"function size(","const exactSize")}
    ${excerpt(text,"const facts=","const code=")}
    ${excerpt(text,"export function verifiedLocalPlanning(","function ownedPage").replace("export function","function")}
    return {verifiedLocalPlanning,localPlanningMarkup};
  `)();
  const bytes=10,base=bytes+Math.floor(bytes/5)+512*1024*1024,kv=131072;
  const projection={declaredContextTokens:1024,contextAmbiguous:false,logicalFp16KvBytesPerToken:kv,modelFileBytes:bytes,
    provisionalFileFloorBytes:base,capacity:{basis:"hostAvailable",planningBytes:base+kv*512},
    choices:[512,1024].map(contextTokens=>({contextTokens,logicalFp16KvBytes:kv*contextTokens,illustrativeCpuBudgetBytes:base+kv*contextTokens})),
    largestListedWithinBudget:512};
  const checked=create.verifiedLocalPlanning(projection,{variant:{bytes}});
  assert.deepEqual(checked,projection);
  const html=create.localPlanningMarkup(checked,item.handle);
  assert.deepEqual([...html.matchAll(/data-model-context="(\d+)"/g)].map(m=>m[1]),["512","1024"]);
  assert.match(html,/Review 512 tokens in Services/);assert.match(html,/Review 1024 tokens in Services/);
  assert.match(html,/Above reading/);assert.match(html,/not measured fit/);
  assert.equal(create.localPlanningMarkup(create.verifiedLocalPlanning({...projection,largestListedWithinBudget:1024},{variant:{bytes}}),item.handle),"");
  assert.doesNotMatch(create.localPlanningMarkup(checked),/data-model-action="plan-context"/);
});
