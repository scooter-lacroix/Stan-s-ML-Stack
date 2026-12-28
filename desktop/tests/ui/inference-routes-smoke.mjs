// Real Chromium/WPE renderers and trusted UI input; IPC fixture only.
import assert from "node:assert/strict";
import {mkdir,readFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {fixtureBrowserOptions,createFixtureSandboxWitness} from "./chromium-sandbox.mjs";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const mode=process.env.BROWSER_ENGINE||"chromium";
const browser=await createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright")[mode].launch(
  fixtureBrowserOptions(mode));
const witnessFixtureSandbox=createFixtureSandboxWitness(mode,browser);
const dir=fileURLToPath(new URL("../../ui/",import.meta.url));
const assets=new Map();
for(const file of ["app.css","inference-services.css","inference-playground.css","inference-services.mjs",
  "model-context-handoff.mjs","local-serve.mjs","inference-playground.mjs","inference-chat-context.mjs","inference-chat-archive.mjs","inference-chat-wire.mjs","inference-prompt-format.mjs","inference-presets.mjs","workbench.mjs","reports.mjs","text.mjs"]){
  assets.set("/"+file,{body:await readFile(join(dir,file)),contentType:file.endsWith("css")?"text/css":"text/javascript"});
}
assets.set("/",{contentType:"text/html",body:`<!doctype html><html lang="en"><head><meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1"><title>Inference routes</title>
  <link rel="stylesheet" href="/app.css"><link rel="stylesheet" href="/inference-services.css">
  <link rel="stylesheet" href="/inference-playground.css"><script type="module" src="/fixture.mjs"></script></head>
  <body><div class="shell"><header class="chrome"><a class="brand" href="#services">Rusty Stack</a>
  <nav class="navigation" aria-label="Workspace"><a href="#services">Inference services</a><a href="#playground">Playground</a></nav></header>
  <div class="workbench"><div class="workbench-scroll"><main id="view" class="view" tabindex="-1"></main></div></div></div>
  <div id="announcement" role="status" class="announcer"></div></body></html>`});
assets.set("/fixture.mjs",{contentType:"text/javascript",body:`
import {createInferenceServices} from "/inference-services.mjs";
import {createInferencePlayground} from "/inference-playground.mjs";
const fixture=window.fixture={calls:[],id:"a".repeat(32),model:"gguf-"+"c".repeat(64)};
const presetCancel=location.search.includes("preset-cancel");
const model={handle:fixture.model,repo:"fixture/owned-model",revision:"0".repeat(40),integrity:"notChecked",
  variant:{format:"gguf",quantization:"Q4_K_M",...(presetCancel?{id:"variant-"+"c".repeat(64)}:{})}};
const second={...model,handle:"gguf-"+"d".repeat(64),repo:"fixture/second-model",revision:"2".repeat(40)};
let completeModelRead;
const detected=location.search.includes("detected");
const checkId="2".repeat(32);
let checking,cancelReply=true;
const verified={backend:"rustyLlama",state:"available",detail:"Pinned runtime files checked. No service started.",
  provenance:{version:"fixture fork",revision:"abc123",artifactSha256:"a".repeat(64),verification:"pinnedArtifact"},
  options:[{key:"contextSize",label:"Context size",min:128,max:32768,defaultValue:4096}]};
const inventory={...(presetCancel?{nativeLocalSupported:true}:{}),backends:[
  detected?{...verified,state:"detected",detail:"Managed files present. Their contents have not been checked.",provenance:null}:verified,
  {backend:"vllm",state:"unverified",detail:"Managed vLLM was not verified.",provenance:null,options:[]}]};
let context={scope:"linux",targetLabel:"This Linux machine",enabled:!location.search.includes("unavailable"),
  unavailableReason:"No native runtime is available.",models:location.search.includes("empty")?[]:[model]};
let snapshot=null, serviceEvent,start,stop,stream,streamReject,streamRequest,chatEvent,beginPending,delay=false,seq=0;
let chatCancelReply=null,finishChatCancel=null;
const argsToReport=(command,args)=>command==="inference_chat_begin"?args.request:
  command==="inference_chat_stream"?{requestId:args.requestId}:
  command==="inference_service_watch"?{channel:typeof args?.events?.onmessage==="function"}:args;
async function invoke(command,args) {
  fixture.calls.push([command,argsToReport(command,args)]);
  if(command==="inference_service_inventory")return inventory;
  if(command==="inference_runtime_verify")return new Promise((resolve,reject)=>{
    checking={events:args.events,resolve,reject};
  });
  if(command==="inference_runtime_cancel"){
    if(args.id!==checkId)return false;
    if(cancelReply==="error")throw Error("Fixture cancellation receipt unavailable.");
    return cancelReply;
  }
  if(command==="inference_service_status"&&args===undefined)return snapshot;
  if(command==="inference_service_watch"&&!serviceEvent&&
    Object.keys(args??{}).join(",")==="events"&&typeof args.events.onmessage==="function"){
    serviceEvent=args.events.onmessage;return snapshot;
  }
  if(command==="inference_service_review")return {reviewId:"1".repeat(32),effectiveSettings:args.request.settings,memory:{
    modelFileBytes:4096,hostAvailableBytes:location.search.includes("memory-pressure")?2048:8192,cgroupHeadroomBytes:null,
    cgroupState:"noVisibleLimit",requiresAcknowledgement:location.search.includes("memory-pressure")}};
  if(command==="inference_service_start"&&serviceEvent&&args.consent?.confirmed===true&&args.consent.reviewId==="1".repeat(32)&&
    args.consent.memoryAcknowledged===location.search.includes("memory-pressure")&&
    Object.keys(args).sort().join(",")==="consent,request"&&args.request?.backend==="rustyLlama"&&
    context.models.some(item=>item.handle===args.request.modelId))
    return new Promise(resolve=>{start={resolve,modelId:args.request.modelId};});
  if(command==="inference_service_stop"&&serviceEvent&&Object.keys(args??{}).join(",")==="id"&&
    args.id===snapshot?.id&&snapshot.purpose==="interactive"&&!stop)
    return new Promise(resolve=>{stop=resolve;});
  if(command==="inference_chat_begin"){
    const value={requestId:"chat-"+String(++seq).padStart(32,"0")};
    if(delay)return new Promise(resolve=>{beginPending=()=>resolve(value);});
    return value;
  }
  if(command==="inference_chat_stream"){
    streamRequest=args.requestId;chatEvent=args.events.onmessage;
    return new Promise((resolve,reject)=>{stream=resolve;streamReject=reject;});
  }
  if(command==="inference_chat_cancel"){
    const exact="chat-"+String(seq).padStart(32,"0");
    if(args.requestId!==exact)return "notActive";
    if(chatCancelReply==="deferred")return new Promise(resolve=>{finishChatCancel=resolve;});
    return chatCancelReply??(streamRequest===exact?"stopRequested":"releasedBeforeStream");
  }
  throw Error("Unexpected fixture command "+command);
}
fixture.replyToChatCancel=value=>{chatCancelReply=value;};
const options={invoke,createChannel:()=>({}),announce:value=>{document.querySelector("#announcement").textContent=value;}};
const services=createInferenceServices(options);
const play=createInferencePlayground({...options,currentService:services.currentService,subscribeService:services.subscribeService,
  refreshStatus:services.refreshStatus});
const root=document.querySelector("main");
let selected;
function render(){
  const next=location.hash==="#playground"?play:services;
  if(selected===next)return;
  selected?.unmount();selected=next;
  services.update(context);play.update(context);
  selected.mount(root,context);
  window.scrollTo(0,0);document.querySelector(".workbench-scroll").scrollTop=0;
  root.focus({preventScroll:true});
}
window.addEventListener("hashchange",render);
function evidence(phase,revision,logs=[],clipped=false,modelId=snapshot?.modelId??fixture.model){
  return {id:fixture.id,revision,phase,purpose:"interactive",backend:"rustyLlama",modelId,detail:"",
    promptFormat:fixture.format??{format:"chatMl",provenance:"matchedModelMetadata"},logs,logsTruncated:clipped};
}
fixture.start=(phase,revision)=>{
  const pending=start;
  start=null;
  snapshot=evidence(phase,revision,[],false,pending.modelId);
  serviceEvent(snapshot);
  pending.resolve(snapshot);
};
fixture.unknownTransportFields=()=>serviceEvent({...snapshot,revision:snapshot.revision+1,
  logs:[{stream:"stderr",text:"Fixture <b>literal</b>"}],logsTruncated:true,
  endpoint:{origin:"http://127.0.0.1:8888/private",modelAlias:"not exposed"},
});
fixture.event=(phase,revision,logs,clipped,stale)=>{const next=evidence(phase,revision,logs,clipped);if(!stale)snapshot=next;serviceEvent(next);};
fixture.stop=(phase,revision)=>{
  // A raw Stop reply never updates the ordered observation/status state.
  const reply=stop;stop=null;reply(evidence(phase,revision));
};
fixture.list=found=>{context={...context,models:found?[model]:[]};services.update(context);};
fixture.setupHandoff=()=>{
  context={...context,models:[model],refreshModels:()=>{
    fixture.calls.push(["model_list_owned"]);
    return new Promise(resolve=>{completeModelRead=resolve;});
  }};
  services.update(context);
};
fixture.completeModels=found=>{const reply=completeModelRead;completeModelRead=null;reply(found?[model,second]:[model]);};
fixture.checkId=()=>checking.events.onmessage({id:checkId});
fixture.cancelReply=value=>{cancelReply=value;};
fixture.verifyResult=(result)=>{
  if(result==="invalid")checking.resolve({...verified,provenance:{...verified.provenance,artifactSha256:undefined}});
  else if(result==="pass")checking.resolve(verified);
  else checking.reject("The local file verification was canceled.");
};
fixture.handoff=choice=>services.selectModel(choice==="second"?second.handle:"gguf-"+"f".repeat(64));
fixture.parity=()=>{
  const modelControl=document.querySelector("#inference-launch-model");
  const settings=document.querySelector("#inference-tune-contextSize");
  fixture.baseOptions=[...modelControl.options];fixture.baseControl=settings;
  const {models,...next}=context;
  for(let i=0;i<24;i++) services.update(next);
  return {model:[...modelControl.options].every((value,index)=>value===fixture.baseOptions[index]),
    settings:settings===document.querySelector("#inference-tune-contextSize"),value:settings.value,
    focused:settings===document.activeElement};
};
fixture.retarget=()=>{context={scope:"windows-native",targetLabel:"This Windows PC",enabled:false};services.update(context);play.update(context);};
fixture.active=services.blocksHostActions;
fixture.resolveStream=()=>{stream();stream=null;streamReject=null;};
fixture.rejectStream=()=>{streamReject("Fixture reservation was released before the stream opened.");stream=null;streamReject=null;};
fixture.finishChatCancel=()=>{const reply=finishChatCancel;finishChatCancel=null;reply("releasedBeforeStream");};
fixture.chat=(kind,text)=>{chatEvent({requestId:"chat-"+String(seq).padStart(32,"0"),kind,text,detail:"Fixture failure.",finishReason:kind==="done"?"stop":undefined});
  if(["done","failed","cancelled"].includes(kind)&&stream)fixture.resolveStream();};
fixture.fillChatHistory=()=>{
  // Match the engine's <=8 KiB UTF-8 batch boundary. One ASCII byte was the prompt.
  const block="fixture ".repeat(1024);
  let left=1024*1024-1;
  while(left){const n=Math.min(block.length,left);fixture.chat("delta",block.slice(0,n));left-=n;}
};
fixture.delay=()=>{delay=true;};
fixture.allocate=()=>{delay=false;beginPending();};
render();
`});

const origin="http://inference-fixture.test";
const role=(page,name,type="button")=>page.getByRole(type,{name,exact:true});
const byText=(page,name)=>page.getByText(name,{exact:true});
const call=(page,method,...args)=>page.evaluate(([method,args])=>window.fixture[method](...args),[method,args]);
const calls=(page,key)=>page.evaluate(key=>window.fixture.calls.filter(pair=>pair[0]===key).map(pair=>pair[1]),key);
const expectCalls=(page,key,n)=>page.waitForFunction(([key,n])=>window.fixture.calls.filter(pair=>pair[0]===key).length===n,[key,n]);
const output=process.env.QA_OUTPUT;
const snap=async(page,label)=>{if(output)await page.screenshot({path:join(output,mode+"-"+label+".png"),animations:"disabled"});};
const prompt=page=>role(page,"Prompt","textbox");
const send=page=>role(page,"Send prompt");
const route=(page,label)=>page.getByRole("navigation",{name:"Workspace",exact:true}).getByRole("link",{name:label,exact:true}).click();
async function open(hash,options={}){
  const {width=600,height=480,forcedColors="none",deviceScaleFactor=1,query=""}=options;
  const page=await browser.newPage({viewport:{width,height},forcedColors,deviceScaleFactor,colorScheme:"dark",reducedMotion:"reduce"});
  const errors=[],missingModules=new Set();
  page.on("pageerror",error=>errors.push(error.message));
  page.setDefaultTimeout(7000);
  await page.route("**/*",route=>{
    const request=route.request(),url=new URL(request.url()),asset=url.origin===origin&&assets.get(url.pathname);
    if(!asset&&url.origin===origin&&request.resourceType()==="script")missingModules.add(url.pathname);
    return asset?route.fulfill({...asset,headers:{"Content-Security-Policy":"default-src 'self'; object-src 'none'; base-uri 'none'"}}):route.abort();
  });
  if(process.env.AXE_CORE)await page.addInitScript({path:process.env.AXE_CORE});
  await page.goto(origin+"/"+query+"#"+hash);
  assert.equal(missingModules.size,0,"Missing inference fixture modules: "+[...missingModules].join(", "));
  await page.locator("#page-title").waitFor();
  await witnessFixtureSandbox();
  return {page,errors};
}
async function audit(page){
  const shape=await page.evaluate(()=>{
    const pane=document.querySelector(".workbench-scroll"),body=document.documentElement;
    return {overflow:[pane.scrollWidth-pane.clientWidth,body.scrollWidth-body.clientWidth],
      animations:document.getAnimations().filter(animation=>animation.playState==="running").length};
  });
  assert.ok(shape.overflow.every(value=>value<=1),JSON.stringify(shape));
  assert.equal(shape.animations,0);
  if(!process.env.AXE_CORE)return;
  const findings=await page.evaluate(async()=>(await axe.run()).violations.map(item=>[item.id,item.nodes.map(node=>node.target)]));
  assert.deepEqual(findings,[]);
}
async function verifyIdentity(dialog,revision){
  const disclosure=dialog.locator("#inference-launch-provenance summary");
  const value=byText(dialog,revision);
  assert.equal(await value.isVisible(),false);
  await disclosure.press("Enter");
  await value.waitFor();
  await byText(dialog,"All local bytes are checked again before launch").waitFor();
  await disclosure.press("Enter");
  assert.equal(await disclosure.evaluate(node=>node===document.activeElement),true);
}
async function launch(page){
  await role(page,"Review service launch").click();
  const review=role(page,"Review service launch","dialog");
  await byText(review,"This Linux machine").waitFor();
  await role(review,"Start local service").click();
  await expectCalls(page,"inference_service_start",1);
  await call(page,"start","starting",0);
  await role(page,"Starting","heading").waitFor();
  await call(page,"event","ready",2);
  await role(page,"Ready for requests","heading").waitFor();
}
try{
  if(output)await mkdir(output,{recursive:true});
  {
    const {page,errors}=await open("services",{query:"?detected"});
    await byText(page,"Files found, not checked").waitFor();
    assert.deepEqual(await calls(page,"inference_runtime_verify"),[]);
    assert.equal(await byText(page,"Verified on this target").count(),0);
    await page.waitForFunction(()=>!document.querySelector("#inference-launch-review").disabled);
    const check=role(page,"Verify runtime files");
    await check.press("Enter");
    await expectCalls(page,"inference_runtime_verify",1);
    await byText(page,"Checking the exact installed files…").waitFor();
    await call(page,"checkId");
    await call(page,"verifyResult","pass");
    await byText(page,"Pinned runtime files checked. No service started.").waitFor();
    assert.equal(await check.evaluate(node=>node===document.activeElement),true);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    await audit(page);
    await check.click();
    await expectCalls(page,"inference_runtime_verify",2);
    await route(page,"Playground");
    assert.deepEqual(await calls(page,"inference_runtime_cancel"),[]);
    await call(page,"checkId");
    await expectCalls(page,"inference_runtime_cancel",1);
    assert.deepEqual(await calls(page,"inference_runtime_cancel"),[{id:"2".repeat(32)}]);
    await call(page,"verifyResult","pass"); // A late result from a view the user left.
    await route(page,"Inference services");
    await byText(page,"Files found, not checked").waitFor();
    assert.equal(await byText(page,"Pinned runtime files checked. No service started.").count(),0);
    assert.equal((await calls(page,"inference_runtime_verify")).length,2);
    await check.click();
    await expectCalls(page,"inference_runtime_verify",3);
    await call(page,"checkId");
    await role(page,"Cancel runtime check").press("Enter");
    await expectCalls(page,"inference_runtime_cancel",2);
    await byText(page,"Cancel requested. Waiting for the file check to finish.").waitFor();
    await call(page,"verifyResult","cancel");
    await byText(page,"The local file verification was canceled.").waitFor();
    await check.click();
    await expectCalls(page,"inference_runtime_verify",4);
    await call(page,"checkId");
    await call(page,"cancelReply",false);
    await role(page,"Cancel runtime check").press("Enter");
    await expectCalls(page,"inference_runtime_cancel",3);
    await byText(page,"No active check matched this cancellation. Waiting for the original result.").waitFor();
    const waiting=role(page,"Waiting for result…");
    assert.equal(await waiting.getAttribute("aria-disabled"),"true");
    assert.equal(await waiting.evaluate(node=>node===document.activeElement),true);
    await waiting.press("Enter");
    assert.equal((await calls(page,"inference_runtime_cancel")).length,3);
    await call(page,"verifyResult","pass");
    await byText(page,"The files matched before cancellation took effect. No service was started.").waitFor();
    await check.click();
    await expectCalls(page,"inference_runtime_verify",5);
    await call(page,"checkId");
    await call(page,"verifyResult","invalid");
    await byText(page,"The runtime did not return a verified file receipt.").waitFor();
    assert.deepEqual(errors,[]);
    await page.close();
  }
  {
    const {page,errors}=await open("services",{query:"?preset-cancel&detected"});
    await page.waitForFunction(()=>!document.querySelector("#inference-launch-review").disabled);
    await role(page,"Review service launch").press("Enter");
    const dialog=role(page,"Review service launch","dialog");
    await byText(dialog,"Save these launch choices as a preset").press("Enter");
    await role(dialog,"Preset name","textbox").fill("Do not save");
    await role(dialog,"Save preset").press("Enter");
    await expectCalls(page,"inference_runtime_verify",1);
    await call(page,"checkId");
    await call(page,"cancelReply","error");
    const button=dialog.locator("#inference-preset-save-button");
    assert.equal(await button.evaluate(node=>node===document.activeElement),true);
    await page.keyboard.press("Enter");
    await expectCalls(page,"inference_runtime_cancel",1);
    await byText(dialog,"The cancellation request could not be confirmed. Try Cancel again.").waitFor();
    assert.equal(await button.evaluate(node=>node===document.activeElement),true);
    await call(page,"cancelReply",false);
    await page.keyboard.press("Enter");
    await expectCalls(page,"inference_runtime_cancel",2);
    await byText(dialog,"No active check matched this cancellation. Waiting for the original result.").waitFor();
    assert.equal(await button.getAttribute("aria-disabled"),"true");
    assert.equal(await button.evaluate(node=>node===document.activeElement),true);
    await page.keyboard.press("Enter"); // Still focused, but the guarded action cannot repeat.
    await call(page,"verifyResult","pass");
    await byText(dialog,"The files matched before cancellation took effect. No preset was saved.").waitFor();
    assert.equal(await button.getAttribute("aria-disabled"),"false");
    assert.equal(await button.evaluate(node=>node===document.activeElement),true);
    assert.deepEqual(await calls(page,"inference_runtime_cancel"),[{id:"2".repeat(32)},{id:"2".repeat(32)}]);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    assert.equal(await page.evaluate(()=>localStorage.getItem("rusty-stack.inference-presets.v1")),null);
    assert.deepEqual(errors,[]);
    await page.close();
  }
  {
    const {page,errors}=await open("services",{width:300,forcedColors:"active",deviceScaleFactor:2,query:"?unavailable"});
    await byText(page,"No native runtime is available.").waitFor();
    assert.equal(await role(page,"Review service launch").count(),0);
    await audit(page);await snap(page,"unavailable-300");
    await route(page,"Playground");
    assert.notEqual(await prompt(page).getAttribute("readonly"),null);
    assert.equal(await send(page).getAttribute("aria-disabled"),"true");
    assert.deepEqual(await page.evaluate(()=>window.fixture.calls),[]);
    await audit(page);await snap(page,"playground-unavailable-300");
    assert.deepEqual(errors,[]);await page.close();
  }
  {
    const {page,errors}=await open("services",{query:"?empty"});
    await page.getByText(/No owned local models are visible/).waitFor();
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    assert.equal(await role(page,"Open model library","link").getAttribute("href"),"#models");
    await audit(page);assert.deepEqual(errors,[]);await page.close();
  }
  {
    const {page,errors}=await open("services",{width:1600,height:960});
    await byText(page,"Source: verified release artifact · fixture fork · abc123").waitFor();
    assert.equal(await role(page,"1. Runtime","combobox").inputValue(),"rustyLlama");
    await audit(page);await snap(page,"services-wide");
    await byText(page,"Advanced service settings").press("Enter");
    const size=role(page,"Context size","spinbutton");
    await size.fill("9");
    await role(page,"Review service launch").click();
    assert.equal(await page.getByRole("dialog").count(),0);
    assert.equal(await size.evaluate(node=>node.validity.rangeUnderflow),true);
    await size.fill("8192");
    const modal=role(page,"Review service launch","dialog");
    await role(page,"Review service launch").click();
    await byText(modal,"8192").waitFor();
    await byText(modal,"Match the verified model metadata at launch; nothing starts if it cannot be recognized").waitFor();
    assert.equal(await role(modal,"Review service launch","heading").evaluate(node=>node===document.activeElement),true);
    await verifyIdentity(modal,"0".repeat(40));
    await page.keyboard.press("Escape");
    assert.equal(await role(page,"Review service launch").evaluate(node=>node===document.activeElement),true);
    await role(page,"Review service launch").click();
    await call(page,"list",false);
    await role(modal,"Start local service").click();
    await page.getByText(/verified runtime or model changed/i).waitFor();
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    await call(page,"list",true);
    await launch(page);
    const ids=await page.evaluate(()=>({id:fixture.id,model:fixture.model}));
    assert.deepEqual(await calls(page,"inference_service_watch"),[{channel:true}]);
    assert.deepEqual(await calls(page,"inference_service_start"),[{
      request:{backend:"rustyLlama",modelId:ids.model,settings:{contextSize:8192},promptFormat:{kind:"modelMetadata"}},
      consent:{confirmed:true,reviewId:"1".repeat(32),memoryAcknowledged:false},
    }]);
    assert.equal(await page.evaluate(()=>fixture.active()),true);
    await call(page,"event","starting",1,[],false,true);
    await role(page,"Ready for requests","heading").waitFor();
    await call(page,"unknownTransportFields");
    assert.equal(await page.getByText(/127\.0\.0\.1|not exposed/).count(),0);
    assert.equal(await page.locator("#inference-service-log-tail").textContent(),"");
    await byText(page,"Recent process logs").press("Enter");
    await byText(page,"[stderr] Fixture <b>literal</b>").waitFor();
    assert.equal(await page.locator("#inference-service-log-tail b").count(),0);
    await snap(page,"services-ready");
    await role(page,"Stop service").click();
    await expectCalls(page,"inference_service_stop",1);
    assert.equal(await role(page,"Stop requested…").getAttribute("aria-disabled"),"true");
    assert.equal(await role(page,"Open Playground","link").count(),0);
    await call(page,"stop","stopped",4);
    await role(page,"Stop requested","heading").waitFor();
    assert.equal(await role(page,"Stopped","heading").count(),0,"The command reply is not native cleanup proof.");
    assert.equal(await page.evaluate(()=>fixture.active()),true);
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    assert.equal(await role(page,"Open Playground","link").count(),0);
    await call(page,"event","stopped",4);
    await role(page,"Stopped","heading").waitFor();
    assert.equal(await page.evaluate(()=>fixture.active()),false);
    assert.deepEqual(await calls(page,"inference_service_stop"),[{id:ids.id}]);
    assert.equal(await role(page,"Review service launch").isEnabled(),true);
    await call(page,"event","ready",5,[],false,true);
    await role(page,"Stopped","heading").waitFor();
    assert.deepEqual(errors,[]);await page.close();
  }
  {
    const {page,errors}=await open("playground",{width:600});
    await call(page,"setupHandoff");
    assert.equal(await call(page,"handoff","second"),false,"An off-route hint cannot start a Services handoff.");
    assert.deepEqual(await calls(page,"model_list_owned"),[]);
    await role(page,"Inference services","link").press("Enter");
    const modelBox=role(page,"2. Model on this target","combobox");
    await modelBox.waitFor();
    assert.equal(await call(page,"handoff","second"),true,"The mounted Services view owns the deliberate handoff.");
    await expectCalls(page,"model_list_owned",1);
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    await call(page,"completeModels",true);
    await page.getByText(/Selected from Model library: fixture\/second-model/).waitFor();
    assert.equal(await modelBox.inputValue(),"gguf-"+"d".repeat(64));
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    await byText(page,"Advanced service settings").press("Enter");
    const size=role(page,"Context size","spinbutton");
    await size.fill("6192");await size.focus();
    assert.deepEqual(await call(page,"parity"),{model:true,settings:true,value:"6192",focused:true});
    await audit(page);await snap(page,"services-handoff-600");
    await byText(page,"Advanced prompt format").press("Enter");
    const format=role(page,"Conversation format","combobox");
    await format.press("End");
    assert.equal(await format.inputValue(),"llama3");
    await role(page,"Review service launch").click();
    const modal=role(page,"Review service launch","dialog");
    await byText(modal,"fixture/second-model").waitFor();
    await byText(modal,"Llama 3 · manually selected; compatibility is not proved").waitFor();
    assert.equal(await role(modal,"Start local service").isDisabled(),true);
    await modal.getByRole("checkbox",{name:/checked the publisher/}).check();
    assert.equal(await role(modal,"Start local service").isDisabled(),false);
    await verifyIdentity(modal,"2".repeat(40));
    await byText(modal,"6192").waitFor();
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    await page.keyboard.press("Escape");
    assert.equal(await call(page,"handoff","stale"),true);
    await expectCalls(page,"model_list_owned",2);
    await call(page,"completeModels",false);
    await page.getByText(/That Model library selection is not available/).waitFor();
    assert.equal(await modelBox.inputValue(),"");
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    await route(page,"Playground");await route(page,"Inference services");
    assert.equal(await modelBox.inputValue(),"","Do not silently substitute the remaining local model after remount.");
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    assert.deepEqual(errors,[]);await page.close();
  }
  {
    const {page,errors}=await open("services",{width:600,height:480,query:"?memory-pressure",forcedColors:"active"});
    await byText(page,"Advanced prompt format").press("Enter");
    const format=role(page,"Conversation format","combobox");
    await format.press("End");
    await role(page,"Review service launch").click();
    const dialog=role(page,"Review service launch","dialog");
    await dialog.getByText(/model files are larger/).waitFor();
    await byText(dialog,"4.00 KiB").waitFor();
    await byText(dialog,"2.00 KiB").waitFor();
    const start=role(dialog,"Start local service");
    assert.equal(await start.isDisabled(),true);
    await dialog.getByRole("checkbox",{name:/launch may run short of memory/}).check();
    assert.equal(await start.isDisabled(),true,"Memory acknowledgement cannot substitute for prompt-format review.");
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    await dialog.getByRole("checkbox",{name:/checked the publisher/}).check();
    assert.equal(await start.isEnabled(),true);
    await audit(page);
    await start.press("Enter");
    await expectCalls(page,"inference_service_start",1);
    const [memoryLaunch]=await calls(page,"inference_service_start");
    assert.deepEqual(memoryLaunch.consent,{confirmed:true,reviewId:"1".repeat(32),memoryAcknowledged:true});
    assert.equal(memoryLaunch.request.promptFormat.acknowledged,true);
    await page.evaluate(()=>{fixture.format={format:"llama3",provenance:"userSelected"}; fixture.start("starting",0); fixture.event("ready",2);});
    await role(page,"Open Playground","link").click();
    await byText(page,"Prompt format: Llama 3 · manually selected.").waitFor();
    assert.equal(await page.getByText(/fixed ChatML|ChatML · matched/).count(),0);
    assert.deepEqual(errors,[]);await page.close();
  }
  {
    const {page,errors}=await open("services");
    await launch(page);
    await role(page,"Open Playground","link").click();
    const model="fixture/owned-model · GGUF Q4_K_M · Rusty llama.cpp · Ready for prompts";
    await byText(page,model).waitFor();
    await audit(page);await snap(page,"playground-ready-600");
    await role(page,"Use example prompt").click();
    assert.match(await prompt(page).inputValue(),/CPU and GPU/);
    await prompt(page).fill("First prompt <b>literal</b>");
    await byText(page,"Response settings for this request").press("Enter");
    await role(page,"Maximum response tokens","spinbutton").fill("128");
    await role(page,"Temperature","spinbutton").fill(".3");
    await send(page).press("Enter");
    await expectCalls(page,"inference_chat_stream",1);
    const [first]=await calls(page,"inference_chat_begin");
    assert.deepEqual(first.messages,[{role:"user",content:"First prompt <b>literal</b>"}]);
    assert.deepEqual(first.settings,{maxTokens:128,temperature:.3});
    assert.equal(first.serviceId,await page.evaluate(()=>fixture.id));
    await call(page,"chat","start");
    await call(page,"chat","delta","source <img src=x>\n");
    await call(page,"chat","delta","second line");
    const list=role(page,"Conversation messages","list");
    await byText(list,"source <img src=x> second line").waitFor();
    assert.equal(await list.locator("b,img").count(),0);
    await call(page,"resolveStream");
    assert.equal(await byText(page,"Response finished.").count(),0,"Invoke agreement is not completion.");
    await call(page,"chat","done");
    await byText(page,"Response finished.").waitFor();
    await prompt(page).fill("Second prompt");await send(page).click();
    await expectCalls(page,"inference_chat_stream",2);
    assert.deepEqual((await calls(page,"inference_chat_begin"))[1].messages.map(row=>row.content),
      ["First prompt <b>literal</b>","source <img src=x>\nsecond line","Second prompt"]);
    await call(page,"chat","start");await call(page,"chat","delta","A partial response.");
    await call(page,"replyToChatCancel","notActive");
    await role(page,"Cancel response").press("Enter");
    await expectCalls(page,"inference_chat_cancel",1);
    const cancelError=page.locator("#inference-chat-error");
    await cancelError.filter({hasText:/did not confirm cancellation/}).waitFor();
    assert.equal(await page.locator("#inference-chat-status").textContent(),"Receiving response…");
    await call(page,"replyToChatCancel",null);
    await role(page,"Cancel response").press("Enter");
    await expectCalls(page,"inference_chat_cancel",2);
    await byText(page,"Requesting cancellation…").waitFor();
    assert.equal(await cancelError.textContent(),"");
    const [,activeStream]=await calls(page,"inference_chat_stream");
    assert.deepEqual(await calls(page,"inference_chat_cancel"),[activeStream,activeStream]);
    await call(page,"chat","cancelled");
    await byText(page,"Response canceled.").waitFor();
    await byText(page,"Partial response. It will not be sent as conversation history.").waitFor();
    await page.setViewportSize({width:300,height:480});await page.emulateMedia({forcedColors:"active",colorScheme:"dark"});
    await audit(page);await snap(page,"playground-active-300");
    await prompt(page).fill("Canceled before allocation");
    await call(page,"delay");await send(page).click();
    await expectCalls(page,"inference_chat_begin",3);
    await prompt(page).fill("Next unsent question");await prompt(page).fill("");
    await role(page,"Cancel response").click();await call(page,"allocate");
    await expectCalls(page,"inference_chat_cancel",3);
    assert.equal((await calls(page,"inference_chat_stream")).length,2);
    assert.equal((await calls(page,"inference_chat_begin"))[2].messages.some(row=>row.content==="A partial response."),false);
    await byText(page,"Response canceled.").waitFor();
    assert.equal(await prompt(page).inputValue(),"","Cancel may not refill a deliberately emptied next draft.");
    await byText(list,"Canceled before allocation").waitFor();
    await byText(list,/This prompt was not sent to the local runtime/).waitFor();
    await role(page,"Clear conversation").click();
    const clear=role(page,"Clear this conversation?","dialog");
    assert.equal(await role(clear,"Keep conversation").evaluate(node=>node===document.activeElement),true);
    await page.keyboard.press("Escape");
    await byText(list,"First prompt <b>literal</b>").waitFor();
    await role(page,"Clear conversation").click();
    await role(clear,"Clear messages only").waitFor();
    await audit(page);
    await role(clear,"Clear everything").press("Enter");
    await page.getByText(/No messages yet/).waitFor();
    assert.equal(await page.locator("#inference-chat-max").inputValue(),"");
    assert.equal(await page.locator("#inference-chat-temperature").inputValue(),"");
    assert.equal(await prompt(page).inputValue(),"");
    await prompt(page).fill("In-flight confidential prompt");await send(page).click();
    await expectCalls(page,"inference_chat_stream",3);
    await call(page,"chat","start");await call(page,"chat","delta","Old response");
    await call(page,"retarget");
    await expectCalls(page,"inference_chat_cancel",4);
    assert.notEqual(await prompt(page).getAttribute("readonly"),null);
    assert.equal(await list.count(),0);
    await call(page,"chat","delta","Late old data");
    assert.equal(await page.getByText(/Late old data/).count(),0);
    assert.deepEqual(await page.evaluate(()=>Object.keys(localStorage)),[]);
    assert.deepEqual(errors,[]);await page.close();
  }
  {
    const {page,errors}=await open("services",{width:600,height:480});
    try {
      await launch(page);await role(page,"Open Playground","link").press("Enter");
      await byText(page,"Response settings for this request").press("Enter");
      await role(page,"Maximum response tokens","spinbutton").fill("256");
      await role(page,"Temperature","spinbutton").fill("0.7");
      await prompt(page).fill("q");await send(page).press("Enter");
      await expectCalls(page,"inference_chat_stream",1);
      await call(page,"chat","start");
      await prompt(page).fill("Keep this unsent draft");
      const nav=role(page.getByRole("navigation",{name:"Workspace",exact:true}),"Inference services","link");
      await nav.focus();
      await call(page,"fillChatHistory");await call(page,"chat","done");
      await byText(page,"Response finished. The conversation is full. Compact earlier exchanges or clear the messages.").waitFor();
      assert.equal(await nav.evaluate(node=>node===document.activeElement),true);
      assert.equal(await prompt(page).inputValue(),"Keep this unsent draft");
      assert.equal(await send(page).getAttribute("aria-disabled"),"true");
      assert.equal(await role(page,"Conversation messages","list").locator("li").count(),2);
      assert.equal(await page.locator("#inference-chat-error").textContent(),"");

      const clear=role(page,"Clear this conversation?","dialog");
      await role(page,"Clear conversation").press("Enter");
      const keep=role(clear,"Keep conversation"), keepDraft=role(clear,"Clear messages only");
      assert.equal(await keep.evaluate(node=>node===document.activeElement),true);
      await page.keyboard.press("Escape");
      assert.equal(await role(page,"Clear conversation").evaluate(node=>node===document.activeElement),true);
      assert.equal(await prompt(page).inputValue(),"Keep this unsent draft");
      await role(page,"Clear conversation").press("Enter");
      assert.equal(await keep.evaluate(node=>node===document.activeElement),true);
      await page.keyboard.press("Tab");
      assert.equal(await keepDraft.evaluate(node=>node===document.activeElement),true);
      await page.keyboard.press("Enter");
      assert.equal(await page.locator("#announcement").textContent(),"Messages cleared. Draft and response settings kept.");
      assert.equal(await prompt(page).evaluate(node=>node===document.activeElement),true);
      assert.equal(await prompt(page).inputValue(),"Keep this unsent draft");
      assert.equal(await role(page,"Conversation messages","list").count(),0);
      assert.equal(await role(page,"Maximum response tokens","spinbutton").inputValue(),"256");
      assert.equal(await role(page,"Temperature","spinbutton").inputValue(),"0.7");
      assert.equal((await calls(page,"inference_chat_begin")).length,1,"Clearing never sends the kept draft.");
      await send(page).press("Enter");await expectCalls(page,"inference_chat_stream",2);
      const [,fresh]=await calls(page,"inference_chat_begin");
      assert.deepEqual(fresh.messages,[{role:"user",content:"Keep this unsent draft"}]);
      assert.deepEqual(fresh.settings,{maxTokens:256,temperature:0.7});
      await call(page,"chat","failed");
      await byText(page,"Fixture failure.").waitFor();
      assert.deepEqual(errors,[]);
    }finally{await page.close();}
  }
  for(const streamFirst of [false,true]) {
    const {page,errors}=await open("services");
    try {
      await launch(page);await role(page,"Open Playground","link").click();
      const text="Scope cancellation for the pending fixture stream";
      await prompt(page).fill(text);
      await send(page).press("Enter");
      await expectCalls(page,"inference_chat_stream",1);
      await call(page,"replyToChatCancel","deferred");
      await role(page,"Cancel response").press("Enter");
      await expectCalls(page,"inference_chat_cancel",1);
      if(streamFirst) {
        await call(page,"rejectStream");
        await byText(page,"Requesting cancellation…").waitFor();
        assert.equal(await page.locator("#inference-chat-error").textContent(),"");
      }
      await call(page,"finishChatCancel");
      await byText(page,"Response canceled.").waitFor();
      if(!streamFirst) await call(page,"rejectStream");
      assert.equal(await page.locator("#inference-chat-error").textContent(),"");
      assert.equal(await prompt(page).inputValue(),text);
      assert.equal(await prompt(page).evaluate(node=>node===document.activeElement),true);
      assert.equal(await page.locator("#inference-chat-transcript li").count(),0);
      assert.equal(await send(page).getAttribute("aria-disabled"),"false","A released reservation does not use conversation room.");
      assert.deepEqual(await calls(page,"inference_chat_cancel"),await calls(page,"inference_chat_stream"));
      assert.deepEqual(errors,[]);
    }finally{await page.close();}
  }
  console.log(mode+" inference Services and Playground passed: owned target/model, readiness/liveness, consent/retry, bounded plain text, cancellation, focus, reflow and a11y.");
}finally{await browser.close();}
