// Real browser input for the typed Model controller. No network or native file access.
import assert from "node:assert/strict";
import {readFile,mkdir} from "node:fs/promises";
import {createServer} from "node:http";
import {createRequire} from "node:module";
import {fixtureBrowserOptions} from "./chromium-sandbox.mjs";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const ui=fileURLToPath(new URL("../../ui/",import.meta.url));
const engine=process.env.PLAYWRIGHT_ENGINE||"chromium";
const { [engine]:browserType }=createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright");
const browser=await browserType.launch(fixtureBrowserOptions(engine));
const output=process.env.QA_OUTPUT;
const revision="a".repeat(40),digest="b".repeat(64),handle="gguf-"+"d".repeat(64);
const repo="unsloth/QA-GGUF",restricted="bartowski/Requires-Access",legacy="fixture/Metadata-Only";
const half=2**30,bytes=half*2;
const variant={id:"variant-"+"d".repeat(64),label:"Q4_K_M",format:"gguf",quantization:"Q4_K_M",bytes,
  files:[{name:"Q4/chapter-1.gguf",bytes:half,sha256:digest},{name:"Q4/chapter-2.gguf",bytes:half,sha256:"f".repeat(64)}],downloadable:true};
const bundled={repo,publisher:"unsloth",license:"apache-2.0",access:"public",revision,format:"gguf",
  variants:[variant,{...variant,id:"variant-"+"e".repeat(64),label:"Variant missing digest",downloadable:false,
    files:[{name:"other.gguf",bytes,sha256:null}]}]};
const searchItems=[{repo,publisher:"unsloth",license:"apache-2.0",access:"public",format:"gguf",downloads:42},
  {repo:restricted,publisher:"bartowski",license:"custom",access:"gated",format:"gguf"},
  {repo:legacy,publisher:"other",license:null,access:"unverified",format:"safetensors"}];
const saved={handle,repo,revision,license:"apache-2.0",variant,integrity:"verified"};

const base=await readFile(join(ui,"index.html"),"utf8");
const fixtureNav=base.includes('data-route="models"')?"":'<a href="#models" data-route="models">Models</a>'
  +'<a href="#marketplace" data-route="marketplace">Marketplace</a><a href="#services" data-route="services">Services</a>';
const template=base.replace('<script src="./app.mjs" type="module"></script>',
  '<link rel="stylesheet" href="/model-catalog.css"><script src="/fixture.mjs" type="module"></script>')
  .replace("</nav>",fixtureNav+"</nav>");
const localFiles=new Set(["app.css","model-catalog.css","model-catalog.mjs","model-context-handoff.mjs","model-compare.mjs","workbench.mjs","text.mjs","reports.mjs",
  "library.css","preferences.css","advanced-install.css","operations.css","mark.svg","services.css",
  "tuning-history.mjs","inference-tuning.mjs","inference-eval.mjs"]);
const driver=`
import {createModelCatalog} from "/model-catalog.mjs";
const view=document.getElementById("view"),announcer=document.getElementById("announcement");
window.calls=[]; window.launches=[];window.reviewMode="normal";window.resumeBytes=0;window.localRows=[]; window.pageMode=false; window.badPage=false;
let review=0,transfer,verifyPending,verifyCancelPending,historyPending;
window.finishHistory=value=>{
  const current=historyPending;historyPending=null;
  if(!current)throw Error("No pending history read");
  if(value==="busy")current.reject(Error("Synthetic history reader busy"));
  else current.resolve(value);
};
const inspections=[];
window.holdInspect=false;
window.finishInspect=(fail,at=0,revision)=>{
  const current=inspections[at];inspections[at]=null;
  if(!current)throw Error("No held inspector request");
  if(fail)current.reject({code:"network"});
  else current.resolve(revision?{...current.value,revision}:current.value);
};
const verifyId="3".repeat(32);
window.deliverVerifyId=()=>verifyPending.events.onmessage({id:verifyId});
window.completeDownload=(status)=>{
  const current=transfer; transfer=null;
  if (!current) throw Error("No test download");
  if (status==="saved") {window.localRows=[{...window.data.saved,integrity:"notChecked"}];current.resolve(window.data.saved);}
  else current.reject({code:status});
};
window.completeVerify=(valid)=>{
  const current=verifyPending; verifyPending=null;
  if (!current) throw Error("No test verification");
  if (valid===true)current.resolve(window.verifyPlanning===undefined?window.data.saved:{...window.data.saved,localPlanning:window.verifyPlanning});
  else current.reject({code:valid==="cancel"?"verifyCancelled":"integrity"});
};
window.completeVerifyCancel=(result)=>{
  const current=verifyCancelPending;verifyCancelPending=null;
  if (!current) throw Error("No test cancellation response");
  if (result==="transport") current.reject(Error("Synthetic cancellation response lost"));
  else current.resolve(result);
};
window.emitTransfer=(value)=>transfer?.progress.onmessage({reviewId:transfer.reviewId,...value});
const app=createModelCatalog({
  channel:()=>({}),
  launchModel:({handle})=>window.launches.push(handle),
  announce:message=>{announcer.textContent=message;},
  invoke(name,args){
    window.calls.push([name,name==="model_download"?{request:args.request}:name==="model_verify"?{handle:args.handle}:args??null]);
    const d=window.data;
    switch(name) {
      case "model_search": return {items:d.searchItems,truncated:false};
      case "model_inspect": {
        const value=args.request.repo===d.bundled.repo?d.bundled
          :args.request.repo===d.restricted?{...d.bundled,repo:d.restricted,publisher:"bartowski",access:"gated"}
          :{...d.bundled,repo:d.legacy,publisher:"other",access:"unverified",license:null,variants:[]};
        if(!window.holdInspect)return value;
        return new Promise((resolve,reject)=>inspections.push({value,resolve,reject}));
      }
      case "model_recommend":return {
        contextTokens:args.request.contextTokens,modelContextLimit:8192,weightsBytes:d.bundled.variants[0].bytes,
        estimatedRamFloorBytes:6442450944,estimatedFullOffloadVramFloorBytes:4294967296,availableRamBytes:17179869184,planningBasis:"hostAvailable",
        dedicatedVramBytes:8589934592,ram:"aboveEstimate",vram:"aboveEstimate",runtime:"rustyLlamaCandidate",
        notes:["Actual context and offload can change this estimate."]
      };
      case "model_review_download": {
        const v=d.bundled.variants[0];
        const issued=window.lastIssuedReview="review-"+(++review).toString(16).padStart(64,"0");
        return {reviewId:issued,repo:d.bundled.repo,publisher:d.bundled.publisher,
          revision:d.bundled.revision,license:d.bundled.license,variant:window.reviewMode==="changed"?{...v,files:[{...v.files[0],sha256:"9".repeat(64)},v.files[1]]}:v,
          freeBytes:window.reviewMode==="unknown"?null:window.reviewMode==="space"?1:v.bytes*2,requiredBytes:v.bytes-window.resumeBytes,
          resumableBytes:window.resumeBytes,storageScope:"appUserData",owned:false};
      }
      case "model_download":return new Promise((resolve,reject)=>{if (transfer) throw Error("Concurrent fixture");transfer={resolve,reject,progress:args.progress,reviewId:args.request.reviewId};});
      case "model_cancel_download":return true;
      case "model_list_owned":{
        if (!window.pageMode) return window.localRows;
        const cursor=args.request.cursor;
        const rows=cursor?window.localRows.filter(row=>row.handle>cursor):window.localRows;
        const items=rows.slice(0,24);
        return {items:window.badPage?[...items].reverse():items,nextCursor:rows.length>24?items.at(-1).handle:null};
      }
      case "model_verify":
        if(typeof args.events?.onmessage!=="function")break;
        return new Promise((resolve,reject)=>{
          verifyPending={resolve,reject,events:args.events};
          if(!window.delayVerifyId)window.deliverVerifyId();
        });
      case "inference_tuning_history":
        return new Promise((resolve,reject)=>{
          if(historyPending)throw Error("Concurrent history fixture read");
          historyPending={resolve,reject};
        });
      case "model_cancel_verify":
        if(args.id!==verifyId)return false;
        if(!window.holdVerifyCancel)return true;
        return new Promise((resolve,reject)=>{
          if(verifyCancelPending)throw Error("Duplicate pending verification cancellation");
          verifyCancelPending={resolve,reject};
        });
    }
    throw Error("Unexpected command");
  }
});
window.setHistoryAvailable=value=>app.setHistoryAvailable(value);
function route(){const next=location.hash.slice(1);app.mount(view,next==="models"?"models":"marketplace");}
window.addEventListener("hashchange",route);
route();
`;
const server=createServer(async (request,response)=>{
  const file=request.url?.slice(1);
  let type,body;
  if (!file) {type="text/html";body=template;}
  else if (file==="fixture.mjs") {type="text/javascript";body=driver;}
  else if (localFiles.has(file)) {
    type=file.endsWith(".css")?"text/css":file.endsWith(".svg")?"image/svg+xml":"text/javascript";
    body=await readFile(join(ui,file));
  } else { response.writeHead(404).end();return; }
  response.writeHead(200,{"Content-Type":type,"Content-Security-Policy":"default-src 'self'; object-src 'none'; base-uri 'none'"}).end(body);
});
await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
const origin="http://127.0.0.1:"+server.address().port;
const heading=(page,name)=>page.getByRole("heading",{name,exact:true});
const button=(page,name)=>page.getByRole("button",{name,exact:true});
const review=page=>page.getByRole("dialog");
const text=(page,name)=>page.getByText(name,{exact:true});
const calls=page=>page.evaluate(()=>window.calls);
const expectCall=(page,name,count)=>page.waitForFunction(([name,count])=>window.calls.filter(([id])=>id===name).length===count,[name,count]);
const data={bundled,restricted,legacy,searchItems,saved};
const resultButton=(page,name)=>page.locator('[data-model-action="inspect"]').filter({hasText:name});
async function open(width,height,prefs={},route="marketplace",localRows=[]) {
  const page=await browser.newPage({viewport:{width,height},reducedMotion:"reduce",...prefs});
  page.setDefaultTimeout(6500);
  await page.addInitScript(({data,localRows})=>{window.data=data;window.fixtureInitialRows=localRows;},{data,localRows});
  if(localRows.length) await page.route("**/fixture.mjs",path=>path.fulfill({
    body:driver.replace("window.localRows=[]","window.localRows=window.fixtureInitialRows"),contentType:"text/javascript"
  }));
  if(process.env.AXE_CORE) await page.addInitScript({path:process.env.AXE_CORE});
  await page.goto(origin+"/#"+route);
  await heading(page,route==="models"?"Model library":"Model marketplace").waitFor();
  return page;
}
async function audit(page) {
  const overflow=await page.evaluate(()=>{
    if(document.documentElement.scrollWidth<=innerWidth)return null;
    // Hosted disposable UI only. Report bounded geometry, no field values.
    return {viewport:innerWidth,document:document.documentElement.scrollWidth,scrollX,nodes:[...document.body.querySelectorAll("*")]
      .filter(el=>el.getBoundingClientRect().right+scrollX>innerWidth+1)
      .slice(0,16).map(el=>[el.tagName,el.id,Math.round(el.getBoundingClientRect().right+scrollX)])};
  });
  assert.equal(overflow,null,"No horizontal scroll in this real model route: "+JSON.stringify(overflow));
  if(process.env.AXE_CORE) assert.deepEqual(await page.evaluate(async()=>(
    await axe.run()).violations.map(item=>[item.id,item.nodes.map(node=>node.target)])),[]);
}
async function search(page,textValue,publisherIndex=0) {
  const query=page.getByLabel("Search models",{exact:true});
  await query.fill(textValue);
  if(publisherIndex) {await page.getByLabel("Publisher",{exact:true}).focus();await page.keyboard.press("Home");await page.keyboard.press("ArrowDown");}
  await query.press("Enter");
  await resultButton(page,repo).waitFor();
}
async function consent(page) {
  const box=review(page).getByRole("checkbox");
  await box.focus();await page.keyboard.press("Space");
  await button(review(page),"Download approved files").press("Enter");
}
async function verifyPendingInspector(width, fail=false, focusElsewhere="") {
  const page=await open(width,480);
  const assertFocused=async (selector,message)=>assert.ok(
    await page.locator(selector).evaluate(node=>node===document.activeElement),message);
  try {
    await search(page,"qwen");
    await page.evaluate(()=>window.holdInspect=true);
    await resultButton(page,repo).press("Enter");
    await text(page,"Checking source details…").waitFor();
    await expectCall(page,"model_inspect",1);
    await assertFocused("#model-details-title","Opening a model focuses its named inspector");
    assert.equal(await resultButton(page,repo).getAttribute("aria-expanded"),"true");
    assert.equal(await resultButton(page,restricted).getAttribute("aria-expanded"),"false");
    const compact=width<=850;
    if (focusElsewhere==="query") {
      await page.getByLabel("Search models",{exact:true}).click();
    } else if (focusElsewhere==="other-result") {
      await page.keyboard.press("Shift+Tab");
      assert.ok(await resultButton(page,legacy).evaluate(node=>node===document.activeElement),
        "Keyboard can move to another result while metadata is pending");
    } else if (compact) {
      await page.keyboard.press("Tab");
      await assertFocused('[data-model-action="back"]',"Back is reachable while metadata is pending");
    } else {
      assert.equal(await button(page,"Back to search results").count(),0);
    }
    const take=await page.evaluateHandle(()=>{
      const heading=document.getElementById("model-details-title");
      const back=document.querySelector('[data-model-action="back"]');
      const active=document.activeElement;
      const list=document.getElementById("model-results");
      const rows=[...list.querySelectorAll("[data-model-id]")];
      const changes=[];
      const observer=new MutationObserver(events=>changes.push(...events));
      observer.observe(list,{subtree:true,childList:true,attributes:true,attributeFilter:["aria-expanded"]});
      return ()=>{
        changes.push(...observer.takeRecords());
        observer.disconnect();
        const next=[...list.querySelectorAll("[data-model-id]")];
        return {heading:heading===document.getElementById("model-details-title"),
          back:back===document.querySelector('[data-model-action="back"]'),active:active===document.activeElement,
          rows:list===document.getElementById("model-results")&&rows.length===next.length&&rows.every((row,i)=>row===next[i]),
          resultMutations:changes.length};
      };
    });
    await page.evaluate(fail=>window.finishInspect(fail),fail);
    const next=fail?button(page,"Retry model details"):page.getByLabel("File variant",{exact:true});
    await next.waitFor();
    assert.deepEqual(await take.evaluate(finish=>finish()),
      {heading:true,back:true,active:true,rows:true,resultMutations:0},
      "A completed request must keep the mounted inspector controls, focus and unchanged result rows");
    await take.dispose();
    if (!focusElsewhere) {
      await page.keyboard.press("Tab");
      assert.ok(await next.evaluate(node=>document.activeElement===node),
        "The next Tab must reach the new result action rather than loop back");
    } else if (focusElsewhere==="query") {
      await assertFocused("#model-search-query","Late model metadata must not reclaim displaced focus");
    } else {
      assert.ok(await resultButton(page,legacy).evaluate(node=>node===document.activeElement),
        "Metadata completion must not replace the other result or reclaim its focus");
    }
    assert.ok(!(await calls(page)).some(([command])=>["model_review_download","model_download"].includes(command)));
  } finally {await page.close();}
}

async function verifyLatestInspectorOnly() {
  const page=await open(600,480);
  try {
    await search(page,"qwen");
    await page.evaluate(()=>window.holdInspect=true);
    for (const [index,target] of [repo,restricted,repo].entries()) {
      await resultButton(page,target).press("Enter");
      await expectCall(page,"model_inspect",index+1);
    }
    const latest="9".repeat(40);
    await page.evaluate(latest=>window.finishInspect(false,2,latest),latest);
    await page.getByLabel("File variant",{exact:true}).waitFor();
    await text(page,"Publisher, license and pinned source").click();
    await text(page,latest).waitFor();
    await page.evaluate(()=>{window.finishInspect(false,0);window.finishInspect(true,1);});
    assert.equal(await heading(page,repo).count(),1);
    assert.ok(await text(page,latest).isVisible(),"An older request for the same repository cannot replace the latest revision");
    assert.equal(await text(page,"Model details are unavailable. Search again or retry the source.").count(),0);
    assert.equal(await resultButton(page,repo).getAttribute("aria-expanded"),"true");
    assert.equal((await calls(page)).filter(([cmd])=>cmd==="model_recommend").length,1);
  } finally {await page.close();}
}

async function verifyInspectionAfterLeaving() {
  const page=await open(600,480);
  try {
    await search(page,"qwen");
    await page.evaluate(()=>window.holdInspect=true);
    await resultButton(page,repo).press("Enter");
    await expectCall(page,"model_inspect",1);
    await page.getByRole("link",{name:"Open model library",exact:true}).click();
    await heading(page,"Model library").waitFor();
    await button(page,"Installed").click();
    assert.ok(await button(page,"Installed").evaluate(node=>node===document.activeElement));
    await page.evaluate(()=>window.finishInspect(false));
    assert.ok(await button(page,"Installed").evaluate(node=>node===document.activeElement),
      "Late metadata must not repaint or steal focus from the new route");
    assert.equal(await heading(page,repo).count(),0);
    assert.ok(!(await calls(page)).some(([cmd])=>cmd==="model_recommend"));
  } finally {await page.close();}
}

async function verifyCancellationReplies() {
  const otherDigest="e".repeat(64),other={...saved,repo:"unsloth/Other-owned-model",handle:"gguf-"+otherDigest,
    variant:{...saved.variant,id:"variant-"+otherDigest},integrity:"notChecked"};
  const page=await open(600,480,{},"models",[{...saved,integrity:"notChecked"},other]);
  const row=page.locator('[data-model-owned="'+saved.handle+'"]');
  const unaffected=page.locator('[data-model-owned="'+other.handle+'"]');
  const status=row.locator("[data-model-integrity]");
  const start=button(row,"Verify files"),cancel=button(row,"Cancel file check"),choose=button(row,"Choose for Services");
  const requestCancel=async(count)=>{
    await cancel.press("Enter");
    await expectCall(page,"model_cancel_verify",count);
    assert.deepEqual((await calls(page)).at(-1),["model_cancel_verify",{id:"3".repeat(32)}]);
    await status.getByText("Requesting cancellation…",{exact:true}).waitFor();
    assert.equal(await button(page,"Requesting cancellation…").isDisabled(),true);
    assert.equal(await choose.count(),0);
  };
  try {
    await page.evaluate(()=>window.holdVerifyCancel=true);
    await start.press("Enter");
    await cancel.waitFor();
    const witness=await unaffected.evaluateHandle(element=>{
      let count=0;
      const watch=new MutationObserver(records=>{count+=records.length;});
      watch.observe(element,{subtree:true,attributes:true,attributeFilter:["data-model-action","aria-disabled","hidden","disabled"]});
      return {read:()=>count+watch.takeRecords().length,stop:()=>watch.disconnect()};
    });
    try {
      await requestCancel(1);
      await page.evaluate(()=>window.completeVerifyCancel(false));
      await status.getByText("The runtime did not accept cancellation. The file check may already be finishing.",{exact:true}).waitFor();
      assert.equal(await witness.evaluate(observer=>observer.read()),0,"Cancel progress cannot rewrite unchanged controls on other rows.");
    } finally {
      await witness.evaluate(observer=>observer.stop());await witness.dispose();
    }
    assert.equal(await cancel.isEnabled(),true);
    assert.equal(await cancel.evaluate(node=>node===document.activeElement),true);
    await page.evaluate(()=>window.completeVerify(true));
    await status.getByText("Files verified this session.",{exact:true}).waitFor();
    assert.equal(await choose.isVisible(),true);
    assert.equal(await start.evaluate(node=>node===document.activeElement),true);

    await start.press("Enter");
    await requestCancel(2);
    await page.evaluate(()=>window.completeVerifyCancel("transport"));
    await status.getByText("The cancellation request could not be confirmed. Try Cancel again.",{exact:true}).waitFor();
    assert.equal(await cancel.isEnabled(),true);
    await requestCancel(3);
    await page.evaluate(()=>window.completeVerifyCancel(true));
    await status.getByText("Cancel requested. Waiting for the file check to finish.",{exact:true}).waitFor();
    assert.equal(await button(page,"Cancel requested…").isDisabled(),true);
    await page.evaluate(()=>window.completeVerify("cancel"));
    await status.getByText("File check canceled. No new verification was recorded.",{exact:true}).waitFor();
    assert.equal(await choose.count(),0);

    await start.press("Enter");
    await requestCancel(4);
    await page.evaluate(()=>window.completeVerifyCancel("transport"));
    await status.getByText("The cancellation request could not be confirmed. Try Cancel again.",{exact:true}).waitFor();
    await requestCancel(5);
    await page.evaluate(()=>window.completeVerifyCancel(false));
    await status.getByText("The runtime did not accept this retry. The earlier cancellation request could not be confirmed.",{exact:true}).waitFor();
    await page.evaluate(()=>window.completeVerify(true));
    await status.getByText("The file check finished, but cancellation could not be confirmed. Verify again to use its result.",{exact:true}).waitFor();
    assert.equal(await choose.count(),0);
    await start.press("Enter");
    await expectCall(page,"model_verify",4);
    await page.evaluate(()=>window.completeVerify(true));
    await status.getByText("Files verified this session.",{exact:true}).waitFor();
    assert.equal(await choose.isVisible(),true);
    assert.deepEqual(await page.evaluate(()=>window.launches),[]);
    await audit(page);
  } finally {await page.close();}
}

const tick=(stage,count,resumedBytes=0)=>({stage,bytes:count,totalBytes:bytes,resumedBytes});
try {
  if(output) await mkdir(output,{recursive:true});
  await verifyPendingInspector(600);
  await verifyPendingInspector(600,true);
  await verifyPendingInspector(850);
  await verifyPendingInspector(851);
  await verifyPendingInspector(600,false,"query");
  await verifyPendingInspector(600,false,"other-result");
  await verifyLatestInspectorOnly();
  await verifyInspectionAfterLeaving();
  await verifyCancellationReplies();
  const page=await open(600,480);
  const buttonEdge=await button(page,"Find models").evaluate(node=>node.getBoundingClientRect().bottom);
  assert.ok(buttonEdge<=480,"primary search action above fold at 600×480: "+buttonEdge);
  assert.deepEqual(await calls(page),[],"opening marketplace must not query network");
  await search(page,"qwen",1);
  assert.deepEqual((await calls(page)).at(-1),["model_search",{request:{query:"qwen",publisher:"unsloth"}}]);
  await resultButton(page,restricted).press("Enter");
  await text(page,/The publisher restricts access/).waitFor();
  assert.equal(await button(page,"Review download").count(),0);
  await resultButton(page,legacy).click();
  await text(page,"This repository has no managed GGUF variant with known files in this view.").waitFor();
  assert.equal(await button(page,"Review download").count(),0);
  await resultButton(page,repo).press("Enter");
  await heading(page,repo).waitFor();
  await page.getByLabel("File variant",{exact:true}).waitFor();
  assert.equal(await heading(page,repo).evaluate(node=>node===document.activeElement),true);
  await text(page,"Publisher, license and pinned source").click();
  await text(page,"Recognized HF namespace").last().waitFor();
  await text(page,"Publisher, license and pinned source").click();
  await button(page,"Back to search results").press("Enter");
  assert.equal(await resultButton(page,repo).evaluate(node=>node===document.activeElement),true);
  await page.getByLabel("File variant",{exact:true}).focus();
  await page.keyboard.press("End");
  await text(page,/Not every file has an exact size/).waitFor();
  assert.equal(await button(page,"Review download").count(),0);
  await page.keyboard.press("Home");
  // The user sees initial disk and estimated RAM/VRAM before the consent action.
  await text(page,"CPU RAM estimate").waitFor();
  await text(page,"Full GPU offload estimate").waitFor();
  const beforeReview=await page.locator(".model-fit").evaluate(node=>
    Boolean(node.compareDocumentPosition(document.querySelector('[data-model-action="review"]'))&Node.DOCUMENT_POSITION_FOLLOWING));
  assert.equal(beforeReview,true);
  await text(page,"Context, memory assumptions and runtime").click();
  await button(page,"Estimate memory").click();
  await text(page,"Candidate for the verified Rusty Llama runtime. This model has not been run.").waitFor();
  assert.deepEqual((await calls(page)).at(-1),["model_recommend",{request:{variantId:variant.id,contextTokens:4096}}]);
  await text(page,"Context, memory assumptions and runtime").click();
  await text(page,"Pinned file details (2)").click();
  await text(page,"Q4/chapter-1.gguf").waitFor();
  await audit(page);
  if(output) await page.screenshot({path:join(output,engine+"-marketplace-600.png")});

  await page.evaluate(()=>window.reviewMode="changed");
  await button(page,"Review download").click();
  await review(page).getByRole("alert").waitFor();
  assert.equal(await button(review(page),"Download approved files").count(),0);
  await page.keyboard.press("Escape");
  await page.evaluate(()=>window.reviewMode="unknown");
  await button(page,"Review download").press("Enter");
  await review(page).getByRole("alert").waitFor();
  assert.equal(await button(review(page),"Download approved files").count(),0);
  await page.keyboard.press("Escape");
  await page.evaluate(()=>window.reviewMode="space");
  await button(page,"Review download").click();
  await text(review(page),"Not enough free storage. No download will start.").waitFor();
  assert.equal(await button(review(page),"Download approved files").count(),0);
  await page.keyboard.press("Escape");
  await page.evaluate(()=>window.reviewMode="normal");
  await button(page,"Review download").press("Enter");
  const approval=button(review(page),"Download approved files");
  await approval.waitFor();
  assert.equal(await approval.isDisabled(),true);
  assert.equal(await button(review(page),"Cancel").evaluate(node=>node===document.activeElement),true);
  await page.keyboard.press("Escape");
  assert.equal(await button(page,"Review download").evaluate(node=>node===document.activeElement),true);
  assert.equal((await calls(page)).some(([cmd])=>cmd==="model_download"),false);

  await button(page,"Review download").click();
  await review(page).getByRole("checkbox").waitFor();
  await review(page).getByRole("checkbox").focus(); await page.keyboard.press("Space");
  await approval.evaluate(node=>node.click()); // untrusted click cannot approve any writes
  assert.equal((await calls(page)).some(([cmd])=>cmd==="model_download"),false);
  const matchingReview=await page.evaluate(()=>window.lastIssuedReview);
  await approval.press("Enter");
  await expectCall(page,"model_download",1);
  assert.deepEqual((await calls(page)).at(-1),["model_download",{request:{reviewId:matchingReview,confirmed:true}}]);
  await page.evaluate(tick=>window.emitTransfer(tick),{...tick("downloading",half),reviewId:"review-"+"e".repeat(64)});
  assert.equal(await text(page,"1.00 GiB of 2.00 GiB").count(),0,"a stale receipt cannot change a different transfer");
  await page.evaluate(tick=>window.emitTransfer(tick),tick("downloading",half));
  await text(page,"1.00 GiB of 2.00 GiB").waitFor();
  await page.getByRole("link",{name:"Open model library"}).click();
  await heading(page,"Model library").waitFor();
  await button(page,"Downloads").click();
  await button(page,"Cancel download").press("Enter");
  await expectCall(page,"model_cancel_download",1);
  await text(page,"Cancel requested; waiting for the runtime.").waitFor();
  await page.evaluate(()=>window.completeDownload("cancelled"));
  await text(page,/Download canceled. Review the same files again/).first().waitFor();

  await page.evaluate(half=>window.resumeBytes=half,half);
  await button(page,"Review resume").click();
  await text(review(page),/A matching local partial uses/).waitFor();
  const resumeReview=await page.evaluate(()=>window.lastIssuedReview);
  assert.notEqual(resumeReview,matchingReview);
  await consent(page);
  await expectCall(page,"model_download",2);
  assert.equal((await calls(page)).at(-1)[1].request.reviewId,resumeReview);
  await page.evaluate(tick=>window.emitTransfer(tick),tick("verifying",bytes,half));
  await text(page,"Checking file integrity").waitFor();
  await page.evaluate(()=>window.completeDownload("integrity"));
  await text(page,/A file did not match its reviewed digest/).first().waitFor();

  await page.evaluate(()=>window.resumeBytes=0);
  await button(page,"Review resume").click();
  await review(page).getByRole("checkbox").waitFor();
  await consent(page);
  await expectCall(page,"model_download",3);
  await page.evaluate(()=>window.completeDownload("saved"));
  await button(page,"Show installed models").click();
  await heading(page,repo).waitFor();
  await text(page,"Files verified this session.").waitFor();
  await button(page,"Choose for Services").click();
  assert.deepEqual(await page.evaluate(()=>window.launches),[handle]);
  assert.equal((await calls(page)).some(([cmd])=>cmd.includes("serve")),false);
  await audit(page);
  await page.close();

  const narrow=await open(300,480,{deviceScaleFactor:2,...(engine==="chromium"?{forcedColors:"active"}:{})},"models",
    [{...saved,integrity:"notChecked"}]);
  await narrow.evaluate(()=>document.documentElement.style.fontSize="200%");
  await text(narrow,"Files not checked this session.").waitFor();
  assert.equal(await button(narrow,"Choose for Services").count(),0);
  await button(narrow,"Verify files").press("Enter");
  await text(narrow,"Checking every stored file…").waitFor();
  await narrow.evaluate(()=>window.completeVerify(false));
  await text(narrow,/A file did not match its reviewed digest/).first().waitFor();
  assert.equal(await button(narrow,"Choose for Services").count(),0);
  await button(narrow,"Verify files").click();
  await expectCall(narrow,"model_verify",2);
  assert.deepEqual((await calls(narrow)).at(-1),["model_verify",{handle}]);
  await narrow.evaluate(()=>window.completeVerify(true));
  await text(narrow,"Files verified this session.").waitFor();

  await button(narrow,"Verify files").press("Enter");
  const cancel=button(narrow,"Cancel file check");
  await cancel.waitFor();
  assert.equal(await cancel.evaluate(node=>node===document.activeElement),true);
  assert.equal(await button(narrow,"Choose for Services").count(),0);
  await cancel.press("Enter");
  await expectCall(narrow,"model_cancel_verify",1);
  assert.deepEqual((await calls(narrow)).at(-1),["model_cancel_verify",{id:"3".repeat(32)}]);
  await text(narrow,"Cancel requested. Waiting for the file check to finish.").waitFor();
  await narrow.evaluate(()=>window.completeVerify("cancel"));
  await text(narrow,"File check canceled. No new verification was recorded.").first().waitFor();
  assert.equal(await button(narrow,"Choose for Services").count(),0);

  await narrow.evaluate(()=>window.delayVerifyId=true);
  await button(narrow,"Verify files").press("Enter");
  await expectCall(narrow,"model_verify",4);
  await narrow.evaluate(()=>location.hash="#marketplace");
  await heading(narrow,"Model marketplace").waitFor();
  assert.equal((await calls(narrow)).filter(([name])=>name==="model_cancel_verify").length,1);
  await narrow.evaluate(()=>window.deliverVerifyId());
  await expectCall(narrow,"model_cancel_verify",2);
  await narrow.evaluate(()=>window.completeVerify(true));
  await narrow.evaluate(()=>location.hash="#models");
  await text(narrow,"Files not checked this session.").waitFor();
  assert.equal(await button(narrow,"Choose for Services").count(),0);
  await audit(narrow);
  if(output) await narrow.screenshot({path:join(output,engine+"-model-library-300.png"),fullPage:true});
  await narrow.close();

  const pagedRows=Array.from({length:25},(_,i)=>{
    const id=i.toString(16).padStart(64,"0");
    return {...saved,handle:"gguf-"+id,repo:"unsloth/Item-"+String(i+1),integrity:"notChecked",
      variant:{...variant,id:"variant-"+id}};
  });
  const pages=await open(600,480,{},"models",pagedRows);
  await button(pages,"Next page").waitFor(); // older array response is safely paged client-side
  assert.equal(await pages.locator("[data-model-owned]").count(),24);
  await pages.evaluate(()=>window.pageMode=true);
  await button(pages,"Next page").press("Enter");
  await heading(pages,"unsloth/Item-25").waitFor();
  assert.equal(await heading(pages,"Installed models").evaluate(node=>node===document.activeElement),true);
  assert.equal(await pages.locator("[data-model-owned]").count(),1);
  assert.equal(await button(pages,"Next page").count(),0);
  assert.deepEqual((await calls(pages)).at(-1),["model_list_owned",{request:{cursor:pagedRows[23].handle}}]);
  await pages.evaluate(()=>window.badPage=true);
  await button(pages,"Previous page").press("Enter");
  await button(pages,"Retry local library").waitFor();
  assert.equal(await pages.locator("[data-model-owned]").count(),0,"unordered provider rows are never used");
  await pages.evaluate(()=>window.badPage=false);
  await button(pages,"Retry local library").press("Enter");
  await heading(pages,"unsloth/Item-1").waitFor();
  assert.deepEqual((await calls(pages)).at(-1),["model_list_owned",{request:{cursor:null}}]);
  await audit(pages);
  await pages.close();

  // Keyboard-only file check reveals scoped local planning, never a
  // launch. An inconsistent new result cannot retain the old plan.
  const planningPage=await open(300,480,{deviceScaleFactor:2},"models",[{...saved,integrity:"notChecked"}]);
  const planningFloor=bytes+Math.floor(bytes/5)+512*1024*1024, kv=131072;
  const planningRows=[512,1024,2048,4096].map(contextTokens=>({contextTokens,
    logicalFp16KvBytes:kv*contextTokens,illustrativeCpuBudgetBytes:planningFloor+kv*contextTokens}));
  const planningProof={declaredContextTokens:4096,contextAmbiguous:false,logicalFp16KvBytesPerToken:kv,
    modelFileBytes:bytes,provisionalFileFloorBytes:planningFloor,capacity:{basis:"systemAndProcessLimit",planningBytes:planningFloor+kv*1024},
    choices:planningRows,largestListedWithinBudget:1024};
  await planningPage.evaluate(proof=>window.verifyPlanning=proof,planningProof);
  await text(planningPage,"Files not checked this session.").waitFor();
  await button(planningPage,"Verify files").press("Enter");
  await expectCall(planningPage,"model_verify",1);
  await planningPage.evaluate(()=>window.completeVerify(true));
  await text(planningPage,"Files verified this session.").waitFor();
  const planningDetails=planningPage.locator("[data-model-local-planning]");
  await planningDetails.waitFor();
  assert.equal(await planningDetails.evaluate(node=>node.open),false);
  await planningDetails.locator("summary").press("Enter");
  await text(planningPage,"Illustrative CPU planning, not measured fit").waitFor();
  await text(planningPage,/Largest listed context within the illustrative budget/).waitFor();
  assert.equal(await planningDetails.evaluate(node=>node.scrollWidth>node.clientWidth+1),false);
  assert.deepEqual(await planningPage.evaluate(()=>window.launches),[]);

  // The current file check can disclose exact same-file historical measurements,
  // but never imports a previous run into launch settings.
  const reportDigest=handle.slice(5),archiveId=n=>"benchmark-"+String(n).padStart(20,"0")+"-"+"a".repeat(32);
  const profile={settings:[{parameter:"cpuThreads",value:8},{parameter:"gpuLayers",value:0}]};
  const sample={promptTokens:128,generatedTokens:64,elapsedMs:100,firstOutputMs:20,firstTokenMs:null,
    requestTokensPerSecond:640,prefillTokensPerSecond:null,decodeTokensPerSecond:null};
  const distribution=v=>({count:3,min:v,median:v,max:v});
  const receipt=n=>({version:1,archiveId:archiveId(n),recordedMs:n,cleanupConfirmed:true,
    report:{id:"tuning-"+n,target:{id:"native-"+"b".repeat(64),model:repo,backend:"llamaCpp",
      runtime:"Historical runtime fixture",device:"Historical device fixture",
      fingerprint:{modelReceiptSha256:reportDigest,runtimeSha256:"c".repeat(64),hardwareSha256:"a".repeat(64),environmentSha256:"e".repeat(64)},
      maxContextTokens:2048,observedSlotContextTokens:1024,modelTrainingContextTokens:4096,modelFileBytes:bytes,
      baseline:profile,parameters:[]},
      workload:{pattern:"prose",promptTokens:128,generateTokens:64,repeats:3},cancelled:false,invalidatedProfile:false,
      cases:[{kind:"baseline",profile,status:"completed",reason:null,samples:Array.from({length:3},()=>({...sample})),
        effectiveContextTokens:1024,summary:{elapsedMs:distribution(100),firstOutputMs:distribution(20),firstTokenMs:null,
          requestTokensPerSecond:distribution(640),prefillTokensPerSecond:null,decodeTokensPerSecond:null},
        workerPeakRssBytes:17*1048576,comparable:true}]}});
  const firstRows=Array.from({length:8},(_,i)=>receipt(9-i));
  firstRows[1].report.target.fingerprint.modelReceiptSha256="f".repeat(64); // same model title, other exact variant
  firstRows[2].report.target.modelFileBytes=bytes+1;
  firstRows[3].cleanupConfirmed=false;
  firstRows[4].report.cases[0].comparable=false;
  firstRows[5].report.cancelled=true;firstRows[5].report.cases[0].comparable=false;
  firstRows[6].report.target.model="Historical display label"; // still the same exact manifest
  Object.assign(firstRows[7].report.cases[0],{status:"failed",reason:"invalidEvidence",comparable:false});
  const pageOne={reports:firstRows,before:archiveId(2),excludedReceipts:0,storedRecords:9,capacity:128};
  const oldOther=receipt(1);oldOther.report.target.fingerprint.modelReceiptSha256="f".repeat(64);
  const pageTwo={reports:[oldOther],before:null,excludedReceipts:0,storedRecords:9,capacity:128};
  const measurements=planningPage.locator("[data-model-past-benchmarks]");
  const callsHistory=()=>calls(planningPage).then(rows=>rows.filter(([name])=>name==="inference_tuning_history"));
  assert.equal(await measurements.isVisible(),false,"no history controls on unsupported target");
  await planningPage.evaluate(()=>window.setHistoryAvailable(true));
  await measurements.waitFor();
  assert.deepEqual(await callsHistory(),[]);
  await button(planningPage,"Load past measurements").press("Enter");
  await expectCall(planningPage,"inference_tuning_history",1);
  await planningPage.evaluate(value=>window.finishHistory(value),pageOne);
  await text(planningPage,/2 matching measured receipts on this page/).waitFor();
  assert.equal(await measurements.locator(".tuning-history-rows > li").count(),2);
  await button(planningPage,"Inspect measured receipt 2").press("Enter");
  await heading(planningPage,"Past measurements for these files").waitFor();
  assert.equal(await heading(planningPage,"Past measurements for these files").evaluate(node=>node===document.activeElement),true);
  await text(planningPage,"Historical runtime fixture").waitFor();
  await text(planningPage,"640 tok/s").waitFor();
  await text(planningPage,/neither has been matched to the current setup/).waitFor();
  await text(planningPage,/Largest listed context within the illustrative budget/).waitFor();
  assert.equal(await planningDetails.evaluate(node=>node.scrollWidth>node.clientWidth+1),false);
  assert.equal(await measurements.locator("[data-tuning-action],[data-tuning-profile-candidate],[data-model-action=plan-context]").count(),0);
  await button(planningPage,"Next history page").press("Enter");
  await expectCall(planningPage,"inference_tuning_history",2);
  assert.deepEqual((await callsHistory()).at(-1),["inference_tuning_history",{request:{before:archiveId(2)}}]);
  await planningPage.evaluate(value=>window.finishHistory(value),pageTwo);
  await text(planningPage,/No completed comparable measurements of these exact files on this page.*No earlier page is available/).waitFor();
  assert.equal(await measurements.locator(".tuning-history-rows > li").count(),0);
  assert.equal(await button(planningPage,"Next history page").isVisible(),false);
  await button(planningPage,"Previous history page").press("Enter");
  await expectCall(planningPage,"inference_tuning_history",3);
  // A malformed archive is rejected; no stale model or measurements remain.
  const malformed=structuredClone(pageOne);malformed.reports[0].report.cases[0].summary.elapsedMs.median=99;
  await planningPage.evaluate(value=>window.finishHistory(value),malformed);
  await text(planningPage,/Local benchmark history could not be read/).waitFor();
  assert.equal(await measurements.locator(".tuning-history-rows > li").count(),0);
  await button(planningPage,"Load past measurements").press("Enter");
  await expectCall(planningPage,"inference_tuning_history",4);
  await planningPage.evaluate(()=>window.finishHistory("busy"));
  await text(planningPage,/Local benchmark history could not be read/).waitFor();
  await button(planningPage,"Load past measurements").press("Enter");
  await expectCall(planningPage,"inference_tuning_history",5);
  // Departure abandons the renderer read, even if native completes later.
  await planningPage.evaluate(()=>location.hash="#marketplace");
  await heading(planningPage,"Model marketplace").waitFor();
  await planningPage.evaluate(value=>window.finishHistory(value),pageOne);
  await planningPage.evaluate(()=>location.hash="#models");
  await heading(planningPage,"Model library").waitFor();
  await planningDetails.locator(":scope > summary").press("Enter");
  assert.equal(await measurements.locator(".tuning-history-rows > li").count(),0);
  await button(planningPage,"Load past measurements").press("Enter");
  await expectCall(planningPage,"inference_tuning_history",6);
  // A new file check retires the same old verification even if the handle
  // itself did not change. Its late history cannot restore the old plan.
  await planningPage.evaluate(proof=>window.verifyPlanning={...proof,largestListedWithinBudget:4096},planningProof);
  await button(planningPage,"Verify files").press("Enter");
  await expectCall(planningPage,"model_verify",2);
  await planningPage.evaluate(()=>window.completeVerify(true));
  await planningPage.evaluate(value=>window.finishHistory(value),pageOne);
  await text(planningPage,"Files verified this session.").waitFor();
  assert.equal(await planningDetails.isVisible(),false);
  assert.equal(await measurements.locator(".tuning-history-rows > li").count(),0);
  assert.equal((await callsHistory()).length,6);
  assert.equal(await button(planningPage,"Choose for Services").isVisible(),true);
  // An unrelated replacement that shares the friendly repo label does not
  // inherit the old file check or its past-measurement controls.
  await planningPage.evaluate(()=>{
    const old=window.data.saved,replacement="9".repeat(64);
    window.localRows=[{...old,handle:"gguf-"+replacement,variant:{...old.variant,id:"variant-"+replacement},integrity:"notChecked"}];
  });
  await button(planningPage,"Refresh library").press("Enter");
  await planningPage.locator('[data-model-owned="gguf-'+"9".repeat(64)+'"]').waitFor();
  await text(planningPage,"Files not checked this session.").waitFor();
  assert.equal(await measurements.isVisible(),false);
  assert.equal(await button(planningPage,"Choose for Services").isVisible(),false);
  assert.equal((await callsHistory()).length,6);
  assert.deepEqual(await planningPage.evaluate(()=>window.launches),[]);
  await audit(planningPage);
  await planningPage.close();

  const narrowMarket=await open(300,480,{deviceScaleFactor:2,...(engine==="chromium"?{forcedColors:"active"}:{})});
  await narrowMarket.evaluate(()=>document.documentElement.style.fontSize="200%");
  await search(narrowMarket,"gguf");
  await resultButton(narrowMarket,repo).click();
  await button(narrowMarket,"Review download").click();
  await review(narrowMarket).getByRole("checkbox").waitFor();
  assert.equal(await review(narrowMarket).evaluate(dialog=>dialog.scrollWidth>dialog.clientWidth+1),false);
  await audit(narrowMarket);
  if(output) await narrowMarket.screenshot({path:join(output,engine+"-model-review-300.png")});
  await narrowMarket.keyboard.press("Escape");
  assert.equal(await button(narrowMarket,"Review download").evaluate(node=>node===document.activeElement),true);
  assert.equal((await calls(narrowMarket)).some(([cmd])=>cmd==="model_download"),false);
  await narrowMarket.close();

  const wide=await open(1440,900);
  await search(wide,"gguf");
  await resultButton(wide,repo).click();
  await wide.getByLabel("File variant",{exact:true}).waitFor();
  assert.equal(await wide.locator(".model-columns").evaluate(node=>getComputedStyle(node).gridTemplateColumns.split(" ").length),2);
  await audit(wide);
  if(output) await wide.screenshot({path:join(output,engine+"-marketplace-1440.png")});
  await wide.close();
  console.log("Model marketplace, typed reviews, transfer, verify, accessibility and responsive layout passed ("+engine+")");
} finally {
  await browser.close();
  await new Promise(resolve=>server.close(resolve));
}
