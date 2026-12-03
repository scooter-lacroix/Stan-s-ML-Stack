// Real browser input for the typed Model controller. No network or native file access.
import assert from "node:assert/strict";
import {readFile,mkdir} from "node:fs/promises";
import {createServer} from "node:http";
import {createRequire} from "node:module";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const ui=fileURLToPath(new URL("../../ui/",import.meta.url));
const engine=process.env.PLAYWRIGHT_ENGINE||"chromium";
const { [engine]:browserType }=createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright");
const browser=await browserType.launch(engine==="chromium"?{executablePath:process.env.CHROMIUM_BIN||undefined,args:["--disable-dev-shm-usage"]}:{});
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
const localFiles=new Set(["app.css","model-catalog.css","model-catalog.mjs","model-compare.mjs","workbench.mjs","text.mjs","reports.mjs",
  "library.css","preferences.css","advanced-install.css","operations.css","mark.svg","services.css"]);
const driver=`
import {createModelCatalog} from "/model-catalog.mjs";
const view=document.getElementById("view"),announcer=document.getElementById("announcement");
window.calls=[]; window.launches=[];window.reviewMode="normal";window.resumeBytes=0;window.localRows=[]; window.pageMode=false; window.badPage=false;
let review=0,transfer,verifyPending;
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
  if (valid===true)current.resolve(window.data.saved);
  else current.reject({code:valid==="cancel"?"verifyCancelled":"integrity"});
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
      case "model_inspect": return args.request.repo===d.bundled.repo?d.bundled
        :args.request.repo===d.restricted?{...d.bundled,repo:d.restricted,publisher:"bartowski",access:"gated"}
        :{...d.bundled,repo:d.legacy,publisher:"other",access:"unverified",license:null,variants:[]};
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
      case "model_cancel_verify":return args.id===verifyId;
    }
    throw Error("Unexpected command");
  }
});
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
const tick=(stage,count,resumedBytes=0)=>({stage,bytes:count,totalBytes:bytes,resumedBytes});
try {
  if(output) await mkdir(output,{recursive:true});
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
