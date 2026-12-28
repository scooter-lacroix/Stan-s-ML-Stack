/**
 * Exercises the actual integrated app.mjs / index.html under the configured
 * CSP. Only typed native IPC is mocked. Browser snapshots do not attest to
 * Tauri IPC/ACL enforcement, X11 window scaling or physical frame cadence.
 *
 * Usage: node models-entrypoint.mjs /path/to/model-integration /receipt-dir
 * EXPECT_PAGING=1 uses the native cursor protocol instead of the legacy array.
 */
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {mkdir,readdir,readFile,writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {fixtureBrowserOptions} from "./chromium-sandbox.mjs";
import {join,resolve} from "node:path";

const root=resolve(process.argv[2]), output=resolve(process.argv[3]);
const engine=process.env.PLAYWRIGHT_ENGINE||"chromium", paging=process.env.EXPECT_PAGING==="1";
const bootOnly=process.env.BOOT_ONLY==="1";
const module=createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright");
const browser=await module[engine].launch(fixtureBrowserOptions(engine));
await mkdir(output,{recursive:true});
const config=JSON.parse(await readFile(join(root,"desktop/src-tauri/tauri.conf.json")));

const csp=config.app.security.csp;
assert.equal(typeof csp,"string");
assert.match(csp,/default-src 'none'/);
assert.match(csp,/style-src 'self'/);
assert.match(csp,/object-src 'none'/);
assert.doesNotMatch(csp,/unsafe-inline|unsafe-eval/);
if(!bootOnly) {
  const acl=JSON.parse(await readFile(join(root,"desktop/src-tauri/capabilities/model-library.json")));
  assert.deepEqual(acl.windows,["main"]);
  assert.equal(acl.local,true);
  assert.equal(acl.remote,undefined);
  const permissions=new Set(acl.permissions);
  const names=["search","inspect","recommend","compare-variants","review-download","download","cancel-download","list-owned","verify","cancel-verify"];
  assert.deepEqual([...permissions].sort(),names.map(name=>"allow-model-"+name).sort());
}

const ui=join(root,"desktop/ui"), assets=new Map();
const hashes={};
for (const name of (await readdir(ui)).sort()) {
  if (!/\.(?:mjs|css|svg|html)$/.test(name)) continue;
  const bytes=await readFile(join(ui,name));
  hashes[name]=createHash("sha256").update(bytes).digest("hex");
  const type=name.endsWith(".css")?"text/css":name.endsWith(".svg")?"image/svg+xml":name.endsWith(".html")?"text/html":"text/javascript";
  assets.set(name==="index.html"?"/":"/"+name,{body:bytes,contentType:type});
}
const manifest=JSON.parse(await readFile(join(root,"rusty-stack/src/core/fixtures/baseline_manifest.json")));
const catalog=manifest.components.map(c=>({id:c.id,version:c.version,category:c.category,validationTier:c.validation_tier,
  dependencies:c.dependencies??[],exclusiveGroup:c.exclusive_group??"",minRocmVersion:c.min_rocm_version??""}));
const receipts={engine,browser:browser.version(),paging,csp,hashes,cases:[],issues:[]};
const origin="http://desktop-model-qa.test";
const repo="unsloth/UI-Audit-GGUF", gate="bartowski/Requires-Policy", revision="a".repeat(40), id="c".repeat(64), count=3072;
const variant={id:"variant-"+id,label:"Q4_K_M sample",format:"gguf",quantization:"Q4_K_M",bytes:count,
  files:[{name:"model-Q4_K_M.gguf",sha256:"b".repeat(64),bytes:count}],downloadable:true};
const owned={handle:"gguf-"+id,repo,revision,license:"apache-2.0",variant,integrity:"verified"};
const detail={repo,revision,publisher:"unsloth",license:"apache-2.0",access:"public",format:"gguf",variants:[variant],truncated:false};
const list=[{repo,publisher:"unsloth",license:"apache-2.0",access:"public",format:"gguf",downloads:42},
  {repo:gate,publisher:"bartowski",license:"custom",access:"gated",format:"gguf",downloads:1}];
const many=Array.from({length:25},(_,i)=>{
  const digest=(i+1).toString(16).padStart(64,"0");
  return {...owned,handle:"gguf-"+digest,repo:"unsloth/Audit-Model-"+String(i+1),integrity:"notChecked",variant:{...variant,id:"variant-"+digest}};
});
const role=(page,name,type="button")=>page.getByRole(type,{name,exact:true});
const h1=(page,name)=>page.getByRole("heading",{name,level:1,exact:true});
const chooser=page=>page.locator("#inference-nav > summary");
const calls=(page,name)=>page.evaluate(name=>window.modelQa.calls.filter(([key])=>!name||key===name),name);
const control=(page,key,value)=>page.evaluate(([key,value])=>{window.modelQa[key]=value;},[key,value]);
const screenshots=process.env.SNAPSHOTS==="1";
const evidence=async(page,name)=>{
  if (!screenshots) return;
  const before=await page.evaluate(()=>window.modelQa.violations.length);
  await page.screenshot({path:join(output,engine+"-"+name+".png"),animations:"allow",caret:"initial"});
  await settle(page);
  const injectedStyles=await page.evaluate(before=>window.modelQa.violations.slice(before),before);
  if(injectedStyles.length)receipts.screenshotInstrumentation=(receipts.screenshotInstrumentation??[]).concat({name,events:injectedStyles});
};
const settle=page=>page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
const resourceSet=async(page)=>await page.evaluate(()=>performance.getEntriesByType("resource").map(entry=>new URL(entry.name).pathname));
function issue(condition,id,detail) {
  if (!condition) receipts.issues.push({id,detail});
}

async function open({width=600,height=480,deviceScaleFactor=1,forcedColors="none",colorScheme="dark",
  platform="linux",sandbox="native",route="overview",blockedAsset=false,library=[],failLibrary=false,font=null,textSize=100,optimizationFixture=null}={}) {
  const page=await browser.newPage({viewport:{width,height},deviceScaleFactor,forcedColors,colorScheme,reducedMotion:"reduce"});
  page.setDefaultTimeout(6000);
  const state={page,width,height,deviceScaleFactor,forcedColors,platform,sandbox,font,textSize,requests:[],unexpected:[],errors:[],policy:[]};
  page.on("pageerror",error=>state.errors.push(error.message));
  page.on("console",event=>{if(event.type()==="error"&&/Content Security Policy|Refused to (?:load|execute)/i.test(event.text()))state.policy.push(event.text());});
  await page.route("**/*",request=>{
    const url=new URL(request.request().url());
    state.requests.push(url.pathname);
    const asset=url.origin===origin&&assets.get(url.pathname);
    if (!asset) {state.unexpected.push(request.request().url());return request.abort();}
    if (blockedAsset&&url.pathname==="/model-catalog.css") {
      blockedAsset=false;return request.fulfill({status:503,body:"Local candidate asset unavailable"});
    }
    // Alternate local desktop fonts and enlarged text are stress fixtures only;
    // normal runs still serve the exact bundled CSS under the production CSP.
    const body=url.pathname==="/app.css"&&font?Buffer.concat([asset.body,Buffer.from(
      '\n:root{font-family:'+JSON.stringify(font)+',sans-serif;font-size:'+textSize+'%}')]):asset.body;
    return request.fulfill({...asset,body,headers:{"Content-Security-Policy":csp}});
  });
  await page.addInitScript(({catalog,platform,sandbox,detail,list,owned,library,failLibrary,paging,optimizationFixture})=>{
    const qa=window.modelQa={calls:[],violations:[],consent:"normal",mode:"normal",rows:library,failLibrary,wrongPage:false,optimizationFixture};
    let download,downloadCancel;
    // Renderer-only metadata. No gigabyte payload is allocated or transferred.
    const sample=(template,id,label,quant,bytes)=>({...template,id,label,bytes,quantization:quant,
      files:[{name:quant+".gguf",bytes,sha256:"a".repeat(64)}]});
    const larger=sample(detail.variants[0],detail.variants[0].id,"Q4_K_M sample","Q4_K_M",8*1024**3);
    const smaller=sample(detail.variants[0],"variant-"+"d".repeat(64),"Q3 sample","Q3",3*1024**3);
    const capacity=6*1024**3, floor=bytes=>bytes+Math.floor(bytes/5)+512*1024**2;
    window.addEventListener("securitypolicyviolation",event=>{qa.violations.push({directive:event.effectiveDirective,origin:event.blockedURI});});
    const target={kind:sandbox==="flatpak"?"flatpakHost":"linux"};
    const runtime={available:true,detail:"Discovered the fixture CLI on the selected target."};
    const serviceSnapshot=(phase,revision)=>({id:"f".repeat(32),modelId:owned.handle,backend:"rustyLlama",
      purpose:"interactive",phase,revision,detail:"Inert fixture "+phase,logs:[],logsTruncated:false,
      promptFormat:{format:"chatMl",provenance:"matchedModelMetadata"}});
    qa.emitService=(phase,revision)=>{
      if(!qa.recoveryWatch?.onmessage)throw Error("No fixture service observer");
      qa.serviceReceipt=serviceSnapshot(phase,revision);
      qa.recoveryWatch.onmessage(qa.serviceReceipt);
    };
    window.__TAURI__={core:{Channel:class{},invoke:async(name,args)=>{
      qa.calls.push([name,name==="model_download"?{request:args.request}:name==="model_verify"?{handle:args.handle}:
        name==="inference_service_watch"?{channel:typeof args.events?.onmessage==="function"}:args??null]);
      switch (name) {
        case "startup": return {platform,sandbox,version:"0.1.0",catalog,runtime:{available:null,detail:"Not checked yet"},capabilities:{},smokeRequired:true,
          ...(optimizationFixture?{nativeInferenceSupported:platform==="linux"&&sandbox==="native"}:{})};
        case "probe_runtime":return {runtime,target,capabilities:{cargo:true,terminal:true}};
        case "ui_ready":if(args.componentCount===catalog.length)return null;break;
        case "model_search": {
          if(sandbox==="flatpak")throw {code:"offlineSandbox"};
          if(qa.failNextSearch){qa.failNextSearch=false;throw {code:"network"};}
          if(args.request.query==="offline")throw {code:"network"};
          if(qa.holdSearch)await new Promise(resolve=>{
            if(qa.releaseSearch)throw Error("Duplicate held Marketplace request.");
            qa.releaseSearch=()=>{delete qa.releaseSearch;qa.holdSearch=false;resolve();};
          });
          const items=args.request.publisher==="any"?list:list.filter(row=>row.publisher===args.request.publisher);
          return {items,truncated:args.request.query==="many"};
        }
        case "model_inspect":
          if(args.request.repo===detail.repo)return qa.compareFixture?{...detail,variants:qa.contextFixture
            ?[larger,smaller].map(variant=>({...variant,contextLength:8192})):[larger,smaller]}:detail;
          if(args.request.repo===list[1].repo)return {...detail,...list[1]};
          break;
        case "model_compare_variants": {
          if(!qa.compareFixture||!(args.request.variantId===smaller.id||args.request.variantId===detail.variants[0].id))break;
          if(qa.pauseCompare)await new Promise(resolve=>qa.releaseCompare=resolve);
          if(qa.badCompare)throw {code:qa.badCompare==="busy"?"busy":"stale"};
          return {repo:detail.repo,revision:detail.revision,packaging:platform==="windows"?"noManagedLlamaAdapter":"nativeLinux",
            capacity:qa.noCapacity?{basis:"unavailable",planningBytes:null}:{basis:"systemAndProcessLimit",planningBytes:capacity},
            variants:[larger,smaller].map(v=>({variantId:v.id,weightBytes:v.bytes,ramFloorBytes:floor(v.bytes),downloadable:true}))};
        }
        case "model_recommend":
          if(qa.compareFixture){
            const v=[smaller,larger].find(v=>v.id===args.request.variantId);if(!v)break;
            const modelContextLimit=qa.contextFixture?8192:null;
            return {weightsBytes:v.bytes,contextTokens:args.request.contextTokens,modelContextLimit,estimatedRamFloorBytes:floor(v.bytes),estimatedFullOffloadVramFloorBytes:floor(v.bytes),
              availableRamBytes:qa.noCapacity?null:capacity,planningBasis:qa.noCapacity?"unavailable":"systemAndProcessLimit",dedicatedVramBytes:null,ram:qa.noCapacity?"unverified":floor(v.bytes)<=capacity?"aboveEstimate":"belowEstimate",vram:"unverified",runtime:"rustyLlamaNotVerified",notes:modelContextLimit&&args.request.contextTokens>modelContextLimit
                ?["The requested context exceeds the model card’s reported training context."]:[]};
          }
          if(args.request.variantId!==detail.variants[0].id||args.request.contextTokens!==4096)break;
          return {contextTokens:4096,modelContextLimit:null,weightsBytes:detail.variants[0].bytes,
            estimatedRamFloorBytes:4*1024**3,estimatedFullOffloadVramFloorBytes:3*1024**3,
            availableRamBytes:2*1024**3,planningBasis:"systemAndProcessLimit",dedicatedVramBytes:null,ram:"belowEstimate",vram:"unverified",
            runtime:"rustyLlamaNotVerified",notes:["Planning fixture only; this model was not run."]};
        case "model_review_download": {
          if(args.request.repo!==detail.repo||args.request.variantId!==detail.variants[0].id||args.request.revision!==detail.revision)break;
          const variant=detail.variants[0];
          return {reviewId:"review-"+"e".repeat(64),repo:detail.repo,revision:detail.revision,publisher:detail.publisher,
            license:detail.license,variant,freeBytes:qa.consent==="disk"?1:100000,storageScope:"appUserData",
            requiredBytes:variant.bytes,resumableBytes:0,owned:false};
        }
        case "model_download":
          if(args.request?.reviewId!=="review-"+"e".repeat(64)||args.request.confirmed!==true||!args.progress?.onmessage)break;
          return new Promise((resolve,reject)=>{download={resolve,reject,progress:args.progress};});
        case "model_cancel_download":
          if(!download||downloadCancel||args.reviewId!=="review-"+"e".repeat(64))break;
          return new Promise((resolve,reject)=>{downloadCancel={resolve,reject};});
        case "inference_service_watch":
          if(qa.optimizationRecovery){qa.recoveryWatch=args.events;return qa.serviceReceipt??null;}
          // Other fixtures only observe an empty service.
        case "inference_service_status":
          if(qa.optimizationRecovery)return qa.serviceReceipt??null;
          if(qa.catalogActivityFixture||qa.recentDownloadFixture||qa.contextHandoffFixture||qa.optimizationFixture)return null;
          break;
        case "inference_service_inventory":
          if(qa.optimizationRecovery)return {nativeLocalSupported:true,backends:[{
            backend:"rustyLlama",state:"detected",detail:"Inert detected release",provenance:null,
            options:[{key:"contextSize",label:"Context size",min:1,max:1048576,defaultValue:null},
              {key:"gpuLayers",label:"GPU layers",min:0,max:512,defaultValue:null},
              {key:"cpuThreads",label:"CPU threads",min:1,max:8,defaultValue:null}]}]};
          if(qa.contextHandoffFixture)return {nativeLocalSupported:true,backends:[
            qa.contextHandoffFixture==="missing"?{backend:"rustyLlama",state:"missing",detail:"No pinned runtime in this fixture.",provenance:null,options:[]}:
            {backend:"rustyLlama",state:"detected",detail:"Pinned artifact files detected; not verified.",provenance:null,
             options:[{key:"contextSize",label:"Context size",min:1,max:qa.contextHandoffFixture==="outOfRange"?512:1048576,defaultValue:null},
               {key:"gpuLayers",label:"GPU layers",min:0,max:512,defaultValue:null},{key:"cpuThreads",label:"CPU threads",min:1,max:8,defaultValue:null}]}
          ]};
          if(qa.recentDownloadFixture)return {nativeLocalSupported:true,backends:[
            {backend:"rustyLlama",state:"missing",detail:"No pinned runtime in this fixture.",provenance:null,options:[]}
          ]};
          if(qa.catalogActivityFixture)return {nativeLocalSupported:true,backends:[]};
          break;
        case "inference_model_lookup":
          if(qa.optimizationRecovery&&args.modelId===owned.handle){
            const row={...owned,integrity:"notChecked"};
            if(qa.optimizationRecovery==="missing")return null;
            if(qa.optimizationRecovery==="bytes")return {...row,variant:{...row.variant,bytes:row.variant.bytes+1}};
            if(qa.optimizationRecovery==="wrongRepo")return {...row,repo:"fixture/Other"};
            if(qa.optimizationRecovery==="revision")return {...row,revision:"9".repeat(40)};
            if(qa.optimizationRecovery==="variant")return {...row,variant:{...row.variant,id:"variant-"+"f".repeat(64)}};
            return row;
          }
          if(qa.contextHandoffFixture&&args.modelId===owned.handle){
            const row=qa.rows.find(row=>row.handle===args.modelId);
            return qa.contextHandoffFixture==="stale"?{...row,revision:"9".repeat(40)}:row??null;
          }
          if(qa.recentDownloadFixture&&args.modelId===owned.handle)
            return qa.rows.find(row=>row.handle===args.modelId)??null;
          break;
        case "inference_service_review":
          if(qa.optimizationRecovery==="normal"&&args.request.modelId===owned.handle){
            qa.recoveryReview=args.request;
            return {reviewId:"1".repeat(32),effectiveSettings:args.request.settings,
              memory:{modelFileBytes:owned.variant.bytes,hostAvailableBytes:8192,cgroupHeadroomBytes:null,
                cgroupState:"noVisibleLimit",requiresAcknowledgement:false}};
          }
          break;
        case "inference_service_start":
          if(qa.optimizationRecovery==="normal"&&args.request.modelId===owned.handle&&
             args.consent?.confirmed===true&&args.consent.reviewId==="1".repeat(32)&&
             args.consent.memoryAcknowledged===false&&JSON.stringify(args.request.settings)===JSON.stringify(qa.recoveryReview?.settings)){
            qa.serviceReceipt=serviceSnapshot("starting",0);return qa.serviceReceipt;
          }
          break;
        case "inference_service_stop":
          if(qa.optimizationRecovery==="normal"&&args.id===qa.serviceReceipt?.id&&qa.serviceReceipt.phase==="ready")
            return serviceSnapshot("stopped",3); // Acknowledgement alone is not a native terminal observation.
          break;
        case "inference_tuning_inventory":
          if(qa.optimizationFixture){
            // Independent synthetic inventory: a native generation id is not
            // the model manifest digest or a label.
            const target={id:"native-"+"e".repeat(64),backend:"llamaCpp",model:owned.repo,
              runtime:"Pinned fixture runtime",device:"Inert fixture device",modelFileBytes:owned.variant.bytes,maxContextTokens:4096,
              observedSlotContextTokens:4096,modelTrainingContextTokens:8192,
              fingerprint:{modelReceiptSha256:qa.optimizationFixture==="other"?"f".repeat(64):owned.handle.slice(5),
                runtimeSha256:"2a72d51c7a251d8d5c9c4f8085da0874f5981096932b8ad09aae95ac0fec31a7",
                hardwareSha256:"c".repeat(64),environmentSha256:"d".repeat(64)},
              baseline:{settings:[{parameter:"cpuThreads",value:8},{parameter:"gpuLayers",value:0}]},
              parameters:[{parameter:"cpuThreads",values:[1,4,8]}]};
            qa.optimizationTarget=target;
            const snapshot={targets:qa.optimizationFixture==="empty"?[]:[target],profiles:[],
              unavailable:qa.optimizationFixture==="empty"?"readyBaselineRequired":null,latestProfileRunId:null};
            if(qa.optimizationHold)await new Promise(resolve=>{qa.releaseOptimization=()=>{delete qa.releaseOptimization;resolve();};});
            return snapshot;
          }
          if(!qa.catalogActivityFixture)break;
          return {targets:[{id:"catalog-activity-fixture",backend:"llamaCpp",model:owned.repo,
            runtime:"Pinned fixture runtime",device:"Inert fixture device",modelFileBytes:owned.variant.bytes,maxContextTokens:4096,
            fingerprint:{modelReceiptSha256:"a".repeat(64),runtimeSha256:"b".repeat(64),
              hardwareSha256:"c".repeat(64),environmentSha256:"d".repeat(64)},baseline:{settings:[]},parameters:[]}],
            profiles:[],unavailable:null,latestProfileRunId:null};
        case "inference_tuning_preview": {
          if(!qa.optimizationFixture)break;
          const request=args.request,target=qa.optimizationTarget;
          if(request.targetId!==target.id||request.search.kind!=="sweep"||request.search.parameter!=="cpuThreads"||
             JSON.stringify(request.search.alternatives)!=="[1,4]")break;
          return {id:"optimization-fixture",target,workload:request.workload,
            cases:[{kind:"baseline",profile:target.baseline},...[1,4].map(value=>({kind:"candidate",
              profile:{settings:[{parameter:"cpuThreads",value},{parameter:"gpuLayers",value:0}]}})),
              {kind:"baselineRepeat",profile:target.baseline}],
            memory:{modelFileBytes:target.modelFileBytes,hostAvailableBytes:qa.optimizationFixture==="pressure"?64:8192,cgroupHeadroomBytes:null,
              cgroupState:"noVisibleLimit",requiresAcknowledgement:qa.optimizationFixture==="pressure"}};
        }
        case "model_list_owned": {
          if(qa.holdLibrary)await new Promise(resolve=>{
            if(qa.releaseLibrary)throw Error("Duplicate held Model Library read.");
            qa.releaseLibrary=()=>{delete qa.releaseLibrary;qa.holdLibrary=false;resolve();};
          });
          if(qa.failLibrary)throw {code:"storage"};
          if(!paging)return qa.rows;
          if(!args?.request||!Object.hasOwn(args.request,"cursor"))break;
          const cursor=args.request.cursor;
          if(qa.failedLibraryCursor===cursor)throw {code:"storage"};
          const remaining=cursor?qa.rows.filter(row=>row.handle>cursor):qa.rows;
          const items=remaining.slice(0,24);
          return {items:qa.wrongPage?[...items].reverse():items,nextCursor:remaining.length>24?items.at(-1).handle:null};
        }
        case "model_verify":
          if(qa.rows.some(row=>row.handle===args.handle)&&typeof args.events?.onmessage==="function") {
            args.events.onmessage({id:"3".repeat(32)});
            return {...qa.rows.find(row=>row.handle===args.handle),integrity:"verified",
              ...(qa.commonPlans&&Object.hasOwn(qa.commonPlans,args.handle)?{localPlanning:qa.commonPlans[args.handle]}:
                qa.contextHandoffFixture?{localPlanning:qa.contextPlan}:{})};
          }
          break;
      }
      throw Error("Unexpected or malformed fixture IPC: "+name);
    }}};
    qa.downloadCancelPending=()=>!!downloadCancel;
    qa.replyDownloadCancel=value=>{
      if(!downloadCancel)throw Error("No pending fixture cancellation.");
      const pending=downloadCancel;downloadCancel=null;
      if(value==="lost")pending.reject(Error("Fixture cancellation reply lost."));
      else pending.resolve(value);
    };
    qa.progressDownload=(bytes,stage="downloading")=>{
      if(!download)throw Error("No requested fixture download.");
      download.progress.onmessage({reviewId:"review-"+"e".repeat(64),stage,bytes,
        totalBytes:owned.variant.bytes,resumedBytes:0});
    };
    qa.finish=(rows=[owned])=>{
      if(!download)throw Error("No requested fixture download.");
      download.progress.onmessage({reviewId:"review-"+"e".repeat(64),stage:"verifying",bytes:owned.variant.bytes,
        totalBytes:owned.variant.bytes,resumedBytes:0});
      qa.rows=rows;
      download.resolve(owned);download=null;
    };
  },{catalog,platform,sandbox,detail,list,owned,library,failLibrary,paging,optimizationFixture});
  if (process.env.AXE_CORE) await page.addInitScript({path:process.env.AXE_CORE});
  const start=performance.now();
  await page.goto(origin+"/#"+route);
  if(platform==="linux")await role(page,"CLI detected").waitFor();
  else await page.waitForFunction(()=>window.modelQa.calls.some(([name])=>name==="ui_ready"));
  await settle(page);
  state.bootMs=Number((performance.now()-start).toFixed(2));
  return state;
}
async function close(state,label) {
  const {page,requests,unexpected,errors,policy,...rest}=state;
  const violations=await page.evaluate(()=>window.modelQa.violations);
  assert.deepEqual(errors,[],"Renderer exceptions at "+label);
  if (screenshots||process.env.AXE_CORE) {
    // The Playwright WebKit screenshotter can inject a transient empty inline
    // style. Retain these events, but use a separate non-instrumented run for
    // the exact zero-CSP-rejection proof.
    issue(policy.every(message=>message.includes("stylesheet")&&message.includes("style-src"))&&
      violations.every(item=>item.directive.startsWith("style-src")&&item.origin==="inline"),"non-style-csp-violation",{label,policy,violations});
  } else {
    issue(policy.length===0&&violations.length===0,"production-csp-violation",{label,policy,violations});
  }
  assert.deepEqual(unexpected,[],"Non-bundled browser request at "+label);
  receipts.cases.push({label,...rest,requests,policy,violations,ipc:await calls(page)});
  await page.close();
}
async function fit(page,label) {
  const frame=await page.evaluate(()=>{
    const pane=document.querySelector(".workbench-scroll"),root=document.documentElement,chrome=document.querySelector(".chrome");
    const panel=document.querySelector(".inference-nav-panel");
    const opened=document.querySelector("#inference-nav").open, trigger=document.querySelector("#inference-nav>summary");
    const r=panel.getBoundingClientRect();
    // ScrollWidth cannot detect text overpaint between flex siblings.
    const controls=[...document.querySelectorAll(".brand span,.navigation > a,#inference-nav > summary,#platform,#connection-label")];
    const fragments=controls.flatMap(control=>{
      const range=document.createRange();range.selectNodeContents(control);
      return [...range.getClientRects()].filter(rect=>rect.width>0&&rect.height>0)
        .map(({left,right,top,bottom})=>({label:control.textContent.trim(),control,left,right,top,bottom}));
    });
    const intersections=[];
    for(const [index,a] of fragments.entries())for(const b of fragments.slice(index+1)){
      if(a.control===b.control)continue;
      const x=Math.min(a.right,b.right)-Math.max(a.left,b.left),y=Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top);
      if(x>2&&y>2)intersections.push({a:a.label,b:b.label,x:Math.round(x*10)/10,y:Math.round(y*10)/10});
    }
    return {width:innerWidth,height:innerHeight,dpr:devicePixelRatio,intersections,
      chromeHeight:Math.ceil(chrome.getBoundingClientRect().height),chromeBottom:chrome.getBoundingClientRect().bottom,
      scope:document.querySelector("#platform").textContent,connection:document.querySelector("#connection-label").textContent,
      navLines:new Set([...document.querySelectorAll(".navigation>a,#inference-nav>summary")]
        .map(node=>Math.round(node.getBoundingClientRect().top))).size,
      overflow:Math.max(root.scrollWidth-root.clientWidth,pane.scrollWidth-pane.clientWidth),
      paneOverflow:getComputedStyle(pane).overflowY,rootRange:root.scrollHeight-root.clientHeight,
      panel:opened?{left:r.left,right:r.right,top:r.top,bottom:r.bottom,anchorRight:trigger.getBoundingClientRect().right}:null,
      running:document.getAnimations().filter(a=>a.playState==="running").length};
  });
  issue(frame.overflow<=1,"horizontal-overflow",{label,...frame});
  issue(frame.intersections.length===0,"header-text-overpaint",{label,width:frame.width,overlap:frame.intersections});
  if(frame.width>=791)issue(frame.rootRange<=1&&["auto","scroll"].includes(frame.paneOverflow),
    "desktop-scroll-ownership",{label,...frame});
  if(frame.panel)issue(frame.panel.left>=-.5&&frame.panel.right<=frame.width+.5&&frame.panel.top>=frame.chromeBottom-1&&frame.panel.bottom<=frame.height+.5,
    "chooser-clipped",{label,...frame});
  assert.equal(frame.running,0);
  if(process.env.AXE_CORE) {
    const violations=await page.evaluate(async()=>(await axe.run()).violations.map(v=>({id:v.id,targets:v.nodes.map(x=>x.target)})));
    issue(!violations.length,"axe",{label,violations});
  }
  return frame;
}
async function keyboardChooser(page,target) {
  const summary=chooser(page);
  const prefs=role(page,"Preferences","link");
  await prefs.focus();
  await page.keyboard.press("Tab");
  assert.equal(await summary.evaluate(node=>node===document.activeElement),true,"Tab from Preferences reaches native disclosure");
  await page.keyboard.press("Space");
  assert.equal(await summary.evaluate(node=>node.parentElement.open),true);
  const menu=page.getByRole("group",{name:"Inference destinations",exact:true});
  await menu.waitFor();
  const destinations=await menu.getByRole("link").evaluateAll(links=>links.map(link=>[
    link.dataset.route,link.getAttribute("href"),link.querySelector("strong")?.textContent,
  ]));
  assert.deepEqual(destinations,[
    ["models","#models","Model library"],["marketplace","#marketplace","Model marketplace"],
    ["services","#services","Inference services"],["playground","#playground","Playground"],
    ["tuning","#tuning","Benchmark & Tune"],
  ],"The chooser exposes exactly the five real destinations in keyboard order.");
  await page.keyboard.press("Tab");
  assert.equal(await page.evaluate(()=>document.activeElement.dataset.route),"models");
  if(target==="marketplace"){
    await page.keyboard.press("Tab");
    assert.equal(await page.evaluate(()=>document.activeElement.dataset.route),"marketplace");
  }
  return summary;
}
async function search(page,query) {
  const field=role(page,"Search models","searchbox");
  await field.fill(query);await field.press("Enter");
}
const heading=(page,name)=>page.getByRole("heading",{name,exact:true});
const rendered=page=>page.locator(".model-catalog");
const modelResult=(page,id)=>page.locator('[data-model-action="inspect"]').filter({hasText:id});
async function test(label,options,check) {
  const state=await open(options);
  try {await check(state);}
  catch(error) {
    receipts.issues.push({id:"test-failure",detail:{label,message:String(error)}});
    if (!state.page.isClosed()) await evidence(state.page,label+"-failure");
  }
  await close(state,label);
}
try {
  if(bootOnly){
    for(let run=1;run<=3;run++)await test("cold-start-"+run,{width:1440,height:900},async state=>{
      const {page,requests}=state;
      await h1(page,"Control room").waitFor();
      state.resourcesBefore=await resourceSet(page);
      state.jsCssBytesBefore=requests.reduce((sum,file)=>sum+(/\.(?:mjs|css)$/.test(file)?assets.get(file)?.body?.length??0:0),0);
      assert.deepEqual((await calls(page)).map(([id])=>id).sort(),["probe_runtime","startup","ui_ready"]);
      assert.ok(!requests.includes("/model-catalog.mjs")&&!requests.includes("/model-catalog.css"));
    });
  } else {
  for(const [font,platform,sandbox,textSize,widths,height=760] of [
    ["DejaVu Sans","linux","native",100,[1000,1024,1050,1051,1070,1100,1150,1200,1280]],
    ["Noto Sans","linux","flatpak",112.5,[1050,1051,1100,1200,1280]],
    ["Liberation Sans","windows","native",125,[1050,1051,1100,1200,1280]],
    ["DejaVu Sans","linux","native",200,[600,1051,1280]],
    ["DejaVu Sans","linux","native",200,[600,1051],480]
  ]) {
    const label="intrinsic-header-"+platform+"-"+sandbox+"-"+textSize+"-"+height;
    await test(label,{width:widths[0],height,font,platform,sandbox,textSize,
      forcedColors:textSize===200?"active":"none"},async state=>{
      const {page}=state;
      const expected=platform==="windows"?"Windows (this PC)":sandbox==="flatpak"?"Linux / Flatpak":"Linux workstation";
      const observations=[];
      for(const width of widths) {
        await page.setViewportSize({width,height});
        const closed=await fit(page,label+"-closed-"+width);
        assert.equal(closed.scope,expected,"The actual boundary label must not be elided.");
        assert.ok(closed.connection.trim(),"The connection badge remains informative.");
        const summary=await keyboardChooser(page,"marketplace");
        const open=await fit(page,label+"-open-"+width);
        assert.equal(open.chromeHeight,closed.chromeHeight,"Opening the absolute menu must not move the workbench.");
        if(width>=791)assert.ok(Math.abs(open.panel.right-open.panel.anchorRight)<=1,
          "The menu must still align with Inference when it wraps to a new line.");
        observations.push({closed,open});
        if(width===1051||width===600)await evidence(page,label+"-"+width);
        await page.keyboard.press("Escape");
        assert.equal(await summary.evaluate(node=>!node.parentElement.open&&document.activeElement===node),true);
      }
      state.headerObservations=observations;
      await keyboardChooser(page,"marketplace");
      await page.keyboard.press("Enter");
      await h1(page,"Model marketplace").waitFor();await rendered(page).waitFor();
      assert.equal(await page.evaluate(()=>document.activeElement.id),"view");
      await fit(page,label+"-selected-marketplace");
    });
  }
  for (const [width,height,scale,scheme] of [[600,480,1,"none"],[791,610,1,"none"],[850,650,1,"none"],
    [1050,650,1,"none"],[1051,650,1,"none"],[1440,900,1,"none"],[360,480,1,"light"],[300,480,2,"dark"]]) {
    const label="nav-"+width;
    await test(label,{width,height,deviceScaleFactor:scale,forcedColors:scheme==="none"?"none":"active",
      colorScheme:scheme==="none"?"dark":scheme},async state=>{
      const {page,requests}=state;
      await h1(page,"Control room").waitFor();
      assert.equal(requests.filter(req=>req==="/model-catalog.mjs"||req==="/model-catalog.css").length,0,
        "Model code and styles must be lazy on the workstation");
      assert.deepEqual((await calls(page)).map(([id])=>id).sort(),["probe_runtime","startup","ui_ready"]);
      assert.deepEqual(await calls(page,"ui_ready"),[["ui_ready",{componentCount:catalog.length}]]);
      const before=await resourceSet(page);
      state.resourcesBefore=before; state.jsCssBytesBefore=requests.reduce((sum,file)=>sum+(/\.(?:mjs|css)$/.test(file)?assets.get(file)?.body?.length??0:0),0);
      await fit(page,label+"-workstation");
      const menu=await keyboardChooser(page,"marketplace");
      await fit(page,label+"-chooser");
      await evidence(page,label+"-chooser");
      await page.keyboard.press("Escape");
      assert.equal(await menu.evaluate(node=>!node.parentElement.open&&node===document.activeElement),true,"Escape restores chooser focus");
      await keyboardChooser(page,"marketplace");
      await page.keyboard.press("Enter");
      await h1(page,"Model marketplace").waitFor();await rendered(page).waitFor();
      assert.equal(await menu.evaluate(node=>node.parentElement.open),false);
      assert.equal(await page.evaluate(()=>document.activeElement.id),"view","Choosing a destination focuses the main landmark");
      assert.equal(await page.locator('[data-route="marketplace"]').getAttribute("aria-current"),"page");
      assert.equal(requests.filter(req=>req==="/model-catalog.css").length,1);
      assert.equal(requests.filter(req=>req==="/model-catalog.mjs").length,1);
      assert.equal(await page.locator('head link[href$="model-catalog.css"]').count(),1);
      assert.equal(await page.locator(".model-search").evaluate(form=>getComputedStyle(form).display),"grid","The route-specific stylesheet really applies.");
      assert.deepEqual((await calls(page)).filter(([id])=>id.startsWith("model_")),[]);
      await fit(page,label+"-marketplace");
      const firstSearch=await role(page,"Find models").evaluate(node=>{
        const r=node.getBoundingClientRect();return {top:r.top,bottom:r.bottom,viewport:innerHeight};
      });
      if(width===600) issue(firstSearch.top>=0&&firstSearch.bottom<=firstSearch.viewport,"search-below-minimum-fold",{label,...firstSearch});
      state.firstSearch=firstSearch;
      await evidence(page,label+"-marketplace");
      await role(page,"Open model library","link").click();
      await heading(page,"Installed models").waitFor();
      await page.getByText(/No managed model files are recorded/).waitFor();
      assert.equal((await calls(page,"model_list_owned")).length,1);
      await role(page,"Browse marketplace","link").click();
      await h1(page,"Model marketplace").waitFor();
      assert.equal(requests.filter(req=>req==="/model-catalog.css").length,1,"The lazy CSS is not reloaded on navigation.");
    });
  }

  for(const [name,width,height,forcedColors] of [["wide",1440,900,"none"],["compact",600,480,"none"],["narrow-contrast",300,480,"active"]]) {
    await test("system-comparison-"+name,{width,height,forcedColors,route:"marketplace"},async({page})=>{
      if(name==="narrow-contrast")await page.evaluate(()=>document.documentElement.style.fontSize="200%");
      await control(page,"compareFixture",true);
      await search(page,"fixtures");
      const filter=page.getByLabel("Runtime file format",{exact:true});
      await fit(page,"format-filter-"+name);
      await filter.press("End");await page.getByText("0 of 2 returned listings match this format.").waitFor();
      assert.equal((await calls(page,"model_inspect")).length,0);
      await filter.press("Home");await modelResult(page,repo).press("Enter");
      const variant=page.getByLabel("File variant",{exact:true});
      await variant.waitFor();const original=await variant.inputValue();
      const trigger=role(page,"Compare variants for this system");
      assert.equal((await calls(page,"model_compare_variants")).length,0);
      assert.ok(!(await resourceSet(page)).includes("/model-compare.mjs"));
      await trigger.press("Enter");const budget=page.getByLabel("Show only managed variants within the estimate");
      await budget.waitFor();assert.equal(await variant.inputValue(),original);
      assert.equal(await page.getByRole("list",{name:"Compared file variants"}).getByRole("listitem").count(),2);
      await budget.press("Space");assert.equal(await budget.isChecked(),true);
      assert.equal(await page.getByRole("list",{name:"Compared file variants"}).getByRole("listitem").count(),1);
      await role(page,"Inspect Q3 sample").waitFor();await fit(page,"capacity-filter-"+name);await evidence(page,"market-system-comparison-"+name);
      await role(page,"Inspect Q3 sample").press("Enter");
      assert.equal(await variant.inputValue(),"variant-"+"d".repeat(64));
      assert.equal(await variant.evaluate(node=>node===document.activeElement),true);
      const assumptions=page.getByText("Context, memory assumptions and runtime",{exact:true});
      await assumptions.press("Enter");
      const planning=page.getByText("Estimated available RAM within visible cgroup limits",{exact:true});
      await planning.waitFor();
      assert.match(await planning.evaluate(el=>el.nextElementSibling.textContent),/6.00 GiB.*meets the estimated floor/);
      await assumptions.press("Enter");
      assert.equal((await calls(page,"model_download")).length,0);
      assert.equal((await calls(page,"model_review_download")).length,0);
      assert.equal((await calls(page,"inference_service_start")).length,0);
      await control(page,"noCapacity",true);await trigger.press("Enter");
      await page.getByText(/A reliable local memory allowance was not available/).waitFor();
      assert.ok(await budget.isDisabled());
      const stable=role(page,"Close variant comparison");
      await control(page,"badCompare",true);
      await role(page,"Refresh capacity snapshot").press("Enter");
      await page.getByText(/The comparison could not be verified/).waitFor();
      assert.equal(await stable.evaluate(el=>el===document.activeElement),true);
      await control(page,"badCompare","busy");
      await role(page,"Refresh capacity snapshot").press("Enter");
      await page.getByText(/Another local memory check is still running/).waitFor();
      assert.equal(await stable.evaluate(el=>el===document.activeElement),true);
      await control(page,"badCompare",false);
      await role(page,"Refresh capacity snapshot").press("Enter");
      await page.getByText(/A reliable local memory allowance was not available/).waitFor();
      assert.equal(await stable.evaluate(el=>el===document.activeElement),true);
      await stable.press("Enter");
      await control(page,"pauseCompare",true);await trigger.press("Enter");
      await page.waitForFunction(()=>typeof window.modelQa.releaseCompare==="function");
      await role(page,"Close variant comparison").press("Enter");
      await page.evaluate(()=>window.modelQa.releaseCompare());await settle(page);
      assert.equal(await page.getByRole("list",{name:"Compared file variants"}).count(),0);
      assert.equal((await calls(page,"model_search")).length,1);
    });
  }
  await test("submitted-market-search-identity-and-keyboard-retry",{width:600,height:480,forcedColors:"active",route:"marketplace"},async({page})=>{
    await rendered(page).waitFor();
    const query=role(page,"Search models","searchbox"), submit=role(page,"Find models");
    const publisher=page.getByLabel("Publisher",{exact:true});
    const status=page.locator("#model-search-status"), scope=page.locator("#model-search-scope");
    assert.equal(await scope.isVisible(),false);
    assert.equal(await page.getByRole("region",{name:"Search results",exact:true}).getAttribute("aria-describedby"),null);
    await control(page,"holdSearch",true);
    await query.fill("fixture A");await publisher.press("Home");await publisher.press("ArrowDown");
    assert.equal(await publisher.inputValue(),"unsloth");
    await submit.focus();await page.keyboard.press("Enter");
    await page.waitForFunction(()=>typeof window.modelQa.releaseSearch==="function");
    assert.equal(await submit.getAttribute("aria-disabled"),"true");
    assert.equal(await submit.evaluate(node=>node===document.activeElement&&!node.disabled),true);
    await page.keyboard.press("Enter");
    await query.fill("é".repeat(49));await publisher.press("End");
    assert.equal(await publisher.inputValue(),"bartowski");
    await query.press("Enter");
    assert.equal(await status.textContent(),"Searching…","Repeated submits do not validate future drafts or overwrite the current request.");
    assert.equal((await calls(page,"model_search")).length,1);
    assert.equal(await scope.textContent(),"Submitted search: “fixture A” · Unsloth");
    await query.fill("fixture B");await query.focus();
    await page.evaluate(()=>window.modelQa.releaseSearch());
    await modelResult(page,repo).waitFor();
    assert.equal(await query.evaluate(node=>node===document.activeElement),true);
    assert.equal(await query.inputValue(),"fixture B");
    assert.equal(await scope.textContent(),"Submitted search: “fixture A” · Unsloth");
    assert.equal(await page.getByRole("region",{name:"Search results",exact:true}).getAttribute("aria-describedby"),"model-search-scope");
    await query.press("Enter");await modelResult(page,gate).waitFor();
    assert.equal(await modelResult(page,repo).count(),0);
    assert.equal(await scope.textContent(),"Submitted search: “fixture B” · bartowski");
    await control(page,"failNextSearch",true);await query.fill("retry");
    await submit.focus();await page.keyboard.press("Enter");
    await page.getByText("Search unavailable.",{exact:true}).waitFor();
    assert.equal(await submit.evaluate(node=>node===document.activeElement&&node.getAttribute("aria-disabled")==="false"),true);
    await page.keyboard.press("Enter"); // Retry the same request with the existing focused action.
    await modelResult(page,gate).waitFor();
    assert.deepEqual((await calls(page,"model_search")).map(([,value])=>value.request),[
      {query:"fixture A",publisher:"unsloth"},{query:"fixture B",publisher:"bartowski"},
      {query:"retry",publisher:"bartowski"},{query:"retry",publisher:"bartowski"}
    ]);
    assert.equal((await calls(page)).filter(([name])=>name.startsWith("model_")&&name!=="model_search").length,0);
    await fit(page,"market-submitted-scope-600");
  });
  await test("context-receipt-matches-restored-model-variant-and-choice",{width:600,height:480,forcedColors:"active",route:"marketplace"},async({page})=>{
    await rendered(page).waitFor();
    await control(page,"compareFixture",true);await control(page,"contextFixture",true);
    await search(page,"context fixture");await modelResult(page,repo).press("Enter");
    const variant=page.getByLabel("File variant",{exact:true}), field=page.getByLabel("Context length",{exact:true});
    await variant.waitFor();
    const contextTools=page.getByText("Context, memory assumptions and runtime",{exact:true});
    const warning=page.getByText("The requested context exceeds the model card’s reported training context.",{exact:true});
    const revealWarning=async()=>{
      const notes=page.getByText("How this estimate was made",{exact:true});
      await notes.waitFor();await notes.press("Enter");await warning.waitFor();
    };
    const expectEstimate=(id,tokens)=>page.waitForFunction(([id,tokens])=>{
      const last=window.modelQa.calls.filter(([name])=>name==="model_recommend").at(-1)?.[1]?.request;
      return last?.variantId===id&&last.contextTokens===tokens;
    },[id,tokens]);
    await expectEstimate(detail.variants[0].id,4096);
    await contextTools.press("Enter");
    await field.press("ArrowDown");await field.press("ArrowDown");
    await expectEstimate(detail.variants[0].id,16384);await revealWarning();
    assert.equal(await field.inputValue(),"16384");
    const requests=(await calls(page,"model_recommend")).length;
    await role(page,"Open model library","link").click();await heading(page,"Installed models").waitFor();
    await role(page,"Browse marketplace","link").click();await variant.waitFor();
    assert.equal(await field.inputValue(),"16384");
    assert.match(await page.locator("#model-fit-context").textContent(),/16[^0-9]?384 tokens/);
    await contextTools.press("Enter");await revealWarning();
    assert.equal((await calls(page,"model_recommend")).length,requests,"Remount must not rerequest a matching recommendation.");
    await variant.press("End");
    const alternate="variant-"+"d".repeat(64);
    await expectEstimate(alternate,16384);
    assert.equal(await field.inputValue(),"16384");
    assert.equal(await field.evaluate(node=>node.closest("details").open),true);
    await role(page,"Compare variants for this system").press("Enter");
    await role(page,"Inspect Q4_K_M sample").press("Enter");
    await expectEstimate(detail.variants[0].id,16384);
    assert.equal(await field.inputValue(),"16384");
    assert.equal(await variant.evaluate(node=>node===document.activeElement),true);
    await revealWarning();
    assert.equal((await calls(page,"model_download")).length,0);
    assert.equal((await calls(page,"model_review_download")).length,0);
    assert.equal((await calls(page,"inference_service_start")).length,0);
    await fit(page,"market-context-600");
  });
  await test("typed-market-flow",{width:600,height:480},async ({page})=>{
    await keyboardChooser(page,"marketplace");await page.keyboard.press("Enter");
    await rendered(page).waitFor();
    await search(page,"offline");
    await page.getByText(/The connection stopped/).waitFor();
    assert.equal(await page.locator(".model-result").count(),0);
    await search(page,"many");
    await page.getByText(/2 models shown · refine your search/).waitFor();
    assert.deepEqual(await calls(page,"model_search"),[
      ["model_search",{request:{query:"offline",publisher:"any"}}],["model_search",{request:{query:"many",publisher:"any"}}]]);
    await modelResult(page,gate).press("Enter");
    await page.getByText(/The publisher restricts access/).waitFor();
    assert.equal(await role(page,"Review download").count(),0);
    await modelResult(page,repo).press("Enter");
    await page.getByLabel("File variant",{exact:true}).waitFor();
    await page.getByRole("region",{name:"Hardware fit",exact:true}).getByText(/Reported capacity is below at least one estimate/).waitFor();
    assert.equal(await heading(page,repo).evaluate(node=>node===document.activeElement),true);
    await role(page,"Back to search results").press("Enter");
    assert.equal(await modelResult(page,repo).evaluate(node=>node===document.activeElement),true);
    await modelResult(page,repo).press("Enter");
    const review=role(page,"Review download");
    await control(page,"consent","disk");
    await review.press("Enter");
    const dialog=page.getByRole("dialog");
    await dialog.getByText(/Not enough free storage/).waitFor();
    assert.equal(await role(dialog,"Download approved files").count(),0);
    await page.keyboard.press("Escape");
    assert.equal(await review.evaluate(node=>node===document.activeElement),true,"Consent Escape restores the initiating control.");
    await control(page,"consent","normal");
    await review.press("Enter");
    await dialog.getByRole("checkbox").waitFor();
    assert.equal(await role(dialog,"Download approved files").isDisabled(),true);
    assert.deepEqual(await calls(page,"model_download"),[]);
    await dialog.getByRole("checkbox").press("Space");
    await role(dialog,"Download approved files").press("Enter");
    await page.waitForFunction(()=>window.modelQa.calls.some(([id])=>id==="model_download"));
    assert.deepEqual(await calls(page,"model_download"),[["model_download",{request:{reviewId:"review-"+"e".repeat(64),confirmed:true}}]]);
    await page.evaluate(()=>window.modelQa.finish());
    await page.getByRole("link",{name:"Open model library",exact:true}).click();
    // The same repository heading exists in Marketplace. Wait for the exact
    // owned row, not a previous route's heading during the hash transition.
    await h1(page,"Model library").waitFor();
    const saved=page.locator('[data-model-owned="'+owned.handle+'"]');
    await heading(saved,repo).waitFor();
    const handoff=role(saved,"Choose for Services");
    await handoff.waitFor();
    assert.equal(await handoff.getAttribute("data-model-id"),owned.handle);
    assert.equal(await handoff.isEnabled(),true);
    assert.deepEqual(await calls(page,"inference_service_start"),[],"Download does not start a service.");
    await role(saved,"Verify files").press("Enter");
    await page.waitForFunction(()=>window.modelQa.calls.some(([id])=>id==="model_verify"));
    assert.deepEqual(await calls(page,"model_verify"),[["model_verify",{handle:owned.handle}]]);
    await fit(page,"typed-market-flow-owned");
    await evidence(page,"typed-market-flow-owned");
  });

  await test("download-cancel-retry-keeps-owned-progress-and-truthful-outcome",{width:600,height:480,route:"marketplace"},async({page})=>{
    await search(page,"sample");
    await modelResult(page,repo).press("Enter");
    await role(page,"Review download").press("Enter");
    const dialog=page.getByRole("dialog");
    await dialog.getByRole("checkbox").press("Space");
    await role(dialog,"Download approved files").press("Enter");
    const transfer=page.getByRole("region",{name:"Current model transfer",exact:true});
    const status=transfer.getByRole("status");
    const global=page.locator("#announcement");
    const progress=transfer.getByRole("progressbar",{name:"Download bytes",exact:true});
    await status.filter({hasText:"Preparing download"}).waitFor();
    await page.evaluate(()=>window.modelQa.progressDownload(1024));
    assert.equal(await progress.getAttribute("value"),"1024");

    const before=await global.textContent();
    const cancel=role(transfer,"Cancel download"),retry=role(transfer,"Retry cancellation");
    const startCancel=async button=>{
      await button.press("Enter");
      await page.waitForFunction(()=>window.modelQa.downloadCancelPending());
      await status.filter({hasText:"Waiting for cancellation…"}).waitFor();
      assert.equal(await button.getAttribute("aria-disabled"),"true");
    };
    await startCancel(cancel);
    await page.keyboard.press("Enter");
    assert.equal((await calls(page,"model_cancel_download")).length,1);
    await page.evaluate(()=>window.modelQa.replyDownloadCancel(false));
    await status.filter({hasText:/The runtime did not accept cancellation/}).waitFor();
    assert.equal(await retry.evaluate(el=>el===document.activeElement),true);
    assert.equal(await global.textContent(),before);
    await page.evaluate(()=>window.modelQa.progressDownload(2048,"verifying"));
    assert.equal(await progress.getAttribute("value"),"2048");
    await status.filter({hasText:/Checking file integrity.*did not accept cancellation/}).waitFor();

    await startCancel(retry);
    await page.evaluate(()=>window.modelQa.replyDownloadCancel("lost"));
    await status.filter({hasText:/Cancellation could not be confirmed/}).waitFor();
    await role(page,"Open model library","link").press("Enter");
    await h1(page,"Model library").waitFor();
    await status.filter({hasText:/Checking file integrity.*Cancellation could not be confirmed/}).waitFor();
    assert.equal(await progress.getAttribute("value"),"2048");

    await startCancel(retry);
    await role(page,"Preferences","link").press("Enter");
    await h1(page,"Preferences").waitFor();
    await page.evaluate(()=>window.modelQa.replyDownloadCancel(false));
    await global.filter({hasText:/earlier cancellation request is still unconfirmed.*Open Model Library/}).waitFor();
    await keyboardChooser(page,"models");await page.keyboard.press("Enter");
    await h1(page,"Model library").waitFor();
    await status.filter({hasText:/earlier cancellation request is still unconfirmed/}).waitFor();
    await startCancel(retry);
    await page.evaluate(()=>window.modelQa.replyDownloadCancel(true));
    await status.filter({hasText:/Cancel requested; waiting for the runtime/}).waitFor();
    assert.equal(await role(transfer,"Cancel download").getAttribute("aria-disabled"),"true");
    await page.evaluate(()=>window.modelQa.finish());
    await transfer.waitFor({state:"hidden"});
    await role(page,"Downloads").press("Enter");
    await page.getByText("Verified model files were saved in this session.",{exact:true}).waitFor();
    await page.locator('[data-model-owned="'+owned.handle+'"]').getByText("Files verified this session.",{exact:true}).waitFor();
    const sameJob=["model_cancel_download",{reviewId:"review-"+"e".repeat(64)}];
    assert.deepEqual(await calls(page,"model_cancel_download"),Array(4).fill(sameJob));
    assert.equal((await calls(page,"model_download")).length,1);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });

  await test("background-catalog-terminal-releases-current-benchmark-without-starting-it",{width:600,height:480,route:"marketplace"},async({page})=>{
    await page.evaluate(()=>{window.modelQa.catalogActivityFixture=true;});
    await search(page,"sample");
    await modelResult(page,repo).press("Enter");
    await role(page,"Review download").press("Enter");
    const dialog=page.getByRole("dialog");
    await dialog.getByRole("checkbox").press("Space");
    await role(dialog,"Download approved files").press("Enter");
    await page.getByRole("region",{name:"Current model transfer",exact:true}).waitFor();
    await keyboardChooser(page,"models");
    for(const destination of ["marketplace","services","playground","tuning"]){
      await page.keyboard.press("Tab");
      assert.equal(await page.evaluate(()=>document.activeElement.dataset.route),destination);
    }
    await page.keyboard.press("Enter");
    await h1(page,"Benchmark & Tune").waitFor();
    const review=role(page,"Review benchmark");
    const held=page.locator("#tuning-workstation-busy");
    await held.waitFor();
    await review.waitFor();
    assert.equal(await review.isDisabled(),true);
    assert.equal((await calls(page,"inference_tuning_inventory")).length,1);

    const rail=role(page,"Preferences","link");
    await rail.focus();
    await page.evaluate(()=>window.modelQa.finish());
    await held.waitFor({state:"hidden"});
    await page.waitForFunction(()=>document.querySelector('[data-tuning-action="preview"]')?.disabled===false);
    assert.equal(await rail.evaluate(node=>node===document.activeElement),true);
    assert.equal((await calls(page,"inference_tuning_inventory")).length,2,"Only the existing eligibility refresh runs.");
    assert.equal((await calls(page,"model_download")).length,1);
    for(const name of ["inference_tuning_preview","inference_tuning_run","inference_service_start"])
      assert.deepEqual(await calls(page,name),[]);
  });

  const contextFloor=owned.variant.bytes+Math.floor(owned.variant.bytes/5)+512*1024*1024,kv=131072;
  const contextPlan={declaredContextTokens:4096,contextAmbiguous:false,logicalFp16KvBytesPerToken:kv,
    modelFileBytes:owned.variant.bytes,provisionalFileFloorBytes:contextFloor,
    capacity:{basis:"systemAndProcessLimit",planningBytes:contextFloor+kv*1024},
    choices:[512,1024,2048,4096].map(contextTokens=>({contextTokens,logicalFp16KvBytes:kv*contextTokens,
      illustrativeCpuBudgetBytes:contextFloor+kv*contextTokens})),largestListedWithinBudget:1024};
  // Different exact files with the same friendly identity and deliberately
  // disparate, separately observed capacity readings.
  const commonModels=["1","2","3"].map(digit=>({...owned,handle:"gguf-"+digit.repeat(64),
    revision:digit.repeat(40),integrity:"notChecked",variant:{...variant,id:"variant-"+digit.repeat(64),
      files:[{...variant.files[0],sha256:digit.repeat(64)}]}}));
  const commonPlan=(limit,kv,read)=>({...contextPlan,declaredContextTokens:limit,
    logicalFp16KvBytesPerToken:kv,capacity:{basis:"hostAvailable",planningBytes:read},
    choices:[512,1024,2048,4096,8192,16384,32768].filter(n=>n<=limit).map(contextTokens=>({contextTokens,
      logicalFp16KvBytes:kv*contextTokens,illustrativeCpuBudgetBytes:contextFloor+kv*contextTokens})),
    largestListedWithinBudget:[512,1024,2048,4096,8192,16384,32768].filter(n=>n<=limit&&contextFloor+kv*n<=read).at(-1)??null});
  for(const width of [600,1440])await test("verified-model-common-context-"+width,
    {width,height:760,route:"models",library:commonModels,optimizationFixture:"matching"},async({page})=>{
    const panel=page.locator("#model-common-context"),result=page.locator("#model-common-result");
    const source=Object.fromEntries(commonModels.map((m,index)=>[m.handle,index===0?commonPlan(32768,4096,1):
      index===1?commonPlan(32768,8192,8*1024**3):commonPlan(1024,4096,1024)]));
    await control(page,"commonPlans",source);
    const row=m=>page.locator('[data-model-owned="'+m.handle+'"]');
    await row(commonModels[0]).waitFor();
    assert.equal(await panel.isVisible(),false);
    for(const m of commonModels){
      await row(m).getByRole("button",{name:"Verify files",exact:true}).press("Enter");
      await row(m).getByText("Files verified this session.",{exact:true}).waitFor();
      if(m===commonModels[0])assert.equal(await panel.isVisible(),false,"Two exact file checks are required");
    }
    await panel.waitFor();
    assert.equal(await panel.evaluate(node=>node.open),false);
    const before=await calls(page);
    await panel.locator("summary").press("Enter");
    const select=panel.getByRole("combobox",{name:"Common context",exact:true});
    const budget=panel.getByRole("textbox",{name:"Hypothetical allowance (MiB, optional)",exact:true});
    const checkbox=m=>panel.locator('[data-model-common-choice="'+m.handle+'"]');
    assert.equal(await select.inputValue(),"");assert.equal(await budget.inputValue(),"");
    assert.equal(await panel.getByRole("checkbox").count(),3);
    // Native activation of a programmatic checkbox click can emit a trusted
    // change event. Reject the original synthetic activation (including
    // its label) and the change notification as independent selection paths.
    const commonStatus=page.locator("#model-common-status"),initial=checkbox(commonModels[0]);
    await initial.evaluate(node=>node.click());
    assert.match(await commonStatus.textContent(),/^0 of 4/);
    assert.equal(await initial.isChecked(),false,"Canceled synthetic click restores native checkedness");
    await initial.evaluate(node=>node.closest("label").click());
    assert.match(await commonStatus.textContent(),/^0 of 4/);
    assert.equal(await initial.isChecked(),false,"Synthetic label cannot forward activation");
    await initial.evaluate(node=>{node.checked=true;node.dispatchEvent(new Event("change",{bubbles:true}));});
    assert.match(await commonStatus.textContent(),/^0 of 4/);
    assert.equal(await initial.isChecked(),false,"Checkbox notification alone only synchronizes the admitted state");
    for(const m of commonModels){
      await checkbox(m).press("Space");
      assert.equal(await checkbox(m).isChecked(),true);
      assert.equal(await checkbox(m).evaluate(node=>node===document.activeElement),true);
    }
    // Actual pointer input and native label activation must still work in
    // addition to the three trusted keyboard selections above.
    const pointer=checkbox(commonModels[2]);
    await pointer.click();assert.equal(await pointer.isChecked(),false);
    assert.match(await commonStatus.textContent(),/^2 of 4/);
    await panel.locator('label.model-common-option:has([data-model-common-choice="'+commonModels[2].handle+'"]) > span').click();
    assert.equal(await pointer.isChecked(),true);assert.match(await commonStatus.textContent(),/^3 of 4/);
    assert.equal(await result.locator("[data-model-common-result]").count(),0);
    await select.selectOption("1024");
    assert.equal(await result.locator("[data-model-common-result]").count(),0,"Synthetic selection cannot create a comparison.");
    await select.press("Home");
    await select.evaluate(node=>{
      window.modelQa.commonInputEvents=[];
      node.addEventListener("input",event=>window.modelQa.commonInputEvents.push({
        trusted:event.isTrusted,value:event.target.value
      }));
    });
    await select.press("End");
    assert.equal(await select.inputValue(),"32768");
    const events=await page.evaluate(()=>window.modelQa.commonInputEvents);
    assert.ok(events.length>0&&events.every(event=>event.trusted)&&events.at(-1).value==="32768");
    assert.equal(await select.evaluate(node=>node===document.activeElement),true);
    assert.deepEqual(await result.locator("[data-model-common-result]").evaluateAll(nodes=>nodes.map(node=>node.dataset.modelCommonResult)),
      commonModels.map(m=>m.handle),"Same name and bytes do not conflate exact models or sort by budget");
    const receipt=m=>result.locator('[data-model-common-result="'+m.handle+'"]');
    assert.match(await receipt(commonModels[0]).textContent(),/Logical FP16 K\/V/);
    assert.match(await receipt(commonModels[1]).textContent(),/Illustrative CPU budget/);
    assert.match(await receipt(commonModels[2]).textContent(),/exceeds the declared GGUF context/);
    assert.doesNotMatch(await receipt(commonModels[2]).textContent(),/Illustrative CPU budget|Logical FP16 K\/V/);
    assert.doesNotMatch(await result.textContent(),/Within reading|Above reading|Estimated available host RAM|Estimated available RAM within/);
    await budget.focus();for(const digit of "700")await budget.press(digit);
    assert.equal(await budget.inputValue(),"700");
    assert.equal(await budget.evaluate(node=>node===document.activeElement),true);
    assert.match(await receipt(commonModels[0]).textContent(),/Budget within your hypothetical allowance/);
    assert.match(await receipt(commonModels[1]).textContent(),/Budget above your hypothetical allowance/);
    await budget.press("End");await budget.press("e");
    assert.equal(await budget.getAttribute("aria-invalid"),"true");
    assert.doesNotMatch(await result.textContent(),/Budget (?:within|above) your hypothetical allowance/);
    assert.deepEqual(await calls(page),before,"Comparison, context and manual allowance are local-only.");
    await fit(page,"verified-model-common-context-"+width);

    // A current library refresh retires the tray before the response.
    await control(page,"holdLibrary",true);
    await role(page,"Refresh library").press("Enter");
    await page.waitForFunction(()=>typeof window.modelQa.releaseLibrary==="function");
    await panel.waitFor({state:"hidden"});
    await page.evaluate(()=>window.modelQa.releaseLibrary());
    await panel.waitFor();
    assert.equal(await panel.evaluate(node=>node.open),false);
    await panel.locator("summary").press("Enter");
    assert.deepEqual(await panel.getByRole("checkbox").evaluateAll(nodes=>nodes.map(node=>node.checked)),[false,false,false]);
    assert.equal(await select.inputValue(),"");assert.equal(await budget.inputValue(),"");
    assert.equal(await result.locator("[data-model-common-result]").count(),0);
    // A real route detour cannot retain a comparison, even with the same
    // exact files and session proofs on return.
    await checkbox(commonModels[0]).press("Space");
    await role(page,"Browse marketplace","link").press("Enter");
    await h1(page,"Model marketplace").waitFor();
    await role(page,"Open model library","link").press("Enter");
    await panel.waitFor();
    assert.equal(await panel.evaluate(node=>node.open),false);
    await panel.locator("summary").press("Enter");
    assert.deepEqual(await panel.getByRole("checkbox").evaluateAll(nodes=>nodes.map(node=>node.checked)),[false,false,false]);
    assert.equal(await select.inputValue(),"");
  });
  const verifyForContext=async page=>{
    await role(page,"Verify files").press("Enter");
    await page.getByText("Files verified this session.",{exact:true}).waitFor();
    const details=page.locator("[data-model-local-planning]");
    if(!await details.evaluate(node=>node.open))await details.locator("summary").press("Enter");
    await role(page,"Review 1024 tokens in Services").waitFor();
  };
  await test("verified-context-choice-requires-explicit-adoption",{width:600,height:480,route:"models",library:[{...owned,integrity:"notChecked"}]},async({page})=>{
    await control(page,"contextHandoffFixture","detected");await control(page,"contextPlan",contextPlan);
    await verifyForContext(page);
    await role(page,"Choose for Services").press("Enter");
    await h1(page,"Inference services").waitFor();
    const model=page.locator("#inference-launch-model"),context=page.locator("#inference-tune-contextSize"),
      gpu=page.locator("#inference-tune-gpuLayers"),threads=page.locator("#inference-tune-cpuThreads");
    await page.waitForFunction(handle=>document.querySelector("#inference-launch-model")?.value===handle,owned.handle);
    await page.locator("#inference-service-settings > summary").press("Enter");
    await context.fill("2048");await gpu.fill("3");await threads.fill("4");
    await role(page,"Open model library","link").press("Enter");
    await h1(page,"Model library").waitFor();
    await verifyForContext(page);
    const choice=role(page,"Review 1024 tokens in Services");
    await choice.evaluate(node=>node.click());
    assert.equal(await h1(page,"Model library").count(),1,"Synthetic click cannot navigate.");
    await choice.press("Enter");
    await h1(page,"Inference services").waitFor();
    const offer=page.locator("#inference-context-offer"),adopt=role(page,"Use this context");
    await offer.waitFor();
    await offer.getByText(/Runtime files have not been checked here/).waitFor();
    assert.equal(await model.inputValue(),owned.handle);
    assert.equal(await context.inputValue(),"2048");assert.equal(await gpu.inputValue(),"3");assert.equal(await threads.inputValue(),"4");
    await adopt.evaluate(node=>node.click());
    assert.equal(await context.inputValue(),"2048","Synthetic adoption does not modify the draft.");
    await adopt.press("Enter");
    await offer.waitFor({state:"hidden"});
    assert.equal(await context.inputValue(),"1024");assert.equal(await gpu.inputValue(),"3");assert.equal(await threads.inputValue(),"4");
    assert.equal(await context.evaluate(node=>node===document.activeElement),true);
    assert.equal(await page.locator("#inference-service-settings").evaluate(node=>node.open),true);
    for(const name of ["inference_service_review","inference_service_start","inference_tuning_profile_apply","inference_runtime_verify"])
      assert.deepEqual(await calls(page,name),[],"Context adoption is local draft only.");
    assert.equal((await calls(page,"inference_model_lookup")).length,2);
    await fit(page,"verified-context-choice");
  });
  for(const mode of ["stale","missing","outOfRange"])await test("verified-context-choice-refuses-"+mode,
      {width:600,height:480,route:"models",library:[{...owned,integrity:"notChecked"}]},async({page})=>{
    await control(page,"contextHandoffFixture",mode);await control(page,"contextPlan",contextPlan);
    await verifyForContext(page);
    await role(page,"Review 1024 tokens in Services").press("Enter");
    await h1(page,"Inference services").waitFor();
    const note=page.locator("#inference-model-handoff");
    await note.filter({hasText:mode==="stale"?/exact planned model could not be rechecked/:mode==="missing"?/context choice was not retained/:/context choice is unavailable/}).waitFor();
    assert.equal(await page.locator("#inference-context-offer").isVisible(),false);
    assert.equal(await page.locator("#inference-launch-model").inputValue(),mode==="outOfRange"?owned.handle:"");
    if(mode==="outOfRange")assert.equal(await page.locator("#inference-tune-contextSize").inputValue(),"");
    assert.deepEqual(await calls(page,"inference_service_review"),[]);assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });

  const optimizationNoExecution=async page=>{
    for(const name of ["inference_tuning_run","inference_tuning_profile_apply","inference_service_start","inference_service_review","inference_runtime_verify"])
      assert.deepEqual(await calls(page,name),[],"No execution or profile mutation during optimization review");
  };
  const enterOptimization=async page=>{
    const optimize=role(page,"Optimize settings");
    assert.equal(await optimize.count(),0,"Unverified model has no optimization action");
    await role(page,"Verify files").press("Enter");
    await page.getByText("Files verified this session.",{exact:true}).waitFor();
    await optimize.waitFor();
    await optimize.evaluate(node=>node.click());
    assert.equal(await h1(page,"Model library").count(),1,"Synthetic clicks cannot transfer a verified choice");
    await optimize.press("Enter");
    await h1(page,"Benchmark & Tune").waitFor();
  };
  for(const width of [600,1440])await test("verified-exact-model-optimization-"+width,
      {width,height:760,route:"models",library:[{...owned,integrity:"notChecked"}],optimizationFixture:"matching"},async({page})=>{
    await enterOptimization(page);
    const quick=role(page,"Review CPU optimization comparison"),form=page.locator("#tuning-form-slot");
    await quick.waitFor();
    assert.equal(await page.locator("#tuning-target").inputValue(),"native-"+"e".repeat(64));
    await form.getByText("Requested exact model:",{exact:false}).waitFor();
    assert.deepEqual(await calls(page,"inference_tuning_preview"),[],"Navigation only reads current inventory");
    await page.locator("#tuning-promptTokens").fill("64");
    await page.locator("#tuning-generateTokens").fill("32");
    // selectOption dispatches untrusted DOM events. Tuning intentionally
    // admits only trusted input, so use real keyboard selection as in the
    // standalone tuning QA and prove the controller rendered the sweep.
    const mode=page.getByRole("combobox",{name:"Test type",exact:true});
    await mode.press("Home");
    await mode.evaluate(node=>{
      window.modelQa.optimizationModeEvents=[];
      node.addEventListener("input",event=>window.modelQa.optimizationModeEvents.push({
        trusted:event.isTrusted,value:event.target.value
      }));
    });
    await mode.press("End");
    assert.equal(await mode.inputValue(),"sweep");
    const modeEvents=await page.evaluate(()=>window.modelQa.optimizationModeEvents);
    assert.ok(modeEvents.length>0&&modeEvents.every(event=>event.trusted)&&modeEvents.at(-1).value==="sweep",
      "Keyboard selection must emit trusted sweep input");
    const manualChoice=page.locator('[data-tuning-value="4"]');
    await manualChoice.waitFor({state:"visible"});
    await manualChoice.press("Space");
    assert.equal(await manualChoice.isChecked(),true);
    await quick.evaluate(node=>node.click());
    assert.deepEqual(await calls(page,"inference_tuning_preview"),[],"Synthetic click cannot open the review");
    await quick.press("Enter");
    await page.getByRole("heading",{name:"Review isolated benchmark",exact:true}).waitFor();
    assert.deepEqual(await calls(page,"inference_tuning_preview"),[["inference_tuning_preview",{request:{
      targetId:"native-"+"e".repeat(64),workload:{pattern:"prose",promptTokens:64,generateTokens:32,repeats:3},
      search:{kind:"sweep",parameter:"cpuThreads",alternatives:[1,4]}}}]]);
    assert.equal(await page.locator("#tuning-review-title").evaluate(node=>node===document.activeElement),true);
    assert.equal(await role(page,"Start reviewed benchmark").isEnabled(),true);
    await role(page,"Cancel review").press("Enter");
    assert.equal(await quick.evaluate(node=>node===document.activeElement),true);
    assert.equal(await page.locator("#tuning-mode").inputValue(),"sweep");
    assert.equal(await manualChoice.isChecked(),true,"The shortcut does not change manual comparison choices");
    assert.equal(await page.locator("#tuning-promptTokens").inputValue(),"64");
    assert.equal(await page.locator("#tuning-generateTokens").inputValue(),"32");
    await optimizationNoExecution(page);await fit(page,"exact-model-optimization-"+width);
  });
  for(const width of [600,1440])await test("exact-first-optimization-service-roundtrip-"+width,
      {width,height:760,route:"models",library:[{...owned,integrity:"notChecked"}],optimizationFixture:"empty"},async({page})=>{
    await control(page,"optimizationRecovery","normal");
    await enterOptimization(page);
    const recover=role(page,"Review this model in Services");
    await recover.waitFor();
    await recover.evaluate(node=>node.click());
    assert.equal(await h1(page,"Benchmark & Tune").count(),1);
    await recover.press("Enter");
    await h1(page,"Inference services").waitFor();
    const note=page.locator("#inference-model-handoff"),model=page.locator("#inference-launch-model");
    await note.filter({hasText:"Selected exact optimization model:"}).waitFor();
    assert.equal(await model.inputValue(),owned.handle);
    assert.deepEqual(await calls(page,"inference_model_lookup"),[["inference_model_lookup",{modelId:owned.handle}]]);
    await role(page,"Refresh inventory").press("Enter");
    await page.waitForFunction(()=>window.modelQa.calls.filter(([name])=>name==="inference_model_lookup").length===2);
    await note.filter({hasText:"Selected exact optimization model:"}).waitFor();
    assert.equal(await model.inputValue(),owned.handle);
    await optimizationNoExecution(page);
    await page.locator("#inference-service-settings > summary").press("Enter");
    await page.locator("#inference-tune-contextSize").fill("4096");
    await page.locator("#inference-tune-cpuThreads").fill("8");
    await page.locator("#inference-tune-gpuLayers").fill("0");
    const review=role(page,"Review service launch"),start=role(page,"Start local service"),
      returned=role(page,"Review stopped model in Benchmark & Tune");
    await page.waitForFunction(()=>!document.querySelector("#inference-launch-review").disabled);
    await review.press("Enter");await start.waitFor();await role(page,"Cancel").press("Enter");
    assert.equal(await page.locator("#inference-tune-contextSize").inputValue(),"4096");
    assert.equal(await page.locator("#inference-tune-cpuThreads").inputValue(),"8");
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    await review.press("Enter");await start.waitFor();
    await page.waitForFunction(()=>!document.querySelector("#inference-review-start").disabled);
    await start.press("Enter");
    await page.waitForFunction(()=>window.modelQa.serviceReceipt?.phase==="starting");
    assert.equal(await returned.count(),0);
    await page.evaluate(()=>window.modelQa.emitService("ready",1));
    await role(page,"Stop service").waitFor();
    assert.equal(await returned.count(),0);
    await role(page,"Stop service").press("Enter");
    await page.waitForFunction(()=>window.modelQa.calls.some(([name])=>name==="inference_service_stop"));
    await settle(page);
    assert.equal(await returned.count(),0,"Stop acknowledgement must not offer the return");
    await page.evaluate(()=>window.modelQa.emitService("stopped",3));
    await returned.waitFor();
    await control(page,"optimizationFixture","matching");
    await returned.press("Enter");
    await h1(page,"Benchmark & Tune").waitFor();
    await role(page,"Review CPU optimization comparison").waitFor();
    assert.equal(await page.locator("#tuning-target").inputValue(),"native-"+"e".repeat(64));
    assert.equal((await calls(page,"inference_tuning_inventory")).length,2);
    for(const name of ["inference_tuning_preview","inference_tuning_run","inference_tuning_profile_apply"])
      assert.deepEqual(await calls(page,name),[],"Explicit stopped-model return is only fresh inventory");
    assert.equal((await calls(page,"inference_service_start")).length,1);
    assert.equal((await calls(page,"inference_service_stop")).length,1);
    await fit(page,"exact-first-optimization-service-roundtrip-"+width);
  });
  for(const mismatch of ["missing","bytes","wrongRepo","revision","variant"])
    await test("exact-first-optimization-recheck-refuses-"+mismatch,
      {width:600,height:760,route:"models",library:[{...owned,integrity:"notChecked"}],optimizationFixture:"empty"},async({page})=>{
      await control(page,"optimizationRecovery",mismatch);
      await enterOptimization(page);
      await role(page,"Review this model in Services").press("Enter");
      await h1(page,"Inference services").waitFor();
      await page.locator("#inference-model-handoff").filter({hasText:"exact optimization model could not be rechecked"}).waitFor();
      assert.equal(await page.locator("#inference-launch-model").inputValue(),"");
      assert.equal(await role(page,"Review service launch").isDisabled(),true);
      await optimizationNoExecution(page);
  });
  await test("exact-first-optimization-refresh-rechecks-full-identity",
      {width:600,height:760,route:"models",library:[{...owned,integrity:"notChecked"}],optimizationFixture:"empty"},async({page})=>{
    await control(page,"optimizationRecovery","normal");
    await enterOptimization(page);await role(page,"Review this model in Services").press("Enter");
    const note=page.locator("#inference-model-handoff");
    await note.filter({hasText:"Selected exact optimization model:"}).waitFor();
    await control(page,"optimizationRecovery","wrongRepo");
    await role(page,"Refresh inventory").press("Enter");
    await note.filter({hasText:"exact optimization model could not be rechecked"}).waitFor();
    assert.equal(await page.locator("#inference-launch-model").inputValue(),"");
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    assert.equal((await calls(page,"inference_model_lookup")).length,2);
    await optimizationNoExecution(page);
  });
  await test("verified-model-optimization-preserves-memory-consent",
      {width:600,height:760,route:"models",library:[{...owned,integrity:"notChecked"}],optimizationFixture:"pressure"},async({page})=>{
    await enterOptimization(page);
    await role(page,"Review CPU optimization comparison").press("Enter");
    await page.getByRole("heading",{name:"Review isolated benchmark",exact:true}).waitFor();
    const start=role(page,"Start reviewed benchmark");
    assert.equal(await start.isDisabled(),true);
    await page.locator("#tuning-memory-ack").press("Space");
    assert.equal(await start.isEnabled(),true);
    await role(page,"Cancel review").press("Enter");
    await optimizationNoExecution(page);
  });
  for(const status of ["other","empty"])await test("verified-model-optimization-refuses-"+status,
      {width:600,height:760,route:"models",library:[{...owned,integrity:"notChecked"}],optimizationFixture:status},async({page})=>{
    await enterOptimization(page);
    await page.getByText("No other model was selected.",{exact:false}).waitFor();
    await page.waitForFunction(()=>window.modelQa.calls.some(([name])=>name==="inference_tuning_inventory"));
    await settle(page);
    assert.equal(await page.locator("#tuning-target").count(),0);
    assert.equal(await role(page,"Review CPU optimization comparison").count(),0);
    assert.equal(await role(page,"Review benchmark").count(),0);
    assert.deepEqual(await calls(page,"inference_tuning_preview"),[]);
    await role(page,"Return to Model Library","link").waitFor();
    if(status==="other"){
      await role(page,"Choose another eligible setup").press("Enter");
      await role(page,"Review benchmark").waitFor();
      assert.equal(await page.locator("#tuning-target").inputValue(),"native-"+"e".repeat(64));
      assert.equal(await role(page,"Review CPU optimization comparison").count(),0);
    }
    await optimizationNoExecution(page);await fit(page,"optimization-refused-"+status);
  });
  await test("verified-model-optimization-departed-inventory",
      {width:600,height:760,route:"models",library:[{...owned,integrity:"notChecked"}],optimizationFixture:"matching"},async({page})=>{
    await control(page,"optimizationHold",true);
    await enterOptimization(page);
    await page.waitForFunction(()=>typeof window.modelQa.releaseOptimization==="function");
    await role(page,"Preferences","link").press("Enter");
    await h1(page,"Preferences").waitFor();
    await page.evaluate(()=>window.modelQa.releaseOptimization());
    await settle(page);
    assert.equal(await h1(page,"Preferences").count(),1);
    assert.deepEqual(await calls(page,"inference_tuning_preview"),[]);
    await optimizationNoExecution(page);
  });

  if(paging) {
    const oldModel={...many.at(-1),handle:"gguf-"+"d".repeat(64),variant:{...variant,id:"variant-"+"d".repeat(64)}};
    const startTransferFromMarket=async page=>{
      await search(page,"sample");
      await modelResult(page,repo).press("Enter");
      await role(page,"Review download").press("Enter");
      const dialog=page.getByRole("dialog");
      await dialog.getByRole("checkbox").press("Space");
      await role(dialog,"Download approved files").press("Enter");
      await page.waitForFunction(()=>window.modelQa.calls.some(([id])=>id==="model_download"));
      await role(page,"Open model library","link").press("Enter");
      await h1(page,"Model library").waitFor();
    };
    const oldRow=page=>page.locator('[data-model-owned="'+oldModel.handle+'"]');
    const pinnedRecordSummary=row=>row.locator("summary").filter({hasText:/^Show pinned file record$/});
    const pinnedFilesSummary=row=>row.locator("summary").filter({hasText:/^Pinned file details \(\d+\)$/});
    const focused=locator=>locator.evaluate(node=>node===document.activeElement);
    const cursor=locator=>locator.evaluate(node=>getComputedStyle(node).cursor);
    const filesOpen=async row=>{
      // Planning is a separate disclosure and is unavailable on these never-verified rows.
      assert.equal(await row.locator("[data-model-local-planning]").evaluate(node=>node.hidden&&!node.open),true);
      return Promise.all([pinnedRecordSummary(row),pinnedFilesSummary(row)].map(summary=>
        summary.evaluate(node=>node.parentElement.open)));
    };
    const finishAndHold=async(page,rows)=>{
      await page.evaluate(rows=>{window.modelQa.holdLibrary=true;window.modelQa.finish(rows);},rows);
      await page.waitForFunction(()=>typeof window.modelQa.releaseLibrary==="function");
      await page.locator("#model-store-status").filter({hasText:/Refreshing the first page after download/}).waitFor();
    };
    const release=async(page,fails=false)=>page.evaluate(fails=>{
      window.modelQa.failLibrary=fails;window.modelQa.releaseLibrary();
    },fails);
    const firstPage=["model_list_owned",{request:{cursor:null}}];

    for(const outcome of ["choose","invalidate"]) {
      const competing=many.slice(0,24);
      await test("recent-download-"+outcome+"-without-paging",{width:600,height:480,route:"marketplace",
        library:competing},async ({page})=>{
        await control(page,"recentDownloadFixture",true);
        await startTransferFromMarket(page);
        await page.locator("#model-store-status").filter({hasText:"Page 1 · 24 models shown"}).waitFor();
        assert.equal(await role(page,"Next page").count(),0);
        await page.evaluate(rows=>window.modelQa.finish(rows),[...competing,owned]);
        await role(page,"Next page").waitFor();
        const receipt=page.locator('[data-model-owned="'+owned.handle+'"]');
        assert.equal(await receipt.count(),0,"The just-saved exact file sorts beyond the first page.");
        const libraryTabs=page.getByRole("group",{name:"Library views",exact:true});
        const installed=role(libraryTabs,"Installed"),downloads=role(libraryTabs,"Downloads");
        await downloads.press("Enter");
        await heading(receipt,repo).waitFor();
        const choose=role(receipt,"Choose for Services");
        const proof=receipt.getByRole("status");
        await proof.getByText("Files verified this session.",{exact:true}).waitFor();
        await pinnedRecordSummary(receipt).press("Enter");
        await receipt.getByText(revision,{exact:true}).waitFor();
        assert.equal(await choose.getAttribute("data-model-id"),owned.handle);
        assert.deepEqual(await calls(page,"model_list_owned"),[firstPage,firstPage]);
        assert.deepEqual(await calls(page,"model_verify"),[],"Displaying the genuine download receipt needs no second hash.");
        assert.deepEqual(await calls(page,"inference_model_lookup"),[]);
        if (outcome==="invalidate") {
          // Only a newly admitted covering page can contradict the saved
          // receipt. The first page with a later cursor did not do that.
          await control(page,"rows",competing);
          await installed.press("Enter");
          await role(page,"Next page").waitFor();
          await role(page,"Refresh library").press("Enter");
          await role(page,"Next page").waitFor({state:"hidden"});
          await downloads.press("Enter");
          await proof.getByText(/no longer confirms this exact saved record/).waitFor();
          await choose.waitFor({state:"hidden"});
          const verify=role(receipt,"Verify files");
          assert.equal(await verify.getAttribute("aria-disabled"),"false");
          assert.deepEqual(await calls(page,"model_list_owned"),[firstPage,firstPage,firstPage]);
          await control(page,"rows",[...competing,owned]);
          await verify.press("Enter");
          await proof.getByText("Files verified this session.",{exact:true}).waitFor();
          assert.equal(await focused(verify),true);
          await choose.waitFor();
          assert.deepEqual(await calls(page,"model_verify"),[["model_verify",{handle:owned.handle}]]);
          assert.deepEqual(await calls(page,"inference_model_lookup"),[]);
        } else {
          await fit(page,"recent-download-exact-card");
          await choose.evaluate(node=>node.click());
          assert.deepEqual(await calls(page,"inference_model_lookup"),[],"Synthetic clicks do not make a selection.");
          await choose.press("Enter");
          await h1(page,"Inference services").waitFor();
          await page.getByText(/Rusty Llama is not installed on this target. Your model choice is kept/).waitFor();
          assert.deepEqual(await calls(page,"inference_model_lookup"),[["inference_model_lookup",{modelId:owned.handle}]]);
          assert.ok((await calls(page,"model_list_owned")).every(([,args])=>args.request.cursor===null),
            "The exact continuation must not walk the library pages.");
          assert.deepEqual(await calls(page,"model_verify"),[]);
        }
        assert.deepEqual(await calls(page,"inference_service_start"),[]);
        assert.deepEqual(await calls(page,"inference_service_review"),[]);
        assert.equal((await calls(page,"model_download")).length,1);
      });
    }

    await test("download-refresh-retains-focused-pinned-files-and-retries",{width:600,height:480,route:"marketplace",
      library:[...many.slice(0,24),oldModel]},async ({page})=>{
      await startTransferFromMarket(page);
      await role(page,"Next page").press("Enter");
      const row=oldRow(page),verification=role(row,"Verify files");
      await pinnedRecordSummary(row).press("Enter");
      await pinnedFilesSummary(row).press("Enter");
      const pageTwo=page.locator("#model-store-status").filter({hasText:/Page 2/});
      assert.equal(await focused(pinnedFilesSummary(row)),true);
      assert.deepEqual(await filesOpen(row),[true,true]);
      await finishAndHold(page,[owned,oldModel]);
      await pageTwo.waitFor();
      assert.equal(await focused(pinnedFilesSummary(row)),true);
      assert.deepEqual(await filesOpen(row),[true,true]);
      assert.equal(await role(page,"Previous page").getAttribute("aria-disabled"),"true");
      assert.equal(await verification.getAttribute("aria-disabled"),"true");
      assert.equal(await cursor(verification),"wait");
      await release(page,true);
      await pageTwo.filter({hasText:/first page could not be refreshed/}).waitFor();
      assert.equal(await verification.getAttribute("aria-disabled"),"false");
      assert.notEqual(await cursor(verification),"wait");
      assert.equal(await focused(pinnedFilesSummary(row)),true);
      assert.deepEqual(await filesOpen(row),[true,true]);
      await control(page,"holdLibrary",true);
      await role(page,"Refresh library").press("Enter");
      await page.waitForFunction(()=>typeof window.modelQa.releaseLibrary==="function");
      await page.keyboard.press("Shift+Tab");
      assert.equal(await focused(verification),true);
      await page.keyboard.press("Shift+Tab");
      assert.equal(await focused(pinnedFilesSummary(row)),true);
      await release(page);
      await page.locator("#model-store-status").filter({hasText:/Page 1 · 2 models shown/}).waitFor();
      assert.deepEqual(await page.locator("[data-model-owned]").evaluateAll(rows=>rows.map(row=>row.dataset.modelOwned)),
        [owned.handle,oldModel.handle]);
      assert.equal(await focused(pinnedFilesSummary(row)),true);
      assert.deepEqual(await filesOpen(row),[true,true]);
      assert.deepEqual(await calls(page,"model_list_owned"),[firstPage,
        ["model_list_owned",{request:{cursor:many[23].handle}}],firstPage,firstPage]);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
    });

    await test("download-refresh-does-not-transfer-focus-to-a-replaced-pinned-file",{width:600,height:480,route:"marketplace",
      forcedColors:"active",library:[oldModel]},async ({page})=>{
      await startTransferFromMarket(page);
      const row=oldRow(page);
      await pinnedRecordSummary(row).press("Enter");
      assert.equal(await focused(pinnedRecordSummary(row)),true);
      const replacement={...oldModel,variant:{...oldModel.variant,
        files:[{...oldModel.variant.files[0],sha256:"1".repeat(64)}]}};
      await finishAndHold(page,[owned,replacement]);
      assert.equal(await page.evaluate(()=>matchMedia("(forced-colors: active)").matches),true);
      assert.equal(await cursor(role(row,"Verify files")),"wait");
      await release(page);
      await page.locator("#model-store-status").filter({hasText:/Page 1 · 2 models shown/}).waitFor();
      assert.equal(await focused(heading(page,"Installed models")),true);
      assert.deepEqual(await filesOpen(row),[false,false]);
      assert.deepEqual(await calls(page,"model_list_owned"),[firstPage,firstPage]);
    });
  }

  await test("blocked-flatpak",{width:600,height:480,sandbox:"flatpak",route:"marketplace"},async ({page})=>{
    await page.getByText(/This Flatpak is offline by design/).waitFor();
    await search(page,"sample");
    await page.getByText(/This offline Flatpak does not connect to Hugging Face/).waitFor();
    assert.deepEqual(await calls(page,"model_download"),[]);
    await evidence(page,"blocked-flatpak");
  });

  await test("lazy-style-recovery",{width:600,height:480,blockedAsset:true},async ({page,requests})=>{
    await keyboardChooser(page,"marketplace");await page.keyboard.press("Enter");
    await page.getByText(/model tools could not open/i).waitFor();
    const retry=role(page,"Try again");
    await retry.press("Enter");
    await rendered(page).waitFor();
    assert.equal(requests.filter(req=>req==="/model-catalog.css").length,2);
    assert.equal(await page.locator('head link[href$="model-catalog.css"]').count(),1);
    const focused=await page.evaluate(()=>({tag:document.activeElement.tagName,id:document.activeElement.id,title:document.activeElement.getAttribute("aria-label")}));
    issue(focused.id==="view"||focused.id==="page-title","lazy-retry-focus-lost",focused);
    assert.deepEqual((await calls(page)).filter(([id])=>id.startsWith("model_")),[]);
    await evidence(page,"lazy-style-recovery");
  });

  await test("owned-recovery",{width:600,height:480,route:"models",failLibrary:true},async ({page})=>{
    const retry=role(page,"Retry local library");
    await retry.waitFor();
    await control(page,"rows",[owned]);await control(page,"failLibrary",false);
    await retry.press("Enter");
    await heading(page,repo).waitFor();
    assert.equal((await calls(page,"model_list_owned")).length,2);
    const focused=await page.evaluate(()=>({tag:document.activeElement.tagName,id:document.activeElement.id,text:document.activeElement.textContent?.slice(0,80)}));
    issue(focused.tag!=="BODY","owned-retry-focus-lost",focused);
  });

  if(paging) for(const width of [790,791,850,1050,1051])await test("workbench-wheel-"+width,{width,height:620,route:"models",library:many},async state=>{
    const {page}=state;
    await heading(page,"unsloth/Audit-Model-1").waitFor();
    await settle(page);
    const position=()=>page.evaluate(()=>({root:window.scrollY,pane:document.querySelector(".workbench-scroll").scrollTop}));
    const before=await position();
    const marker=await page.locator("#model-library-results").evaluate(element=>{
      const r=element.getBoundingClientRect();return {x:Math.round(r.left+Math.min(r.width/2,120)),y:Math.round(Math.min(innerHeight-15,r.top+60))};
    });
    await page.mouse.move(marker.x,marker.y);
    await page.mouse.wheel(0,398);
    await page.waitForFunction(([root,pane])=>scrollY>root||document.querySelector(".workbench-scroll").scrollTop>pane,[before.root,before.pane]);
    const after=await position();
    assert.equal(width>=791?after.root:after.pane,0);
    assert.ok(width>=791?after.pane>before.pane:after.root>before.root,"Wheel must move the expected real scroll owner.");
    state.scroll={before,after};
  });
  if(paging) await test("owned-paging",{width:600,height:480,route:"models",library:many},async ({page})=>{
    const next=role(page,"Next page");
    await next.waitFor();
    assert.equal(await page.locator("[data-model-owned]").count(),24);
    await next.press("Enter");
    await heading(page,"unsloth/Audit-Model-25").waitFor();
    assert.equal(await page.locator("[data-model-owned]").count(),1);
    const focused=await heading(page,"Installed models").evaluate(node=>node===document.activeElement);
    issue(focused,"paging-focus-lost","The new page heading did not receive focus.");
    assert.deepEqual((await calls(page,"model_list_owned")).at(-1),["model_list_owned",{request:{cursor:many[23].handle}}]);
    const priorReads=(await calls(page,"model_list_owned")).length;
    await role(page,"Refresh library").press("Enter");
    await page.waitForFunction(n=>window.modelQa.calls.filter(x=>x[0]==="model_list_owned").length>n,priorReads);
    assert.deepEqual((await calls(page,"model_list_owned")).at(-1),["model_list_owned",{request:{cursor:many[23].handle}}]);
    await control(page,"wrongPage",true);
    await role(page,"Previous page").press("Enter");
    await role(page,"Retry local library").waitFor();
    assert.equal(await page.locator("[data-model-owned]").count(),0);
    await control(page,"wrongPage",false);
    await role(page,"Retry local library").press("Enter");
    await heading(page,"unsloth/Audit-Model-1").waitFor();
    assert.deepEqual((await calls(page,"model_list_owned")).at(-1),["model_list_owned",{request:{cursor:null}}]);
    await evidence(page,"owned-paging");
  });
  if(paging) await test("owned-paging-read-error-recovery",{width:600,height:480,route:"models",library:many},async ({page})=>{
    const retry=role(page,"Retry local library");
    const recover=role(page,"Return to last loaded page");
    const previous=role(page,"Try previous library page");
    const bad=many[23].handle;
    const cursors=async()=> (await calls(page,"model_list_owned")).map(([,args])=>args.request.cursor);
    const ready=heading(page,"Installed models");
    const cards=page.locator("[data-model-owned]");
    async function holdRecovery(button){
      await control(page,"holdLibrary",true);
      await button.press("Enter");
      await page.waitForFunction(()=>Boolean(window.modelQa.releaseLibrary));
      assert.equal(await cards.count(),0,"No unrefreshed model rows or actions are shown.");
      await page.evaluate(()=>window.modelQa.releaseLibrary());
      await heading(page,"unsloth/Audit-Model-1").waitFor();
      assert.equal(await ready.evaluate(node=>node===document.activeElement),true);
      assert.equal(await cards.count(),24);
    }

    await role(page,"Next page").waitFor();
    await control(page,"failedLibraryCursor",bad);
    await role(page,"Next page").press("Enter");
    await recover.waitFor();
    assert.equal(await cards.count(),0);
    assert.deepEqual(await cursors(),[null,bad]);
    await retry.press("Enter");
    await recover.waitFor();
    assert.deepEqual(await cursors(),[null,bad,bad],"Retry still requests only the failed page.");

    await page.getByRole("link",{name:"Workspace",exact:true}).press("Enter");
    await h1(page,"Control room").waitFor();
    await keyboardChooser(page,"models");
    await page.keyboard.press("Enter");
    await recover.waitFor();
    assert.deepEqual(await cursors(),[null,bad,bad],"Reopening does not silently read or replace the rejected page.");
    await holdRecovery(recover);
    assert.deepEqual(await cursors(),[null,bad,bad,null]);

    await control(page,"failedLibraryCursor",false);
    await role(page,"Next page").press("Enter");
    await heading(page,"unsloth/Audit-Model-25").waitFor();
    await control(page,"failedLibraryCursor",bad);
    await role(page,"Refresh library").press("Enter");
    await previous.waitFor();
    assert.equal(await recover.count(),0,"Don't offer the same failed cursor as the recovery route.");
    await holdRecovery(previous);
    assert.deepEqual(await cursors(),[null,bad,bad,null,bad,bad,null]);
    assert.deepEqual((await calls(page)).filter(([key])=>/^(model_(download|verify|cancel_verify)|inference_)/.test(key)),[]);
  });
  else receipts.pagingNote="Current integrated source exposes only a native owned-array DTO; cursor UI qualification requires the integrated paging slice.";

  if(paging) for(const [reply,width,height] of [["success",600,480],["failure",1440,900]]){
    await test("owned-paging-disregards-departed-installed-"+reply,{width,height,route:"models",library:many},async ({page})=>{
      const installed=role(page,"Installed"),downloads=role(page,"Downloads"),next=role(page,"Next page");
      const title=heading(page,"Installed models");
      const cards=page.locator("[data-model-owned]");
      const retained=page.locator('[data-model-owned="'+many[1].handle+'"]');
      const second=page.locator('[data-model-owned="'+many[24].handle+'"]');
      const choose=role(retained,"Choose for Services"),verify=role(retained,"Verify files");
      const status=page.locator("#model-store-status");
      const listCalls=()=>calls(page,"model_list_owned");
      const focused=locator=>locator.evaluate(node=>document.activeElement===node);
      const firstRead=["model_list_owned",{request:{cursor:null}}];
      const nextRead=["model_list_owned",{request:{cursor:many[23].handle}}];

      await title.waitFor();
      await next.waitFor();
      assert.equal(await cards.count(),24);
      await verify.press("Enter");
      await retained.getByText("Files verified this session.",{exact:true}).waitFor();
      await choose.waitFor();

      // Hold only the exact next-page reply. User navigation below still
      // goes through Chromium's trusted keyboard and the same Browser CSP.
      await control(page,"holdLibrary",true);
      await next.press("Enter");
      await page.waitForFunction(()=>typeof window.modelQa.releaseLibrary==="function");
      assert.deepEqual(await listCalls(),[firstRead,nextRead]);
      assert.equal(await second.count(),0);
      await downloads.press("Enter");
      await heading(page,"Downloads this session").waitFor();
      await page.getByText(/^No transfers in this session\./).waitFor();
      assert.equal(await downloads.getAttribute("aria-pressed"),"true");
      assert.equal(await focused(downloads),true);
      await installed.press("Enter");
      await title.waitFor();
      assert.equal(await installed.getAttribute("aria-pressed"),"true");
      assert.equal(await focused(installed),true);
      assert.equal(await page.evaluate(()=>location.hash),"#models");
      assert.deepEqual(await listCalls(),[firstRead,nextRead],"Returning to Installed does not replace the physical pending read.");

      await page.evaluate(failed=>{
        window.modelQa.failLibrary=failed;
        window.modelQa.releaseLibrary();
      },reply==="failure");
      const current=status.filter({hasText:/An earlier read is no longer current\. Use Refresh library to check again\./});
      await current.waitFor();
      assert.match(await current.textContent(),/^Page 1 · 24 models shown · /);
      assert.equal(await cards.count(),24);
      assert.equal(await second.count(),0);
      await retained.getByText("Files verified this session.",{exact:true}).waitFor();
      assert.equal(await choose.isVisible(),true);
      assert.equal(await role(page,"Retry local library").count(),0);
      assert.equal(await role(page,"Return to last loaded page").count(),0);
      assert.equal(await focused(installed),true);
      assert.deepEqual(await listCalls(),[firstRead,nextRead],"Neither a late success nor a late failure silently changes or rereads the page.");

      // Only a new explicit Next may use that cursor on this Installed visit.
      await control(page,"failLibrary",false);
      await next.press("Enter");
      await second.waitFor();
      assert.equal(await cards.count(),1);
      assert.match(await status.textContent(),/^Page 2 · 1 models shown · /);
      assert.equal(await focused(title),true);
      assert.deepEqual((await calls(page)).filter(([name])=>/^(model_|inference_)/.test(name)),[
        firstRead,["model_verify",{handle:many[1].handle}],nextRead,nextRead
      ]);
    });
  }
  }
}finally{
  await writeFile(join(output,engine+"-models-entrypoint.json"),JSON.stringify(receipts,null,2));
  await browser.close();
}
console.log(engine,"production entry point:",receipts.cases.length,"cases;",receipts.issues.length,"findings");
for(const finding of receipts.issues)console.log(JSON.stringify(finding));
if(receipts.issues.length)process.exitCode=1;
