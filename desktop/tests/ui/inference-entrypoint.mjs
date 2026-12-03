// Production entry point with only a typed IPC fixture. No external network,
// native process, GPU, or model bytes. Snapshot pass is optional and separate.
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {mkdir,readdir,readFile,writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {join,resolve} from "node:path";
import {fileURLToPath} from "node:url";

const root=fileURLToPath(new URL("../../../",import.meta.url));
const ui=join(root,"desktop/ui"), out=resolve(process.env.QA_OUTPUT??"inference-entrypoint-evidence");
const engine=process.env.PLAYWRIGHT_ENGINE||"chromium";
const browser=await createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright")[engine].launch(
  engine==="chromium"?{executablePath:process.env.CHROMIUM_BIN||undefined,args:["--disable-dev-shm-usage"]}:{});
const cfg=JSON.parse(await readFile(join(root,"desktop/src-tauri/tauri.conf.json")));
const manifest=JSON.parse(await readFile(join(root,"rusty-stack/src/core/fixtures/baseline_manifest.json")));
const csp=cfg.app.security.csp;
assert.match(csp,/script-src 'self'; style-src 'self'/);
assert.doesNotMatch(csp,/unsafe-inline|unsafe-eval/);
await mkdir(out,{recursive:true});
const origin="http://inference-entrypoint.test", assets=new Map(), hashes={};
for(const name of (await readdir(ui)).sort()){
  if(!/\.(html|mjs|css|svg)$/.test(name))continue;
  const body=await readFile(join(ui,name));
  const mime=name.endsWith(".html")?"text/html":name.endsWith(".css")?"text/css":name.endsWith(".mjs")?"text/javascript":"image/svg+xml";
  hashes[name]=createHash("sha256").update(body).digest("hex");
  assets.set(name==="index.html"?"/":"/"+name,{body,contentType:mime});
}
const catalog=manifest.components.map(row=>({id:row.id,version:row.version,category:row.category,validationTier:row.validation_tier,
  dependencies:row.dependencies??[],exclusiveGroup:row.exclusive_group??"",minRocmVersion:row.min_rocm_version??""}));
const result={engine,version:browser.version(),csp,hashes,cases:[],issues:[]};
const targets=["models","marketplace","services","playground","tuning"];
const role=(scope,name,type="button")=>scope.getByRole(type,{name,exact:true});
const head=(page,name)=>page.getByRole("heading",{name,exact:true,level:1});
const text=(page,label)=>page.getByText(label,{exact:true});
const calls=(page,id)=>page.evaluate(id=>window.inferenceQa.calls.filter(([key])=>!id||key===id),id);
const fire=(page,method,...args)=>page.evaluate(([method,args])=>window.inferenceQa[method](...args),[method,args]);
const settle=page=>page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
const next=process.env.SNAPSHOTS==="1";
result.geometry={};
async function snap(page,label){if(next)await page.screenshot({path:join(out,engine+"-"+label+".png"),caret:"initial"});}
const expectCalls=(page,name,n)=>page.waitForFunction(([name,n])=>window.inferenceQa.calls.filter(v=>v[0]===name).length===n,[name,n]);
const slot=page=>page.locator("#inference-nav > summary");
const selectedID="gguf-"+(25).toString(16).padStart(64,"0");
const verifiedName="unsloth/Inference-Fixture-25";
const serviceID="a".repeat(32);
const detached="Finish any install or update you already opened in a terminal before starting. Desktop cannot see when an external terminal finishes.";
// These receipts and replies are illustrative inputs only: no model files,
// hardware or runtime operated. Keep the literal-HTML regression independent.
const example=Object.freeze({
  handle:"gguf-c481b627e926eda101f1ed9cf7aecf156cb216043a1435710e199c4cb76652a7",
  repo:"workshop-example/Local-4B-Instruct-GGUF",
  revision:"d21e9b538cb6a4a84b267318da88492f916751c5",
  weights:3.25*1024**3,
  prompt:"I’m running a small language model locally. What do the CPU, GPU and RAM each do?",
  reply:[
    "• CPU: prepares your prompt and coordinates the work. It can also run model layers that aren’t on the GPU.\n",
    "• GPU: speeds up the math for layers you offload to it, using its own video memory.\n",
    "• RAM: holds the model data that stays on the CPU and the program’s working data. Longer conversations need more working memory."
  ]
});

async function open({width=600,height=480,dpr=1,forced="none",colorScheme="dark",route="overview",system="linux",ready=false,staleLookup=false,tuneReady=false,workedExample=false,textSize=100}={}) {
  const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:dpr,forcedColors:forced,colorScheme,reducedMotion:"reduce"});
  const observed={page,requests:[],external:[],errors:[],route,system,width,height,dpr,forced,colorScheme,workedExample,textSize};
  page.on("pageerror",error=>observed.errors.push(error.message));
  page.setDefaultTimeout(7000);
  await page.route("**/*",request=>{
    const url=new URL(request.request().url());
    const item=url.origin===origin?assets.get(url.pathname):null;
    if(!item){observed.external.push(url.origin+url.pathname);return request.abort();}
    observed.requests.push(url.pathname);
    // Text enlargement stress keeps the ordinary CSS/resource/CSP path.
    const body=url.pathname==="/app.css"&&textSize!==100?Buffer.concat([item.body,Buffer.from(
      "\n:root{font-size:"+textSize+"%}")]):item.body;
    return request.fulfill({...item,body,headers:{"Content-Security-Policy":csp}});
  });
  await page.addInitScript(({catalog,system,serviceID,ready,staleLookup,tuneReady,example})=>{
    const api=window.inferenceQa={calls:[],csp:[],stream:null,start:null,run:null,watch:null,reviewOrdinal:0};
    window.addEventListener("securitypolicyviolation",event=>api.csp.push([event.effectiveDirective,event.blockedURI]));
    const windows=system==="windows"||system==="wsl2", flatpak=system==="flatpak";
    if(system==="wsl2")localStorage.setItem("rusty-stack.windows-target.v1","wsl2");
    const scope=system==="wsl2"?{kind:"wsl2",distribution:"Fixture WSL distro"}:flatpak?{kind:"flatpakHost"}:{kind:"linux"};
    const models=Array.from({length:25},(_,index)=>{
      const digest=(index+1).toString(16).padStart(64,"0");
      return {handle:"gguf-"+digest,repo:"unsloth/Inference-Fixture-"+(index+1),revision:"4".repeat(40),license:"apache-2.0",
        variant:{id:"variant-"+digest,label:"Q4_K_M",format:"gguf",quantization:"Q4_K_M",bytes:4096,
          files:[{name:"synthetic.gguf",bytes:4096,sha256:"5".repeat(64)}],downloadable:true},integrity:"notChecked"};
    });
    if(example) {
      const row=models.at(-1);
      Object.assign(row,{handle:example.handle,repo:example.repo,revision:example.revision});
      row.variant={...row.variant,bytes:example.weights,files:[
        {name:"local-4b-instruct-Q4_K_M.gguf",bytes:example.weights,sha256:example.handle.slice(5)}]};
    }
    const activeModel=models.at(-1);
    const artifact={backend:"rustyLlama",state:"available",detail:"Exact owner runtime verified.",
      provenance:{version:example?"Owner fork · example receipt":"Pinned owner fixture",revision:"8".repeat(40),verification:"pinnedArtifact"},
      options:[{key:"contextSize",label:"Context size",min:1,max:1048576,defaultValue:null},
        ...(example?[{key:"cpuThreads",label:"CPU threads",min:1,max:64,defaultValue:null}]:[])]};
    const other={backend:"vllm",state:"unverified",detail:"No qualified managed vLLM runtime or model bundle.",provenance:null,options:[]};
    const service=(phase,revision,modelId=activeModel.handle,logs=[])=>({id:serviceID,phase,revision,modelId,
      detail:"",backend:"rustyLlama",purpose:"interactive",promptFormat:{format:"chatMl",provenance:"matchedModelMetadata"},logs,logsTruncated:false});
    let current=ready?service("ready",2):null,plan=null,baseline=tuneReady,chatOrdinal=0,chatId=null,tuningTarget;
    api.service=(phase,revision,logs=[])=>{
      current=service(phase,revision,current?.modelId,logs);api.watch.onmessage(current);
    };
    api.stale=()=>api.watch.onmessage(service("starting",1));
    api.resolveLaunch=()=>{
      const requested=api.start.request.modelId;
      current=service("ready",3,requested);api.watch.onmessage(current);
      api.start.resolve(service("starting",1,requested));api.start=null;
    };
    api.chat=(kind,text,reason)=>{
      api.stream.events.onmessage({requestId:chatId,kind,text,detail:kind==="failed"?"Fixture transport stopped.":undefined,finishReason:reason});
      if(kind==="done"||kind==="failed"||kind==="cancelled"){api.stream.resolve(null);api.stream=null;}
    };
    api.failTune=()=>{api.run.reject(Error("Fixture worker stopped; review the model and retry."));api.run=null;};
    api.measure=()=>{
      api.run.progress.onmessage({runId:plan.id,stage:"measuring",caseIndex:0,caseCount:1,recordedSamples:3,samplesPerCase:3});
      const timings=[
        {elapsed:[1476,1500,1524],first:[128,139,145],rss:4820},
        {elapsed:[1395,1416,1436],first:[119,128,135],rss:4652},
        {elapsed:[1484,1515,1540],first:[127,142,150],rss:4834}
      ];
      function metric(values) {
        const sorted=[...values].sort((a,b)=>a-b);
        return {min:sorted[0],median:sorted[1],max:sorted.at(-1),count:sorted.length};
      }
      const cases=plan.cases.map((entry,index)=>{
        const samples=Array.from({length:plan.workload.repeats},()=>({
          promptTokens:plan.workload.promptTokens,generatedTokens:plan.workload.generateTokens
        }));
        if(!example)return {...entry,status:"completed",comparable:true,samples,
          summary:{elapsedMs:metric([15,16,17])}};
        const timing=timings[index];
        return {...entry,status:"completed",comparable:true,samples,workerPeakRssBytes:timing.rss*1048576,
          summary:{elapsedMs:metric(timing.elapsed),firstTokenMs:metric(timing.first),
            requestTokensPerSecond:metric(timing.elapsed.map(ms=>1000*plan.workload.generateTokens/ms))}};
      });
      api.run.resolve({id:plan.id,target:plan.target,workload:plan.workload,cancelled:false,cases});
      api.run=null;
    };
    const summary=(name,args)=>name==="inference_service_watch"?{channel:typeof args.events?.onmessage==="function"}:
      name==="inference_chat_stream"?{requestId:args.requestId}:name==="inference_tuning_run"?{planId:args.planId,confirmed:args.confirmed,memoryAcknowledged:args.memoryAcknowledged}:args??null;
    window.__TAURI__={core:{Channel:class{},async invoke(name,args){
      api.calls.push([name,summary(name,args)]);
      switch(name){
        case "startup":return {platform:windows?"windows":"linux",sandbox:flatpak?"flatpak":"native",version:"0.1.0",catalog,
          runtime:{available:null,detail:"Not checked yet"},capabilities:{},windowsNative:null,smokeRequired:true};
        case "probe_runtime":return {target:scope,runtime:{available:true,detail:"Fixture host detected."},capabilities:{cargo:true,terminal:true}};
        case "ui_ready":if(args.componentCount===catalog.length)return null;break;
        case "model_list_owned":{
          if(!Object.hasOwn(args?.request??{},"cursor"))break;
          const rows=args.request.cursor?models.filter(item=>item.handle>args.request.cursor):models;
          const items=rows.slice(0,24);
          return {items,nextCursor:rows.length>24?items.at(-1).handle:null};
        }
        case "model_verify":{
          const row=models.find(item=>item.handle===args.handle);
          if(row)return {...row,integrity:"verified"};
          break;
        }
        case "inference_model_lookup":{
          const row=models.find(item=>item.handle===args.modelId);
          if(staleLookup)throw Error("The selected owned entry is no longer present.");
          if(row)return row;
          break;
        }
        case "inference_service_inventory":return {nativeLocalSupported:true,backends:[artifact,other]};
        case "inference_service_status":return current;
        case "inference_service_watch":
          if(api.watch||typeof args.events?.onmessage!=="function")break;
          api.watch=args.events;return current;
        case "inference_service_review":
          if(!models.some(item=>item.handle===args.request.modelId))break;
          api.reviewId=(++api.reviewOrdinal).toString(16).padStart(32,"0");
          return {reviewId:api.reviewId,effectiveSettings:args.request.settings,memory:{
            modelFileBytes:3489660928,hostAvailableBytes:19864223744,cgroupHeadroomBytes:null,cgroupState:"noVisibleLimit",requiresAcknowledgement:false}};
        case "inference_service_start":
          if(!api.watch||args.consent?.confirmed!==true||args.consent.reviewId!==api.reviewId||args.consent.memoryAcknowledged!==false||
            Object.hasOwn(args,"events")||args.request.backend!=="rustyLlama"||
            !models.some(item=>item.handle===args.request.modelId))break;
          return new Promise(resolve=>{api.start={resolve,request:args.request};});
        case "inference_service_stop":
          if(args.id!==current?.id||current.phase!=="ready")break;
          const stopping=service("stopping",current.revision+1,current.modelId);
          current=stopping;api.watch.onmessage(stopping);return stopping;
        case "inference_chat_begin":
          if(args.request.serviceId!==current?.id||current.phase!=="ready"||Object.hasOwn(args.request,"url"))break;
          chatId="chat-"+String(++chatOrdinal).padStart(32,"0");return {requestId:chatId};
        case "inference_chat_stream":
          if(args.requestId!==chatId||api.stream||typeof args.events?.onmessage!=="function")break;
          return new Promise(resolve=>{api.stream={resolve,events:args.events};});
        case "inference_chat_cancel":return args.requestId===chatId;
        case "inference_tuning_inventory":
          if(current?.phase==="ready"||current?.phase==="stopping")return {targets:[],profiles:[],unavailable:"activeService"};
          if(current?.phase==="stopped")baseline=true;
          if(!baseline)return {targets:[],profiles:[],unavailable:"readyBaselineRequired"};
          tuningTarget??={id:"owned-inference-benchmark",backend:"llamaCpp",model:activeModel.repo,
            runtime:example?"Owner fork (sample)": "Pinned runtime fixture",
            device:example?"Example local workstation":"Observed fixture device",maxContextTokens:4096,modelFileBytes:128*1048576,
            fingerprint:{modelReceiptSha256:example?"3f41baf303e966c48d451568bd38c2653315f84687ab2674af7b7f642ce17410":"4".repeat(64),
              runtimeSha256:"5".repeat(64),hardwareSha256:"6".repeat(64),environmentSha256:"7".repeat(64)},
            baseline:{settings:example?[{parameter:"cpuThreads",value:8}]:[]},
            parameters:example?[{parameter:"cpuThreads",values:[4,6,8]}]:[]};
          return {targets:[tuningTarget],profiles:[],unavailable:null};
        case "inference_tuning_preview": {
          const {targetId,search,workload}=args.request;
          if(!tuningTarget||targetId!==tuningTarget.id)break;
          const cases=[{kind:"baseline",profile:tuningTarget.baseline}];
          if(search.kind!=="baseline") {
            if(!example||search.kind!=="sweep"||search.parameter!=="cpuThreads"||search.alternatives.length!==1||
              search.alternatives[0]!==4||workload.repeats!==3)break;
            cases.push({kind:"candidate",profile:{settings:[{parameter:"cpuThreads",value:4}]}},
              {kind:"baselineRepeat",profile:tuningTarget.baseline});
          }
          plan={id:"approved-fixture-plan",target:tuningTarget,workload,cases,
            memory:{modelFileBytes:tuningTarget.modelFileBytes,hostAvailableBytes:4*1024**3,cgroupHeadroomBytes:null,
              cgroupState:"noVisibleLimit",requiresAcknowledgement:false}};
          if(api.pauseNextPreview){
            api.pauseNextPreview=false;
            const reviewed=plan;
            return new Promise(resolve=>{api.finishRead=()=>{api.finishRead=null;resolve(reviewed);};});
          }
          return plan;
        }
        case "inference_tuning_profile_preview":
          if(!example||args.request.kind!=="useCandidate"||args.request.runId!==plan?.id||args.request.caseIndex!==1)break;
          return {id:"sample-profile-review",target:tuningTarget,before:tuningTarget.baseline,after:plan.cases[1].profile};
        case "inference_tuning_run":
          if(!plan||args.planId!==plan.id||args.confirmed!==true||args.memoryAcknowledged!==false||typeof args.progress?.onmessage!=="function")break;
          return new Promise((resolve,reject)=>{api.run={resolve,reject,progress:args.progress};});
      }
      throw Error("Missing or malformed fixture IPC: "+name);
    }}};
  },{catalog,system,serviceID,ready,staleLookup,tuneReady,example:workedExample?example:null});
  if(process.env.AXE_CORE)await page.addInitScript({path:process.env.AXE_CORE});
  await page.goto(origin+"/#"+route);
  try {await page.waitForFunction(()=>window.inferenceQa.calls.some(([key])=>key==="ui_ready"));}
  catch {throw Error("The actual desktop startup did not finish: "+JSON.stringify({system,route,errors:observed.errors,
    ipc:await page.evaluate(()=>window.inferenceQa?.calls),status:await page.locator("#announcement").textContent()}));}
  await settle(page);
  return observed;
}

async function choose(page,route){
  const picker=slot(page);
  await page.getByRole("link",{name:"Preferences",exact:true}).focus();
  await page.keyboard.press("Tab");
  assert.equal(await picker.evaluate(node=>document.activeElement===node),true);
  await page.keyboard.press("Space");
  assert.equal(await picker.evaluate(node=>node.parentElement.open),true);
  const links=page.locator(".inference-nav-panel [data-route]");
  assert.deepEqual(await links.evaluateAll(nodes=>nodes.map(node=>node.dataset.route)),targets);
  for(let index=0;index<=targets.indexOf(route);index++)await page.keyboard.press("Tab");
  assert.equal(await page.evaluate(()=>document.activeElement.dataset.route),route);
  await page.keyboard.press("Enter");
  await page.waitForFunction(route=>location.hash==="#"+route,route);
  assert.equal(await picker.evaluate(node=>node.parentElement.open),false);
}
async function layout(page,label){
  const sizes=await page.evaluate(()=>{
    const root=document.documentElement,pane=document.querySelector(".workbench-scroll");
    const composer=document.querySelector(".inference-chat-composer"),footer=document.querySelector(".desk-footer");
    const overlap=composer&&footer?Math.max(0,composer.getBoundingClientRect().bottom-footer.getBoundingClientRect().top):0;
    return [root.scrollWidth-root.clientWidth,pane.scrollWidth-pane.clientWidth,
      document.getAnimations().filter(animation=>animation.playState==="running").length,overlap];
  });
  if(sizes[0]>1||sizes[1]>1) {
    result.geometry[label]=await page.evaluate(()=>{
      const viewport=document.documentElement.clientWidth;
      return [...document.querySelectorAll("#view *")].map(node=>{
        const box=node.getBoundingClientRect(),style=getComputedStyle(node);
        return {node:node.id||node.tagName+"."+String(node.className),left:Math.round(box.left),
          right:Math.round(box.right),scrollWidth:node.scrollWidth,clientWidth:node.clientWidth,
          display:style.display,overflowX:style.overflowX};
      }).filter(row=>row.right>viewport+1||row.scrollWidth-row.clientWidth>1).slice(0,36);
    });
  }
  assert.ok(sizes[0]<=1&&sizes[1]<=1&&sizes[2]===0&&sizes[3]<=1,label+": "+JSON.stringify(sizes));
  if(process.env.AXE_CORE) {
    const violations=await page.evaluate(async()=>(await axe.run()).violations.map(row=>[row.id,row.nodes.map(node=>node.target)]));
    assert.deepEqual(violations,[],label);
  }
}
async function test(label,options,run){
  const state=await open(options),{page}=state;
  try{await run(state);}
  catch(error){result.issues.push({label,message:String(error)});await snap(page,label+"-failure");}
  const violating=await page.evaluate(()=>window.inferenceQa.csp);
  try{
    assert.deepEqual(state.external,[],label+" attempted non-bundled loads");
    assert.deepEqual(state.errors,[],label+" runtime errors");
    if(!next&&!process.env.AXE_CORE)assert.deepEqual(violating,[],label+" CSP");
    else assert.ok(violating.every(([rule,origin])=>rule.startsWith("style-src")&&origin==="inline"),label+" CSP");
  }catch(error){result.issues.push({label,message:String(error)});}
  const {page:ignored,...rest}=state;
  result.cases.push({label,...rest,violating,ipc:await calls(page)});
  await page.close();
}

const model=page=>role(page,"2. Model on this target","combobox");
async function selectExampleModel(page) {
  await role(page,"Next model page").press("Enter");
  const picker=model(page);
  await picker.locator("option").filter({hasText:example.repo}).waitFor({state:"attached"});
  await picker.press("End");
  assert.equal(await picker.inputValue(),example.handle,"The visible native selector remains operable.");
}
const prompt=page=>role(page,"Prompt","textbox");
const task=page=>role(page,"Send prompt");
async function reviewStartsAtHeading(dialog) {
  const heading=role(dialog,"Review service launch","heading");
  assert.equal(await heading.evaluate(node=>{
    const rect=node.getBoundingClientRect(),frame=node.closest("dialog").getBoundingClientRect();
    return node===document.activeElement&&rect.top>=frame.top&&rect.bottom<=frame.bottom;
  }),true,"The launch title receives visible, non-committing focus.");
}
try{
  for(const width of [1440,600]) {
    const label="worked-example-"+width;
    await test(label,{route:"services",width,height:width===1440?900:480,workedExample:true},async ({page})=>{
      await head(page,"Inference services").waitFor();
      await selectExampleModel(page);
      await text(page,"Advanced service settings").press("Enter");
      await role(page,"Context size","spinbutton").fill("4096");
      await role(page,"CPU threads","spinbutton").fill("8");
      const review=role(page,"Review service launch");
      await review.press("Enter");
      const dialog=role(page,"Review service launch","dialog");
      await text(dialog,"3.25 GiB").waitFor();
      await text(dialog,"18.50 GiB").waitFor();
      await text(dialog,example.repo).waitFor();
      await dialog.getByText(/File size is not RAM usage.*GPU memory were not measured/).waitFor();
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      await reviewStartsAtHeading(dialog);
      await page.keyboard.press("Enter");
      assert.deepEqual(await calls(page,"inference_service_start"),[],"Enter on the title cannot approve launch.");
      await layout(page,label+" service review");
      await snap(page,label+"-service-review");
      const identity=dialog.locator("#inference-launch-provenance");
      assert.equal(await identity.getAttribute("open"),null);
      await identity.locator("summary").press("Enter");
      await text(dialog,example.revision).waitFor();
      await text(dialog,example.handle).waitFor();
      await text(dialog,"All local bytes are checked again before launch").waitFor();
      await snap(page,label+"-service-identity");
      await identity.locator("summary").press("Enter");
      await role(dialog,"Start local service").press("Enter");
      await expectCalls(page,"inference_service_start",1);
      assert.deepEqual((await calls(page,"inference_service_start"))[0][1],{
        request:{backend:"rustyLlama",modelId:example.handle,settings:{contextSize:4096,cpuThreads:8},promptFormat:{kind:"modelMetadata"}},
        consent:{confirmed:true,reviewId:"1".padStart(32,"0"),memoryAcknowledged:false}
      });
      await fire(page,"resolveLaunch");
      await text(page,"Ready for requests").waitFor();
      await text(page,"ChatML · matched verified model metadata").waitFor();
      await snap(page,label+"-service-ready");
      await role(page,"Open Playground","link").press("Enter");
      await text(page,"Prompt format: ChatML · matched verified model metadata.").waitFor();
      await prompt(page).fill(example.prompt);
      await task(page).press("Enter");
      await expectCalls(page,"inference_chat_stream",1);
      assert.deepEqual((await calls(page,"inference_chat_begin"))[0][1].request.messages,[{role:"user",content:example.prompt}]);
      await fire(page,"chat","start");
      for(const chunk of example.reply)await fire(page,"chat","delta",chunk);
      await fire(page,"chat","done",null,"stop");
      await text(page,"Response finished.").waitFor();
      const transcript=page.locator("#inference-chat-transcript");
      const answer=transcript.locator('[data-role="assistant"] p').first();
      assert.equal(await answer.textContent(),example.reply.join(""));
      await answer.scrollIntoViewIfNeeded();
      await layout(page,label+" natural chat");
      await snap(page,label+"-playground");
      await choose(page,"services");
      await role(page,"Stop service").press("Enter");
      await text(page,"Stopping").waitFor();
      await fire(page,"service","stopped",6);
      await text(page,"Stopped").waitFor();
      await choose(page,"tuning");
      const type=role(page,"Test type","combobox");
      await type.press("End");
      await page.getByRole("checkbox",{name:"4",exact:true}).check();
      await role(page,"Review benchmark").press("Enter");
      const tune=page.locator("#tuning-review");
      await text(tune,"Baseline: CPU threads: 8").waitFor();
      await text(tune,"Candidate: CPU threads: 4").waitFor();
      await text(tune,"Baseline repeat: CPU threads: 8").waitFor();
      assert.equal(await tune.locator("h2").evaluate(node=>node===document.activeElement),true);
      assert.deepEqual(await calls(page,"inference_tuning_run"),[]);
      await snap(page,label+"-tuning-review");
      await page.keyboard.press("Tab");
      await page.keyboard.press("Tab");
      await page.keyboard.press("Enter");
      await expectCalls(page,"inference_tuning_run",1);
      await fire(page,"measure");
      const cases=page.locator(".tuning-case");
      await cases.nth(1).getByRole("heading",{name:"Candidate · Completed"}).waitFor();
      await cases.first().getByText("1,476 ms to 1,524 ms · 3 samples",{exact:true}).waitFor();
      await cases.nth(1).getByText("Worker peak RSS -168 MiB",{exact:true}).waitFor();
      const summary=role(page,"Benchmark case comparison","list");
      assert.equal(await summary.getByRole("listitem").count(),3);
      await text(summary,"4,652 MiB").waitFor();
      await summary.getByText(/^41\.99 tok\/s to 43\.36 tok\/s/).waitFor();
      await snap(page,label+"-tuning-tradeoffs");
      assert.equal(await text(summary,"Not measured").count(),3);
      assert.equal(await summary.evaluate(node=>Boolean(node.compareDocumentPosition(
        document.querySelector(".tuning-case"))&Node.DOCUMENT_POSITION_FOLLOWING)),true);

      await cases.nth(1).getByText(/4,652 MiB.*Worker RSS/).waitFor();
      await cases.nth(1).getByText("Not measured",{exact:true}).waitFor();
      const candidate=role(cases.nth(1),"Review this measured profile");
      await cases.nth(1).locator("h3").scrollIntoViewIfNeeded();
      await layout(page,label+" benchmark comparison");
      await snap(page,label+"-tuning-results");
      await candidate.press("Enter");
      await tune.getByRole("heading",{name:"Review measured profile"}).waitFor();
      await text(tune,"Before").waitFor();
      await text(tune,"After").waitFor();
      assert.equal(await tune.locator("h2").evaluate(node=>node===document.activeElement),true);
      assert.deepEqual(await calls(page,"inference_tuning_profile_apply"),[]);
      await snap(page,label+"-tuning-profile");
      await page.keyboard.press("Escape");
      assert.equal(await candidate.evaluate(node=>node===document.activeElement),true);
      assert.deepEqual(await calls(page,"inference_tuning_profile_apply"),[]);
    });
  }

  await test("worked-example-forced-review",{route:"services",width:300,height:480,dpr:2,forced:"active",workedExample:true},async ({page})=>{
    await head(page,"Inference services").waitFor();
    await selectExampleModel(page);
    const review=role(page,"Review service launch");
    await review.press("Enter");
    const dialog=role(page,"Review service launch","dialog");
    await text(dialog,"18.50 GiB").waitFor();
    await reviewStartsAtHeading(dialog);
    await page.keyboard.press("Enter");
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    await layout(page,"forced 300 DPR2 service review");
    await snap(page,"worked-example-forced-review");
    await page.keyboard.press("Tab");
    assert.equal(await dialog.locator("#inference-launch-provenance summary").evaluate(node=>node===document.activeElement),true);
    await page.keyboard.press("Tab");
    assert.equal(await role(dialog,"Cancel").evaluate(node=>node===document.activeElement),true);
    await page.keyboard.press("Escape");
    assert.equal(await review.evaluate(node=>node===document.activeElement),true);
    await review.press("Enter");
    await text(dialog,"18.50 GiB").waitFor();
    await reviewStartsAtHeading(dialog);
    assert.equal(await dialog.evaluate(node=>node.scrollTop),0);
    await page.keyboard.press("Escape");
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });

  await test("owned-paged-service-chat-tuning",{width:1440,height:900},async state=>{
    const {page,requests}=state;
    await head(page,"Control room").waitFor();
    state.coldBytes=requests.reduce((sum,path)=>sum+(/\.(mjs|css)$/.test(path)?assets.get(path).body.length:0),0);
    assert.equal(requests.some(path=>/^\/(inference-|model-catalog)/.test(path)),false);
    assert.deepEqual((await calls(page)).map(pair=>pair[0]).sort(),["probe_runtime","startup","ui_ready"]);
    await choose(page,"models");
    await role(page,"Next page").press("Enter");
    const card=page.locator("[data-model-owned]").filter({hasText:verifiedName});
    await role(card,"Verify files").press("Enter");
    await text(card,"Files verified this session.").waitFor();
    assert.deepEqual(await calls(page,"model_verify"),[["model_verify",{handle:selectedID}]]);
    assert.equal((await calls(page,"inference_service_watch")).length,0);
    await role(card,"Choose for Services").press("Enter");
    await head(page,"Inference services").waitFor();
    await page.getByText(/Selected from Model library: unsloth\/Inference-Fixture-25/).waitFor();
    assert.equal(await model(page).inputValue(),selectedID);
    assert.equal(await model(page).locator("option").count(),26,"24 paged receipts + one selected exact handle + placeholder.");
    assert.deepEqual(await calls(page,"inference_model_lookup"),[["inference_model_lookup",{modelId:selectedID}]]);
    assert.deepEqual(await calls(page,"model_list_owned"),[
      ["model_list_owned",{request:{cursor:null}}],["model_list_owned",{request:{cursor:"gguf-"+"18".padStart(64,"0")}}],
      ["model_list_owned",{request:{cursor:null}}]]);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    assert.equal(requests.includes("/inference-playground.css"),false);
    assert.equal(requests.includes("/inference-tuning.css"),false);
    await layout(page,"services 1440");await snap(page,"services-1440");
    await role(page,"Next model page").press("Enter");
    await text(page,"Page 2 · 1 listed model receipts").waitFor();
    assert.equal(await model(page).inputValue(),selectedID);
    await role(page,"Previous model page").press("Enter");
    await text(page,"Page 1 · 24 listed model receipts").waitFor();
    assert.equal(await model(page).inputValue(),selectedID);
    await text(page,"Advanced service settings").press("Enter");
    await role(page,"Context size","spinbutton").fill("4096");
    await role(page,"Review service launch").press("Enter");
    const dialog=role(page,"Review service launch","dialog");
    await text(dialog,detached).waitFor();
    await text(dialog,verifiedName).waitFor();
    await reviewStartsAtHeading(dialog);
    const identity=dialog.locator("#inference-launch-provenance");
    assert.equal(await identity.getAttribute("open"),null,"File digests do not obscure launch decisions");
    await identity.locator("summary").press("Enter");
    await text(dialog,selectedID).waitFor();
    await identity.locator("summary").press("Enter");
    assert.equal(await identity.locator("summary").evaluate(node=>node===document.activeElement),true);
    await page.keyboard.press("Escape");
    assert.equal(await role(page,"Review service launch").evaluate(node=>node===document.activeElement),true);
    await role(page,"Review service launch").press("Enter");
    await snap(page,"wide-service-review");
    await role(dialog,"Start local service").press("Enter");
    await expectCalls(page,"inference_service_start",1);
    assert.deepEqual(await calls(page,"inference_service_start"),[["inference_service_start",
      {request:{backend:"rustyLlama",modelId:selectedID,settings:{contextSize:4096},promptFormat:{kind:"modelMetadata"}},consent:{confirmed:true,reviewId:"2".padStart(32,"0"),memoryAcknowledged:false}}]]);
    await text(page,"Launch requested").waitFor();
    await fire(page,"resolveLaunch");await text(page,"Ready for requests").waitFor();
    await fire(page,"stale");assert.equal(await text(page,"Ready for requests").count(),1);
    await page.evaluate(()=>{
      window.inferenceQa.localMutations=0;
      new MutationObserver(records=>{window.inferenceQa.localMutations+=records.length;}).observe(document.querySelector(".inference-service-live"),
        {subtree:true,childList:true,attributes:true,characterData:true});
    });
    await fire(page,"service","ready",4,[{stream:"stdout",text:"Deferred log fixture <img>."}]);
    await settle(page);
    assert.equal(await page.evaluate(()=>window.inferenceQa.localMutations),0,"Closed log tails do not mutate even the local console.");
    await text(page,"Recent process logs").press("Enter");
    await text(page,"[stdout] Deferred log fixture <img>.").waitFor();
    assert.equal(await page.locator("#inference-service-log-tail img").count(),0);
    await role(page,"Open Playground","link").click();
    await head(page,"Playground").waitFor();
    await page.getByText(/Inference-Fixture-25.*Ready for prompts/).waitFor();
    assert.equal((await calls(page,"inference_service_watch")).length,1);
    await prompt(page).fill("Untrusted-looking <b>literal</b> text.");await task(page).press("Enter");
    await expectCalls(page,"inference_chat_stream",1);
    assert.deepEqual((await calls(page,"inference_chat_begin"))[0][1].request.messages,[{role:"user",content:"Untrusted-looking <b>literal</b> text."}]);
    await page.evaluate(()=>{
      const nav=document.querySelector(".chrome");
      window.inferenceQa.chromeMutations=0;
      new MutationObserver(records=>{window.inferenceQa.chromeMutations+=records.length;}).observe(nav,{subtree:true,childList:true,attributes:true,characterData:true});
    });
    await fire(page,"chat","start");await fire(page,"chat","delta","Local result <img>.");
    await fire(page,"service","ready",5,[{stream:"stdout",text:"Synthetic process log (not prompt output)."}]);
    await fire(page,"chat","failed");
    await text(page,"Fixture transport stopped.").waitFor();
    await snap(page,"wide-chat-recovery");
    await text(page,"Partial response. It will not be sent as conversation history.").waitFor();
    assert.equal(await page.locator("[aria-label='Conversation messages'] img,b").count(),0);
    assert.equal(await page.evaluate(()=>window.inferenceQa.chromeMutations),0,"Service logs and token frames must not repaint the shell.");
    await prompt(page).fill("Try again.");await task(page).press("Enter");await expectCalls(page,"inference_chat_stream",2);
    assert.deepEqual((await calls(page,"inference_chat_begin"))[1][1].request.messages,[{role:"user",content:"Try again."}]);
    await fire(page,"chat","start");await fire(page,"chat","delta","Second response.");await fire(page,"chat","done",null,"stop");
    await text(page,"Response finished.").waitFor();
    await layout(page,"playground desktop");await snap(page,"playground-1440");
    await choose(page,"tuning");
    await page.getByText(/app-owned inference service is active/).waitFor();
    assert.deepEqual(await calls(page,"inference_tuning_preview"),[]);
    await choose(page,"services");
    await role(page,"Stop service").press("Enter");
    await text(page,"Stopping").waitFor();
    await fire(page,"service","stopped",7);
    await text(page,"Stopped").waitFor();
    await choose(page,"tuning");
    await role(page,"Review benchmark").press("Enter");
    await text(page,detached).waitFor();
    await settle(page);
    const reviewTitle=page.locator("#tuning-review-title");
    const review=await reviewTitle.evaluate(node=>{
      const r=node.getBoundingClientRect(), viewport=document.querySelector(".workbench-scroll").getBoundingClientRect();
      return {top:Math.round(r.top),bottom:Math.round(r.bottom),viewportTop:Math.round(viewport.top),
        viewportBottom:Math.round(viewport.bottom),hasFocus:document.activeElement===node};
    });
    result.geometry.wideBenchmarkReview=review;
    assert.ok(review.hasFocus&&review.top>=review.viewportTop&&review.bottom<=review.viewportBottom,"Benchmark review is in view with heading focus");
    assert.deepEqual(await calls(page,"inference_tuning_run"),[]);
    await snap(page,"wide-tuning-review");
    await page.keyboard.press("Tab");
    assert.equal(await role(page,"Cancel review").evaluate(node=>node===document.activeElement),true);
    await page.keyboard.press("Enter");
    assert.equal(await role(page,"Review benchmark").evaluate(node=>node===document.activeElement),true);
    await page.keyboard.press("Enter");
    await text(page,detached).waitFor();
    await page.keyboard.press("Tab");
    await page.keyboard.press("Tab");
    assert.equal(await role(page,"Start reviewed benchmark").evaluate(node=>node===document.activeElement),true);
    await page.keyboard.press("Enter");
    await expectCalls(page,"inference_tuning_run",1);
    assert.deepEqual(await calls(page,"inference_tuning_run"),[["inference_tuning_run",{planId:"approved-fixture-plan",confirmed:true,memoryAcknowledged:false}]]);
    await fire(page,"measure");
    await text(page,"Benchmark results").waitFor();
    await text(page,"Owned process RAM peak").waitFor();
    await layout(page,"tuning desktop");await snap(page,"tuning-1440");
    assert.equal((await calls(page,"inference_service_watch")).length,1);
  });

  for(const [width,height,dpr,forced] of [[1440,900,1,"none"],[600,480,1,"none"],[600,370,1,"none"],[300,480,2,"active"]]){
    const label="chat-history-dock-"+width+"x"+height;
    await test(label,{route:"playground",width,height,dpr,forced,ready:true},async ({page})=>{
      await page.getByText(/Inference-Fixture-25.*Ready for prompts/).waitFor();
      const feed=role(page,"Conversation history","log");
      const jump=role(page,"Jump to latest");
      assert.equal(await feed.getAttribute("aria-live"),"off","Tokens are not a screen-reader live-region firehose.");
      const box=()=>feed.evaluate(node=>({top:node.scrollTop,max:node.scrollHeight-node.clientHeight,height:node.clientHeight}));
      const words=Array.from({length:12},(_,index)=>"Line "+(index+1)+" explains how the Vulkan command queue handles a local workload.").join("\n");
      for(let index=1;index<=3;index++){
        await prompt(page).fill("Compare device memory and system memory, part "+index+".");
        await task(page).press("Enter");
        await expectCalls(page,"inference_chat_stream",index);
        await fire(page,"chat","start");await fire(page,"chat","delta",words+"\nReply marker "+index+".");
        await fire(page,"chat","done",null,"stop");
        await text(page,"Response finished.").waitFor();
        await settle(page);
      }
      const latest=await box();
      assert.ok(latest.max>40&&Math.abs(latest.top-latest.max)<=1,"Fresh long replies follow the tail.");
      await feed.focus();
      await page.keyboard.press("Home");
      await page.waitForFunction(()=>document.querySelector("#inference-chat-feed").scrollTop===0);
      assert.equal(await jump.isEnabled(),true);
      await choose(page,"services");await text(page,"Ready for requests").waitFor();
      await choose(page,"playground");await text(page,"Response finished.").waitFor();
      assert.equal((await box()).top,0,"Reopening preserves an older reading position.");
      await prompt(page).fill("One more detail.");
      await task(page).press("Enter");await expectCalls(page,"inference_chat_stream",4);
      await fire(page,"chat","start");
      await fire(page,"chat","delta",words+"\n");await settle(page);
      assert.equal((await box()).top,0,"Streaming does not move a reader at the start of history.");
      await fire(page,"chat","delta","Tail receipt after scrolling back.");
      await fire(page,"chat","done",null,"stop");await text(page,"Response finished.").waitFor();await settle(page);
      assert.equal((await box()).top,0);
      await jump.press("Enter");
      assert.equal(await feed.evaluate(node=>document.activeElement===node),true);
      assert.equal((await box()).top,(await box()).max,"Explicit jump takes focus and scrolls only the history.");
      await prompt(page).fill("Follow-up question.");
      await task(page).focus();
      assert.equal(await task(page).getAttribute("aria-disabled"),"false");
      await settle(page);
      const visible=await page.evaluate(()=>{
        const viewport=innerHeight, pane=document.querySelector(".workbench-scroll"), root=document.documentElement;
        const feed=document.querySelector("#inference-chat-feed").getBoundingClientRect();
        const send=document.querySelector("#inference-chat-send").getBoundingClientRect();
        const prompt=document.querySelector("#inference-chat-prompt").getBoundingClientRect();
        return {replySpace:Math.round(Math.min(viewport,feed.bottom)-Math.max(0,feed.top)),
          feedBottom:Math.round(feed.bottom),promptTop:Math.round(prompt.top),sendBottom:Math.round(send.bottom),
          viewport,overflow:Math.max(root.scrollWidth-root.clientWidth,pane.scrollWidth-pane.clientWidth)};
      });
      result.geometry[label]=visible;
      assert.ok(visible.replySpace>=50&&visible.sendBottom<=visible.viewport+1&&visible.promptTop>visible.feedBottom&&visible.overflow<=1,
        "Latest reply, editor and Send fit together: "+JSON.stringify(visible));
      await layout(page,label);
      await snap(page,label);
    });
  }

  await test("enlarged-text-chat-controls",{route:"playground",width:600,height:760,textSize:200,forced:"active",ready:true},async ({page})=>{
    await page.getByText(/Inference-Fixture-25.*Ready for prompts/).waitFor();
    await prompt(page).fill("Large text keeps this composer usable.");
    await page.keyboard.press("Tab");
    assert.equal(await task(page).evaluate(node=>document.activeElement===node),true);
    await layout(page,"200% text chat controls");
    await snap(page,"enlarged-text-chat-controls");
    await page.keyboard.press("Enter");await expectCalls(page,"inference_chat_stream",1);
    await fire(page,"chat","start");await fire(page,"chat","delta","Short local fixture response.");
    await fire(page,"chat","done",null,"stop");await text(page,"Response finished.").waitFor();
  });
  await test("forced-compact-benchmark-summary",{route:"tuning",width:300,height:480,dpr:2,forced:"active",tuneReady:true,workedExample:true},async ({page})=>{
    const picker=role(page,"Verified model","combobox");
    await picker.press("Home");
    assert.equal(await picker.inputValue(),"owned-inference-benchmark");
    assert.equal(await picker.evaluate(node=>document.activeElement===node&&node.matches(":focus-visible")),true);
    await layout(page,"300 CSS forced Benchmark picker");
    const type=role(page,"Test type","combobox");
    await type.press("End");
    await page.getByRole("checkbox",{name:"4",exact:true}).check();
    await role(page,"Review benchmark").press("Enter");
    await role(page,"Start reviewed benchmark").press("Enter");
    await expectCalls(page,"inference_tuning_run",1);
    await fire(page,"measure");
    const summary=role(page,"Benchmark case comparison","list");
    await text(summary,"4,652 MiB").waitFor();
    assert.equal(await summary.getByRole("listitem").count(),3);
    assert.equal(await summary.evaluate(node=>getComputedStyle(node).gridTemplateColumns.split(" ").length),1);
    await layout(page,"300 CSS forced Benchmark summary");
    await snap(page,"forced-compact-benchmark-summary");
  });

  await test("direct-playground-and-return",{route:"playground",width:300,height:480,dpr:2,forced:"active",colorScheme:"light",ready:true},async ({page,requests})=>{
    await head(page,"Playground").waitFor();
    await page.getByText(/Inference-Fixture-25.*Ready for prompts/).waitFor();
    assert.deepEqual(await calls(page,"inference_model_lookup"),[["inference_model_lookup",{modelId:selectedID}]]);
    assert.deepEqual(await calls(page,"model_list_owned"),[]);
    assert.equal(requests.includes("/inference-services.css"),false);
    assert.equal(requests.includes("/model-catalog.css"),false);
    await layout(page,"forced Playground DPR2");await snap(page,"playground-forced-300");
    await role(page,"Open Inference services","link").click();
    await text(page,"Ready for requests").waitFor();
    assert.equal((await calls(page,"inference_service_watch")).length,1);
    await layout(page,"forced Services DPR2");await snap(page,"services-forced-300");
  });

  for(const [system,reason] of [["windows",/This Windows build does not start managed inference services/],
    ["wsl2",/does not start managed inference in WSL 2/],["flatpak",/This Flatpak does not start inference services/]]) {
    await test("unavailable-"+system,{system,route:"services",width:600},async ({page})=>{
      await page.getByText(reason).waitFor();
      assert.equal(await role(page,"Review service launch").count(),0);
      await choose(page,"playground");await page.getByText(reason).waitFor();
      assert.notEqual(await prompt(page).getAttribute("readonly"),null);
      await choose(page,"tuning");await page.getByText(reason).waitFor();
      assert.equal((await calls(page)).filter(([id])=>id.startsWith("inference_")).length,0);
      await layout(page,"unavailable "+system);
    });
  }
  await test("compact-chat-input-after-resize",{route:"playground",width:300,height:480,dpr:2,ready:true},async ({page})=>{
    await page.getByText(/Inference-Fixture-25.*Ready for prompts/).waitFor();
    await text(page,"Response settings for this request").press("Enter");
    await prompt(page).fill("Can I reach Send while typing?");
    await prompt(page).focus();
    await page.setViewportSize({width:300,height:280});
    await settle(page);
    await prompt(page).scrollIntoViewIfNeeded();
    await settle(page);
    const geometry=await page.evaluate(()=>{
      const read=id=>{
        const r=document.getElementById(id).getBoundingClientRect();
        return {top:Math.round(r.top),bottom:Math.round(r.bottom),width:Math.round(r.width)};
      };
      return {viewport:innerHeight,documentXOverflow:document.documentElement.scrollWidth-document.documentElement.clientWidth,
        prompt:read("inference-chat-prompt"),send:read("inference-chat-send"),advanced:read("inference-chat-settings")};
    });
    await snap(page,"compact-chat-typing-proxy");
    await page.keyboard.press("Tab");
    geometry.focusAfterPrompt=await page.evaluate(()=>document.activeElement.id);
    result.geometry.compactChat=geometry;
    assert.equal(geometry.focusAfterPrompt,"inference-chat-send");
    assert.ok(geometry.send.bottom<=geometry.viewport,"Ready Send is reachable within viewport after textarea is brought into view.");
    await page.keyboard.press("Enter");
    await expectCalls(page,"inference_chat_begin",1);
  });
  await test("first-run-services-600",{route:"services",width:600,height:480},async ({page})=>{
    await role(page,"Refresh inventory").waitFor();
    await page.getByText("Choose a runtime to see approved compatible models.").waitFor();
    const runtime=await role(page,"1. Runtime","combobox").evaluate(node=>{
      const bounds=node.getBoundingClientRect();
      return {top:Math.round(bounds.top),bottom:Math.round(bounds.bottom),viewport:innerHeight};
    });
    result.geometry.firstRunRuntime=runtime;
    assert.ok(runtime.bottom<=runtime.viewport,"At 600×480 the first selectable native runtime fits without clipping.");
    await snap(page,"first-run-services-600");
  });
  await test("first-run-windows-600",{system:"windows",route:"services",width:600,height:480},async ({page})=>{
    await page.getByText(/This Windows build does not start managed inference services/).waitFor();
    await page.getByRole("heading",{name:"Your model library",exact:true}).waitFor();
    assert.equal(await page.getByRole("heading",{name:"Start a local service",exact:true}).count(),0);
    assert.equal(await page.getByRole("link",{name:"Find runtime components",exact:true}).count(),0);
    assert.equal(await page.getByRole("link",{name:"Open model library",exact:true}).count(),1);
    await snap(page,"unavailable-windows-600");
  });
  await test("compact-tuning-review-and-recovery",{route:"tuning",width:600,height:480,tuneReady:true},async ({page})=>{
    const reviewAction=role(page,"Review benchmark");
    const reviewTitle=page.locator("#tuning-review-title");
    const visibleFocus=selector=>selector.evaluate(node=>{
      const r=node.getBoundingClientRect();
      return document.activeElement===node&&r.top>=0&&r.bottom<=innerHeight;
    });
    await reviewAction.press("Enter"); await text(page,detached).waitFor();
    assert.equal(await visibleFocus(reviewTitle),true);
    await snap(page,"compact-tuning-review");
    await page.keyboard.press("Escape");
    assert.equal(await visibleFocus(reviewAction),true);
    assert.deepEqual(await calls(page,"inference_tuning_run"),[]);
    await page.keyboard.press("Enter"); await reviewTitle.waitFor();
    await page.keyboard.press("Tab");await page.keyboard.press("Tab");await page.keyboard.press("Enter");
    await expectCalls(page,"inference_tuning_run",1);
    const progressTitle=page.locator("#tuning-progress-title");
    assert.equal(await visibleFocus(progressTitle),true);
    await fire(page,"failTune");
    const failure=page.getByRole("alert").filter({hasText:"Fixture worker stopped; review the model and retry."});
    await failure.waitFor();
    assert.notEqual(await page.locator("#announcement").textContent(),await failure.textContent(),"Alert is not also broadcast by the shared announcer.");
    assert.equal(await visibleFocus(page.locator("#tuning-error")),true);
    await snap(page,"compact-tuning-recovery");
    await page.keyboard.press("Tab");
    assert.equal(await role(page,"Verified model","combobox").evaluate(node=>node===document.activeElement),true);
    await layout(page,"benchmark error recovery");
    assert.equal(await text(page,"Benchmark results").count(),0);
  });
  await test("navigation-never-leaves-an-unapproved-benchmark-lock",{route:"tuning",width:1070,height:720,tuneReady:true},async ({page})=>{
    const submit=role(page,"Review benchmark"),check=page.locator('button[data-check="verify"]');
    const openChecks=async()=>{
      await role(page,"Checks","link").press("Enter");await check.waitFor();
    };
    // Viewed but never approved. Leaving is equivalent to dismissing this draft.
    await submit.press("Enter");await text(page,detached).waitFor();
    await openChecks();assert.equal(await check.isEnabled(),true);
    await choose(page,"tuning");await submit.waitFor();assert.equal(await submit.isEnabled(),true);
    assert.equal(await page.locator("#tuning-review").isHidden(),true);
    // An old request remains physically outstanding across leave and re-entry.
    await page.evaluate(()=>{window.inferenceQa.pauseNextPreview=true;});
    await submit.press("Enter");await page.waitForFunction(()=>!!window.inferenceQa.finishRead);
    await openChecks();assert.equal(await check.isEnabled(),true);
    await choose(page,"tuning");await submit.waitFor();
    await fire(page,"finishRead");await settle(page);
    assert.equal(await submit.isEnabled(),true);assert.equal(await page.locator("#tuning-review").isHidden(),true);
    assert.deepEqual(await calls(page,"inference_tuning_run"),[]);
    // Once explicitly confirmed, only actual completion releases other tools.
    await submit.press("Enter");await role(page,"Start reviewed benchmark").press("Enter");
    await expectCalls(page,"inference_tuning_run",1);
    await openChecks();assert.equal(await check.isDisabled(),true);
    await fire(page,"measure");
    await page.waitForFunction(()=>document.querySelector('button[data-check="verify"]')?.disabled===false);
    await choose(page,"tuning");await head(page,"Benchmark & Tune").waitFor();
    await text(page,"Benchmark results").waitFor();
    assert.equal((await calls(page,"inference_tuning_run")).length,1);
  });
  await test("direct-wsl-tuning",{system:"wsl2",route:"tuning",width:600},async ({page})=>{
    await head(page,"Benchmark & Tune").waitFor();
    await page.getByText(/does not start managed inference in WSL 2/).waitFor();
    assert.equal((await calls(page)).filter(([id])=>id.startsWith("inference_")).length,0);
  });
  await test("stale-owned-handoff",{width:600,route:"models",staleLookup:true},async ({page})=>{
    await role(page,"Next page").press("Enter");
    const card=page.locator("[data-model-owned]").filter({hasText:verifiedName});
    await role(card,"Verify files").press("Enter");
    await role(card,"Choose for Services").press("Enter");
    await page.getByText(/Model library selection is not available/).waitFor();
    assert.equal(await model(page).inputValue(),"");
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
}finally{
  await writeFile(join(out,engine+"-inference-entrypoint.json"),JSON.stringify(result,null,2));
  await browser.close();
}
console.log(engine,result.cases.length,"production entrypoint cases;",result.issues.length,"findings");
for(const issue of result.issues)console.log(JSON.stringify(issue));
if(result.issues.length)process.exitCode=1;
