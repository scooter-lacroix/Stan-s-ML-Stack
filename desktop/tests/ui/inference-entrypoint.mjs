// Production entry point with only a typed IPC fixture. No external network,
// native process, GPU, or model bytes. Snapshot pass is optional and separate.
import assert from "node:assert/strict";
import {nativeLinuxFirstGuide} from "../../packaging/qa/native-visual-witness.mjs";
import {testSavedPresets} from "./inference-presets-cases.mjs";
import {testPlaygroundCompaction} from "./playground-compaction.mjs";
import {createHash} from "node:crypto";
import {mkdir,readdir,readFile,writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {fixtureBrowserOptions,createFixtureSandboxWitness} from "./chromium-sandbox.mjs";
import {release} from "node:os";
import {join,resolve} from "node:path";
import {fileURLToPath} from "node:url";

const root=fileURLToPath(new URL("../../../",import.meta.url));
const ui=join(root,"desktop/ui"), out=resolve(process.env.QA_OUTPUT??"inference-entrypoint-evidence");
const engine=process.env.PLAYWRIGHT_ENGINE||"chromium";
const browser=await createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright")[engine].launch(
  fixtureBrowserOptions(engine));
const witnessFixtureSandbox=createFixtureSandboxWitness(engine,browser);
const cfg=JSON.parse(await readFile(join(root,"desktop/src-tauri/tauri.conf.json")));
const manifest=JSON.parse(await readFile(join(root,"rusty-stack/src/core/fixtures/baseline_manifest.json")));
const ownerCpuManifest=JSON.parse(await readFile(join(root,"desktop/packaging/qa/owner-cpu-manifest.json")));
function fixtureRocmReview(){
  const packages=ownerCpuManifest.packages.map(([base,v,downloadBytes,installedKib,sha256])=>{
    const name=base+"-rpath7.2.1",version=v+".70201-81~24.04";
    return {pin:{name,version,architecture:"amd64",downloadBytes,installedKib,sha256,filename:"pool/main/"+base[0]+"/"+name+"/"+name+"_"+version+"_amd64.deb"},existing:"missing",observed:[]};
  });
  return {installation:"exactTransactionBrokerUnavailable",dependencies:{state:"transactionObserved",scope:"localUbuntuNobleAmd64OsNamespaceOwnerRocm721DependenciesOnly",
    ownerManifestSha256:"1a02bc5960a8074d77e2037e76888682ded942a83b801c60bdf2e67f7b921138",requiredLibraryRoot:"/opt/rocm-7.2.1/lib",
    signedCatalogVerified:true,nativeResolverObserved:true,installationAuthorized:false,packages,legacyPackagesNeedingReview:[],
    proposedAmdDownloadBytes:packages.reduce((a,p)=>a+p.pin.downloadBytes,0),proposedAmdInstalledKib:packages.reduce((a,p)=>a+p.pin.installedKib,0),
    additionalPackagesNeedingReview:[],targetFreeBytes:20*1024**3,packageCacheFreeBytes:20*1024**3,sharedVolume:true}};
}
const csp=cfg.app.security.csp;
assert.match(csp,/script-src 'self'; style-src 'self'/);
assert.doesNotMatch(csp,/unsafe-inline|unsafe-eval/);
await mkdir(out,{recursive:true});
// Opt-in output of the native test's private, reopened History::page, not
// an arbitrary app path, an official run, or an IPC command to save a receipt.
const nativeListing=(()=>{
  const data=process.env.RUSTY_EVAL_REOPENED_JSON;if(data===undefined)return null;
  assert.ok(Buffer.byteLength(data)<=32768);
  const listing=JSON.parse(data),r=listing.page?.reports;
  assert.equal(listing.suite?.version,"rusty-local-eval/3");
  assert.equal(r?.length,1);assert.equal(r[0].identity?.origin,"fixture");
  assert.equal(r[0].model,"Fixture not a real model");assert.equal(r[0].cases?.length,20);
  assert.equal(listing.page.ranking,null);assert.equal(listing.page.comparisonIssue,null);
  return listing;
})();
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
const settledTuningRefresh=page=>page.locator('button[data-tuning-action="refresh"]:enabled:not([aria-disabled="true"])');
const slot=page=>page.locator("#inference-nav > summary");
const selectedID="gguf-"+(25).toString(16).padStart(64,"0");
const verifiedName="unsloth/Inference-Fixture-25";
const serviceID="a".repeat(32);
const cleanupInstruction="Desktop is confirming that inference work from the previous view stopped. Open Inference services to check the result.";
const restartInstruction="Desktop could not confirm that its inference worker stopped. Close and reopen Rusty Stack before starting another workstation operation.";
const detached="Finish any install or update you already opened in a terminal before starting. Desktop cannot see when an external terminal finishes.";
const runtimeFileReceipt="Finished checking the pinned Rusty Llama files. Starting checks the bytes again; no service, GPU, or model was tested.";
const runtimeFileMismatch="The fixture runtime files did not match the pinned build.";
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

// Public candidate metadata, not a transferred or tested GGUF. The IPC fixture
// also presents a different default quantization, so the user must choose.
const starterFixture=Object.freeze({
  repo:"bartowski/SmolLM2-135M-Instruct-GGUF",query:"SmolLM2-135M-Instruct-GGUF",
  revision:"09816acd5d99df7be770d85ea30822623dab342c",
  digest:"2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
  variantDigest:"ad38301dd4da775b8a26655e0f70fe5d4335a6913d1c9230bf5e7f3029ecf2e5",
  file:"SmolLM2-135M-Instruct-Q4_K_M.gguf",bytes:105454432
});

const reviewRoster=[
  ["sum-positive","Sum strictly positive values","code",8],["negative-magnitude","Sum negative magnitudes","code",8],
  ["garden-plan","Plan a community garden","planning",4],["dashboard-markup","Mark up a small dashboard","html",3],
  ["landing-markup","Mark up an event landing page","html",3],["gallery-markup","Mark up a captioned gallery","html",3],
  ["watertight-obj","Produce a watertight Wavefront OBJ box","geometry",4],["arrival-motion","Plan a revealing motion sequence","motion",5],
  ["market-data","Extract and total stock records","data",4],["preview-recovery","Recover a simulated artifact preview","agentic",6],
].map(([id,label,category,checks],index)=>({id,label,category,checks,inputSha256:(index+1).toString(16).padStart(64,"0")}));

async function open({width=600,height=480,dpr=1,forced="none",colorScheme="dark",route="overview",system="linux",ready=false,observedTuning=false,staleLookup=false,tuneReady=false,tuningContextFixture=null,evaluationFixture=false,readNativeHistory=false,workedExample=false,textSize=100,wideFont=false,presetFixture=false,profileFocusFixture=false,runtimeProofFixture=null,cleanupLocked=false,cleanupPending=false,holdWatchReply=false,settledBeforeWatch=false,nativeSupport=true,compactionFixture=false,cliAvailable=true,cpuLaunchFixture=false,freshStarter=false,deferStartup=false,storageState}={}) {
  const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:dpr,forcedColors:forced,colorScheme,reducedMotion:"reduce",storageState});
  const observed={page,requests:[],external:[],errors:[],route,system,width,height,dpr,forced,colorScheme,workedExample,textSize};
  page.on("pageerror",error=>observed.errors.push(error.message));
  page.setDefaultTimeout(7000);
  await page.route("**/*",request=>{
    const url=new URL(request.request().url());
    const item=url.origin===origin?assets.get(url.pathname):null;
    if(!item){observed.external.push(url.origin+url.pathname);return request.abort();}
    observed.requests.push(url.pathname);
    // Text enlargement stress keeps the ordinary CSS/resource/CSP path.
    const overrides=(textSize!==100?":root{font-size:"+textSize+"%}":"")
      +(wideFont?':root{font-family:"DejaVu Sans",system-ui,sans-serif}':"");
    const body=url.pathname==="/app.css"&&overrides?Buffer.concat([item.body,Buffer.from("\n"+overrides)]):item.body;
    return request.fulfill({...item,body,headers:{"Content-Security-Policy":csp}});
  });
  await page.addInitScript(({catalog,system,serviceID,ready,observedTuning,staleLookup,tuneReady,tuningContextFixture,evaluationFixture,readNativeHistory,example,presetFixture,profileFocusFixture,runtimeProofFixture,runtimeFileReceipt,runtimeFileMismatch,cleanupLocked,cleanupPending,holdWatchReply,settledBeforeWatch,nativeSupport,compactionFixture,cliAvailable,cpuLaunchFixture,freshStarter,starterFixture,deferStartup})=>{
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
      row.variant={...row.variant,id:"variant-"+example.handle.slice(5),bytes:example.weights,files:[
        {name:"local-4b-instruct-Q4_K_M.gguf",bytes:example.weights,sha256:example.handle.slice(5)}]};
    }
    const starterVariant={id:"variant-"+starterFixture.variantDigest,label:"Q4_K_M",format:"gguf",quantization:"Q4_K_M",
      architecture:"llama",contextLength:8192,parameters:134515008,bytes:starterFixture.bytes,downloadable:true,
      files:[{name:starterFixture.file,bytes:starterFixture.bytes,sha256:starterFixture.digest}]};
    const starterAlternative={...starterVariant,id:"variant-"+"a".repeat(64),label:"Q2_K test alternate",quantization:"Q2_K",
      bytes:67000000,files:[{name:"alternative-Q2_K.gguf",bytes:67000000,sha256:"b".repeat(64)}]};
    const listing={repo:starterFixture.repo,publisher:"bartowski",license:"apache-2.0",access:"public",format:"gguf"};
    const starter={...listing,handle:"gguf-"+starterFixture.variantDigest,revision:starterFixture.revision,variant:starterVariant,integrity:"verified"};
    const variants=[starterAlternative,starterVariant];
    const downloadReview="review-"+"e".repeat(64);
    if(freshStarter)models.length=0;
    const activeModel=freshStarter?starter:models.at(-1);
    const artifact={backend:"rustyLlama",state:"available",detail:"Exact owner runtime verified.",
      provenance:{version:example?"Owner fork · example receipt":"Pinned owner fixture",revision:"8".repeat(40),artifactSha256:"9".repeat(64),verification:"pinnedArtifact"},
      options:[{key:"contextSize",label:"Context size",min:1,max:1048576,defaultValue:null},
        ...(cpuLaunchFixture?[{key:"gpuLayers",label:"GPU layers",min:0,max:512,defaultValue:null}]:[]),
        ...((example||presetFixture)?[{key:"cpuThreads",label:"CPU threads",min:1,max:64,defaultValue:null}]:[])]};
    const other={backend:"vllm",state:"unverified",detail:"No qualified managed vLLM runtime or model bundle.",provenance:null,options:[]};
    const service=(phase,revision,modelId=activeModel.handle,logs=[])=>({id:serviceID,phase,revision,modelId,
      detail:"",backend:"rustyLlama",purpose:"interactive",promptFormat:{format:"chatMl",provenance:"matchedModelMetadata"},logs,logsTruncated:false});
    let current=observedTuning?{...service("ready",2),purpose:"tuning"}:ready?service("ready",2):null;
    const observation=()=>cleanupLocked?{kind:"restartRequired",snapshot:current}:
      cleanupPending?{kind:"cleanupPending",snapshot:null}:current;
    api.settleEarlierCleanup=()=>{cleanupPending=false;current=null;api.watch.onmessage(observation());};
    api.observeEarlierCleanupForPager=()=>{cleanupPending=true;current=null;api.watch.onmessage(observation());};
    api.requireRestart=withSnapshot=>{
      cleanupLocked=true;cleanupPending=false;
      current=withSnapshot?{...service("failed",3),detail:"The fixture worker exit could not be confirmed."}:null;
      api.watch.onmessage(observation());
    };
    api.oldReady=()=>api.watch.onmessage(service("ready",4));
    api.repeatObservation=()=>api.watch.onmessage(observation());
    api.observeHeldStop=publish=>{
      if(!api.rejectHeldNativeStop||current?.phase!=="ready")throw Error("No held Stop for the fixture worker.");
      current=service("stopping",current.revision+1,current.modelId);
      if(publish)api.watch.onmessage(current);
    };
    let holdServiceStatus=false;
    api.holdServiceStatus=()=>{holdServiceStatus=true;};
    api.deliverStatusFailure=()=>{
      if(!api.rejectServiceStatus)throw Error("No held service status reply.");
      const reject=api.rejectServiceStatus;api.rejectServiceStatus=null;
      reject(Error("The fixture service status read failed."));
    };
    api.foreignReady=revision=>api.watch.onmessage({...service("ready",revision),id:"f".repeat(32)});
    let plan=null,baseline=tuneReady,chatOrdinal=0,chatId=null,tuningTarget;
    let profileOrdinal=0,profileState,profilePlan=null;
    const pendingProfileReads=new Map();
    const threadProfile=value=>({settings:[{parameter:"cpuThreads",value}]});
    if(profileFocusFixture) {
      api.hasProfileRead=id=>pendingProfileReads.has(id);
      api.finishProfileRead=id=>{
        const finish=pendingProfileReads.get(id);
        if(!finish)throw Error("Missing held fixture profile preview");
        pendingProfileReads.delete(id);
        finish();
      };
      api.replaceProfileGeneration=()=>{
        if(!tuningTarget)throw Error("Missing verified fixture benchmark target");
        // Retain the same ID so the refresh tests the fingerprint boundary,
        // not a route change or a different selected target.
        tuningTarget={...tuningTarget,runtime:"Pinned replacement runtime fixture",
          fingerprint:{...tuningTarget.fingerprint,runtimeSha256:"8".repeat(64)}};
      };
    }
    api.service=(phase,revision,logs=[])=>{
      current={...service(phase,revision,current?.modelId,logs),purpose:current?.purpose??"interactive"};
      api.watch.onmessage(current);
    };
    api.stale=()=>api.watch.onmessage(service("starting",1));
    let lastLaunchRequest=null;
    api.publishLaunchObservation=phase=>{
      if(!lastLaunchRequest||!["ready","failed"].includes(phase))throw Error("Missing or invalid fixture launch observation.");
      current=service(phase,3,lastLaunchRequest.modelId);
      if(phase==="failed")current.detail="The admitted fixture worker failed its own readiness check.";
      api.watch.onmessage(current);
    };
    api.finishLaunchReply=mode=>{
      const pending=api.start;
      if(!pending||!["lost","malformed","out-of-phase","busy"].includes(mode))throw Error("Missing or invalid fixture launch reply.");
      api.start=null;
      if(mode==="lost")pending.reject(Error("The fixture launch acknowledgement was lost."));
      else if(mode==="busy")pending.reject(Error("Finish the current workstation operation, inference service or benchmark first."));
      else pending.resolve(mode==="out-of-phase"?service("ready",3,pending.request.modelId):{id:"not-a-service-receipt"});
    };
    api.resolveLaunch=()=>{
      const requested=api.start.request.modelId;
      current=service("ready",3,requested);api.watch.onmessage(current);
      api.start.resolve(service("starting",0,requested));api.start=null;
    };
    api.chat=(kind,text,reason)=>{
      const refusal=kind==="contextRefused";
      api.stream.events.onmessage({requestId:chatId,kind,text:refusal?undefined:text,
        detail:refusal?text:kind==="failed"?"Fixture transport stopped.":undefined,finishReason:reason});
      if(kind==="done"||kind==="failed"||kind==="cancelled"||refusal){
        api.stream.resolve(null);api.stream=null;
        if(compactionFixture)chatId=null;
      }
    };
    let detachedOrdinary=null;
    if(compactionFixture){
      api.holdDetachedOrdinary=()=>{
        if(detachedOrdinary||measurement||!api.stream||!chatId)throw Error("Expected the original ordinary chat.");
        detachedOrdinary={id:chatId,stream:api.stream,stop:null,drained:false};
      };
      api.admitDetachedSuccessor=()=>{
        if(!detachedOrdinary||!api.start||current.phase!=="stopped")throw Error("The successor needs a deliberate Start after the old worker stopped.");
        const {request,resolve}=api.start,id="b".repeat(32);
        current={...service("ready",3,request.modelId),id};api.watch.onmessage(current);
        api.start=null;resolve({...service("starting",0,request.modelId),id});
      };
      api.detachedOrdinaryStopReady=()=>Boolean(detachedOrdinary?.stop);
      api.replyDetachedOrdinaryStop=outcome=>{
        const pending=detachedOrdinary?.stop;
        if(!pending)throw Error("No exact detached Stop.");
        detachedOrdinary.stop=null;
        if(outcome==="lost")pending.reject(Error("The old Cancel Invoke did not return."));
        else pending.resolve(outcome);
      };
      api.drainDetachedOrdinary=()=>{
        if(!detachedOrdinary||api.stream!==detachedOrdinary.stream||chatId!==detachedOrdinary.id)
          throw Error("Only the exact old ordinary slot may drain.");
        api.stream=null;chatId=null;detachedOrdinary.drained=true;
      };
      api.detachedOrdinaryEvent=kind=>{
        const old=detachedOrdinary;
        if(!old)throw Error("No exact old ordinary Channel.");
        if(kind==="wrong"){
          old.stream.events.onmessage({requestId:"chat-"+"9".repeat(32),kind:"cancelled",detail:"The local request was canceled."});
          return;
        }
        if(kind==="malformed"){
          old.stream.events.onmessage({requestId:old.id,kind:"done",finishReason:"unexpected"});
          return;
        }
        if(!old.drained)throw Error("Native cleanup has not been witnessed.");
        old.stream.events.onmessage(kind==="done"?{requestId:old.id,kind,finishReason:"stop"}:
          {requestId:old.id,kind,detail:"The local request was canceled."});
      };
      api.settleDetachedOrdinaryStream=outcome=>{
        const old=detachedOrdinary;
        if(!old)throw Error("No exact old stream Invoke.");
        if(outcome==="lost")old.stream.reject(Error("The old Stream Invoke did not return."));
        else {
          if(!old.drained)throw Error("Native cleanup has not been witnessed.");
          old.stream.resolve(null);
        }
      };
    }
    if(compactionFixture) api.conflictingChatFormat=()=>{
      // A service's verified framing is immutable. Test a conflicting
      // observation without changing the canonical fixture service.
      api.watch.onmessage({...current,revision:current.revision+1,
        promptFormat:{format:"llama3",provenance:"userSelected"}});
    };
    let nextUnclaimedMeasure=false,heldUnclaimed=null,measurement=false;
    let holdNextChatBegin=false,loseNextChatCancel=false;
    if(compactionFixture){
      api.holdNextChatBegin=()=>{holdNextChatBegin=true;};
      api.loseNextChatCancel=()=>{loseNextChatCancel=true;};
      api.expirePendingChat=()=>{
        if(!chatId||api.stream||heldUnclaimed)throw Error("No pending fixture reservation to expire.");
        chatId=null;
      };
      api.queueContextTerminal=(kind,value)=>{
        if(!measurement||!api.stream||!chatId||api.deliverQueuedContext||api.settleContextInvoke||
           !["measured","cancelled"].includes(kind))
          throw Error("No exact fixture measurement or a previous delivery is still held.");
        const {events,resolve,reject}=api.stream,id=chatId;
        events.onmessage({requestId:id,kind:"start"});
        api.stream=null;chatId=null;
        api.deliverQueuedContext=()=>{
          api.deliverQueuedContext=null;
          events.onmessage({requestId:id,kind,measurement:value});
        };
        api.settleContextInvoke=ok=>{
          api.settleContextInvoke=null;
          if(ok)resolve(null);else reject(Error("The fixture stream Invoke acknowledgement was lost."));
        };
      };
    }
    if(compactionFixture){
      api.holdUnclaimedMeasure=()=>{if(heldUnclaimed)throw Error("A fixture stream is still held.");nextUnclaimedMeasure=true;};
      const settleUnclaimed=edge=>{
        const finish=heldUnclaimed?.[edge];
        if(!finish)throw Error("The held fixture has no "+edge+" edge.");
        heldUnclaimed[edge]=null;
        if(!heldUnclaimed.reject&&!heldUnclaimed.cancel)heldUnclaimed=null;
        finish(edge==="reject"?Error("The fixture reservation was released before the worker could claim it."):"releasedBeforeStream");
      };
      api.rejectUnclaimedMeasure=()=>settleUnclaimed("reject");
      api.releaseUnclaimedCancel=()=>settleUnclaimed("cancel");
    }
    if(compactionFixture) api.finishContext=(measurement,defer=false)=>{
      const {events,resolve}=api.stream;
      const id=chatId;
      const deliver=()=>{api.deliverContext=null;events.onmessage({requestId:id,kind:"measured",measurement});};
      events.onmessage({requestId:id,kind:"start"});
      if(defer)api.deliverContext=deliver;else deliver();
      api.stream=null;chatId=null;resolve(null);
    };
    api.failTune=()=>{api.run.reject(Error("Fixture worker stopped; review the model and retry."));api.run=null;};
    api.setTuningContext=facts=>{
      if(!tuningContextFixture||!tuningTarget)throw Error("Missing tuning context fixture.");
      tuningTarget={...tuningTarget,...facts};
    };
    api.refuseTuningContext=(reason,retired=false)=>{
      if(!tuningContextFixture||!api.run||!["effectiveContextTooSmall","effectiveContextUnverified","effectiveContextChanged"].includes(reason))
        throw Error("Missing exact held capacity check.");
      if(retired){
        if(!profileState?.active||profileState.targetId!==plan.target.id||reason!=="effectiveContextChanged")
          throw Error("No matching active profile or dispute to retire.");
        profileState={...profileState,active:null,canRevert:false};
      }
      const cases=plan.cases.map((entry,index)=>({...entry,status:index===0?"failed":"skipped",reason,comparable:false,
        samples:[],effectiveContextTokens:null,summary:{}}));
      api.run.resolve({id:plan.id,target:plan.target,workload:plan.workload,cancelled:false,cases,invalidatedProfile:retired});
      api.run=null;
    };
    api.measure=(effectiveContextTokens=plan.target.maxContextTokens)=>{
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
        if(!example)return {...entry,status:"completed",reason:null,comparable:true,samples,effectiveContextTokens,
          summary:{elapsedMs:metric([15,16,17])}};
        const timing=timings[index];
        return {...entry,status:"completed",reason:null,comparable:true,samples,effectiveContextTokens:plan.target.maxContextTokens,workerPeakRssBytes:timing.rss*1048576,
          summary:{elapsedMs:metric(timing.elapsed),firstTokenMs:metric(timing.first),
            requestTokensPerSecond:metric(timing.elapsed.map(ms=>1000*plan.workload.generateTokens/ms))}};
      });
      api.run.resolve({id:plan.id,target:plan.target,workload:plan.workload,cancelled:false,cases});
      api.run=null;
    };
    let evalReview=null,evalRun=null,savedEval=null;
    const evalSuite=evaluationFixture?{version:"rusty-local-eval/3",sha256:"b".repeat(64),tasks:evaluationFixture,repeats:[2,3]}:null;
    api.completeModelEvaluationFixture=()=>{
      if(!evalRun)throw Error("No scoped evaluation was started.");
      const {review,resolve,events}=evalRun, fp=review.target.fingerprint, startedMs=123;
      const cases=Array.from({length:review.requests},(_,index)=>{
        const task=review.tasks[index%review.tasksPerRound];
        return {taskId:task.id,repeat:Math.floor(index/review.tasksPerRound)+1,
          reading:{score:{passed:task.checks,checks:task.checks},...(task.id==="watertight-obj"?{artifact:{format:"wavefrontObj",bytes:124,sha256:"a924b1a62f6282aaa3703eec5b398d8d7ff2c78bd62da2407d85ff21cc274e74",content:"v 0 0 0\nv 2 0 0\nv 2 3 0\nv 0 3 0\nv 0 0 1\nv 2 0 1\nv 2 3 1\nv 0 3 1\nf 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 4 8 7 3\nf 1 5 8 4\nf 2 3 7 6\n"}}:{}),inputTokens:64,outputTokens:32,elapsedUs:3000,firstTextUs:1000},unavailable:null};
      });
      savedEval={id:String(startedMs).padStart(20,"0")+"-"+"a".repeat(32),startedMs,model:review.target.model,
        modelVariant:review.modelVariant,state:"completed",cause:null,workerPeakRssBytes:null,refusedContextTokens:null,cases,
        identity:{origin:"ownedRustyLlama",suiteSha256:review.suiteSha256,framing:review.framing,sourceRevision:"b".repeat(40),
          runtimeSha256:fp.runtimeSha256,modelSha256:fp.modelReceiptSha256,tuningHardwareSha256:fp.hardwareSha256,
          environmentSha256:fp.environmentSha256,hostScopeSha256:"c".repeat(64),requestedContextTokens:review.target.maxContextTokens,
          effectiveContextTokens:review.target.maxContextTokens,configuration:"{}",repeats:review.repeats,protocol:"fixture-only",
          fixedWorkload:{schema:"objTenV3",inputSha256:review.tasks.map(task=>task.inputSha256)}}};
      evalRun=null;
      events.onmessage({id:review.id,stage:"recording",recorded:review.requests,total:review.requests});
      resolve({reviewId:review.id,report:savedEval,storage:"saved"});
    };
    // Keep the escape-heavy test prompt out of the durable browser receipt.
    const largeChatAttempt=(name,args)=>{
      if(name!=="inference_chat_begin"||!api.checkChatEnvelope||
         !args.request.messages.some(message=>message.content.length>=1024*1024))return null;
      return {request:{...args.request,messages:args.request.messages.map(({role,content})=>({role,characters:content.length}))}};
    };
    const summary=(name,args)=>name==="inference_service_watch"||name==="inference_runtime_dependencies"||name==="inference_rocm_dependency_review"||(runtimeProofFixture&&name==="inference_runtime_verify")?
      {channel:typeof args.events?.onmessage==="function"}:
      name==="training_data_select"?{channel:typeof args.events?.onmessage==="function"}:
      name==="training_data_recheck"?{id:args.id,channel:typeof args.events?.onmessage==="function"}:
      name==="model_verify"?{handle:args.handle}:name==="model_download"?{request:args.request}:name==="inference_chat_stream"?{requestId:args.requestId}:name==="inference_tuning_run"?{planId:args.planId,confirmed:args.confirmed,memoryAcknowledged:args.memoryAcknowledged}:
      name==="inference_eval_run"?{reviewId:args.reviewId,confirmed:args.confirmed,memoryAcknowledged:args.memoryAcknowledged}:largeChatAttempt(name,args)??args??null;
    const fileCheckReply=(kind,events,id,value)=>{
      if(api.holdFileReply!==kind){events.onmessage({id});return value;}
      api.holdFileReply=null;
      return new Promise((resolve,reject)=>{
        api.heldFileReply={kind,id,finish:()=>resolve(value),fail:()=>reject({code:"integrity"}),sendId:()=>events.onmessage({id})};
      });
    };
    window.__TAURI__={core:{Channel:class{},async invoke(name,args){
      api.calls.push([name,summary(name,args)]);
      switch(name){
        case "startup": {
          const receipt={platform:windows?"windows":"linux",sandbox:flatpak?"flatpak":"native",version:"0.1.0",catalog,
            runtime:{available:null,detail:"Not checked yet"},capabilities:{},windowsNative:windows?{schema:1,components:[]}:null,
            nativeInferenceSupported:!windows&&!flatpak&&nativeSupport,nativePythonWorkspaceSupported:!windows&&!flatpak&&nativeSupport,nativeTrainingDataSupported:!windows&&!flatpak&&nativeSupport,inferenceRestartRequired:cleanupLocked,
            inferenceCleanupPending:cleanupPending,smokeRequired:true};
          return deferStartup?new Promise(resolve=>{api.finishStartup=()=>resolve(receipt);}):receipt;
        }
        case "probe_runtime":return {target:scope,runtime:{available:cliAvailable,detail:cliAvailable?"Fixture host detected.":"No CLI, Cargo or terminal is available."},
          capabilities:{cargo:cliAvailable,terminal:cliAvailable}};
        case "run_check":
          if(!api.legacyWrapperFixture||args.kind!=="verify")throw Error("Unexpected host check");
          return {target:scope,ok:false,exitCode:1,output:JSON.stringify({mode:"full",total:1,passed:0,failed:1,all_passed:false,
            items:[{component_id:"ml-stack-core",label:"ML Stack Core",installed:false}]}),diagnostics:""};
        case "training_run_status":
          if(!args||Object.keys(args).length!==0)throw Error("Training status fixture accepts no arguments.");
          return api.trainingStatus??{availability:"cacheUnavailable",job:null};
        case "training_data_select":
        case "training_data_recheck": {
          const rechecked=name==="training_data_recheck";
          if(Object.keys(args).sort().join(",")!==(rechecked?"events,id":"events"))throw Error("Dataset request contains unexpected fields");
          if(rechecked&&args.id!==api.datasetLast)throw Error("Recheck must target the exact previous receipt");
          api.dataSequence=(api.dataSequence??0)+1;
          const id=api.dataSequence.toString(16).padStart(32,"0"),stage=rechecked?"rechecking":"checking";
          const receipt={id,schema:"rusty-training-text-jsonl/v1",bytes:37,records:1,longestLineBytes:36,sha256:"b".repeat(64),rechecked};
          api.datasetActive=id;
          return new Promise((resolve,reject)=>{
            let pending=true;
            api.datasetStage=()=>args.events.onmessage({id,stage});
            api.datasetFinish=override=>{
              if(!pending)return;pending=false;api.datasetLast=id;api.datasetActive=null;resolve({...receipt,...override});
            };
            api.datasetFail=error=>{if(!pending)return;pending=false;api.datasetActive=null;reject(error);};
            if(!api.holdDatasetId)api.datasetStage();
          });
        }
        case "training_data_cancel":
          if(args.id===api.datasetActive||args.id===api.datasetLast){if(args.id===api.datasetLast)api.datasetLast=null;return true;}
          return false;
        case "core_component_inventory": {
          if(args!==undefined)throw Error("Native Core inventory accepts no arguments.");
          const evidence=(state,version=null)=>({state,version});
          const result={rocmDefault:evidence("observed","7.2.4"),rocmPinned:evidence("notObserved"),
            managedDefault:{state:"observed",packages:[
              {id:"pytorch",...evidence("observed","2.13.0+rocm7.2")},
              {id:"triton",...evidence("unverified")},{id:"mpi4py",...evidence("notObserved")},
              {id:"deepspeed",...evidence("notObserved")},{id:"onnx",...evidence("notObserved")},
            ]},desktopWorkspace:{state:"notObserved",packages:[]},mpiWorkspace:api.mpiInstalled?
              {state:"observed",packages:["pytorch","triton","mpi4py","deepspeed","onnx"].map(id=>({id,...(id==="mpi4py"?evidence("observed","4.1.2"):evidence("notObserved"))}))}:
              {state:"notObserved",packages:[]}};
          if(api.malformedCoreResult)result.managedDefault.packages[0].version="<scr"+"ipt>";
          if(api.holdCoreResult){
            api.holdCoreResult=false;
            return new Promise(resolve=>{api.finishCoreResult=()=>resolve(result);});
          }
          return result;
        }
        case "core_python_workspace_review": {
          const isMpi=args?.recipe==="mpi4py";
          if(args!==undefined&&!isMpi)throw Error("unknown recipe");
          const review=()=>{const state=isMpi?(api.mpiState??"canPrepare"):(api.workspaceState??"canPrepare"),id=(++api.workspaceIssue).toString(16).padStart(32,"0");
            api.lastWorkspaceIsMpi=isMpi;api.lastWorkspaceId=id;
            const ready=state==="canPrepare";
            const mpi=isMpi&&ready?{version:"4.1.2",bytes:1358844,
              sha256:"00f4cce8999d19f35243c3442ea22debbe3336f69c309cd5d3176df4e51c717a",
              source:"https://files.pythonhosted.org/packages/9f/2b/1e48c4c5f9acbdca8dd28beeba9123dde140cd2ca520f8e3a3cf22faeeaa/mpi4py-4.1.2-cp312-cp312-manylinux1_x86_64.manylinux_2_5_x86_64.whl",
              library:"/usr/lib/x86_64-linux-gnu/libmpi.so.40.40.7",implementation:"Open MPI"}:null;
            if(mpi&&api.malformedMpi)mpi.source="https://files.pythonhosted.org/packages/wrong.whl";
            return {state,destination:"~/.mlstack/envs/"+(isMpi?"desktop-mpi4py":"desktop-workspace"),pythonVersion:ready?"3.12":null,id:ready?id:null,mpi};};
          api.workspaceIssue??=0;
          if(api.holdWorkspaceReview){api.holdWorkspaceReview=false;return new Promise(done=>{api.finishWorkspaceCheck=()=>done(review());});}
          return review();
        }
        case "core_python_workspace_prepare":return new Promise(resolve=>{
          if(args.id!==api.lastWorkspaceId)throw Error("wrong reviewed generation");
          api.workspaceProgress=args.progress;api.finishWorkspace=state=>{
            if(["prepared","preparedWithDiagnostics"].includes(state)){
              if(api.lastWorkspaceIsMpi){api.mpiState="previouslyPrepared";api.mpiInstalled=true;}
              else api.workspaceState="previouslyPrepared";
            }
            resolve({state});
          };
        });
        case "core_python_workspace_cancel":return true;
        case "core_python_workspace_discard":return true;
        case "inference_owner_install_review":return {state:api.ownerInstalled?"existing":"ready",destination:"/home/fixture/.mlstack/components/llama-cpp",
          archiveBytes:44403219,installedBytes:203835146,requiredBytes:248400000,availableBytes:340000000,
          sourceRevision:"8317454b64456fd372b21f6218f435376578b49c",id:api.ownerInstalled?null:"ab".repeat(16)};
        case "inference_owner_install":return new Promise(resolve=>{
          api.ownerProgress=args.progress;api.finishOwnerInstall=outcome=>{api.ownerInstalled=outcome==="installed";resolve({outcome});};
        });
        case "inference_owner_install_cancel":return true;
        case "inference_owner_install_discard":return true;
        case "ui_ready":if(args.componentCount===catalog.length)return null;break;
        case "model_search":
          if(!freshStarter)break;
          return {items:args.request.query===starterFixture.query&&args.request.publisher==="bartowski"?[listing]:[],truncated:false};
        case "model_inspect":
          if(!freshStarter||args.request.repo!==starter.repo)break;
          return {...listing,revision:starter.revision,variants,truncated:false};
        case "model_recommend": {
          const variant=variants.find(item=>item.id===args.request.variantId);
          if(!freshStarter||!variant||args.request.contextTokens!==4096)break;
          return {contextTokens:4096,modelContextLimit:8192,weightsBytes:variant.bytes,
            estimatedRamFloorBytes:512*1024**2,estimatedFullOffloadVramFloorBytes:256*1024**2,
            availableRamBytes:null,planningBasis:"unavailable",dedicatedVramBytes:null,
            ram:"unverified",vram:"unverified",runtime:"rustyLlamaCandidate",notes:["No model was run by this fixture."]};
        }
        case "model_review_download":
          if(!freshStarter||args.request.repo!==starter.repo||args.request.revision!==starter.revision||args.request.variantId!==starterVariant.id)break;
          return {...listing,reviewId:downloadReview,revision:starter.revision,variant:starterVariant,
            freeBytes:340000000,requiredBytes:starterVariant.bytes,resumableBytes:0,owned:false,storageScope:"appUserData"};
        case "model_download":
          if(!freshStarter||args.request.reviewId!==downloadReview||args.request.confirmed!==true||typeof args.progress?.onmessage!=="function")break;
          return new Promise(resolve=>{
            args.progress.onmessage({reviewId:downloadReview,stage:"verifying",bytes:starterVariant.bytes,totalBytes:starterVariant.bytes,resumedBytes:0});
            api.finishStarterDownload=()=>{
              if(freshStarter==="wrong-revision")resolve({...starter,revision:"d".repeat(40)});
              else {models.push(starter);resolve(starter);}
            };
          });
        case "model_list_owned":{
          if(!Object.hasOwn(args?.request??{},"cursor"))break;
          if(api.failServiceModelCollection&&location.hash==="#services")throw {
            code:"storage",message:"The private model store could not be safely read or updated; no existing model is overwritten."};
          const rows=args.request.cursor?models.filter(item=>item.handle>args.request.cursor):models;
          const items=rows.slice(0,24);
          const result={items,nextCursor:rows.length>24?items.at(-1).handle:null};
          if(api.holdServiceModelPage&&location.hash==="#services"){
            api.holdServiceModelPage=false;
            return new Promise((resolve,reject)=>{
              api.finishServiceModelPage=mode=>{
                api.finishServiceModelPage=null;
                if(mode==="failed")reject({code:"storage",message:"The fixture local model page could not be read."});
                else if(mode==="empty")resolve({items:[],nextCursor:null});
                else if(mode==="healthy")resolve(result);
                else reject(Error("Unknown fixture page mode."));
              };
            });
          }
          return result;
        }
        case "model_verify":{
          const row=models.find(item=>item.handle===args.handle);
          if(row&&typeof args.events?.onmessage==="function") {
            const id=(api.modelFileOrdinal=(api.modelFileOrdinal??2)+1).toString(16).padStart(32,"0");
            return fileCheckReply("model",args.events,id,{...row,integrity:"verified"});
          }
          break;
        }
        case "model_cancel_verify":
          if(api.heldFileReply?.kind==="model"&&args.id===api.heldFileReply.id)return false;
          break;
        case "inference_model_lookup":{
          const row=models.find(item=>item.handle===args.modelId);
          if(staleLookup||api.setupRemovedHandle===args.modelId)throw Error("The selected owned entry is no longer present.");
          if(row&&api.holdNextModelLookup){
            api.holdNextModelLookup=false;
            return new Promise(resolve=>{api.completeModelLookup=()=>{
              api.completeModelLookup=null;resolve(row);
            };});
          }
          if(row)return row;
          break;
        }
        case "inference_preset_model_lookup":{
          const {revision,repo,variantId}=args.request??{};
          const row=models.find(item=>item.repo===repo&&item.revision===revision&&item.variant.id===variantId);
          if(api.presetMissing||!row)throw Error("Fixture owned variant no longer present");
          return row;
        }
        case "inference_service_inventory":{
          const retryFixture=runtimeProofFixture==="retry";
          if(retryFixture&&api.failRuntimeDiscovery)throw Error("The fixture runtime inventory could not be read.");
          const setupFixture=runtimeProofFixture==="missing"||retryFixture;
          const receipt={nativeLocalSupported:true,backends:[api.reportBusyRuntime&&api.presetFilePending||setupFixture&&api.setupRuntimeBusy?
            {...artifact,state:"unverified",detail:"Rusty Llama files are already being checked. Try again when that check finishes.",provenance:null,options:[]}:
            setupFixture&&!api.setupRuntimeDetected?
            {...artifact,state:"missing",detail:"The managed Rusty Llama files are not installed.",provenance:null,options:[]}:
            presetFixture||runtimeProofFixture==="detected"||setupFixture?
              {...artifact,state:"detected",detail:"Managed files present. Their contents have not been checked.",provenance:null}:
              artifact,other]};
          if(setupFixture&&api.holdSetupInventory){
            api.holdSetupInventory=false;
            return new Promise(resolve=>{api.completeSetupInventory=()=>{
              api.completeSetupInventory=null;resolve(receipt);
            };});
          }
          return receipt;
        }
        case "inference_runtime_dependencies":{
          if(typeof args.events?.onmessage!=="function")break;
          const id=(++api.reviewOrdinal).toString(16).padStart(32,"0");
          const typed=api.dependencyReceipt??{state:"resolvedAtCheck",missingDependency:null};
          if(api.holdDependency){
            return new Promise((resolve,reject)=>{api.pendingDependency={id,announce:()=>args.events.onmessage({id}),
              finish:()=>resolve(typed),stop:()=>reject("dependencyCheckCanceled")};});
          }
          args.events.onmessage({id});return typed;
        }
        case "inference_runtime_dependencies_cancel":
          return Boolean(api.pendingDependency&&args.id===api.pendingDependency.id);
        case "inference_rocm_dependency_review":{
          if(typeof args.events?.onmessage!=="function")break;
          const id=(++api.reviewOrdinal).toString(16).padStart(32,"0"),typed=api.rocmReceipt;
          if(api.holdRocmReview){
            return new Promise((resolve,reject)=>{api.pendingRocmReview={id,announce:()=>args.events.onmessage({id}),
              finish:()=>resolve(typed),stop:()=>reject("rocmReviewCanceled")};});
          }
          args.events.onmessage({id});return typed;
        }
        case "inference_rocm_dependency_review_cancel":
          return Boolean(api.pendingRocmReview&&args.id===api.pendingRocmReview.id);
        case "inference_rocm_dependency_prepare":
          if(api.rocmReceipt?.installation!=="exactArchivePreparationAvailable"||
            args.id!==api.rocmReceipt.preparationId||api.rocmPreparationConsumed)throw "rocmPreparationReviewRequired";
          api.rocmPreparationConsumed=true;
          return new Promise(resolve=>{api.pendingRocmPreparation={id:args.id,
            finish:result=>resolve({result,installed:false})};});
        case "inference_rocm_dependency_prepare_cancel":
          return Boolean(api.pendingRocmPreparation&&args.id===api.pendingRocmPreparation.id);
        case "inference_rocm_dependency_prepare_discard":
          return Boolean(args.id===api.rocmReceipt?.preparationId);
        case "inference_runtime_verify":{
          if(typeof args.events?.onmessage!=="function")break;
          if(runtimeProofFixture==="detected"||runtimeProofFixture==="retry"){
            const id=(++api.reviewOrdinal).toString(16).padStart(32,"0");
            if(api.runtimeProofMismatch){
              args.events.onmessage({id});
              throw Error(runtimeFileMismatch);
            }
            return fileCheckReply("runtime",args.events,id,{...artifact,detail:runtimeFileReceipt});
          }
          if(!presetFixture)break;
          const id=(api.presetFileOrdinal=(api.presetFileOrdinal??0)+1).toString(16).padStart(32,"0");
          if(api.presetRuntimeUnavailable)throw Error("The test runtime files are no longer available.");
          const verified={...artifact,provenance:{...artifact.provenance,
            revision:api.presetRuntimeRevision??artifact.provenance.revision,
            artifactSha256:api.presetRuntimeDigest??artifact.provenance.artifactSha256},
            options:artifact.options.map(option=>option.key==="cpuThreads"&&api.presetOptionMax?{...option,max:api.presetOptionMax}:option)};
          if(api.holdPresetCheck)return new Promise(resolve=>{
            api.presetFilePending={id,sendId:()=>args.events.onmessage({id}),finish:()=>{api.presetFilePending=null;resolve(verified);}};
          });
          args.events.onmessage({id});
          return verified;
        }
        case "inference_runtime_cancel":
          if(api.heldFileReply?.kind==="runtime"&&args.id===api.heldFileReply.id)return false;
          if(!presetFixture||args.id!==api.presetFilePending?.id)break;
          return true;
        case "inference_service_status":
          if(api.emptyNextServiceStatus){
            api.emptyNextServiceStatus=false;
            return null;
          }
          if(holdServiceStatus){
            holdServiceStatus=false;
            return new Promise((_,reject)=>{api.rejectServiceStatus=reject;});
          }
          return observation();
        case "inference_service_watch":
          if(api.watch||typeof args.events?.onmessage!=="function")break;
          api.watch=args.events;
          if(settledBeforeWatch)cleanupPending=false;
          if(holdWatchReply){
            const initial=observation();
            return new Promise(resolve=>{api.replyWatch=()=>{api.replyWatch=null;resolve(initial);};});
          }
          return observation();
        case "inference_service_review":{
          if(!models.some(item=>item.handle===args.request.modelId))break;
          api.reviewId=(++api.reviewOrdinal).toString(16).padStart(32,"0");
          const receipt={reviewId:api.reviewId,effectiveSettings:presetFixture?{cpuThreads:8,...args.request.settings}:args.request.settings,memory:{
            modelFileBytes:freshStarter?starterVariant.bytes:3489660928,hostAvailableBytes:19864223744,cgroupHeadroomBytes:null,cgroupState:"noVisibleLimit",requiresAcknowledgement:false}};
          if(api.holdNextServiceReview){
            api.holdNextServiceReview=false;
            return new Promise(resolve=>{api.finishHeldServiceReview=()=>{api.finishHeldServiceReview=null;resolve(receipt);};});
          }
          return receipt;
        }
        case "inference_service_start":
          if(!api.watch||args.consent?.confirmed!==true||args.consent.reviewId!==api.reviewId||args.consent.memoryAcknowledged!==false||
            Object.hasOwn(args,"events")||args.request.backend!=="rustyLlama"||
            !models.some(item=>item.handle===args.request.modelId))break;
          lastLaunchRequest=args.request;
          return new Promise((resolve,reject)=>{api.start={resolve,reject,request:args.request};});
        case "inference_service_stop":
          if(args.id!==current?.id||current.phase!=="ready")break;
          if(api.rejectNativeStop)throw Error("The fixture Stop reply was lost.");
          if(api.holdRejectedNativeStop)return new Promise((_,reject)=>{
            api.rejectHeldNativeStop=()=>{
              api.rejectHeldNativeStop=null;
              reject(Error("The fixture Stop reply was lost."));
            };
          });
          if(api.holdNativeStop){
            const raw=service(api.holdNativeStop,current.revision+1,current.modelId);
            return new Promise(resolve=>{api.replyNativeStop=()=>{api.replyNativeStop=null;resolve(raw);};});
          }
          const stopping=service("stopping",current.revision+1,current.modelId);
          current=stopping;api.watch.onmessage(stopping);return stopping;
        case "inference_chat_begin": {
          if(args.request.serviceId!==current?.id||current.phase!=="ready"||Object.hasOwn(args.request,"url"))break;
          const compact=args.context;
          if(compactionFixture&&chatId){
            if(detachedOrdinary?.id===chatId)throw Error("Finish or cancel the current chat request first.");
            break;
          }
          if(compact&&(!compactionFixture||!["measure","sendReviewed"].includes(compact.kind)))break;
          if(api.checkChatEnvelope&&!compact) {
            const encoded=new TextEncoder().encode(JSON.stringify({model:"fixture-owner",messages:args.request.messages,
              stream:true,n:1,max_tokens:args.request.settings.maxTokens??512,temperature:args.request.settings.temperature}));
            if(encoded.byteLength>2*1024*1024) {
              const message="The encoded local chat exceeds the 2 MiB request envelope. Shorten the history; no response was generated.";
              if(api.holdNextEnvelopeFailure) {
                api.holdNextEnvelopeFailure=false;
                return new Promise((_,reject)=>{api.failHeldEnvelope=()=>{
                  api.failHeldEnvelope=null;reject(message);
                };});
              }
              throw message;
            }
          }
          measurement=compact?.kind==="measure";
          chatId="chat-"+String(++chatOrdinal).padStart(32,"0");
          const reservation={requestId:chatId};
          if(holdNextChatBegin||(compact?.kind==="measure"&&api.holdContextBegin)){
            holdNextChatBegin=false;api.holdContextBegin=false;
            return new Promise(resolve=>{api.resolveContextBegin=()=>{api.resolveContextBegin=null;resolve(reservation);};});
          }
          return reservation;
        }
        case "inference_chat_stream":
          if(args.requestId!==chatId||api.stream||typeof args.events?.onmessage!=="function")break;
          if(measurement&&nextUnclaimedMeasure){
            nextUnclaimedMeasure=false;
            return new Promise((_,reject)=>{heldUnclaimed={id:chatId,reject,cancel:null};});
          }
          return new Promise((resolve,reject)=>{api.stream={resolve,reject,events:args.events};});
        case "inference_chat_cancel":
          if(args.requestId!==chatId)return "notActive";
          if(detachedOrdinary?.id===args.requestId) {
            if(detachedOrdinary.stop)throw Error("The old Stop was dispatched twice.");
            return new Promise((resolve,reject)=>{detachedOrdinary.stop={resolve,reject};});
          }
          if(loseNextChatCancel){
            loseNextChatCancel=false;
            throw Error("The fixture Cancel did not reach native.");
          }
          if(api.stream)return "stopRequested";
          if(heldUnclaimed?.id===chatId){
            chatId=null;
            return new Promise(resolve=>{heldUnclaimed.cancel=resolve;});
          }
          if(compactionFixture)chatId=null;
          return "releasedBeforeStream";
        case "inference_tuning_inventory": {
          if(current?.phase==="ready"||current?.phase==="stopping")return {targets:[],profiles:[],unavailable:"activeService"};
          if(current?.phase==="stopped")baseline=true;
          if(!baseline)return {targets:[],profiles:[],unavailable:"readyBaselineRequired"};
          tuningTarget??={id:"owned-inference-benchmark",backend:"llamaCpp",model:activeModel.repo,
            runtime:example?"Owner fork (sample)": "Pinned runtime fixture",
            device:example?"Example local workstation":"Observed fixture device",maxContextTokens:4096,modelFileBytes:128*1048576,
            ...tuningContextFixture,
            fingerprint:{modelReceiptSha256:example?"3f41baf303e966c48d451568bd38c2653315f84687ab2674af7b7f642ce17410":"4".repeat(64),
              runtimeSha256:"5".repeat(64),hardwareSha256:"6".repeat(64),environmentSha256:"7".repeat(64)},
            baseline:example||profileFocusFixture?threadProfile(8):{settings:[]},
            parameters:example||profileFocusFixture?[{parameter:"cpuThreads",values:[4,6,8]}]:[]};
          if(profileFocusFixture&&profileState===undefined)profileState={targetId:tuningTarget.id,
            fingerprint:tuningTarget.fingerprint,active:threadProfile(6),canRevert:true};
          const receipt={targets:[tuningTarget],profiles:profileState?.active?[profileState]:[],unavailable:null};
          if(!api.holdTuningInventory)return receipt;
          api.holdTuningInventory=false;
          return new Promise((resolve,reject)=>{
            api.finishTuningInventory=outcome=>{
              api.finishTuningInventory=null;
              if(outcome==="failed")reject(Error("Fixture inventory could not be read."));
              else if(outcome==="empty")resolve({targets:[],profiles:[],unavailable:"readyBaselineRequired"});
              else if(outcome==="same")resolve(receipt);
              else reject(Error("Unexpected fixture inventory outcome."));
            };
          });
        }
        case "inference_tuning_preview": {
          const {targetId,search,workload}=args.request;
          if(!tuningTarget||targetId!==tuningTarget.id||!Number.isSafeInteger(workload?.promptTokens)||
            !Number.isSafeInteger(workload?.generateTokens)||
            workload.promptTokens+workload.generateTokens>=tuningTarget.maxContextTokens)break;
          const cases=[{kind:"baseline",profile:tuningTarget.baseline}];
          if(search.kind!=="baseline") {
            if(!(example||profileFocusFixture)||search.kind!=="sweep"||search.parameter!=="cpuThreads"||search.alternatives.length!==1||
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
        case "inference_tuning_profile_preview": {
          const request=args.request;
          const measured=request?.kind==="useCandidate"&&request.runId===plan?.id&&request.caseIndex===1&&
            plan?.cases[1]?.kind==="candidate";
          if(!profileFocusFixture) {
            if(!example||!measured)break;
            return {id:"sample-profile-review",target:tuningTarget,before:tuningTarget.baseline,after:plan.cases[1].profile};
          }
          const revert=request?.kind==="revert"&&request.targetId===tuningTarget?.id&&profileState?.canRevert===true;
          if(!(measured||revert))break;
          const reviewed={id:"fixture-profile-"+(++profileOrdinal),target:tuningTarget,before:profileState?.active??null,
            after:revert?null:plan.cases[1].profile};
          return new Promise(resolve=>pendingProfileReads.set(reviewed.id,()=>{
            profilePlan=reviewed;
            resolve(reviewed);
          }));
        }
        case "inference_tuning_profile_apply": {
          if(!profileFocusFixture||!profilePlan||args.planId!==profilePlan.id||args.confirmed!==true||
            Object.keys(args).length!==2||api.finishProfileApply)break;
          const approved=profilePlan;
          profilePlan=null;
          return new Promise(resolve=>{
            api.finishProfileApply=()=>{
              api.finishProfileApply=null;
              const active=approved.after;
              profileState={targetId:approved.target.id,fingerprint:approved.target.fingerprint,active,canRevert:active!==null};
              resolve(profileState);
            };
          });
        }
        case "inference_eval_preview":{
          const {targetId,repeats}=args.request;
          if(!evalSuite||evalRun||tuningTarget?.id!==targetId||!evalSuite.repeats.includes(repeats))break;
          const tasksPerRound=evalSuite.tasks.length,requests=tasksPerRound*repeats;
          return evalReview={id:"eval-"+"e".repeat(32),target:tuningTarget,repeats,requests,tasksPerRound,
            suiteVersion:evalSuite.version,suiteSha256:evalSuite.sha256,tasks:evalSuite.tasks,
            framing:"reviewedChatMl",outputTokenBudgetPerRequest:512,maxOperationSeconds:180+45*(requests+1)+8,
            modelVariant:{repository:"example/QA-Only",revision:"a".repeat(40),entryFile:"qa-Q4_K_M.gguf",
              fileCount:1,filenameQuantization:"Q4_K_M"},
            memory:{modelFileBytes:tuningTarget.modelFileBytes,hostAvailableBytes:4*1024**3,cgroupHeadroomBytes:null,
              cgroupState:"noVisibleLimit",requiresAcknowledgement:false},comparableHostAvailable:true};
        }
        case "inference_eval_run":{
          const {reviewId,events,memoryAcknowledged,confirmed}=args;
          if(!evalReview||evalRun||evalReview.id!==reviewId||memoryAcknowledged!==false||confirmed!==true||
            typeof events?.onmessage!=="function")break;
          const review=evalReview;evalReview=null;
          return new Promise(resolve=>{
            evalRun={review,events,resolve};
            events.onmessage({id:reviewId,stage:"running",total:review.requests,recorded:1});
          });
        }
        case "inference_eval_history":{
          const {before,compareTo}=args.request;
          if(readNativeHistory&&before===null&&compareTo===null)return readNativeHistory;
          if(!evalSuite||before!==null||compareTo!==null&&compareTo!==savedEval?.id)break;
          const score=savedEval?.cases.reduce((count,c)=>count+c.reading.score.checks,0);
          return {suite:evalSuite,page:{reports:savedEval?[savedEval]:[],before:null,excludedReceipts:0,comparisonIssue:null,
            ranking:compareTo?{cohortAnchor:compareTo,matchingCompleteRuns:1,excludedReceipts:0,
              entries:[{id:savedEval.id,model:savedEval.model,modelVariant:savedEval.modelVariant,
                modelSha256:savedEval.identity.modelSha256,passed:score,checks:score}]}:null}};
        }
        case "inference_tuning_run":
          if(!plan||args.planId!==plan.id||args.confirmed!==true||args.memoryAcknowledged!==false||typeof args.progress?.onmessage!=="function")break;
          return new Promise((resolve,reject)=>{api.run={resolve,reject,progress:args.progress};});
      }
      throw Error("Missing or malformed fixture IPC: "+name);
    }}};
  },{catalog,system,serviceID,ready,observedTuning,staleLookup,tuneReady,tuningContextFixture,evaluationFixture:evaluationFixture?reviewRoster:null,readNativeHistory:readNativeHistory?nativeListing:null,example:workedExample?example:null,presetFixture,profileFocusFixture,
    runtimeProofFixture,runtimeFileReceipt,runtimeFileMismatch,cleanupLocked,cleanupPending,holdWatchReply,settledBeforeWatch,nativeSupport,compactionFixture,cliAvailable,cpuLaunchFixture,freshStarter,starterFixture,deferStartup});
  if(process.env.AXE_CORE)await page.addInitScript({path:process.env.AXE_CORE});
  await page.goto(origin+"/#"+route);
  try {
    if (deferStartup) await page.waitForFunction(()=>typeof window.inferenceQa.finishStartup==="function");
    else await page.waitForFunction(()=>window.inferenceQa.calls.some(([key])=>key==="ui_ready"));
  }
  catch {throw Error("The actual desktop startup did not finish: "+JSON.stringify({system,route,errors:observed.errors,
    ipc:await page.evaluate(()=>window.inferenceQa?.calls),status:await page.locator("#announcement").textContent()}));}
  result.browserSandbox??=await witnessFixtureSandbox();
  await settle(page);
  return observed;
}

async function choose(page,route){
  const picker=slot(page);
  await page.getByRole("link",{name:"Preferences",exact:true}).focus();
  await page.keyboard.press("Tab");
  assert.equal(await picker.evaluate(node=>document.activeElement===node),true,
    route+": Tab reached the inference disclosure.");
  await page.keyboard.press("Space");
  assert.equal(await picker.evaluate(node=>node.parentElement.open),true,
    route+": Space opened the focused inference disclosure.");
  const links=page.locator(".inference-nav-panel [data-route]");
  assert.deepEqual(await links.evaluateAll(nodes=>nodes.map(node=>node.dataset.route)),targets);
  for(let index=0;index<=targets.indexOf(route);index++)await page.keyboard.press("Tab");
  assert.equal(await page.evaluate(()=>document.activeElement.dataset.route),route,
    route+": trusted Tab reached the intended inference link.");
  await page.keyboard.press("Enter");
  await page.waitForFunction(route=>location.hash==="#"+route,route);
  assert.equal(await picker.evaluate(node=>node.parentElement.open),false,
    route+": activating the inference link closed its disclosure.");
}
const profileRead="inference_tuning_profile_preview",profileWrite="inference_tuning_profile_apply";
const revertRequest={kind:"revert",targetId:"owned-inference-benchmark"};
const candidateRequest={kind:"useCandidate",runId:"approved-fixture-plan",caseIndex:1};
const profileFixtures={route:"tuning",tuneReady:true,profileFocusFixture:true};
const focused=locator=>locator.evaluate(node=>document.activeElement===node);
async function focusRailFromTuning(page) {
  const rail=role(page,"Preferences","link");
  // Use trusted sequential navigation, not a locator that silently refocuses
  // after the delayed result. Cap traversal so changed tab order fails clearly.
  for(let index=0;index<18&&!await focused(rail);index++)await page.keyboard.press("Shift+Tab");
  assert.equal(await focused(rail),true,"Keyboard focus reached the real global navigation.");
  return rail;
}
async function traceFocus(page) {
  await page.evaluate(()=>{
    const api=window.inferenceQa;
    if(!api.focusTrace){
      const key=node=>node?.id||node?.dataset?.tuningAction||node?.dataset?.route||null;
      document.addEventListener("focusin",event=>api.focusTrace.push(["in",key(event.target)]));
      document.addEventListener("focusout",event=>api.focusTrace.push(["out",key(event.target),key(event.relatedTarget)]));
    }
    api.focusTrace=[];
  });
}
const focusTrace=page=>page.evaluate(()=>window.inferenceQa.focusTrace);
async function beginProfileRead(page,origin,ordinal,request) {
  await origin.press("Enter");
  const id="fixture-profile-"+ordinal;
  await page.waitForFunction(id=>window.inferenceQa.hasProfileRead(id),id);
  await text(page,"Preparing profile review…").waitFor();
  assert.equal(await origin.evaluate(node=>node===document.activeElement&&!node.disabled&&
    node.getAttribute("aria-disabled")==="true"),true);
  assert.deepEqual((await calls(page,profileRead)).at(-1),[profileRead,{request}]);
  await page.keyboard.press("Enter");
  assert.equal((await calls(page,profileRead)).length,ordinal,"Pending key repetition sends no second preview.");
  return id;
}
async function dismissProfileReview(page,origin,action) {
  await traceFocus(page);
  await page.keyboard.press("Escape");
  await page.locator("#tuning-review").waitFor({state:"hidden"});
  assert.equal(await focused(origin),true);
  assert.deepEqual(await focusTrace(page),[["out","tuning-review-title",action],["in",action]],
    "Removing the review transfers focus directly to the exact originating action.");
}
async function beginProfileApply(page,confirm,id,expected) {
  const result=page.locator("#tuning-profile-result");
  await confirm.focus();
  await traceFocus(page);
  await page.keyboard.press("Enter");
  await page.waitForFunction(()=>typeof window.inferenceQa.finishProfileApply==="function");
  assert.equal(await result.getAttribute("role"),"status");
  assert.equal(await result.getAttribute("tabindex"),"-1");
  assert.equal(await result.textContent(),expected);
  assert.equal(await focused(result),true);
  assert.deepEqual(await focusTrace(page),[["out","confirm","tuning-profile-result"],["in","tuning-profile-result"]],
    "Move directly to the persistent status before removing the focused Confirm button.");
  await page.keyboard.press("Enter");
  assert.deepEqual((await calls(page,profileWrite)).at(-1),[profileWrite,{planId:id,confirmed:true}]);
  return result;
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
async function compactServiceGeometry(page,system) {
  const nodes=Object.freeze({
    chrome:".chrome",nav:".navigation",scope:".chrome-scope",inference:"#inference-nav > summary",
    chromeLabel:'.navigation [data-route="overview"]',
    title:".page-head h1",intro:".page-head p:not(.eyebrow)",target:".inference-service-target",
    targetState:"#inference-service-target-state",launch:".inference-service-launch",
    launchIntro:"#inference-launch-intro",inventory:"#inference-inventory-status",form:"#inference-launch-form",runtime:"#inference-backend"
  });
  const layout=await page.evaluate(async selectors=>{
    await document.fonts.ready;
    const round=value=>Math.round(value*100)/100;
    const boxes=Object.fromEntries(Object.entries(selectors).map(([name,selector])=>{
      const node=document.querySelector(selector),rect=node?.getBoundingClientRect();
      if(!node)return [name,null];
      const font=getComputedStyle(node);
      return [name,{top:round(rect.top),bottom:round(rect.bottom),width:round(rect.width),height:round(rect.height),
        font:font.fontFamily,size:font.fontSize,line:font.lineHeight}];
    }));
    return {width:innerWidth,viewport:innerHeight,scale:visualViewport?.scale??1,devicePixelRatio,
      scrollY:round(scrollY),scrollX:round(scrollX),runtime:boxes.runtime,boxes};
  },nodes);
  const actualFonts={};
  if(engine==="chromium") {
    let cdp;
    try {
      cdp=await page.context().newCDPSession(page);
      await cdp.send("DOM.enable");await cdp.send("CSS.enable");
      const {root}=await cdp.send("DOM.getDocument",{depth:0});
      for(const key of ["chromeLabel","inference","title","intro","targetState","launchIntro","inventory"]) {
        const {nodeId}=await cdp.send("DOM.querySelector",{nodeId:root.nodeId,selector:nodes[key]});
        if(!nodeId)continue;
        const {fonts}=await cdp.send("CSS.getPlatformFontsForNode",{nodeId});
        actualFonts[key]=fonts.slice(0,4).map(font=>({family:font.familyName.slice(0,80),glyphs:font.glyphCount}));
      }
    } catch { /* Chromium debug protocol is optional diagnostic evidence only. */ }
    finally {if(cdp)await cdp.detach().catch(()=>{});}
  }
  return {...layout,browser:result.version,platform:{os:process.platform,version:release(),arch:process.arch,target:system},actualFonts};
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
  await testPlaygroundCompaction({test,role,text,calls,fire,expectCalls,settle});
  await testSavedPresets({test,open,choose,role,text,model,calls,layout,snap,origin,selectedID,verifiedName});
  await test("playground-reservation-rejection-does-not-fill-the-conversation",{route:"playground",ready:true},async ({page})=>{
    const editor=prompt(page), send=task(page);
    const error=page.locator("#inference-chat-error"), feed=page.locator("#inference-chat-transcript");
    const row=role=>feed.locator('[data-role="'+role+'"]');
    const begins="inference_chat_begin", streams="inference_chat_stream", cancels="inference_chat_cancel";
    const refused="The encoded local chat exceeds the 2 MiB request envelope. Shorten the history; no response was generated.";
    await page.getByText(/Inference-Fixture-25.*Ready for prompts/).waitFor();
    await page.evaluate(()=>{window.inferenceQa.checkChatEnvelope=true;});
    await text(page,"Response settings for this request").press("Enter");
    const maximum=role(page,"Maximum response tokens","spinbutton");
    const temperature=role(page,"Temperature","spinbutton");
    await maximum.fill("8");await temperature.fill("0.25");
    const limit=1024*1024, oversized=String.fromCharCode(92).repeat(limit), settings={maxTokens:8,temperature:0.25};
    await editor.fill(oversized);
    for(let index=1;index<=4;index++){
      assert.equal(await send.getAttribute("aria-disabled"),"false");
      await send.press("Enter");
      await expectCalls(page,begins,index);
      await error.filter({hasText:refused}).waitFor();
      assert.equal(await error.textContent(),refused);
      assert.equal(await editor.evaluate((node,bytes)=>node.value.length===bytes&&!node.value.replaceAll(String.fromCharCode(92),""),limit),true);
      assert.equal(await row("user").count(),0);
      assert.equal(await row("assistant").count(),0);
      assert.deepEqual(await calls(page,streams),[]);
      assert.deepEqual(await calls(page,cancels),[]);
    }
    assert.deepEqual(await calls(page,begins),Array.from({length:4},()=>[begins,{request:{
      serviceId:serviceID,messages:[{role:"user",characters:limit}],settings}}]));

    await page.evaluate(()=>{window.inferenceQa.holdNextEnvelopeFailure=true;});
    await send.press("Enter");
    await page.waitForFunction(()=>!!window.inferenceQa.failHeldEnvelope);
    const edited="A shorter question I intentionally edited.";
    await editor.fill(edited);
    await fire(page,"failHeldEnvelope");
    await error.filter({hasText:refused}).waitFor();
    assert.equal(await editor.inputValue(),edited);
    await text(feed,"Desktop did not send this prompt for generation. It was kept here because you changed the draft.").waitFor();
    assert.equal(await row("user").count(),1);
    assert.equal(await maximum.inputValue(),"8");
    assert.equal(await temperature.inputValue(),"0.25");
    assert.deepEqual(await calls(page,streams),[]);
    assert.deepEqual(await calls(page,cancels),[]);
    await send.press("Enter");
    await expectCalls(page,streams,1);
    assert.deepEqual((await calls(page,begins)).at(-1),[begins,{request:{serviceId:serviceID,
      messages:[{role:"user",content:edited}],settings}}]);
    await fire(page,"chat","start");
    await fire(page,"chat","delta","A completed local fixture response.");
    await fire(page,"chat","done",null,"stop");
    await text(feed,"A completed local fixture response.").waitFor();
    await text(page,"Response finished.").waitFor();

    await editor.fill("One more local question.");
    await send.press("Enter");
    await expectCalls(page,streams,2);
    assert.deepEqual((await calls(page,begins)).at(-1),[begins,{request:{serviceId:serviceID,messages:[
      {role:"user",content:edited},{role:"assistant",content:"A completed local fixture response."},
      {role:"user",content:"One more local question."}],settings}}]);
    await fire(page,"chat","start");
    await fire(page,"chat","delta","An actual partial fixture response.");
    await fire(page,"chat","failed");
    await text(feed,"An actual partial fixture response.").waitFor();
    await text(feed,"Partial response. It will not be sent as conversation history.").waitFor();
    assert.equal(await row("user").count(),3);
    assert.equal(await row("assistant").count(),3);
    assert.equal((await calls(page,begins)).length,7,"Only the seven deliberate submissions may reserve.");
    assert.deepEqual(await calls(page,cancels),[]);
  });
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
    assert.equal(await text(dialog,"Save these launch choices as a preset").evaluate(node=>node===document.activeElement),true);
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

  for(const scenario of [
    {mode:"failed",width:600,height:480,forced:"active"},
    {mode:"empty",width:1440,height:900},
  ]){
    const {mode}=scenario;
    await test("services-keyboard-pager-"+mode,{route:"services",...scenario},async ({page})=>{
      const read="model_list_owned",next=role(page,"Next model page"),previous=role(page,"Previous model page");
      const refresh=role(page,"Refresh inventory"),picker=model(page),help=page.locator("#inference-model-help");
      const cursor="gguf-"+"18".padStart(64,"0");
      const begin=async (origin,reads)=>{
        await origin.and(page.locator("button:enabled:not([aria-disabled=true])")).waitFor();
        await page.evaluate(()=>{window.inferenceQa.holdServiceModelPage=true;});
        await origin.press("Enter");
        await page.waitForFunction(()=>typeof window.inferenceQa.finishServiceModelPage==="function");
        assert.equal(await origin.evaluate(el=>el===document.activeElement&&!el.disabled&&
          el.getAttribute("aria-disabled")==="true"&&getComputedStyle(el).cursor==="not-allowed"),true);
        await page.keyboard.press("Enter");
        assert.equal((await calls(page,read)).length,reads,"An occupied pager can't submit again.");
      };
      await expectCalls(page,read,1);
      await next.waitFor();
      await begin(next,2);
      await fire(page,"finishServiceModelPage",mode);
      if(mode==="failed"){
        await help.filter({hasText:"The fixture local model page could not be read."}).waitFor();
        assert.equal(await refresh.evaluate(el=>el===document.activeElement&&
          el.getAttribute("aria-describedby")==="inference-model-help"),true);
        assert.equal(await next.isHidden(),true);
        await page.keyboard.press("Enter");
      }else{
        await help.filter({hasText:"No model receipts are listed on this page."}).waitFor();
        assert.equal(await previous.evaluate(el=>el===document.activeElement&&!el.disabled),true);
        assert.equal(await next.isDisabled(),true);
        await begin(previous,3);
        await fire(page,"finishServiceModelPage","healthy");
      }
      await text(page,"Page 1 · 24 listed model receipts").waitFor();
      assert.equal(await refresh.getAttribute("aria-describedby"),null);
      if(mode==="empty")assert.equal(await picker.evaluate(el=>el===document.activeElement&&!el.disabled),true);
      assert.deepEqual(await calls(page,read),[null,cursor,null].map(cursor=>[read,{request:{cursor}}]));

      // A separate healthy completion proves explicit navigation still works
      // and a user who left the originating control is not moved back.
      await begin(next,4);
      await page.keyboard.press("Shift+Tab");
      const kept=await page.evaluateHandle(()=>document.activeElement);
      assert.equal(await kept.evaluate(el=>el!==document.body&&el.id!=="inference-next-models"),true);
      await fire(page,"finishServiceModelPage","healthy");
      await text(page,"Page 2 · 1 listed model receipts").waitFor();
      assert.equal(await kept.evaluate(el=>el===document.activeElement),true);
      await kept.dispose();
      const cursors=[null,cursor,null,cursor];
      if(mode==="empty"){
        await begin(previous,5);
        await fire(page,"observeEarlierCleanupForPager");
        await role(page,"Confirming earlier inference cleanup","heading").waitFor();
        assert.equal(await previous.evaluate(el=>el===document.activeElement&&!el.disabled&&el.getAttribute("aria-disabled")==="true"),true);
        await page.keyboard.press("Enter");
        assert.equal((await calls(page,read)).length,5);
        await fire(page,"finishServiceModelPage","healthy");
        await text(page,"Page 1 · 24 listed model receipts").waitFor();
        assert.equal(await refresh.evaluate(el=>el===document.activeElement&&!el.disabled),true);
        assert.equal(await picker.isDisabled(),true);
        assert.equal(await role(page,"Review service launch").isDisabled(),true);
        cursors.push(null);
      }
      assert.deepEqual(await calls(page,read),cursors.map(cursor=>[read,{request:{cursor}}]));
      assert.deepEqual((await calls(page)).filter(([name])=>/^(model_verify|model_download|inference_service_review|inference_service_start)$/.test(name)),[]);
    });
  }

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
  await test("first-answer-route-load-is-scoped",{route:"guide",width:600},async ({page,requests})=>{
    assert.equal(requests.includes("/first-answer.mjs"),false,"Reading the stack guide does not load optional lessons.");
    const link=role(page,"First-answer walkthrough","link");
    const open=async()=>{
      await page.getByRole("combobox",{name:/^Guide step [1-4] of 4$/}).press("End");
      await link.press("Enter");
    };
    let release;
    const hold=new Promise(resolve=>{release=resolve;});
    await page.route("**/first-answer.mjs",async request=>{await hold;await request.fallback();});
    await open();
    await text(page,"Opening the optional walkthrough…").waitFor();
    await role(page,"Workspace","link").press("Enter");
    await head(page,"Control room").waitFor();
    const loaded=page.waitForResponse(response=>response.url().endsWith("/first-answer.mjs"));
    release();await loaded;await settle(page);
    assert.equal(await head(page,"Control room").count(),1,"A late guide module cannot repaint the route just opened.");
    await role(page,"Guided setup","link").press("Enter");
    await link.press("Enter");
    await role(page,"Check available runtimes","link").waitFor();
    assert.equal(requests.filter(path=>path==="/first-answer.mjs").length,1);
  });
  await test("first-answer-unavailable-resource",{route:"guide",width:600},async ({page})=>{
    await page.route("**/first-answer.mjs",request=>request.abort());
    await page.getByRole("combobox",{name:/^Guide step [1-4] of 4$/}).press("End");
    await role(page,"First-answer walkthrough","link").press("Enter");
    await head(page,"Your first local answer").waitFor();
    await text(page,"The first-answer guide could not open. Reopen Rusty Stack to try again.").waitFor();
    assert.equal(await page.evaluate(()=>document.activeElement.id),"view");
    assert.deepEqual((await calls(page)).filter(([name])=>name.startsWith("inference_")),[]);
    await role(page,"Guided setup","link").press("Enter");
    await head(page,"Guided setup").waitFor();
    await page.locator("#host-guide-step").getByText("Install the stack", {exact:true}).waitFor({state:"attached"});
    assert.equal(await page.locator("#host-guide-step").inputValue(),"3","The original guide remains usable and at the same step.");
  });
  for(const [width,textSize] of [[1440,100],[600,100],[300,100],[300,200]]) {
    const label="first-answer-path-"+width+(textSize>100?"-enlarged":"");
    await test(label,{route:"guide",width,height:width===1440?900:480,dpr:width===300?2:1,
      forced:width===300?"active":"none",workedExample:true,cpuLaunchFixture:width===600,textSize},async ({page})=>{
      const link=(name)=>role(page,name,"link");
      const walkthrough=()=>link("First-answer walkthrough");
      const picker=page.getByRole("combobox",{name:/^Guide step [1-4] of 4$/});
      const appOperations=async()=> (await calls(page)).filter(([name])=>/^(inference_|model_|open_host_terminal)/.test(name));
      const currentStep=()=>page.locator("#guide-step-title");
      await currentStep().waitFor();
      assert.equal(await walkthrough().count(),0,"The first stack lesson is unchanged.");
      if(width===1440)await page.locator('.step-link[data-step="3"]').press("Enter");
      else await picker.press("End");
      await link("First-answer walkthrough").waitFor();
      assert.equal(await currentStep().textContent(),"Install the stack");
      const before=await page.evaluate(()=>localStorage.getItem("rusty-stack.guide.v2.linux"));
      assert.ok(before&&JSON.parse(before).step===3,"The four-step guide remains independent.");
      await walkthrough().press("Enter");
      await head(page,"Your first local answer").waitFor();
      const first=role(page,"Check runtime dependencies");
      await first.waitFor();
      const start=await page.evaluate(()=>{
        const control=document.querySelector('[data-dependency-check]'), title=document.querySelector(".first-answer-lesson h2");
        const bounds=control.getBoundingClientRect(), name=title.getBoundingClientRect();
        return {viewport:innerHeight,buttonTop:bounds.top,buttonBottom:bounds.bottom,labelBottom:name.bottom,
          focus:document.activeElement.id,main:document.querySelector("main").getAttribute("aria-label")};
      });
      result.geometry[label]=start;
      assert.equal(start.focus,"view");
      assert.equal(start.main,"Your first local answer");
      assert.equal(await link("Guided setup").getAttribute("aria-current"),"location");
      assert.deepEqual(await appOperations(),[]);
      assert.equal(await page.getByRole("list",{name:"First answer steps"}).getByRole("listitem").count(),4);
      await page.keyboard.press("Tab");
      assert.equal(await first.evaluate(node=>{
        const bounds=node.getBoundingClientRect();
        return node===document.activeElement&&bounds.top>=0&&bounds.bottom<=innerHeight;
      }),true,"Keyboard focus brings the whole primary action into view, including at enlarged text.");
      if(width===600)assert.ok(start.buttonTop>=0&&start.buttonBottom<=480,"First real instruction and action fit the desktop minimum.");
      await layout(page,label);
      await snap(page,label);
      const recovery=text(page,"If verification is unavailable or fails");
      await recovery.press("Enter");
      const visibleCta=page.locator(".first-answer-steps details[open]").getByRole("link",{name:"open the Rusty Llama installer"});
      await visibleCta.waitFor();
      const indicator=await recovery.evaluate(node=>{
        const style=getComputedStyle(node,"::before");
        return [document.activeElement===node,node.parentElement.open,node.getBoundingClientRect().height,
          style.content,style.borderInlineEndStyle,style.borderInlineEndColor===getComputedStyle(node).color];
      });
      assert.equal(indicator[0],true);
      assert.equal(indicator[1],true);
      assert.ok(indicator[2]>=24);
      assert.ok(indicator[3]==='""'&&indicator[4]==="solid"&&indicator[5], "The native disclosure has a monochrome, glyph-free marker.");
      await layout(page,label+" recovery");
      await snap(page,label+"-recovery");
      await recovery.press("Enter");
      await link("Back to the stack guide").press("Enter");
      await head(page,"Guided setup").waitFor();
      assert.equal(await currentStep().textContent(),"Install the stack");
      assert.equal(await page.evaluate(()=>localStorage.getItem("rusty-stack.guide.v2.linux")),before);
      assert.deepEqual(await appOperations(),[]);
      if(width!==600)return;

      // No model fetch or service activation on entry. Exercise the actual
      // destinations, not test-side navigate() or implicit setup.
      await walkthrough().press("Enter");
      await link("Check available runtimes").press("Enter");
      await head(page,"Inference services").waitFor();
      await role(page,"Refresh inventory").waitFor();
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      await walkthrough().press("Enter");
      const gated=role(page,"Continue with checked runtime");
      assert.equal(await gated.getAttribute("aria-disabled"),"true");
      await first.press("Enter");await page.locator('[data-dependency-model][aria-disabled="false"]').waitFor();
      await gated.press("Enter");
      await head(page,"Model marketplace").waitFor();
      assert.deepEqual(await calls(page,"model_search"),[]);
      await link("Open model library").press("Enter");
      await head(page,"Model library").waitFor();
      await role(page,"Next page").press("Enter");
      const row=page.locator("[data-model-owned]").filter({hasText:example.repo});
      await role(row,"Verify files").press("Enter");
      await role(row,"Choose for Services").press("Enter");
      const review=role(page,"Review service launch");
      await review.waitFor();
      await page.waitForFunction(handle=>document.querySelector("#inference-launch-model")?.value===handle,example.handle);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      const cpuReview=role(page,"Review CPU-only launch");
      const gpu=role(page,"GPU layers","spinbutton");
      const dialog=role(page,"Review service launch","dialog");
      const approved=dialog.locator("#inference-review-start:enabled");
      await text(page,"Advanced service settings").press("Enter");
      await gpu.fill("8");
      await review.press("Enter");await approved.waitFor();
      assert.equal(await text(dialog,"Compute devices").count(),0);
      assert.deepEqual((await calls(page,"inference_service_review"))[0][1].request.settings,{gpuLayers:8});
      await page.keyboard.press("Escape");
      assert.equal(await review.evaluate(node=>document.activeElement===node),true);
      await cpuReview.press("Enter");await approved.waitFor();
      await text(dialog,"CPU only. This Rusty Llama build still needs its ROCm libraries to start.").waitFor();
      const reviewed=(await calls(page,"inference_service_review"))[1][1].request;
      assert.equal(reviewed.modelId,example.handle);
      assert.deepEqual(reviewed.settings,{gpuLayers:0});
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      await page.keyboard.press("Escape");
      assert.equal(await cpuReview.evaluate(node=>document.activeElement===node),true);
      assert.equal(await gpu.inputValue(),"8","A CPU review must not write the ordinary launch draft.");
      await cpuReview.press("Enter");await approved.waitFor();
      await role(dialog,"Start local service").press("Enter");
      await expectCalls(page,"inference_service_start",1);
      const [[,startArgs]]=await calls(page,"inference_service_start");
      assert.deepEqual(startArgs.request,reviewed);
      assert.equal(startArgs.consent.confirmed,true);
      await fire(page,"resolveLaunch");
      await text(page,"Ready for requests").waitFor();
      assert.equal(await page.locator("#inference-service-model").textContent(),example.repo+" · Q4_K_M");
      await link("Open Playground").press("Enter");
      await head(page,"Playground").waitFor();
      assert.equal(await prompt(page).inputValue(),"","Opening Playground does not fill or send the sample.");
      await role(page,"Use example prompt").press("Enter");
      assert.match(await prompt(page).inputValue(),/^Explain how the CPU and GPU share work/);
      assert.deepEqual(await calls(page,"inference_chat_begin"),[]);
      await task(page).press("Enter");
      await expectCalls(page,"inference_chat_stream",1);
      await fire(page,"chat","start");
      await fire(page,"chat","delta","The CPU prepares the prompt; the GPU can accelerate model layers.");
      await fire(page,"chat","done",undefined,"stop");
      await text(page,"The CPU prepares the prompt; the GPU can accelerate model layers.").waitFor();
      await snap(page,label+"-mock-reply");
      await link("Open Inference services").press("Enter");
      await text(page,"Ready for requests").waitFor();
      await role(page,"Stop service").press("Enter");
      await text(page,"Stopping").waitFor();
      assert.deepEqual(await calls(page,"inference_service_stop"),[["inference_service_stop",{id:serviceID}]]);
      await fire(page,"service","stopped",6);
      await text(page,"Stopped").waitFor();
    });
  }
  await test("marketplace-starter-needs-confirmed-native-support",{route:"marketplace",nativeSupport:false,
    deferStartup:true,freshStarter:"unsupported",cliAvailable:false},async ({page})=>{
    const query=page.getByLabel("Search models"), example=text(page,"Small instruction model example");
    await query.waitFor();
    assert.equal(await example.isVisible(),false,"Unknown native capability does not offer a first-answer starter.");
    await query.fill("My unfinished search");
    await query.evaluate(node=>{window.inferenceQa.originalDraft=node;});
    await fire(page,"finishStartup");
    await expectCalls(page,"ui_ready",1);
    await settle(page);
    assert.equal(await example.isVisible(),false,"Unsupported native capability does not offer a first-answer starter.");
    assert.equal(await query.evaluate(node=>window.inferenceQa.originalDraft===node),true,"Capability resolution does not remount search.");
    assert.equal(await query.inputValue(),"My unfinished search");
    assert.deepEqual(await calls(page,"model_search"),[]);
    await role(page,"Find models").press("Enter");
    await text(page,"No models matched. Try a shorter name or another publisher.").waitFor();
    assert.deepEqual(await calls(page,"model_search"),[["model_search",{request:{query:"My unfinished search",publisher:"any"}}]]);
  });

  await test("marketplace-supported-starter-prefill",{route:"marketplace",nativeSupport:true,
    freshStarter:"prefill",cliAvailable:false},async ({page})=>{
    const query=page.getByLabel("Search models"), publisher=page.getByLabel("Publisher");
    const example=text(page,"Small instruction model example");
    await query.waitFor();
    assert.equal(await query.inputValue(),"");
    assert.equal(await publisher.inputValue(),"any");
    assert.deepEqual((await calls(page)).filter(([name])=>name.startsWith("model_")),[]);
    // This is a separate regression: the download/settlement tests below use
    // ordinary Marketplace controls on both the original and changed app.
    assert.equal(await example.isVisible(),true,"Confirmed native support offers an optional starter.");
    await example.press("Enter");
    await role(page,"Fill example search").press("Enter");
    assert.equal(await query.inputValue(),starterFixture.query);
    assert.equal(await publisher.inputValue(),"bartowski");
    assert.equal(await focused(query),true);
    assert.deepEqual((await calls(page)).filter(([name])=>name.startsWith("model_")),[]);
    await role(page,"Find models").press("Enter");
    await page.locator('[data-model-id="'+starterFixture.repo+'"]').waitFor();
    assert.deepEqual(await calls(page,"model_search"),[["model_search",{request:{query:starterFixture.query,publisher:"bartowski"}}]]);
    assert.deepEqual((await calls(page)).filter(([name])=>/^(model_(inspect|review_download|download)|inference_service_start)$/.test(name)),[]);
  });

  for (const freshStarter of ["verified","wrong-revision"]) {
    await test("first-answer-fresh-marketplace-"+freshStarter,{route:"first-answer",width:1200,height:1024,cliAvailable:false,
      cpuLaunchFixture:true,freshStarter},async ({page})=>{
      const link=name=>role(page,name,"link");
      await head(page,"Your first local answer").waitFor();
      const continueButton=role(page,"Continue with checked runtime");
      assert.equal(await continueButton.getAttribute("aria-disabled"),"true");
      await role(page,"Check runtime dependencies").press("Enter");
      await page.locator('[data-dependency-model][aria-disabled="false"]').waitFor();
      await continueButton.press("Enter");
      await link("Open model library").press("Enter");
      await head(page,"Model library").waitFor();
      await text(page,"No managed model files are recorded here. Start by finding a model in the marketplace.").waitFor();
      await link("Browse marketplace").press("Enter");
      // Drive the existing original UI through a real successful or rejected
      // transfer, independent of whether the optional starter exists.
      const query=page.getByLabel("Search models"), publisher=page.getByLabel("Publisher");
      await query.fill(starterFixture.query);
      await publisher.press("End");
      assert.equal(await query.inputValue(),starterFixture.query);
      assert.equal(await publisher.inputValue(),"bartowski");
      assert.deepEqual((await calls(page)).filter(([name])=>/^(model_(search|inspect|review_download|download)|inference_service_start)$/.test(name)),[]);
      await role(page,"Find models").press("Enter");
      await expectCalls(page,"model_search",1);
      assert.deepEqual(await calls(page,"model_search"),[["model_search",{request:{query:starterFixture.query,publisher:"bartowski"}}]]);
      await page.locator('[data-model-id="'+starterFixture.repo+'"]').press("Enter");
      const variants=page.getByLabel("File variant");
      await variants.waitFor();
      assert.notEqual(await variants.inputValue(),"variant-"+starterFixture.variantDigest,"Do not silently choose a quantization.");
      await variants.press("End");
      assert.equal(await variants.inputValue(),"variant-"+starterFixture.variantDigest);
      await role(page,"Review download").press("Enter");
      const review=role(page,"Review "+starterFixture.repo,"dialog");
      await review.waitFor();
      await text(review,starterFixture.revision).waitFor();
      await text(review,"Pinned file details (1)").press("Enter");
      await text(review,starterFixture.file).waitFor();
      await text(review,"SHA-256: "+starterFixture.digest).waitFor();
      const exactReview=["model_review_download",{request:{
        repo:starterFixture.repo,revision:starterFixture.revision,variantId:"variant-"+starterFixture.variantDigest}}];
      assert.deepEqual(await calls(page,"model_review_download"),[exactReview]);
      const download=role(review,"Download approved files");
      assert.equal(await download.isDisabled(),true);
      assert.deepEqual(await calls(page,"model_download"),[]);
      await role(review,"Cancel").press("Enter");
      await review.waitFor({state:"hidden"});
      assert.deepEqual(await calls(page,"model_download"),[]);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      await role(page,"Review download").press("Enter");
      await review.waitFor();
      assert.equal(await download.isDisabled(),true,"Reopening requests fresh manual consent.");
      assert.deepEqual(await calls(page,"model_review_download"),[exactReview,exactReview]);
      await review.getByRole("checkbox").check();
      await download.press("Enter");
      await text(page,"Checking file integrity").waitFor();
      assert.equal(await role(page,"Open download receipt").count(),0,"Verification is still pending.");
      assert.deepEqual(await calls(page,"model_download"),[["model_download",{request:{reviewId:"review-"+"e".repeat(64),confirmed:true}}]]);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      await fire(page,"finishStarterDownload");
      if(freshStarter==="wrong-revision"){
        await page.locator("#model-transfer").waitFor({state:"hidden"});
        assert.equal(await role(page,"Open download receipt").count(),0);
        await link("Open model library").press("Enter");
        await text(page,"No managed model files are recorded here. Start by finding a model in the marketplace.").waitFor();
        await role(page,"Downloads").press("Enter");
        await text(page.locator("#model-library-results"),"The download did not finish. Review the same pinned files to check for a resumable partial.").waitFor();
        assert.equal(await role(page,"Choose for Services").count(),0);
        return;
      }
      // The baseline really saved the fixture: first observe its existing
      // success announcement, then check the specific Marketplace deficiency.
      await page.waitForFunction(()=>document.querySelector("#announcement")?.textContent==="Verified model files saved.");
      const transfer=page.locator("#model-transfer"),handle="gguf-"+starterFixture.variantDigest;
      assert.equal(await transfer.isVisible(),true,"An accepted verified settlement remains visible on Marketplace.");
      await role(transfer,"Verified model saved","heading").waitFor();
      await text(transfer,starterFixture.repo+" · Q4_K_M").waitFor();
      const receipt=role(transfer,"Open download receipt");
      assert.equal(await receipt.getAttribute("data-model-id"),handle);
      await receipt.press("Enter");
      await role(page,"Downloads this session","heading").waitFor();
      const row=page.locator('[data-model-owned="'+handle+'"]');
      await text(row,"Files verified this session.").waitFor();
      await role(row,"Choose for Services").press("Enter");
      await head(page,"Inference services").waitFor();
      await page.waitForFunction(handle=>document.querySelector("#inference-launch-model")?.value===handle,handle);
      await role(page,"Review CPU-only launch").press("Enter");
      const launch=role(page,"Review service launch","dialog");
      await text(launch,"CPU only. This Rusty Llama build still needs its ROCm libraries to start.").waitFor();
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      const [[,reviewed]]=await calls(page,"inference_service_review");
      assert.equal(reviewed.request.modelId,handle);
      assert.deepEqual(reviewed.request.settings,{gpuLayers:0});
      await role(launch,"Start local service").press("Enter");
      await expectCalls(page,"inference_service_start",1);
      const [[,started]]=await calls(page,"inference_service_start");
      assert.deepEqual(started.request,reviewed.request);
      assert.equal(started.consent.confirmed,true);
      await fire(page,"resolveLaunch");
      await text(page,"Ready for requests").waitFor();
      await role(page,"Stop service").press("Enter");
      await text(page,"Stopping").waitFor();
      await fire(page,"service","stopped",6);
      await text(page,"Stopped").waitFor();
    });
  }
  await test("runtime-file-final-does-not-wait-for-its-cancel-hint",{route:"services",runtimeProofFixture:"detected"},async ({page})=>{
    const check=page.locator("#inference-runtime-check-action");
    const note=page.locator("#inference-runtime-check-status");
    const invoke="inference_runtime_verify",cancel="inference_runtime_cancel";
    async function begin(){
      await page.locator('#inference-runtime-check-action[aria-disabled="false"]').waitFor();
      await page.evaluate(()=>{
        window.inferenceQa.heldFileReply=null;
        window.inferenceQa.holdFileReply="runtime";
      });
      await check.press("Enter");
      await page.waitForFunction(()=>window.inferenceQa.heldFileReply?.kind==="runtime");
    }
    async function finishBeforeHint(expected){
      await page.evaluate(()=>window.inferenceQa.heldFileReply.finish());
      await note.filter({hasText:expected}).waitFor();
      assert.equal(await note.textContent(),expected);
      await page.evaluate(async()=>{
        window.inferenceQa.heldFileReply.sendId();
        await new Promise(resolve=>requestAnimationFrame(resolve));
      });
      assert.equal(await note.textContent(),expected);
      assert.equal(await focused(check),true);
      assert.deepEqual(await calls(page,cancel),[]);
    }
    await begin();
    await finishBeforeHint(runtimeFileReceipt);
    await text(page.locator("#inference-backend-list"),"Files found, not checked").waitFor();
    await begin();
    await check.press("Enter");
    await note.filter({hasText:"Cancel requested"}).waitFor();
    await finishBeforeHint("The files matched before cancellation took effect. No service was started.");
    assert.deepEqual(await calls(page,invoke),[[invoke,{channel:true}],[invoke,{channel:true}]]);
    assert.deepEqual((await calls(page)).filter(([name])=>/^(inference_service_(review|start)|model_(search|download))/.test(name)),[]);
  });
  await test("model-file-final-does-not-wait-for-its-cancel-hint",{route:"models"},async ({page})=>{
    const handle="gguf-"+"1".padStart(64,"0");
    const row=page.locator('[data-model-owned="'+handle+'"]');
    const check=row.locator('[data-model-action="verify"],[data-model-action="cancel-verify"]');
    const result=row.locator("[data-model-integrity]");
    const choose=row.locator('[data-model-action="choose"]');
    const invoke="model_verify",cancel="model_cancel_verify";
    async function begin(){
      await row.locator('[data-model-action="verify"][aria-disabled="false"]').waitFor();
      await page.evaluate(()=>{
        window.inferenceQa.heldFileReply=null;
        window.inferenceQa.holdFileReply="model";
      });
      await check.press("Enter");
      await page.waitForFunction(()=>window.inferenceQa.heldFileReply?.kind==="model");
    }
    async function finishBeforeHint(expected,fail=false){
      assert.equal(await result.getAttribute("role"),"status");
      await result.evaluate((local,failed)=>{
        const global=document.querySelector("#announcement");
        const changes={local:[],global:[]};
        const watch=(node,values)=>{
          const observer=new MutationObserver(()=>values.push(node.textContent));
          observer.observe(node,{childList:true,subtree:true});
          return observer;
        };
        const witnesses=[watch(local,changes.local),watch(global,changes.global)];
        window.inferenceQa.readCheckFeedback=()=>{
          witnesses.forEach(observer=>observer.disconnect());
          delete window.inferenceQa.readCheckFeedback;
          return changes;
        };
        const held=window.inferenceQa.heldFileReply;
        if(failed)held.fail();else held.finish();
      },fail);
      await result.filter({hasText:expected}).waitFor();
      assert.equal(await result.textContent(),expected);
      await page.evaluate(async()=>{
        window.inferenceQa.heldFileReply.sendId();
        await new Promise(resolve=>requestAnimationFrame(resolve));
      });
      assert.equal(await result.textContent(),expected);
      assert.equal(await focused(check),true);
      assert.deepEqual(await calls(page,cancel),[]);
      assert.deepEqual(await page.evaluate(()=>window.inferenceQa.readCheckFeedback()),{local:[expected],global:[]});
    }
    await begin();
    await finishBeforeHint("Files verified this session.");
    await choose.waitFor();
    await begin();
    await check.press("Enter");
    await result.filter({hasText:"Requesting cancellation"}).waitFor();
    await finishBeforeHint("The file check finished before cancellation was confirmed. Verify again to use its result.");
    assert.equal(await choose.isVisible(),false);
    await begin();
    await finishBeforeHint("A file did not match its reviewed digest. It cannot be used. Review the pinned source and try again.",true);
    assert.equal(await choose.isVisible(),false);
    assert.deepEqual(await calls(page,invoke),[[invoke,{handle}],[invoke,{handle}],[invoke,{handle}]]);
    assert.deepEqual((await calls(page)).filter(([name])=>/^(inference_service_(review|start)|model_(search|download))/.test(name)),[]);
  });
  await test("model-file-check-only-publishes-for-the-live-library-visit",{route:"models"},async ({page})=>{
    const handle="gguf-"+"1".padStart(64,"0");
    const row=page.locator('[data-model-owned="'+handle+'"]');
    const verify=row.locator('[data-model-action="verify"][aria-disabled="false"]');
    const choose=row.locator('[data-model-action="choose"]');
    const status=row.locator("[data-model-integrity]");
    const invoke="model_verify",cancel="model_cancel_verify";
    let started=0;
    async function begin(){
      await verify.waitFor();
      await page.evaluate(()=>{
        window.inferenceQa.heldFileReply=null;
        window.inferenceQa.holdFileReply="model";
      });
      await verify.press("Enter");
      await expectCalls(page,invoke,++started);
      await page.waitForFunction(()=>window.inferenceQa.heldFileReply?.kind==="model");
    }
    async function visit(hash,title){
      await page.evaluate(hash=>{location.hash=hash;},hash);
      await head(page,title).waitFor();
    }
    async function unchecked(){
      const text="Files not checked this session.";
      await status.filter({hasText:text}).waitFor();
      assert.equal(await status.textContent(),text);
      assert.equal(await choose.isVisible(),false);
    }
    for(const failed of [false,true]){
      await begin();
      await status.evaluate((oldStatus,failed)=>{
        const api=window.inferenceQa,changes=[];
        const witness=new MutationObserver(()=>changes.push(oldStatus.textContent));
        witness.observe(oldStatus,{childList:true,subtree:true});
        api.finishDepartureWitness=()=>{witness.disconnect();return changes;};
        // A reply can settle in the microtasks preceding queued hashchange.
        location.hash="#overview";
        if(failed)api.heldFileReply.fail();else api.heldFileReply.finish();
      },failed);
      await head(page,"Control room").waitFor();
      const departure=await page.evaluate(()=>{
        const api=window.inferenceQa,changes=api.finishDepartureWitness();
        delete api.finishDepartureWitness;
        return changes;
      });
      assert.deepEqual(departure,[],"Neither a receipt nor an error may announce on the departing row.");
      await visit("#models","Model library");
      await unchecked();
    }

    await begin();
    await page.evaluate(()=>window.inferenceQa.heldFileReply.finish());
    await status.filter({hasText:"Files verified this session."}).waitFor();
    assert.equal(await status.textContent(),"Files verified this session.");
    await choose.waitFor();
    await visit("#overview","Control room");
    await visit("#models","Model library");
    await choose.waitFor(); // A completed same-file proof stays valid.

    await begin(); // Starting a fresh check supersedes the prior proof.
    await visit("#overview","Control room");
    const id=await page.evaluate(()=>{
      const held=window.inferenceQa.heldFileReply;
      held.sendId();
      return held.id;
    });
    await expectCalls(page,cancel,1);
    assert.deepEqual(await calls(page,cancel),[[cancel,{id}]]);
    await visit("#models","Model library");
    await row.waitFor();
    await row.locator('[data-model-action="cancel-verify"]').waitFor();
    const refused="The runtime did not accept cancellation. The file check may already be finishing.";
    await status.filter({hasText:refused}).waitFor();
    assert.equal(await status.textContent(),refused);
    assert.equal(await verify.count(),0,"A returned visit cannot start the successor while the old read drains.");
    assert.equal(await choose.isVisible(),false);
    assert.equal((await calls(page,invoke)).length,started);
    await page.evaluate(()=>window.inferenceQa.heldFileReply.finish());
    await unchecked();
    await verify.waitFor();
    assert.deepEqual(await calls(page,cancel),[[cancel,{id}]]);

    await begin();
    await page.evaluate(()=>window.inferenceQa.heldFileReply.finish());
    await choose.waitFor();
    assert.deepEqual(await calls(page,invoke),Array.from({length:started},()=>[invoke,{handle}]));
    assert.deepEqual((await calls(page)).filter(([name])=>/^(inference_service_(review|start)|model_(search|download))/.test(name)),[]);
  });
  for(const width of [600,1200]){
    await test("first-answer-loader-advisory-"+width,{width,height:600,route:"first-answer",cliAvailable:false},async({page})=>{
      const again=role(page,"Check runtime dependencies again"),next=role(page,"Continue with checked runtime"),
        note=page.locator("#first-dependency-status"),browse=role(page,"Browse models without a runtime check","link");
      await role(page,"Check runtime dependencies").waitFor();
      assert.equal(await next.getAttribute("aria-disabled"),"true");await next.press("Enter");
      assert.equal(await page.evaluate(()=>location.hash),"#first-answer");
      await page.evaluate(()=>{window.inferenceQa.dependencyReceipt={state:"missingRocmDependency",missingDependency:"librocsolver.so.0"};});
      await role(page,"Check runtime dependencies").press("Enter");await note.filter({hasText:"librocsolver.so.0"}).waitFor();
      assert.equal(await next.getAttribute("aria-disabled"),"true");
      await page.evaluate(()=>{window.inferenceQa.dependencyReceipt={state:"unverified",missingDependency:null};});
      await again.press("Enter");await note.filter({hasText:"could not confirm"}).waitFor();
      assert.equal(await next.getAttribute("aria-disabled"),"true");
      await browse.press("Enter");await head(page,"Model marketplace").waitFor();
      assert.deepEqual(await calls(page,"inference_runtime_dependencies"),Array(2).fill(["inference_runtime_dependencies",{channel:true}]));
      assert.deepEqual((await calls(page)).filter(([name])=>/^(model_(search|download)|inference_service_(review|start)|open_host_terminal)/.test(name)),[]);
    });
  }
  for(const width of [600,1200]){
    await test("first-answer-rocm-read-only-review-"+width,{width,height:600,route:"first-answer",cliAvailable:false},async({page})=>{
      const panel=page.locator("[data-rocm-plan]"),check=role(panel,"Check matching ROCm packages"),next=role(page,"Continue with checked runtime");
      await check.waitFor();assert.deepEqual(await calls(page,"inference_rocm_dependency_review"),[]);
      await panel.getByRole("heading",{name:"Matching ROCm dependencies",level:3,exact:true}).waitFor();
      assert.equal(await panel.locator("[data-rocm-extra] > h4").count(),1);
      await check.evaluate(node=>node.click());assert.deepEqual(await calls(page,"inference_rocm_dependency_review"),[]);
      await page.evaluate(receipt=>{window.inferenceQa.rocmReceipt=receipt;},fixtureRocmReview());
      await check.press("Enter");
      await panel.getByText(/The dry run matched the reviewed AMD additions/).waitFor();
      await panel.getByText(/Signed AMD catalog verified/).waitFor();
      await panel.locator("summary").press("Enter");
      await panel.getByText(/hipblaslt-rpath7\.2\.1.*1\.2\.2\.70201-81~24\.04/).waitFor();
      await panel.getByText(/Installation is not available in this build/).waitFor();
      assert.equal(await panel.getByRole("button",{name:/^install/i}).count(),0);
      assert.equal(await next.getAttribute("aria-disabled"),"true");
      assert.deepEqual(await calls(page,"inference_rocm_dependency_review"),[["inference_rocm_dependency_review",{channel:true}]]);
      assert.deepEqual((await calls(page)).filter(([name])=>/^(inference_service_(review|start)|model_(search|download)|open_host_terminal|inference_owner_install)/.test(name)),[]);
      await layout(page,"ROCm read-only review "+width);
    });
  }
  for(const width of [600,1200]){
    await test("first-answer-rocm-reviewed-preparation-"+width,{width,height:600,route:"first-answer",cliAvailable:false},async({page})=>{
      const panel=page.locator("[data-rocm-plan]"),check=role(panel,"Check matching ROCm packages");
      const prepare=role(panel,"Download and verify reviewed packages"),id="a".repeat(32);
      await check.waitFor();
      const receipt=fixtureRocmReview();receipt.installation="exactArchivePreparationAvailable";receipt.preparationId=id;
      await page.evaluate(receipt=>{window.inferenceQa.rocmReceipt=receipt;},receipt);
      assert.equal(await prepare.count(),0);
      await check.press("Enter");await prepare.waitFor();
      await panel.getByText(/removes the stage afterward/).waitFor();
      assert.deepEqual(await calls(page,"inference_rocm_dependency_prepare"),[]);
      await prepare.evaluate(node=>node.click());
      assert.deepEqual(await calls(page,"inference_rocm_dependency_prepare"),[]);
      await prepare.press("Enter");
      await expectCalls(page,"inference_rocm_dependency_prepare",1);
      const stop=role(panel,"Stop archive preparation");await stop.waitFor();
      assert.equal(await stop.evaluate(n=>n===n.ownerDocument.activeElement),true);
      await stop.press("Enter");
      await expectCalls(page,"inference_rocm_dependency_prepare_cancel",1);
      assert.deepEqual(await calls(page,"inference_rocm_dependency_prepare"),[["inference_rocm_dependency_prepare",{id}]]);
      assert.deepEqual(await calls(page,"inference_rocm_dependency_prepare_cancel"),[["inference_rocm_dependency_prepare_cancel",{id}]]);
      await panel.getByText(/Waiting for the exact helper to exit/).waitFor();
      assert.equal(await panel.locator("[data-rocm-prepare]").isVisible(),false);
      await page.evaluate(()=>window.inferenceQa.pendingRocmPreparation.finish("exactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled"));
      await panel.getByText(/Verification finished.*before Stop took effect/).waitFor();
      await expectCalls(page,"inference_rocm_dependency_prepare_discard",1);
      assert.equal(await panel.locator("[data-rocm-prepare]").isVisible(),false);
      assert.equal(await role(page,"Continue with checked runtime").getAttribute("aria-disabled"),"true");
      assert.deepEqual((await calls(page)).filter(([name])=>/^(inference_service_(review|start)|inference_owner_install|open_host_terminal)/.test(name)),[]);
      await layout(page,"ROCm acquisition-only preparation "+width);
    });
  }
  await test("checks-rocm-preparation-departure-cancels-exact-id",{width:600,route:"checks",cliAvailable:false},async({page})=>{
    const panel=page.locator("[data-rocm-plan]"),check=role(panel,"Check matching ROCm packages");
    const receipt=fixtureRocmReview(),id="b".repeat(32);
    receipt.installation="exactArchivePreparationAvailable";receipt.preparationId=id;
    await check.waitFor();
    await page.evaluate(receipt=>{window.inferenceQa.rocmReceipt=receipt;},receipt);
    await check.press("Enter");await role(panel,"Download and verify reviewed packages").press("Enter");
    await expectCalls(page,"inference_rocm_dependency_prepare",1);
    await role(page,"Workspace","link").press("Enter");await head(page,"Control room").waitFor();
    await expectCalls(page,"inference_rocm_dependency_prepare_cancel",1);
    await page.goBack();await check.waitFor();
    await page.evaluate(()=>window.inferenceQa.pendingRocmPreparation.finish("acquisitionStoppedNotInstalled"));
    await expectCalls(page,"inference_rocm_dependency_prepare_discard",1);await settle(page);
    assert.equal(await panel.locator("[data-rocm-result]").isVisible(),false);
    assert.equal(await panel.locator("[data-rocm-prepare]").isVisible(),false);
    assert.deepEqual(await calls(page,"inference_rocm_dependency_prepare_cancel"),[["inference_rocm_dependency_prepare_cancel",{id}]]);
  });
  await test("checks-rocm-review-depart-before-id",{width:600,route:"checks",cliAvailable:false},async({page})=>{
    const panel=page.locator("[data-rocm-plan]"),check=role(panel,"Check matching ROCm packages");
    await check.waitFor();
    await page.evaluate(receipt=>{window.inferenceQa.rocmReceipt=receipt;window.inferenceQa.holdRocmReview=true;},fixtureRocmReview());
    await check.press("Enter");await role(panel,"Stop dependency review").waitFor();
    await role(page,"Workspace","link").press("Enter");await head(page,"Control room").waitFor();
    await page.evaluate(()=>window.inferenceQa.pendingRocmReview.announce());
    await expectCalls(page,"inference_rocm_dependency_review_cancel",1);
    const old=await page.evaluate(()=>window.inferenceQa.pendingRocmReview.id);
    assert.deepEqual(await calls(page,"inference_rocm_dependency_review_cancel"),[["inference_rocm_dependency_review_cancel",{id:old}]]);
    await page.goBack();await check.waitFor();
    await page.evaluate(()=>window.inferenceQa.pendingRocmReview.finish());await settle(page);
    assert.equal(await panel.locator("[data-rocm-result]").isVisible(),false);
    await page.evaluate(()=>{window.inferenceQa.holdRocmReview=false;});
    await check.press("Enter");await panel.getByText(/The dry run matched/).waitFor();
    assert.equal((await calls(page,"inference_rocm_dependency_review")).length,2);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
  await test("checks-rocm-stop-is-advisory",{width:600,route:"checks",cliAvailable:false},async({page})=>{
    const panel=page.locator("[data-rocm-plan]"),check=role(panel,"Check matching ROCm packages");
    await check.waitFor();
    await page.evaluate(receipt=>{window.inferenceQa.rocmReceipt=receipt;window.inferenceQa.holdRocmReview=true;},fixtureRocmReview());
    await check.press("Enter");await role(panel,"Stop dependency review").press("Enter");
    await panel.getByText(/Stop requested. Waiting/).waitFor();
    await page.evaluate(()=>window.inferenceQa.pendingRocmReview.announce());await expectCalls(page,"inference_rocm_dependency_review_cancel",1);
    await page.evaluate(()=>window.inferenceQa.pendingRocmReview.finish());
    await panel.getByText(/No result was accepted after Stop/).waitFor();
    assert.equal(await panel.locator("[data-rocm-result]").isVisible(),false);
    await role(panel,"Recheck matching ROCm packages").waitFor();
  });
  await test("first-answer-loader-depart-before-id",{width:600,route:"first-answer",cliAvailable:false},async({page})=>{
    await page.evaluate(()=>{window.inferenceQa.holdDependency=true;});
    const check=role(page,"Check runtime dependencies"),next=role(page,"Continue with checked runtime");
    await check.press("Enter");await role(page,"Stop checking").waitFor();
    await role(page,"Browse models without a runtime check","link").press("Enter");
    await head(page,"Model marketplace").waitFor();
    await page.evaluate(()=>{window.inferenceQa.pendingDependency.announce();});
    await expectCalls(page,"inference_runtime_dependencies_cancel",1);
    const old=await page.evaluate(()=>window.inferenceQa.pendingDependency.id);
    assert.deepEqual(await calls(page,"inference_runtime_dependencies_cancel"),[["inference_runtime_dependencies_cancel",{id:old}]]);
    await page.goBack();await check.waitFor();
    await page.evaluate(()=>{window.inferenceQa.pendingDependency.finish();});await settle(page);
    assert.equal(await next.getAttribute("aria-disabled"),"true");
    await page.evaluate(()=>{window.inferenceQa.holdDependency=false;window.inferenceQa.dependencyReceipt={state:"missingPinnedRuntime",missingDependency:null};});
    await check.press("Enter");
    const setup=role(page,"Open Rusty Llama setup","link");await setup.waitFor();await setup.press("Enter");
    await head(page,"Component library").waitFor();await page.locator("#runtime-owner-setup").getByRole("button",{name:"Check this computer",exact:true}).waitFor();
    assert.deepEqual(await calls(page,"inference_owner_install_review"),[]);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
  await test("first-answer-discovery-is-not-runtime-file-proof",{route:"first-answer",runtimeProofFixture:"detected"},async ({page})=>{
    const layer=page.locator(".first-answer-steps > li").first();
    const lesson=layer.locator(":scope > .first-answer-lesson");
    const disclosure=layer.locator(":scope > details");
    const discovery=page.locator("#inference-backend-list");
    const inventoryCard=page.locator(".inference-backend-panel");
    const check=role(inventoryCard,"Verify runtime files");
    const checkReady=inventoryCard.locator('#inference-runtime-check-action[aria-disabled="false"]');
    const refresh=role(inventoryCard,"Refresh inventory");
    const note=page.locator("#inference-runtime-check-status"),badge=text(discovery,"Files found, not checked");
    const command="inference_runtime_verify", inventory="inference_service_inventory";
    await role(lesson,"Check runtime dependencies").waitFor();
    await lesson.locator("p").filter({hasText:"Verifying files alone cannot tell you this"}).waitFor();
    assert.equal(await role(page,"Continue with checked runtime").getAttribute("aria-disabled"),"true");
    assert.deepEqual((await calls(page)).filter(([name])=>/^(inference_|model_)/.test(name)),[]);
    await text(disclosure,"If verification is unavailable or fails").press("Enter");
    const recovery=layer.locator(":scope > details[open]");
    await text(recovery,"Refresh inventory").waitFor();
    await recovery.locator("p").filter({hasText:"does not test your GPU or tell you whether a model fits in memory"}).waitFor();
    await role(lesson,"Check available runtimes","link").press("Enter");
    await head(page,"Inference services").waitFor();
    await badge.waitFor();
    await inventoryCard.locator("#inference-inventory-refresh:enabled").waitFor();
    const before=(await calls(page,inventory)).length;
    await refresh.press("Enter");
    await expectCalls(page,inventory,before+1);
    await checkReady.waitFor();
    await badge.waitFor();
    assert.equal(await note.textContent(),"");
    assert.deepEqual(await calls(page,command),[],"Refresh does not verify the contents.");

    await page.evaluate(()=>{window.inferenceQa.runtimeProofMismatch=true;});
    await check.press("Enter");
    await note.filter({hasText:runtimeFileMismatch}).waitFor();
    assert.equal(await note.textContent(),runtimeFileMismatch);
    assert.deepEqual(await calls(page,command),[[command,{channel:true}]]);
    await page.evaluate(()=>{window.inferenceQa.runtimeProofMismatch=false;});
    await checkReady.waitFor();
    await check.press("Enter");
    await note.filter({hasText:runtimeFileReceipt}).waitFor();
    assert.equal(await note.textContent(),runtimeFileReceipt);
    assert.equal(await focused(check),true);
    await badge.waitFor();
    assert.deepEqual(await calls(page,command),[[command,{channel:true}],[command,{channel:true}]]);
    assert.deepEqual((await calls(page)).filter(([name])=>/^(inference_service_(review|start)|model_(search|download)|open_host_terminal)/.test(name)),[]);
  });
  for(const initial of ["missing","busy","failed","departed"]) {
    await test("first-answer-runtime-only-retry-"+initial,{route:"first-answer",runtimeProofFixture:"retry"},async ({page})=>{
      const runtime="inference_service_inventory",verify="inference_runtime_verify",list="model_list_owned";
      const inventory=page.locator(".inference-backend-panel");
      const rustyLlama=role(inventory,"Runtime discovery results","list").getByRole("listitem")
        .filter({has:text(page,"Rusty llama.cpp")});
      const retry=role(inventory,"Retry runtime discovery"),refresh=role(inventory,"Refresh inventory");
      const verifyButton=role(inventory,"Verify runtime files");
      const result=page.locator("#inference-runtime-check-status");
      const disclosure=role(page,"Review Rusty Llama setup","link");
      await page.evaluate(initial=>{
        const api=window.inferenceQa;
        api.holdServiceModelPage=true;
        api.setupRuntimeBusy=initial==="busy";
        api.failRuntimeDiscovery=initial==="failed";
      },initial);
      await role(page,"Check available runtimes","link").press("Enter");
      await head(page,"Inference services").waitFor();
      await page.waitForFunction(()=>typeof window.inferenceQa.finishServiceModelPage==="function");
      if(initial==="busy") await text(rustyLlama,"Not verified").waitFor();
      else if(initial==="failed") await text(page,"The fixture runtime inventory could not be read.").waitFor();
      else await text(rustyLlama,"Not found").waitFor();
      await retry.waitFor();
      assert.equal(await retry.isEnabled(),true);
      assert.equal(await verifyButton.count(),0);
      assert.deepEqual(await calls(page,list),[[list,{request:{cursor:null}}]]);
      assert.deepEqual(await calls(page,runtime),[[runtime,null]]);
      assert.deepEqual(await calls(page,verify),[]);
      await page.evaluate(()=>{
        const api=window.inferenceQa;
        api.failRuntimeDiscovery=false;api.setupRuntimeBusy=false;api.setupRuntimeDetected=true;
        api.holdSetupInventory=true;
      });
      await retry.press("Enter");
      await page.waitForFunction(()=>typeof window.inferenceQa.completeSetupInventory==="function");
      await text(page,"Looking for managed runtime files…").waitFor();
      assert.equal(await retry.getAttribute("aria-disabled"),"true");
      assert.equal(await focused(retry),true);
      await page.keyboard.press("Enter");
      assert.equal((await calls(page,runtime)).length,2,"The same pending retry cannot dispatch again.");
      assert.equal((await calls(page,list)).length,1,"Retry does not evict, repeat, or await the model page.");
      assert.deepEqual(await calls(page,verify),[]);
      if(initial==="departed"){
        await page.evaluate(()=>{
          location.hash="#first-answer";
          window.inferenceQa.completeSetupInventory();
        });
        await head(page,"Your first local answer").waitFor();
        await role(page,"Check available runtimes","link").press("Enter");
        await head(page,"Inference services").waitFor();
        await text(rustyLlama,"Files found, not checked").waitFor();
        assert.equal((await calls(page,runtime)).length,3,"An unmounted retry must not populate the return visit.");
        assert.deepEqual(await calls(page,verify),[]);
      }else{
        if(initial==="busy")await disclosure.focus();
        await fire(page,"completeSetupInventory");
        await text(rustyLlama,"Files found, not checked").waitFor();
        assert.equal(await refresh.isDisabled(),true,"The combined action still waits for its model page.");
        assert.equal(await focused(initial==="busy"?disclosure:verifyButton),true);
      }
      await verifyButton.press("Enter");
      await result.filter({hasText:runtimeFileReceipt}).waitFor();
      assert.deepEqual(await calls(page,verify),[[verify,{channel:true}]]);
      assert.equal((await calls(page,list)).length,1);
      await page.evaluate(()=>window.inferenceQa.finishServiceModelPage("healthy"));
      await page.locator("#inference-inventory-refresh:enabled").waitFor();
      assert.deepEqual((await calls(page)).filter(([name])=>/^(inference_service_(review|start)|inference_model_lookup|model_(search|download)|open_host_terminal)/.test(name)),[]);
    });
  }
  for(const [state,ready] of [["missing",false],["detected",true]]) {
    await test("first-answer-no-runtime-proof-"+(ready?"busy":state),{route:"first-answer",runtimeProofFixture:state,ready},async ({page})=>{
      const layer=page.locator(".first-answer-steps > li").first();
      const disclosure=layer.locator(":scope > details");
      await text(disclosure,"If verification is unavailable or fails").press("Enter");
      const recovery=layer.locator(":scope > details[open]");
      await recovery.locator("p").filter({hasText:"stop this walkthrough without downloading a model"}).waitFor();
      assert.deepEqual((await calls(page)).filter(([name])=>/^(model_(search|download)|inference_(runtime_verify|service_review|service_start))/.test(name)),[]);
      if(ready) {
        await recovery.locator("p").filter({hasText:"choose Stop service when you are done using it, then verify"}).waitFor();
      }else{
        await recovery.locator("p").filter({hasText:"open the Rusty Llama installer"}).waitFor();
        await recovery.locator("p").filter({hasText:"Check this computer, review the download and destination"}).waitFor();
        assert.equal(await role(recovery,"open the Rusty Llama installer","link").count(),1);
      }
      await role(layer.locator(":scope > .first-answer-lesson"),"Check available runtimes","link").press("Enter");
      await head(page,"Inference services").waitFor();
      const discovery=page.locator("#inference-backend-list");
      await text(discovery,ready?"Files found, not checked":"Not found").waitFor();
      const verify=role(page.locator(".inference-backend-panel"),"Verify runtime files");
      if(ready){
        await page.locator("#inference-service-state-title").filter({hasText:"Ready for requests"}).waitFor();
        await role(page,"Stop service").waitFor();
        await verify.waitFor();
        assert.equal(await verify.getAttribute("aria-disabled"),"true");
        await verify.press("Enter");
        await settle(page);
      } else {
        assert.equal(await page.locator("#inference-runtime-check").isHidden(),true);
        assert.equal(await verify.count(),0);
      }
      assert.equal(await page.locator("#inference-runtime-check-status").textContent(),"");
      assert.deepEqual(await calls(page,"inference_runtime_verify"),[]);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      assert.deepEqual(await calls(page,"inference_service_stop"),[]);
    });
  }
  for(const [system,reason,nativeSupport=true] of [
    ["linux",/This native package cannot start a managed inference service/,false],
    ["windows",/This Windows build does not start managed inference services/],
    ["wsl2",/This Windows app does not start managed inference in WSL 2/],
    ["flatpak",/This Flatpak does not start inference services here or on the Linux host/]
  ]) {
    await test("first-answer-blocked-"+system,{system,route:"services",width:600,height:480,nativeSupport,cpuLaunchFixture:true},async ({page})=>{
      await page.getByText(reason).waitFor();
      assert.equal(await role(page,"Review CPU-only launch").count(),0);
      await role(page,"First-answer walkthrough","link").press("Enter");
      await head(page,"Your first local answer").waitFor();
      await page.getByText(reason).waitFor();
      assert.equal(await role(page,"Open Playground","link").count(),0);
      assert.equal(await role(page,"Go to service launch","link").count(),0);
      assert.equal(await role(page,"Check available runtimes","link").count(),0);
      assert.equal(await role(page,"Continue with checked runtime").count(),0);
      assert.equal(await role(page,"Check runtime dependencies").count(),0);
      await layout(page,"first answer "+system);
      await snap(page,"first-answer-blocked-"+system);
      assert.equal((await calls(page)).filter(([name])=>name.startsWith("inference_")).length,0);
      if(!nativeSupport){
        await role(page,"Open model library","link").press("Enter");
        await head(page,"Model library").waitFor();
        const row=page.locator('[data-model-owned="'+("gguf-"+"1".padStart(64,"0"))+'"]');
        await role(row,"Verify files").waitFor();
        assert.equal(await role(row,"Choose for Services").count(),0);
        assert.deepEqual((await calls(page)).filter(([name])=>/^(inference_|model_(verify|search|download))/.test(name)),[]);
        await page.goBack();
        await head(page,"Your first local answer").waitFor();
        await page.getByText(reason).waitFor();
      }
      await role(page,"Back to the stack guide","link").press("Enter");
      await head(page,"Guided setup").waitFor();
      if(system==="windows"){
        await page.getByRole("combobox",{name:/^Guide step [1-4] of 4$/}).press("End");
        await page.getByRole("heading",{name:"Verify and discover software",exact:true}).waitFor();
        await role(page,"First-answer walkthrough","link").press("Enter");
        await page.getByText(reason).waitFor();
        assert.equal((await calls(page)).filter(([name])=>name.startsWith("windows_native_")).length,0);
      }
    });
  }
  for(const [suffix,viewport,wideFont,textSize] of [
    ["600",[600,480],false,100],["600-wide-system-font",[600,480],true,100],
    ["300-enlarged",[300,480],true,200],["1440",[1440,900],true,100]
  ]){
    const [width,height]=viewport,label="first-run-services-"+suffix;
    await test(label,{route:"overview",width,height,wideFont,textSize,dpr:width===300?2:1,forced:width===300?"active":"none"},
      async ({page,system})=>{
      await choose(page,"services");
      await role(page,"Refresh inventory").waitFor();
      await page.getByText("Choose a runtime to see compatible owned models.").waitFor();
      assert.equal(await page.evaluate(()=>document.activeElement.id),"view","Opening Services returns to its actual main landmark.");
      const compact=await compactServiceGeometry(page,system);
      result.geometry[label+"-entry"]=compact;
      if(wideFont&&compact.actualFonts.title?.length)
        assert.ok(compact.actualFonts.title.some(font=>font.family==="DejaVu Sans"),"Expected the actual installed wide font, not a silent substitution.");
      if(width===600){
        const fit=compact.runtime.top>=0&&compact.runtime.bottom<=compact.viewport;
        if(!fit)console.error("Compact Services extent: "+JSON.stringify(compact));
        assert.ok(fit,"At 600×480 the first selectable native runtime fits without clipping.");
      }
      const control=role(page,"1. Runtime","combobox");
      for(let tabs=0;tabs<6&&await page.evaluate(()=>document.activeElement.id)!=="inference-backend";tabs++)
        await page.keyboard.press("Tab");
      assert.equal(await control.evaluate(node=>{
        const box=node.getBoundingClientRect();
        return node===document.activeElement&&box.top>=0&&box.bottom<=innerHeight&&!node.disabled;
      }),true,"Genuine keyboard navigation brings the complete interactive runtime selector into view.");
      assert.equal(await control.inputValue(),"rustyLlama");
      assert.equal(await control.locator("option:checked").textContent(),"Rusty Llama");
      await text(page,"Selected verified build: Rusty llama.cpp.").waitFor();
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      await layout(page,label);
      await snap(page,label);
    });
  }
  await test("first-run-windows-600",{system:"windows",route:"services",width:600,height:480},async ({page})=>{
    await page.getByText(/This Windows build does not start managed inference services/).waitFor();
    await page.getByRole("heading",{name:"Your model library",exact:true}).waitFor();
    assert.equal(await page.getByRole("heading",{name:"Start a local service",exact:true}).count(),0);
    assert.equal(await page.getByRole("link",{name:"Review Rusty Llama setup",exact:true}).count(),0);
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
  await test("eligible-model-refresh-keeps-keyboard-owner-through-all-receipts",{route:"tuning",width:600,height:480,forced:"active",tuneReady:true},async ({page})=>{
    const refresh=role(page,"Refresh eligible models"),inventory="inference_tuning_inventory";
    const settled=settledTuningRefresh(page);
    const error=page.locator("#tuning-error");
    await settled.waitFor();
    let reads=(await calls(page,inventory)).length;
    const begin=async()=>{
      await page.evaluate(()=>{window.inferenceQa.holdTuningInventory=true;});
      const origin=await refresh.elementHandle();
      await refresh.press("Enter");
      await page.waitForFunction(()=>typeof window.inferenceQa.finishTuningInventory==="function");
      assert.equal(await origin.evaluate(node=>node===document.activeElement&&!node.disabled&&
        node.getAttribute("aria-disabled")==="true"),true);
      await page.locator("#tuning-status").filter({hasText:"Checking eligible models…"}).waitFor();
      await page.keyboard.press("Enter");
      assert.equal((await calls(page,inventory)).length,++reads,"Pending activation sends exactly one inventory read.");
      return origin;
    };
    const finish=async outcome=>{
      await fire(page,"finishTuningInventory",outcome);
      await settled.waitFor();
      assert.equal(await page.locator("#tuning-status").textContent(),"");
    };

    const moved=await begin();
    for(const forcedColors of ["none","active"]) {
      await page.emulateMedia({forcedColors});
      const paint=await moved.evaluate(node=>{
        const reference=node.closest("#tuning-form-slot").querySelector('[data-tuning-action="preview"]:disabled');
        const actual=getComputedStyle(node),disabled=getComputedStyle(reference);
        return {forced:matchMedia("(forced-colors: active)").matches,focus:node.matches(":focus-visible"),
          outline:actual.outlineStyle,outlineWidth:actual.outlineWidth,
          cursor:actual.cursor,pointerEvents:actual.pointerEvents,
          disabledColors:["backgroundColor","color","borderTopColor"].every(key=>actual[key]===disabled[key])};
      });
      assert.deepEqual(paint,{forced:forcedColors==="active",focus:true,outline:"solid",outlineWidth:"2px",
        cursor:"not-allowed",pointerEvents:"auto",disabledColors:true});
    }
    await moved.scrollIntoViewIfNeeded();
    const bounds=await moved.boundingBox();
    assert.ok(bounds,"The pending button remains present for pointer inspection.");
    await page.mouse.move(bounds.x+bounds.width/2,bounds.y+bounds.height/2);
    await page.mouse.down();
    try {
      assert.deepEqual(await moved.evaluate(node=>[node.matches(":active"),getComputedStyle(node).transform]),[true,"none"],
        "A real pointer press must not depress the pending action.");
    } finally {await page.mouse.up();}
    assert.equal((await calls(page,inventory)).length,reads,"Pointer release still cannot admit a duplicate read.");
    const rail=await focusRailFromTuning(page);
    await finish("same");
    assert.equal(await moved.evaluate(node=>node.isConnected),false);
    assert.equal(await focused(rail),true,"Completion cannot reclaim focus from the global rail.");
    await moved.dispose();

    for(const outcome of ["same","failed","empty"]) {
      const origin=await begin();
      await finish(outcome);
      assert.equal(await origin.evaluate(node=>node.isConnected),false);
      assert.equal(await settled.evaluate(node=>{
        const {top,bottom}=node.getBoundingClientRect();
        return node===document.activeElement&&top>=0&&bottom<=innerHeight;
      }),true,"The equivalent admitted Refresh owns focus and is revealed after "+outcome+".");
      await origin.dispose();
      if(outcome==="failed")assert.equal(await error.textContent(),"Fixture inventory could not be read.");
      else assert.equal(await error.isHidden(),true);
      if(outcome!=="same")await page.getByRole("heading",{name:"No eligible local benchmark",exact:true}).waitFor();
    }
    assert.deepEqual((await calls(page,inventory)).slice(-4),Array.from({length:4},()=>[inventory,null]));
    assert.deepEqual(await calls(page,"inference_tuning_preview"),[]);
    assert.deepEqual(await calls(page,"inference_tuning_run"),[]);
  });
  await test("reviewed-workload-correction-survives-same-inventory-refresh",{route:"tuning",width:600,height:480,tuneReady:true},async ({page})=>{
    const submit=role(page,"Review benchmark"),refresh=role(page,"Refresh eligible models");
    const prompt=role(page,"Prompt length (tokens)","spinbutton"),output=role(page,"Generated length (tokens)","spinbutton");
    const alert=page.locator("#tuning-error"),message="Prompt and output must leave one unused token in the benchmark context.";
    const inventory="inference_tuning_inventory",preview="inference_tuning_preview";
    await prompt.fill("4096");
    await output.fill("2");
    await submit.press("Enter");
    await alert.filter({hasText:message}).waitFor();
    assert.deepEqual(await calls(page,preview),[]);
    await alert.evaluate(node=>{
      const changes=window.inferenceQa.contextAlertChanges=[];
      new MutationObserver(records=>changes.push(...records.map(record=>record.type))).observe(node,
        {attributes:true,attributeFilter:["hidden"],childList:true});
    });
    const reads=(await calls(page,inventory)).length;
    await refresh.press("Enter");
    await expectCalls(page,inventory,reads+1);
    await settledTuningRefresh(page).waitFor();
    assert.equal(await alert.textContent(),message,"The same verified limit still requires correction.");
    assert.equal(await alert.isVisible(),true);
    assert.deepEqual(await page.evaluate(()=>window.inferenceQa.contextAlertChanges),[],"Do not re-announce an unchanged error.");
    assert.deepEqual([await prompt.inputValue(),await output.inputValue()],["4096","2"]);
    await prompt.fill("");
    assert.equal(await prompt.evaluate(node=>node.validity.valueMissing),true);
    await alert.waitFor({state:"hidden"});
    await submit.press("Enter");
    assert.deepEqual(await calls(page,preview),[]);
    await prompt.fill("4095");
    await alert.filter({hasText:message}).waitFor();
    await prompt.fill("4094");
    await alert.filter({hasText:message}).waitFor();
    await submit.press("Enter");
    assert.deepEqual(await calls(page,preview),[],"Filling the context does not leave the worker’s final slot.");
    await prompt.fill("4093");
    await alert.waitFor({state:"hidden"});
    assert.deepEqual(await calls(page,preview),[]);
    await submit.press("Enter");
    await page.locator("#tuning-review-title").waitFor();
    assert.deepEqual(await calls(page,preview),[[preview,{request:{targetId:"owned-inference-benchmark",
      workload:{pattern:"prose",promptTokens:4093,generateTokens:2,repeats:3},search:{kind:"baseline"}}}]]);
    assert.deepEqual(await calls(page,"inference_tuning_run"),[]);
  });
  for(const [width,height,forced] of [[600,480,"active"],[1440,900,"none"]]){
    await test("benchmark-context-provenance-without-clamping-"+width,{route:"tuning",width,height,forced,tuneReady:true,
      tuningContextFixture:{observedSlotContextTokens:2048,modelTrainingContextTokens:8192}},async ({page})=>{
      const form=page.locator("#tuning-form-slot"),review=page.locator("#tuning-review"),results=page.locator("#tuning-results");
      const submit=role(page,"Review benchmark"), refresh=role(page,"Refresh eligible models"), approve=role(page,"Start reviewed benchmark");
      const prompt=role(page,"Prompt length (tokens)","spinbutton"),output=role(page,"Generated length (tokens)","spinbutton");
      const preview="inference_tuning_preview",run="inference_tuning_run",error=page.locator("#tuning-error");
      const fact=(where,label)=>text(where,label).locator("xpath=following-sibling::dd[1]");
      const pending=()=>page.waitForFunction(()=>window.inferenceQa.run!==null);
      await fact(form,"Requested launch context").filter({hasText:"4,096 tokens"}).waitFor();
      await fact(form,"Prior worker slot").filter({hasText:"2,048 tokens"}).waitFor();
      await fact(form,"Model training context").filter({hasText:"8,192 tokens"}).waitFor();
      await fact(form,"Workload planning limit").filter({hasText:"2,047 tokens"}).waitFor();
      await prompt.fill("1984");await output.fill("64");
      await text(form,"Entered workload: 2,048 tokens (prompt + requested output).").waitFor();
      await submit.press("Enter");await error.filter({hasText:"leave one unused token"}).waitFor();
      assert.deepEqual(await calls(page,preview),[]);
      assert.deepEqual([await prompt.inputValue(),await output.inputValue()],["1984","64"]);

      await prompt.fill("1983");await error.waitFor({state:"hidden"});
      assert.equal(await focused(prompt),true);
      await submit.press("Enter");
      await fact(review,"Prior worker slot").filter({hasText:"2,048 tokens"}).waitFor();
      await role(review,"Memory at review","heading").waitFor();
      await text(review,"These are current host readings, not a fit estimate. File size is not resident RAM, and this check neither measures VRAM nor reserves memory.").waitFor();
      assert.equal(await focused(page.locator("#tuning-review-title")),true);
      assert.deepEqual(await calls(page,run),[]);
      await approve.press("Enter");await pending();
      await fire(page,"refuseTuningContext","effectiveContextTooSmall");
      await results.getByText(/Shorten the prompt or requested output and review again/).waitFor();
      assert.equal(await results.getByText(/Worker reported [0-9]/).count(),0,"A rejected request cannot borrow an earlier slot number.");
      assert.deepEqual([await prompt.inputValue(),await output.inputValue()],["1983","64"]);
      assert.deepEqual(await calls(page,"inference_tuning_profile_apply"),[]);

      // The current target did not report a prior slot. For this owner,
      // training limits the possible slot; it is not an observed slot.
      await fire(page,"setTuningContext",{maxContextTokens:8192,observedSlotContextTokens:null,modelTrainingContextTokens:2048});
      await refresh.press("Enter");
      await fact(form,"Prior worker slot").filter({hasText:"Not available"}).waitFor();
      await fact(form,"Requested launch context").filter({hasText:"8,192 tokens"}).waitFor();
      await settledTuningRefresh(page).waitFor();
      assert.equal(await focused(refresh),true);
      await fact(results,"Prior worker slot").filter({hasText:"2,048 tokens"}).waitFor();
      await fact(form,"Workload planning limit").filter({hasText:"2,047 tokens"}).waitFor();
      await prompt.fill("1984");await submit.press("Enter");
      await error.filter({hasText:"Leave one token free under this model’s 2,048-token slot ceiling"}).waitFor();
      assert.equal((await calls(page,preview)).length,1);
      assert.deepEqual([await prompt.inputValue(),await output.inputValue()],["1984","64"]);
      await prompt.fill("1983");await error.waitFor({state:"hidden"});
      await submit.press("Enter");
      await fact(review,"Model training context").filter({hasText:"2,048 tokens"}).waitFor();
      await text(review,"1983 prompt tokens · 64 requested output tokens · 3 measured repeats plus one warmup per case.").waitFor();
      assert.equal((await calls(page,run)).length,1);
      await page.keyboard.press("Escape");
      assert.equal(await focused(submit),true);

      // Finally this exact draft fits a fresh, smaller live slot without
      // claiming the 4096-tokens launch setting or the header were measured.
      await fire(page,"setTuningContext",{observedSlotContextTokens:null,modelTrainingContextTokens:8192});
      await refresh.press("Enter");
      await fact(form,"Model training context").filter({hasText:"8,192 tokens"}).waitFor();
      assert.deepEqual([await prompt.inputValue(),await output.inputValue()],["1983","64"]);
      await prompt.fill("1984");
      await submit.press("Enter");await approve.press("Enter");await pending();
      await fire(page,"measure",2050);
      await results.getByText(/Worker reported 2,050 context tokens per slot/).waitFor();
      assert.deepEqual((await calls(page,preview)).map(([,payload])=>payload.request.workload),[1983,1983,1984].map(promptTokens=>
        ({pattern:"prose",promptTokens,generateTokens:64,repeats:3})));
      assert.equal((await calls(page,run)).length,2);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth===document.documentElement.clientWidth),true);
    });
  }
  await test("workload-correction-and-delayed-review-focus",{route:"tuning",width:600,height:480,forced:"active",tuneReady:true},async ({page})=>{
    const submit=role(page,"Review benchmark"), prompt=role(page,"Prompt length (tokens)","spinbutton");
    const output=role(page,"Generated length (tokens)","spinbutton"), alert=page.locator("#tuning-error");
    const title=page.locator("#tuning-review-title");
    const reviewCalls=()=>calls(page,"inference_tuning_preview");
    const held=()=>page.evaluate(()=>{window.inferenceQa.pauseNextPreview=true;});
    const waitHeld=()=>page.waitForFunction(()=>typeof window.inferenceQa.finishRead==="function");
    await prompt.fill("4096");await output.fill("512");await submit.press("Enter");
    await text(page,"Prompt and output must leave one unused token in the benchmark context.").waitFor();
    await prompt.fill("4000");assert.equal(await alert.isVisible(),true);
    await prompt.fill("3584");assert.equal(await alert.isVisible(),true);
    await prompt.fill("3583");await alert.waitFor({state:"hidden"});
    assert.equal(await prompt.inputValue(),"3583");assert.equal(await output.inputValue(),"512");
    assert.deepEqual(await reviewCalls(),[],"Fixing the draft neither clamps it nor starts a review.");

    await held();await submit.press("Enter");await waitHeld();
    await text(page,"Preparing benchmark review…").waitFor();
    assert.equal(await submit.evaluate(node=>node===document.activeElement&&!node.disabled&&node.matches(":focus-visible")
      &&node.getAttribute("aria-disabled")==="true"),true);
    await page.keyboard.press("Enter");assert.equal((await reviewCalls()).length,1);
    await page.keyboard.press("Shift+Tab");
    const external=await page.evaluateHandle(()=>document.activeElement);
    assert.equal(await external.evaluate(node=>node.isConnected&&!node.closest(".tuning")&&node!==document.body),true);
    await fire(page,"finishRead");await title.waitFor();
    assert.equal(await external.evaluate(node=>node===document.activeElement),true);
    await text(page,"Review ready. Continue to the review below.").waitFor();
    await role(page,"Cancel review").press("Enter");
    assert.equal(await submit.evaluate(node=>node===document.activeElement),true);

    await held();await page.keyboard.press("Enter");await waitHeld();
    await page.evaluate(()=>{
      window.inferenceQa.reviewFocus=[];
      document.addEventListener("focusin",event=>{
        const sequence=window.inferenceQa.reviewFocus;
        if(sequence.length<3)sequence.push(event.target.id);
      });
    });
    await fire(page,"finishRead");await title.waitFor();
    assert.deepEqual(await page.evaluate(()=>window.inferenceQa.reviewFocus),["tuning-review-title"]);
    await page.keyboard.press("Escape");assert.equal(await submit.evaluate(node=>node===document.activeElement),true);

    await held();await page.keyboard.press("Enter");await waitHeld();
    await page.evaluate(()=>{
      window.inferenceQa.reviewFocus.length=0;
      location.hash="#checks";
      window.inferenceQa.finishRead();
    });
    await page.locator('button[data-check="verify"]').waitFor();
    assert.equal((await page.evaluate(()=>window.inferenceQa.reviewFocus)).includes("tuning-review-title"),false);
    await choose(page,"tuning");await submit.waitFor();
    assert.equal(await page.locator("#tuning-review").isHidden(),true);
    assert.equal(await prompt.inputValue(),"3583");assert.equal(await output.inputValue(),"512");
    assert.deepEqual(await reviewCalls(),Array.from({length:3},()=>["inference_tuning_preview",{request:{
      targetId:"owned-inference-benchmark",workload:{pattern:"prose",promptTokens:3583,generateTokens:512,repeats:3},search:{kind:"baseline"}}}]));
    assert.deepEqual(await calls(page,"inference_tuning_run"),[]);
    assert.deepEqual(await calls(page,"inference_tuning_profile_apply"),[]);
  });
  if(nativeListing)await test("actual-rust-reopened-private-fixture-shown-with-no-rank",{route:"tuning",readNativeHistory:true,
    width:600,height:480,forced:"active"},async ({page})=>{
    const panel=page.locator("#tuning-evaluation"),history=panel.locator("#eval-history");
    if(!await panel.evaluate(el=>el.open))await panel.locator(":scope > summary").press("Enter");
    await role(panel,"Show local history").press("Enter");
    await role(history,"Local evaluation history","heading").waitFor();
    const saved=history.locator('ol > li > details[data-eval-history-part^="receipt:"]');
    await saved.locator(":scope > summary").press("Enter");
    await saved.getByText(/Fixture evidence only.*Not ranked/).waitFor();
    await text(saved,"Per-task evidence").press("Enter");
    const task=saved.locator('details[data-eval-history-part^="cases:"] li > strong').filter({hasText:/^Preview recovery$/}).locator("..");
    await task.getByText(/Round 1: 6 \/ 6 checks; 32 input and 24 output tokens/).waitFor();
    await task.getByText(/Round 2: 5 \/ 6 checks; 32 input and 24 output tokens/).waitFor();
    assert.equal(await role(saved,"Compare against this run’s scope").count(),0);
    assert.equal((await calls(page,"inference_eval_run")).length,0);
    assert.equal((await calls(page,"inference_eval_history")).length,1);
  });
  await test("fixed-agentic-evaluation-review-save-and-reopen",{route:"tuning",tuneReady:true,evaluationFixture:true,
    width:600,height:480,forced:"active"},async ({page})=>{
    const panel=page.locator("#tuning-evaluation"),summary=panel.locator(":scope > summary");
    const review=panel.locator("#eval-review"),result=panel.locator("#eval-result"),history=panel.locator("#eval-history");
    const invokeRuns=()=>calls(page,"inference_eval_run");
    const mark="Recover a simulated artifact preview";
    await summary.press("Enter");
    await role(panel,"Measured rounds","combobox").press("End");
    await role(panel,"Review evaluation").press("Enter");
    await review.getByText(/30 measured requests: 10 tasks × 3 rounds/).waitFor();
    await role(review,"Review this model evaluation","heading").waitFor();
    assert.equal(await focused(role(review,"Review this model evaluation","heading")),true);
    await text(review,"Review the 10 fixed tasks and checks").press("Enter");
    await text(review,"Agentic planning: "+mark+" (6 checks)").waitFor();
    assert.equal(await review.getByRole("listitem").count(),10);
    assert.deepEqual(await invokeRuns(),[]);
    await role(review,"Start reviewed evaluation").press("Enter");
    await panel.getByText(/1 \/ 30 task attempts/).waitFor();
    await fire(page,"completeModelEvaluationFixture");
    await result.getByText(/144 of 144 rubric checks passed/).waitFor();
    await text(result,"Per-task evidence").press("Enter");
    assert.equal(await result.getByText(/: 6 \/ 6 checks;/).count(),3);

    await role(page,"Checks","link").press("Enter");await page.locator('button[data-check="verify"]').waitFor();
    await choose(page,"tuning");await head(page,"Benchmark & Tune").waitFor();
    if(!await panel.evaluate(el=>el.open))await summary.press("Enter");
    await role(panel,"Show local history").press("Enter");
    await role(history,"Local evaluation history","heading").waitFor();
    const saved=history.locator('ol > li > details[data-eval-history-part^="receipt:"]');
    await saved.locator(":scope > summary").press("Enter");
    await saved.getByText(/144 of 144 rubric checks passed/).waitFor();
    await role(saved,"Compare against this run’s scope").press("Enter");
    await history.getByRole("region",{name:"Comparable run leaderboard",exact:true})
      .getByText(/144 of 144 checks/).waitFor();
    assert.equal((await invokeRuns()).length,1);
    assert.equal((await calls(page,"inference_eval_history")).length,2);
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth===document.documentElement.clientWidth),true);
  });
  await test("native-profile-retirement-replaces-confirmed-mounted-status",{...profileFixtures,width:600,height:480,forced:"active",
    tuningContextFixture:{observedSlotContextTokens:512,modelTrainingContextTokens:2048}},async ({page})=>{
    const submit=role(page,"Review benchmark"),start=role(page,"Start reviewed benchmark");
    const candidate=role(page,"Review this measured profile"),revert=role(page,"Review profile revert");
    const result=page.locator("#tuning-profile-result"),reportTitle=page.locator("#tuning-results-title");
    const prior="Applied the profile for the next matching app-owned launch.";
    const run=async ()=>{await submit.press("Enter");await start.press("Enter");
      await page.waitForFunction(()=>window.inferenceQa.run!==null);};
    await role(page,"Test type","combobox").press("End");
    await role(page,"4","checkbox").press("Space");
    await run();await fire(page,"measure",512);
    const id=await beginProfileRead(page,candidate,1,candidateRequest);
    await fire(page,"finishProfileRead",id);
    await beginProfileApply(page,role(page,"Apply for future launch"),id,"Applying the session profile…");
    await fire(page,"finishProfileApply");
    await text(result,prior).waitFor();
    await revert.waitFor();

    await run();await fire(page,"refuseTuningContext","effectiveContextUnverified");
    await page.locator("#tuning-results").getByText(/did not verify the slot context for this request/).waitFor();
    assert.equal(await result.textContent(),prior);
    await revert.waitFor();

    await run();await fire(page,"refuseTuningContext","effectiveContextChanged",true);
    await text(result,"The runtime withdrew the previous session profile. Review a new comparable benchmark before applying one.").waitFor();
    assert.equal(await focused(reportTitle),true,"Returning the matching receipt only moves the progress owner to results.");
    assert.equal(await candidate.count(),0);
    assert.equal(await revert.count(),0);
    await role(page,"Refresh eligible models").press("Enter");await settledTuningRefresh(page).waitFor();
    assert.equal(await revert.count(),0);
    assert.equal((await calls(page,"inference_tuning_run")).length,3);
    assert.deepEqual(await calls(page,profileWrite),[[profileWrite,{planId:id,confirmed:true}]]);
  });
  await test("deferred-revert-review-retains-keyboard-ownership",{...profileFixtures,forced:"active"},async ({page})=>{
    const origin=role(page,"Review profile revert"),title=page.locator("#tuning-review-title");
    const id=await beginProfileRead(page,origin,1,revertRequest);
    await traceFocus(page);
    await fire(page,"finishProfileRead",id);
    await title.waitFor();
    assert.equal(await title.textContent(),"Review profile revert");
    assert.equal(await focused(title),true);
    assert.deepEqual(await focusTrace(page),[["out","revert","tuning-review-title"],["in","tuning-review-title"]]);
    await dismissProfileReview(page,origin,"revert");

    const moved=await beginProfileRead(page,origin,2,revertRequest);
    const rail=await focusRailFromTuning(page);
    await traceFocus(page);
    await fire(page,"finishProfileRead",moved);
    await text(page,"Review ready. Continue to the review below.").waitFor();
    assert.equal(await focused(rail),true);
    assert.deepEqual(await focusTrace(page),[]);
    await role(page,"Cancel review").press("Enter");
    assert.equal(await focused(origin),true);

    const stale=await beginProfileRead(page,origin,3,revertRequest);
    await role(page,"Checks","link").press("Enter");
    await page.locator('button[data-check="verify"]').waitFor();
    await choose(page,"tuning");
    await origin.waitFor();
    const fresh=await beginProfileRead(page,origin,4,revertRequest);
    await traceFocus(page);
    await fire(page,"finishProfileRead",stale);
    await settle(page);
    assert.equal(await page.locator("#tuning-review").isHidden(),true);
    assert.equal(await focused(origin),true);
    assert.equal(await origin.getAttribute("aria-disabled"),"true");
    assert.deepEqual(await focusTrace(page),[]);
    await fire(page,"finishProfileRead",fresh);
    await title.waitFor();
    assert.equal(await focused(title),true);
    await dismissProfileReview(page,origin,"revert");
    assert.deepEqual(await calls(page,profileWrite),[]);
    assert.deepEqual(await calls(page,"inference_tuning_run"),[]);
  });
  for(const keepFocus of [true,false])await test(keepFocus?"confirmed-revert-keeps-its-keyboard-result":"confirmed-revert-respects-global-navigation-focus",
    profileFixtures,async ({page})=>{
    const origin=role(page,"Review profile revert"),title=page.locator("#tuning-review-title");
    const id=await beginProfileRead(page,origin,1,revertRequest);
    await fire(page,"finishProfileRead",id);
    await title.waitFor();
    assert.equal(await focused(title),true);
    const result=await beginProfileApply(page,role(page,"Revert for future launch"),id,"Reverting the session profile…");
    const anchor=keepFocus?await result.elementHandle():await (await focusRailFromTuning(page)).elementHandle();
    await traceFocus(page);
    await fire(page,"finishProfileApply");
    await result.filter({hasText:"Reverted the session profile."}).waitFor();
    await page.locator('button[data-tuning-action="revert"]').waitFor({state:"detached"});
    assert.equal(await anchor.evaluate(node=>node.isConnected&&document.activeElement===node),true);
    await anchor.dispose();
    assert.deepEqual(await focusTrace(page),[],"Completion must not refocus Review benchmark.");
    if(keepFocus) {
      const inventory="inference_tuning_inventory",reads=(await calls(page,inventory)).length;
      const previewBefore=await calls(page,profileRead);
      await fire(page,"replaceProfileGeneration");
      await role(page,"Refresh eligible models").press("Enter");
      await page.getByText(/Pinned replacement runtime fixture · Observed fixture device/).waitFor();
      assert.equal(await role(page,"Verified model","combobox").inputValue(),revertRequest.targetId);
      assert.equal(await result.textContent(),"","A success from the previous fingerprint cannot describe its replacement.");
      assert.equal(await text(page,"Reverted the session profile.").count(),0);
      assert.deepEqual((await calls(page,inventory)).slice(reads),[[inventory,null]]);
      assert.deepEqual(await calls(page,profileRead),previewBefore);
      assert.deepEqual(await calls(page,"inference_tuning_run"),[]);
    }
    assert.deepEqual(await calls(page,profileWrite),[[profileWrite,{planId:id,confirmed:true}]]);
  });
  await test("measured-profile-focus-survives-rail-and-a-new-tuning-visit",{...profileFixtures,width:1070,height:720},async ({page})=>{
    const submit=role(page,"Review benchmark"),type=role(page,"Test type","combobox");
    await type.press("End");
    const threads=page.getByRole("checkbox",{name:"4",exact:true});
    await threads.press("Space");
    assert.equal(await threads.isChecked(),true);
    await submit.press("Enter");
    await role(page,"Start reviewed benchmark").press("Enter");
    await expectCalls(page,"inference_tuning_run",1);
    await fire(page,"measure");
    const origin=role(page,"Review this measured profile"),title=page.locator("#tuning-review-title");
    await origin.waitFor();
    const id=await beginProfileRead(page,origin,1,candidateRequest);
    await traceFocus(page);
    await fire(page,"finishProfileRead",id);
    await title.waitFor();
    assert.equal(await title.textContent(),"Review measured profile");
    assert.equal(await focused(title),true);
    assert.deepEqual(await focusTrace(page),[["out","apply","tuning-review-title"],["in","tuning-review-title"]]);
    await dismissProfileReview(page,origin,"apply");

    const moved=await beginProfileRead(page,origin,2,candidateRequest);
    const rail=await focusRailFromTuning(page);
    await traceFocus(page);
    await fire(page,"finishProfileRead",moved);
    await title.waitFor();
    assert.equal(await focused(rail),true);
    assert.deepEqual(await focusTrace(page),[]);
    const result=await beginProfileApply(page,role(page,"Apply for future launch"),moved,"Applying the session profile…");
    const reportDisclosure=page.locator("#tuning-results > details > summary");
    for(let index=0;index<8&&!await focused(reportDisclosure);index++)await page.keyboard.press("Tab");
    assert.equal(await focused(reportDisclosure),true);
    await page.keyboard.press("Enter");
    assert.equal(await reportDisclosure.evaluate(node=>node.parentElement.open),true);
    const viewed=await reportDisclosure.elementHandle();
    await traceFocus(page);
    await fire(page,"finishProfileApply");
    await result.filter({hasText:"Applied the profile for the next matching app-owned launch."}).waitFor();
    assert.equal(await viewed.evaluate(node=>node.isConnected&&document.activeElement===node&&node.parentElement.open),true,
      "Updating the profile must not replace or collapse the focused benchmark evidence.");
    await viewed.dispose();
    assert.deepEqual(await focusTrace(page),[]);
    await text(page.locator("#tuning-form-slot"),"CPU threads: 4").waitFor();

    const revert=role(page,"Review profile revert");
    const leaving=await beginProfileRead(page,revert,3,revertRequest);
    await fire(page,"finishProfileRead",leaving);
    await title.waitFor();
    await beginProfileApply(page,role(page,"Revert for future launch"),leaving,"Reverting the session profile…");
    await role(page,"Checks","link").press("Enter");
    const check=page.locator('button[data-check="verify"]');
    await check.waitFor();
    assert.equal(await check.isDisabled(),true,"Confirmed profile mutation stays exclusive during navigation.");
    await choose(page,"tuning");
    await submit.waitFor();
    const returned=await page.evaluateHandle(()=>document.activeElement);
    assert.equal(await returned.evaluate(node=>node===document.querySelector("#view")),true);
    await traceFocus(page);
    await fire(page,"finishProfileApply");
    await result.filter({hasText:"Reverted the session profile."}).waitFor();
    await page.locator('button[data-tuning-action="revert"]').waitFor({state:"detached"});
    assert.equal(await returned.evaluate(node=>node.isConnected&&node===document.activeElement),true);
    await returned.dispose();
    assert.equal(await page.locator("#tuning-review").isHidden(),true);
    assert.deepEqual(await focusTrace(page),[],"The old confirmation never claims the new visit's focus.");
    assert.deepEqual(await calls(page,profileWrite),[
      [profileWrite,{planId:moved,confirmed:true}],[profileWrite,{planId:leaving,confirmed:true}]
    ]);
    assert.equal((await calls(page,"inference_tuning_run")).length,1,"Only the isolated fixture measurement ran.");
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
    await openWorkspace(page);
    await text(page,"Benchmark in progress").waitFor();
    const follow=role(page,"Open Benchmark & Tune →","link");
    await follow.press("Enter");
    await role(page,"Cancel benchmark").waitFor();
    assert.deepEqual(await calls(page,"inference_tuning_cancel"),[]);
    assert.equal((await calls(page,"inference_tuning_run")).length,1);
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
  async function chooseVerifiedFixtureModel(page) {
    await role(page,"Next page").press("Enter");
    const card=page.locator("[data-model-owned]").filter({hasText:verifiedName});
    await role(card,"Verify files").press("Enter");
    await role(card,"Choose for Services").press("Enter");
  }
  async function openWorkspace(page) {
    await role(page,"Workspace","link").press("Enter");
    await head(page,"Control room").waitFor();
  }
  await test("workspace-follows-managed-inference-without-another-launch",{route:"services",width:600,ready:true},async ({page})=>{
    await text(page,"Ready for requests").waitFor();
    await openWorkspace(page);
    await text(page,"Local inference activity").waitFor();
    const follow=page.locator("#overview-activity-link");
    assert.equal(await follow.getAttribute("href"),"#services");
    await follow.press("Enter");
    await text(page,"Ready for requests").waitFor();
    assert.equal((await calls(page,"inference_service_watch")).length,1);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    await role(page,"Stop service").press("Enter");
    await text(page,"Stopping").waitFor();
    await openWorkspace(page);
    await follow.focus();
    await fire(page,"service","stopped",6);
    await text(page,"No checks yet").waitFor();
    assert.equal(await follow.getAttribute("href"),"#checks");
    assert.equal(await follow.evaluate(node=>node===document.activeElement),true);
    await layout(page,"workspace activity returns to Checks at 600×480");
  });
  await test("workspace-does-not-offer-control-of-an-observed-only-benchmark",{route:"services",observedTuning:true,width:600},async ({page})=>{
    await text(page,"Benchmark worker active").waitFor();
    const worker=page.locator("#inference-benchmark-announcement");
    assert.equal(await worker.getAttribute("role"),"status");
    assert.equal(await worker.getAttribute("aria-atomic"),"true");
    assert.equal(await worker.textContent(),"A benchmark worker is active. It does not accept Playground prompts.");
    await openWorkspace(page);
    await text(page,"Local inference activity").waitFor();
    assert.equal(await text(page,"Benchmark in progress").count(),0);
    await role(page,"Open Inference services →","link").press("Enter");
    await text(page,"Benchmark worker active").waitFor();
    assert.equal(await role(page,"Stop service").count(),0);
    assert.equal(await role(page,"Cancel benchmark").count(),0);
    assert.equal(await worker.textContent(),"","Remount must not announce the already-observed worker again.");
    await fire(page,"service","stopping",3);
    assert.equal(await worker.textContent(),"");
    await fire(page,"service","stopped",4);
    assert.equal(await worker.textContent(),"The benchmark worker is no longer active.");
    assert.deepEqual(await calls(page,"inference_service_stop"),[]);
    assert.deepEqual(await calls(page,"inference_tuning_cancel"),[]);
  });
  await test("service-status-failure-and-owned-watch-have-ordered-authority",
    {route:"services",ready:true},async ({page})=>{
    const refresh=role(page,"Refresh service status");
    const play=role(page,"Open Playground","link");
    const error=page.locator("#inference-service-error");
    const nextReply=()=>page.waitForFunction(()=>!!window.inferenceQa.rejectServiceStatus);
    const requestStatus=async()=>{
      await fire(page,"holdServiceStatus");await refresh.press("Enter");await nextReply();
    };
    await play.waitFor();
    await requestStatus();
    await fire(page,"service","ready",3);
    await fire(page,"deliverStatusFailure");
    await page.waitForFunction(()=>!document.querySelector("#inference-status-refresh").disabled);
    assert.equal(await play.isVisible(),true);
    assert.equal(await error.textContent(),"");

    await requestStatus();
    await fire(page,"deliverStatusFailure");
    await text(page,"Service status unavailable").waitFor();
    assert.equal(await error.textContent(),"The fixture service status read failed.");
    assert.equal(await play.count(),0);
    await fire(page,"repeatObservation");
    await fire(page,"foreignReady",5);
    assert.equal(await play.count(),0,"Duplicate or other-owner observations cannot restore failed readiness.");
    assert.equal(await error.textContent(),"The fixture service status read failed.");

    await requestStatus();
    await choose(page,"playground");
    assert.equal(await prompt(page).getAttribute("readonly"),"");
    await prompt(page).focus();
    await fire(page,"service","ready",4);
    await page.waitForFunction(()=>!document.querySelector("#inference-chat-prompt").readOnly);
    assert.equal(await prompt(page).evaluate(node=>node===document.activeElement),true);
    await fire(page,"deliverStatusFailure");
    await settle(page);
    assert.equal(await prompt(page).getAttribute("readonly"),null,"Late failure cannot eclipse the newer owned Ready again.");
    assert.deepEqual(await calls(page,"inference_service_status"),Array.from({length:3},()=>["inference_service_status",null]));
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    assert.deepEqual(await calls(page,"inference_chat_begin"),[]);
  });
  await test("uncertain-native-exit-keeps-workstation-locked",{route:"services",ready:true},async ({page})=>{
    await text(page,"Ready for requests").waitFor();
    await expectCalls(page,"inference_service_watch",1);
    await fire(page,"requireRestart",true);
    await head(page,"Inference services").waitFor();
    await role(page,"Restart required","heading").waitFor();
    await text(page,"The fixture worker exit could not be confirmed.").waitFor();
    await text(page.locator("#inference-service-recovery"),restartInstruction).waitFor();
    assert.equal(await page.locator("#announcement").textContent(),restartInstruction);
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    assert.equal(await role(page,"Stop service").count(),0);
    await openWorkspace(page);
    await text(page,"Restart required").waitFor();
    await role(page,"Checks","link").press("Enter");
    const check=page.locator('button[data-check="verify"]');
    await check.waitFor();
    assert.equal(await check.isDisabled(),true);
    assert.equal(await page.locator("#checks-inference-gate").textContent(),restartInstruction);
    const currentFocus=await page.evaluateHandle(()=>document.activeElement);
    await fire(page,"oldReady");await fire(page,"repeatObservation");await settle(page);
    assert.equal(await check.isDisabled(),true);
    assert.equal(await currentFocus.evaluate(node=>node===document.activeElement),true);
    await currentFocus.dispose();
    await choose(page,"playground");
    await head(page,"Playground").waitFor();
    const prompt=page.locator("#inference-chat-prompt");
    await prompt.waitFor();
    await page.locator("#inference-chat-route-status").filter({hasText:restartInstruction}).waitFor();
    assert.equal((await prompt.getAttribute("readonly"))!==null,true);
    assert.match(await page.locator("#inference-chat-prompt-help").textContent(),/closed and reopened/);
    assert.deepEqual(await calls(page,"inference_chat_begin"),[]);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
  for(const reverse of [false,true]){
    await test("stop-awaits-authoritative-cleanup-"+(reverse?"watch-first":"reply-first"),
      {route:"services",ready:true},async ({page})=>{
        await text(page,"Ready for requests").waitFor();
        await page.evaluate(()=>{window.inferenceQa.holdNativeStop="failed";});
        await role(page,"Stop service").press("Enter");
        await page.waitForFunction(()=>!!window.inferenceQa.replyNativeStop);
        const reply=()=>fire(page,"replyNativeStop");
        const caution=text(page,"Stop requested. Waiting for the native supervisor to confirm the result.");
        if(!reverse){
          await reply();await settle(page);
          await caution.waitFor();
          assert.equal(await role(page,"Review service launch").isDisabled(),true);
          assert.equal(await role(page,"Stop requested…").getAttribute("aria-disabled"),"true");
          await fire(page,"requireRestart",true);
        } else {
          await fire(page,"service","stopped",3);
          await text(page,"Stopped").waitFor();
          assert.equal(await caution.count(),0);
          await reply();await settle(page);
          await text(page,"Stopped").waitFor();
        }
        if(!reverse)await role(page,"Restart required","heading").waitFor();
        await openWorkspace(page);
        await role(page,"Checks","link").press("Enter");
        const check=page.locator('button[data-check="verify"]');
        await check.waitFor();
        assert.equal(await check.isEnabled(),reverse);
        assert.deepEqual(await calls(page,"inference_service_stop"),[["inference_service_stop",{id:serviceID}]]);
        assert.deepEqual(await calls(page,"inference_service_start"),[]);
      });
  }
  for(const source of ["watch","status"]){
    await test("observed-stopping-outlives-lost-stop-reply-"+source,{route:"services",ready:true},async ({page})=>{
      const stop=page.locator("#inference-service-stop"),title=page.locator("#inference-service-state-title");
      const stopping=text(title,"Stopping"),review=role(page,"Review service launch");
      const fault=page.locator("#inference-service-error"),refresh=role(page,"Refresh service status");
      await text(title,"Ready for requests").waitFor();
      await expectCalls(page,"inference_service_watch",1);
      await page.evaluate(()=>{window.inferenceQa.holdRejectedNativeStop=true;});
      await stop.press("Enter");
      await page.waitForFunction(()=>typeof window.inferenceQa.rejectHeldNativeStop==="function");
      await fire(page,"observeHeldStop",source==="watch");
      if(source==="status")await refresh.press("Enter");
      await stopping.waitFor();
      await fire(page,"rejectHeldNativeStop");
      await settle(page);
      assert.equal(await title.textContent(),"Stopping","The current worker was independently observed stopping.");
      assert.equal(await fault.textContent(),"");
      assert.equal(await stop.getAttribute("aria-disabled"),"true");
      assert.equal(await review.isDisabled(),true);
      if(source==="watch")assert.equal(await stop.evaluate(node=>node===document.activeElement),true);
      // An empty status is not native terminal proof and cannot release this
      // exact worker or the workstation while the Stop is owned.
      await page.evaluate(()=>{window.inferenceQa.emptyNextServiceStatus=true;});
      await refresh.press("Enter");
      await expectCalls(page,"inference_service_status",source==="watch"?1:2);
      await settle(page);
      assert.equal(await title.textContent(),"Stopping");
      await choose(page,"playground");
      await head(page,"Playground").waitFor();
      const prompt=page.locator("#inference-chat-prompt");
      await prompt.waitFor();
      assert.notEqual(await prompt.getAttribute("readonly"),null);
      await openWorkspace(page);
      await role(page,"Checks","link").press("Enter");
      const check=page.locator('button[data-check="verify"]');
      await check.waitFor();
      assert.equal(await check.isDisabled(),true);
      await fire(page,"service","stopped",4);
      await page.waitForFunction(()=>!document.querySelector('button[data-check="verify"]').disabled);
      // Reopen the original Services history entry; the earlier trusted
      // disclosure and keyboard checks already exercised route activation.
      for (const heading of ["Control room","Playground","Inference services"]) {
        await page.goBack();
        await head(page,heading).waitFor();
      }
      await text(title,"Stopped").waitFor();
      assert.equal(await fault.textContent(),"");
      assert.deepEqual(await calls(page,"inference_service_stop"),[["inference_service_stop",{id:serviceID}]]);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      assert.deepEqual(await calls(page,"inference_chat_begin"),[]);
    });
  }
  await test("authoritative-clean-stop-retires-lost-stop-reply",{route:"services",ready:true},async ({page})=>{
    await text(page,"Ready for requests").waitFor();
    await page.evaluate(()=>{window.inferenceQa.rejectNativeStop=true;});
    await role(page,"Stop service").press("Enter");
    await text(page,"The fixture Stop reply was lost.").waitFor();
    await role(page,"Refresh service status").press("Enter");
    await expectCalls(page,"inference_service_status",1);
    await text(page,"Stop not confirmed").waitFor();
    await choose(page,"playground");
    const prompt=page.locator("#inference-chat-prompt");
    await prompt.waitFor();
    assert.equal((await prompt.getAttribute("readonly"))!==null,true);
    await fire(page,"service","stopped",3);
    await choose(page,"services");
    await text(page,"Stopped").waitFor();
    assert.equal(await text(page,"The fixture Stop reply was lost.").count(),0);
    assert.deepEqual(await calls(page,"inference_service_status"),[["inference_service_status",null]]);
    assert.deepEqual(await calls(page,"inference_chat_begin"),[]);
  });
  for(const order of ["channel-first","invoke-first","no-valid-terminal"]){
    await test("ordinary-abandoned-chat-drains-only-on-owned-proof-"+order,{route:"playground",ready:true,compactionFixture:true},
      async ({page})=>{
        const begin="inference_chat_begin",stream="inference_chat_stream",cancel="inference_chat_cancel";
        const status=page.locator("#inference-chat-status"),route=page.locator("#inference-chat-route-status");
        const input=prompt(page),send=task(page),error=page.locator("#inference-chat-error");
        const bId="b".repeat(32),bModel="gguf-"+(24).toString(16).padStart(64,"0");
        await route.filter({hasText:/Inference-Fixture-25.*Ready for prompts/}).waitFor();
        await input.fill("Only the old runtime may see this prompt.");
        await send.press("Enter");
        await expectCalls(page,stream,1);
        await fire(page,"chat","start");
        await fire(page,"chat","delta","Only the old runtime's partial output.");
        await text(page,"Only the old runtime's partial output.").waitFor();
        await fire(page,"holdDetachedOrdinary");
        const [,oldStream]= (await calls(page,stream))[0];
        await role(page,"Open Inference services","link").press("Enter");
        await head(page,"Inference services").waitFor();
        await role(page,"Stop service").press("Enter");
        await text(page.locator("#inference-service-state-title"),"Stopping").waitFor();
        await fire(page,"service","stopped",4);
        await text(page.locator("#inference-service-state-title"),"Stopped").waitFor();
        assert.deepEqual(await calls(page,"inference_service_stop"),[["inference_service_stop",{id:serviceID}]]);
        const picker=model(page),review=role(page,"Review service launch");
        await page.waitForFunction(id=>Array.from(document.querySelector("#inference-launch-model")?.options??[]).some(row=>row.value===id),bModel);
        await picker.press("End");
        assert.equal(await picker.inputValue(),bModel);
        await page.locator("#inference-launch-review:enabled").waitFor();
        await review.press("Enter");
        const start=role(role(page,"Review service launch","dialog"),"Start local service");
        await page.locator("#inference-review-start:enabled").waitFor();
        await start.press("Enter");
        await expectCalls(page,"inference_service_start",1);
        assert.equal((await calls(page,"inference_service_start"))[0][1].request.modelId,bModel);
        await fire(page,"admitDetachedSuccessor");
        await role(page,"Open Playground","link").press("Enter");
        await head(page,"Playground").waitFor();
        await route.filter({hasText:/Inference-Fixture-24.*Ready for prompts/}).waitFor();
        await page.waitForFunction(()=>window.inferenceQa.detachedOrdinaryStopReady());
        assert.deepEqual(await calls(page,cancel),[[cancel,{requestId:oldStream.requestId}]]);
        const bPrompt="A new prompt for the new owned runtime.";
        await input.fill(bPrompt);
        const waiting="Waiting for the previous request to be released…";
        const unavailable=async()=>{
          await text(status,waiting).waitFor();
          assert.equal(await send.getAttribute("aria-disabled"),"true");
          assert.equal(await input.inputValue(),bPrompt);
          assert.equal(await error.textContent(),"");
          assert.equal((await calls(page,begin)).length,1);
        };
        await unavailable();
        await fire(page,"detachedOrdinaryEvent","wrong");
        await fire(page,"detachedOrdinaryEvent","malformed");
        if(order==="no-valid-terminal"){
          await fire(page,"settleDetachedOrdinaryStream","lost");
          await settle(page);
          await unavailable();
          assert.equal(await focused(input),true);
          assert.equal(await page.locator("#inference-chat-transcript li").count(),0);
          // The existing Cancel Invoke fallback does not certify a drain.
          // If native still owns A, an explicit B retry gets a refusal.
          await fire(page,"replyDetachedOrdinaryStop","lost");
          await page.waitForFunction(()=>document.querySelector("#inference-chat-send")?.getAttribute("aria-disabled")==="false");
          await send.press("Enter");
          await error.filter({hasText:"Finish or cancel the current chat request first."}).waitFor();
          assert.equal(await input.inputValue(),bPrompt);
          assert.equal(await page.locator("#inference-chat-transcript li").count(),0);
          assert.equal((await calls(page,begin)).length,2);
          assert.equal((await calls(page,stream)).length,1);
          assert.deepEqual(await calls(page,cancel),[[cancel,{requestId:oldStream.requestId}]]);
          return;
        }
        await fire(page,"drainDetachedOrdinary");
        if(order==="invoke-first"){
          await fire(page,"settleDetachedOrdinaryStream","ok");
          await settle(page);
          await unavailable();
        }
        await fire(page,"detachedOrdinaryEvent",order==="invoke-first"?"done":"cancelled");
        await page.waitForFunction(()=>document.querySelector("#inference-chat-send")?.getAttribute("aria-disabled")==="false");
        assert.equal(await focused(input),true);
        await send.press("Enter");
        await expectCalls(page,stream,2);
        assert.deepEqual((await calls(page,begin)).at(-1),[begin,{request:{
          serviceId:bId,messages:[{role:"user",content:bPrompt}],settings:{}
        }}]);
        await fire(page,"chat","start");
        await fire(page,"chat","delta","The successor stream remains independent.");
        await text(page,"The successor stream remains independent.").waitFor();
        const unsent="Another draft, not yet sent.";
        await input.fill(unsent);
        // Duplicates for A and either late normal transport outcome must not
        // finish B, move focus, clear its draft, or touch its release counter.
        await fire(page,"detachedOrdinaryEvent","cancelled");
        if(order==="channel-first")await fire(page,"settleDetachedOrdinaryStream","ok");
        await fire(page,"chat","done",undefined,"stop");
        await text(status,"Response finished.").waitFor();
        if(order==="channel-first") {
          assert.equal(await page.evaluate(()=>window.inferenceQa.detachedOrdinaryStopReady()),true);
          await fire(page,"replyDetachedOrdinaryStop","lost");
        } else await fire(page,"replyDetachedOrdinaryStop","stopRequested");
        await settle(page);
        assert.equal(await input.inputValue(),unsent);
        assert.equal(await focused(input),true);
        assert.equal(await error.textContent(),"");
        assert.equal(await send.getAttribute("aria-disabled"),"false");
        assert.equal(await page.locator("#inference-chat-transcript li").count(),2);
        assert.equal(await text(page,"Only the old runtime's partial output.").count(),0);
        assert.deepEqual(await calls(page,cancel),[[cancel,{requestId:oldStream.requestId}]]);
      });
  }
  for(const order of ["observation-first","reply-first","terminal-first","ack-only"]){
    await test("launch-authority-"+order,{route:"services",workedExample:true},async ({page})=>{
      await head(page,"Inference services").waitFor();
      await selectExampleModel(page);
      const review=role(page,"Review service launch"),readyLink=role(page,"Open Playground","link");
      const launchError=page.locator("#inference-service-error"),serviceTitle=page.locator("#inference-service-state-title");
      await review.press("Enter");
      const dialog=role(page,"Review service launch","dialog");
      const start=role(dialog,"Start local service"),approved=dialog.locator("#inference-review-start:enabled");
      await approved.waitFor();
      await start.press("Enter");
      await expectCalls(page,"inference_service_start",1);
      assert.deepEqual((await calls(page,"inference_service_start"))[0][1],{
        request:{backend:"rustyLlama",modelId:example.handle,settings:{},promptFormat:{kind:"modelMetadata"}},
        consent:{confirmed:true,reviewId:"1".padStart(32,"0"),memoryAcknowledged:false}
      });
      if(order==="reply-first") {
        await fire(page,"finishLaunchReply","lost");
        await text(page,"Launch not confirmed").waitFor();
        await text(launchError,"The fixture launch acknowledgement was lost.").waitFor();
        assert.equal(await review.isDisabled(),true);
        assert.equal(await readyLink.count(),0);
        await choose(page,"playground");
        const composer=prompt(page);
        await composer.waitFor();
        await composer.focus();
        assert.equal(await composer.getAttribute("readonly"),"");
        await fire(page,"publishLaunchObservation","ready");
        await page.waitForFunction(()=>document.getElementById("inference-chat-prompt")?.readOnly===false);
        assert.equal(await focused(composer),true,"A native observation must not move the focused draft.");
        await choose(page,"services");
      } else if(order==="ack-only") {
        await fire(page,"finishLaunchReply","out-of-phase");
        await text(page,"Launch not confirmed").waitFor();
        await text(launchError,"The local runtime returned an unexpected launch receipt.").waitFor();
        assert.equal(await readyLink.count(),0,"A command reply is not a native Ready observation.");
        await role(page,"Refresh service status").press("Enter");
        await expectCalls(page,"inference_service_status",1);
        await page.locator("#inference-service-status").filter({hasText:/No new service was confirmed/}).waitFor();
        assert.equal(await serviceTitle.textContent(),"Launch not confirmed");
        assert.equal(await review.isEnabled(),true,"An explicit read may offer a fresh review without confirming the previous launch.");
        assert.equal(await readyLink.count(),0);
        await fire(page,"publishLaunchObservation","ready");
      } else {
        await fire(page,"publishLaunchObservation",order==="terminal-first"?"failed":"ready");
        const rail=role(page,"Preferences","link");
        await rail.focus();
        await fire(page,"finishLaunchReply",order==="terminal-first"?"malformed":"lost");
        await settle(page);
        assert.equal(await focused(rail),true,"A delayed launch reply must not move focus.");
      }
      if(order==="terminal-first") {
        await text(serviceTitle,"Service failed").waitFor();
        await text(page,"The admitted fixture worker failed its own readiness check.").waitFor();
        assert.equal(await review.isEnabled(),true);
        assert.equal(await readyLink.count(),0);
      } else {
        await text(serviceTitle,"Ready for requests").waitFor();
        await readyLink.waitFor();
        assert.equal(await review.isDisabled(),true,"The actual service still owns the workstation.");
      }
      assert.equal(await launchError.textContent(),"");
      assert.equal((await calls(page,"inference_service_start")).length,1);
      assert.deepEqual(await calls(page,"inference_service_status"),order==="ack-only"?[["inference_service_status",null]]:[]);
      assert.deepEqual(await calls(page,"inference_chat_begin"),[]);
    });
  }

  for(const width of [600,1440]){
    await test("an-unsubmitted-launch-review-cannot-outlive-its-services-view-"+width,
      {route:"services",workedExample:true,width},async ({page})=>{
        const review=role(page,"Review service launch");
        const dialog=role(page,"Review service launch","dialog");
        const ready=dialog.locator("#inference-review-start:enabled");
        const start=role(dialog,"Start local service");
        const raw=async route=>{
          await page.evaluate(route=>history.replaceState(history.state,"","#"+route),route);
          assert.equal(await page.evaluate(()=>location.hash),"#"+route);
          // The accepted router visit has not rendered the new route yet.
          assert.equal(await page.locator("#page-title").textContent(),"Inference services");
        };
        await selectExampleModel(page);
        await page.locator("#inference-launch-review:enabled").waitFor();
        await raw("overview");
        await review.press("Enter");
        await settle(page);
        assert.deepEqual(await calls(page,"inference_service_review"),[]);
        assert.deepEqual(await calls(page,"inference_service_start"),[]);
        assert.equal(await dialog.count(),0,"The stale visible control did not open a native review.");
        await raw("services");
        await review.press("Enter");
        await ready.waitFor();
        await expectCalls(page,"inference_service_review",1);
        await raw("overview");
        assert.equal(await dialog.isVisible(),true);
        assert.equal(await start.isEnabled(),true);
        await start.press("Enter");
        await settle(page);
        assert.deepEqual(await calls(page,"inference_service_start"),[]);
        assert.equal(await dialog.isVisible(),true,"A stale confirmation did not consume the old modal.");
        await raw("services");
        await page.evaluate(()=>{location.hash="#overview";});
        await head(page,"Control room").waitFor();
        assert.equal(await dialog.count(),0,"Committed route departure retires the old modal.");
        await choose(page,"services");
        await head(page,"Inference services").waitFor();
        await page.locator("#inference-launch-review:enabled").waitFor();
        assert.equal(await model(page).inputValue(),example.handle,"The already chosen last-page model is retained.");
        assert.equal(await role(page,"Next model page").isDisabled(),true);
        assert.equal((await calls(page,"model_list_owned")).length,2);
        await review.press("Enter");
        await ready.waitFor();
        await expectCalls(page,"inference_service_review",2);
        await start.press("Enter");
        await expectCalls(page,"inference_service_start",1);
        assert.deepEqual((await calls(page,"inference_service_start"))[0][1],{
          request:{backend:"rustyLlama",modelId:example.handle,settings:{},promptFormat:{kind:"modelMetadata"}},
          consent:{confirmed:true,reviewId:"2".padStart(32,"0"),memoryAcknowledged:false}
        });
        await page.evaluate(()=>{location.hash="#overview";});
        await head(page,"Control room").waitFor();
        await fire(page,"resolveLaunch");
        await choose(page,"services");
        await text(page.locator("#inference-service-state-title"),"Ready for requests").waitFor();
        assert.deepEqual(await calls(page,"inference_service_stop"),[]);
        assert.deepEqual(await calls(page,"inference_chat_begin"),[]);
        assert.equal((await calls(page,"inference_service_start")).length,1);
    });
  }


  await test("reviewed-explicit-cpu-launch-keeps-zero-and-shows-runtime-dependency",
    {route:"services",workedExample:true,cpuLaunchFixture:true},async ({page})=>{
      await head(page,"Inference services").waitFor();
      await selectExampleModel(page);
      await text(page,"Advanced service settings").press("Enter");
      await role(page,"GPU layers","spinbutton").fill("0");
      await role(page,"Review service launch").press("Enter");
      const dialog=role(page,"Review service launch","dialog");
      await text(dialog,"CPU only. This Rusty Llama build still needs its ROCm libraries to start.").waitFor();
      assert.deepEqual((await calls(page,"inference_service_review"))[0][1].request.settings,{gpuLayers:0});
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      await page.locator("#inference-review-start:enabled").waitFor();
      await role(dialog,"Start local service").press("Enter");
      await expectCalls(page,"inference_service_start",1);
      const [[,start]]=await calls(page,"inference_service_start");
      assert.deepEqual(start.request.settings,{gpuLayers:0});
      assert.equal(start.consent.confirmed,true);
      assert.deepEqual(await calls(page,"inference_chat_begin"),[]);
    });
  await test("one-shot-cpu-validation-keeps-and-focuses-applicable-settings",
    {route:"services",workedExample:true,cpuLaunchFixture:true},async ({page})=>{
      await head(page,"Inference services").waitFor();
      await selectExampleModel(page);
      const advanced=text(page,"Advanced service settings"),cpu=role(page,"Review CPU-only launch"),
        ordinary=role(page,"Review service launch"),dialog=role(page,"Review service launch","dialog"),
        error=page.locator("#inference-launch-error"), context=role(page,"Context size","spinbutton"),
        gpu=role(page,"GPU layers","spinbutton");
      const focused=loc=>loc.evaluate(node=>node===document.activeElement);
      await advanced.press("Enter");
      await gpu.press("e");
      await context.press("e");
      for(const field of [gpu,context]){
        assert.equal(await field.evaluate(node=>node.validity.badInput),true);
      }
      await advanced.press("Enter");
      assert.equal(await advanced.evaluate(node=>node.parentElement.open),false);
      await cpu.press("Enter");
      await error.filter({hasText:/^Context size: .+/}).waitFor();
      assert.equal(await error.getAttribute("role"),"alert");
      assert.equal(await error.textContent(),"Context size: "+await context.evaluate(node=>node.validationMessage));
      assert.equal(await advanced.evaluate(node=>node.parentElement.open),true);
      assert.equal(await focused(context),true);
      assert.equal(await dialog.count(),0);
      assert.deepEqual(await calls(page,"inference_service_review"),[]);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);

      await context.press("ControlOrMeta+a");
      await context.press("0");
      assert.equal(await context.evaluate(node=>node.validity.rangeUnderflow),true);
      await cpu.press("Enter");
      assert.equal(await focused(context),true);
      assert.equal(await error.textContent(),"Context size: "+await context.evaluate(node=>node.validationMessage));
      assert.deepEqual(await calls(page,"inference_service_review"),[]);

      await context.press("ControlOrMeta+a");
      await page.keyboard.type("4096");
      assert.equal(await error.textContent(),"");
      await ordinary.press("Enter");
      assert.equal(await focused(gpu),true,"Ordinary submit still uses browser validation for the malformed GPU draft.");
      assert.deepEqual(await calls(page,"inference_service_review"),[]);
      assert.equal(await gpu.evaluate(node=>node.validity.badInput),true);
      await cpu.press("Enter");
      await dialog.locator("#inference-review-start:enabled").waitFor();
      assert.deepEqual((await calls(page,"inference_service_review"))[0][1].request.settings,{contextSize:4096,gpuLayers:0});
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      await page.keyboard.press("Escape");
      assert.equal(await focused(cpu),true);
      assert.equal(await gpu.evaluate(node=>node.validity.badInput),true,"A CPU review does not edit the GPU draft.");
      await gpu.press("ControlOrMeta+a");
      await gpu.press("8");
      await ordinary.press("Enter");
      await dialog.locator("#inference-review-start:enabled").waitFor();
      assert.deepEqual((await calls(page,"inference_service_review"))[1][1].request.settings,{contextSize:4096,gpuLayers:8});
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
    });
  await test("earlier-same-model-observation-is-not-the-retry-ack",{route:"services",workedExample:true},async ({page})=>{
    await head(page,"Inference services").waitFor();
    await selectExampleModel(page);
    const review=role(page,"Review service launch"),dialog=role(page,"Review service launch","dialog");
    const start=role(dialog,"Start local service"),approved=dialog.locator("#inference-review-start:enabled");
    async function confirm(ordinal) {
      await review.press("Enter");
      await approved.waitFor();
      await start.press("Enter");
      await expectCalls(page,"inference_service_start",ordinal);
    }
    await confirm(1);
    await fire(page,"finishLaunchReply","lost");
    await text(page,"Launch not confirmed").waitFor();
    assert.equal(await review.isDisabled(),true);
    await role(page,"Refresh service status").press("Enter");
    await expectCalls(page,"inference_service_status",1);
    await page.locator("#inference-service-status").filter({hasText:/No new service was confirmed/}).waitFor();
    await text(page,"Advanced service settings").press("Enter");
    await role(page,"Context size","spinbutton").fill("4096");
    await confirm(2);
    const requests=(await calls(page,"inference_service_start")).map(([,args])=>args);
    assert.deepEqual(requests.map(x=>x.request.modelId),[example.handle,example.handle]);
    assert.deepEqual(requests.map(x=>x.request.settings),[{}, {contextSize:4096}]);
    assert.notEqual(requests[0].consent.reviewId,requests[1].consent.reviewId);
    // The earlier worker can become visible after the second review. The same
    // model does not establish which command was admitted.
    await fire(page,"service","ready",3);
    await fire(page,"finishLaunchReply","busy");
    await role(page,"Open Playground","link").waitFor();
    await text(page.locator("#inference-service-error"),"Finish the current workstation operation, inference service or benchmark first.").waitFor();
    assert.equal(await review.isDisabled(),true);
    assert.equal((await calls(page,"inference_service_start")).length,2);
    assert.deepEqual(await calls(page,"inference_chat_begin"),[]);
  });
  await test("clean-native-exit-permits-another-reviewed-launch",{route:"services",ready:true},async ({page})=>{
    await text(page,"Ready for requests").waitFor();
    await fire(page,"service","failed",3);
    await text(page,"Service failed").waitFor();
    const picker=model(page);
    await page.waitForFunction(()=>document.querySelector("#inference-launch-model")?.options.length>1);
    await picker.press("Home");
    await picker.press("ArrowDown");
    const review=role(page,"Review service launch");
    await review.press("Enter");
    const dialog=role(page,"Review service launch","dialog");
    await dialog.waitFor();
    assert.equal(await page.locator("#inference-service-recovery").isHidden(),true);
    await page.keyboard.press("Escape");
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
  await test("renderer-reload-reports-latched-native-exit-without-eager-inference",{cleanupLocked:true},async ({page,requests})=>{
    await head(page,"Control room").waitFor();
    await text(page,"Restart required").waitFor();
    assert.equal(await page.locator("#overview-activity-detail").textContent(),restartInstruction);
    assert.equal(requests.some(path=>/^\/(inference-|model-catalog)/.test(path)),false);
    assert.deepEqual((await calls(page)).map(pair=>pair[0]).sort(),["probe_runtime","startup","ui_ready"]);
    await role(page,"Checks","link").press("Enter");
    const check=page.locator('button[data-check="verify"]');
    await check.waitFor();
    assert.equal(await check.isDisabled(),true);
  });
  for(const uncertain of [false,true]){
    await test("renderer-reload-observes-cleanup-"+(uncertain?"late-restart":"no-snapshot"),
      {cleanupPending:true,holdWatchReply:true},async ({page})=>{
        await page.locator("#overview-activity-detail").filter({hasText:cleanupInstruction}).waitFor();
        await page.waitForFunction(()=>!!window.inferenceQa.replyWatch);
        await role(page,"Checks","link").press("Enter");
        const check=page.locator('button[data-check="verify"]');
        await check.waitFor();
        assert.equal(await check.isDisabled(),true);
        if(uncertain)await fire(page,"requireRestart",false);
        else await fire(page,"settleEarlierCleanup");
        // An old initial watch response can be delivered after the decisive event.
        await fire(page,"replyWatch");await settle(page);
        assert.equal(await check.isDisabled(),uncertain);
        await openWorkspace(page);
        if(uncertain)await page.locator("#overview-activity-detail").filter({hasText:restartInstruction}).waitFor();
        else await text(page,"No checks yet").waitFor();
        assert.equal((await calls(page,"inference_service_watch")).length,1);
        assert.deepEqual(await calls(page,"inference_service_inventory"),[]);
        assert.deepEqual(await calls(page,"inference_service_start"),[]);
      });
  }
  await test("renderer-registers-after-cleanup-already-settled",{cleanupPending:true,settledBeforeWatch:true},async ({page})=>{
    await expectCalls(page,"inference_service_watch",1);
    await text(page,"No checks yet").waitFor();
    await role(page,"Checks","link").press("Enter");
    const check=page.locator('button[data-check="verify"]');
    await check.waitFor();
    assert.equal(await check.isEnabled(),true);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
  await test("first-visit-tuning-never-adopts-a-review-after-uncertain-exit",{route:"tuning",tuneReady:true},async ({page})=>{
    const submit=role(page,"Review benchmark");
    const other=role(page,"Preferences","link");
    await expectCalls(page,"inference_service_watch",1);
    assert.deepEqual(await calls(page,"inference_service_inventory"),[]);
    await page.evaluate(()=>{window.inferenceQa.pauseNextPreview=true;});
    await submit.press("Enter");
    await page.waitForFunction(()=>!!window.inferenceQa.finishRead);
    await other.focus();
    await fire(page,"requireRestart",false);
    await page.locator("#tuning-workstation-busy").filter({hasText:restartInstruction}).waitFor();
    await fire(page,"finishRead");await settle(page);
    assert.equal(await submit.isDisabled(),true);
    assert.equal(await page.locator("#tuning-review").isHidden(),true);
    assert.equal(await other.evaluate(node=>node===document.activeElement),true);
    assert.deepEqual(await calls(page,"inference_tuning_run"),[]);
  });
  for(const [label,system,nativeSupport] of [["flatpak","flatpak",false],["native-windows","windows",false],
    ["remembered-wsl","wsl2",false],["other-native-linux","linux",false]]) {
    await test("verify-only-owned-library-"+label,{route:"models",system,nativeSupport},async ({page})=>{
      const first="gguf-"+"1".padStart(64,"0");
      const card=page.locator('[data-model-owned="'+first+'"]');
      const verify=role(card,"Verify files");
      await verify.press("Enter");
      await text(card,"Files verified this session.").waitFor();
      await text(page,"Files can be verified here. Managed inference is not available on this target.").waitFor();
      assert.equal(await verify.evaluate(node=>node===document.activeElement),true);
      assert.equal(await role(card,"Choose for Services").count(),0);
      assert.equal(new URL(page.url()).hash,"#models");
      assert.deepEqual(await calls(page,"model_verify"),[["model_verify",{handle:first}]]);
      assert.deepEqual((await calls(page)).filter(([name])=>name.startsWith("inference_")),[]);
    });
  }
  async function expectNoPendingModel(page) {
    await choose(page,"services");
    await page.waitForFunction(()=>document.getElementById("inference-launch-model")?.options.length>=25);
    assert.equal(await model(page).locator("option").count(),25,"Placeholder plus 24 current page models; no stale pin.");
    assert.equal(await model(page).inputValue(),"");
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    assert.equal(await page.locator("#view").evaluate(node=>node===document.activeElement),true);
    assert.deepEqual(await calls(page,"inference_service_review"),[]);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  }
  await test("abandon-library-handoff-before-services-mount",{route:"models",width:600},async ({page})=>{
    let release;
    const hold=new Promise(resolve=>{release=resolve;});
    await page.route("**/inference-services.css",async request=>{await hold;await request.fallback();});
    try {
      await chooseVerifiedFixtureModel(page);
      await text(page,"Loading local controls…").waitFor();
      await openWorkspace(page);
    } finally {release();}
    await expectNoPendingModel(page);
    assert.deepEqual(await calls(page,"inference_model_lookup"),[]);
  });
  await test("abandon-library-handoff-during-model-lookup",{route:"models",width:1000,height:700},async ({page})=>{
    await page.evaluate(()=>{window.inferenceQa.holdNextModelLookup=true;});
    await chooseVerifiedFixtureModel(page);
    await page.waitForFunction(()=>!!window.inferenceQa.completeModelLookup);
    await text(page,"Checking the Model library selection…").waitFor();
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    await openWorkspace(page);
    await fire(page,"completeModelLookup");
    await expectNoPendingModel(page);
    assert.deepEqual(await calls(page,"inference_model_lookup"),[["inference_model_lookup",{modelId:selectedID}]]);
  });
  await test("in-place-services-load-retry-keeps-reviewed-library-choice",{route:"models",width:600},async ({page})=>{
    await page.route("**/inference-services.css",request=>request.abort(),{times:1});
    await chooseVerifiedFixtureModel(page);
    await text(page,"The local controls could not load. Nothing was started.").waitFor();
    assert.deepEqual(await calls(page,"inference_model_lookup"),[]);
    await role(page,"Try again").press("Enter");
    await page.getByText(/Selected from Model library: unsloth\/Inference-Fixture-25/).waitFor();
    assert.equal(await model(page).inputValue(),selectedID);
    assert.deepEqual(await calls(page,"inference_model_lookup"),[["inference_model_lookup",{modelId:selectedID}]]);
    assert.equal(await page.locator("#view").evaluate(node=>node===document.activeElement),true);
    assert.deepEqual(await calls(page,"inference_service_review"),[]);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    await layout(page,"restored library handoff at 600×480");
  });
  // Exercise the installed AppImage witness on the actual UI. The IPC state
  // is a fixture here, never evidence of a native install or WebKit cadence.
  for(const [width,height,size] of [[600,480,"compact"],[1600,960,"wide"]]){
    await test("native-linux-first-guide-"+size,{route:"guide",width,height},async({page})=>{
      const read=()=>page.evaluate(nativeLinuxFirstGuide,size);
      const guide=await read();
      assert.ok(guide.nativeLesson&&guide.selected&&guide.aboveFold,JSON.stringify(guide));
      result.geometry["nativeLinuxFirstGuide_"+size]=guide;
      if(size==="compact"){
        // The same correct lesson is not a pass when its controls are cut off.
        await page.setViewportSize({width,height:250});await settle(page);
        const clipped=await read();
        assert.ok(clipped.nativeLesson&&clipped.selected&&!clipped.aboveFold,JSON.stringify(clipped));
      }
    });
  }
  await test("reject-other-linux-first-guide",{route:"guide",nativeSupport:false,width:600,height:480},async({page})=>{
    await page.getByText("First, open the one that will run your ML tools.",{exact:false}).waitFor();
    const guide=await page.evaluate(nativeLinuxFirstGuide,"compact");
    assert.ok(guide.selected&&!guide.nativeLesson,JSON.stringify(guide));
  });
  const workspaceSlot=p=>p.locator("#core-python-workspace");
  async function openCore(p,from){
    const source=from==="overview"?p.locator("#overview-core-setup"):from==="checks"?p.locator("#checks-core-workspace a"):role(p,"Prepare a Python workspace","link");
    await source.press("Enter");await head(p,"Core environment setup").waitFor();
    return workspaceSlot(p);
  }
  for(const width of [600,1200]){
    await test("training-data-review-recheck-"+width,{route:"core-setup",width,cliAvailable:false},async({page})=>{
      const link=role(page,"Local model training","link");
      await link.waitFor();await link.press("Enter");
      await head(page,"Local model training").waitFor();
      const panel=page.locator("#training-data"),chooseData=role(panel,"Choose dataset file");
      await chooseData.waitFor();
      assert.deepEqual(await calls(page,"training_data_select"),[]);
      assert.equal(await panel.locator('input[type="file"],input[type="text"]').count(),0);
      await chooseData.evaluate(node=>node.click());
      assert.deepEqual(await calls(page,"training_data_select"),[],"Synthetic activation opens no native chooser");
      await chooseData.press("Enter");await expectCalls(page,"training_data_select",1);
      await chooseData.press("Enter");
      assert.deepEqual(await calls(page,"training_data_select"),[["training_data_select",{channel:true}]]);
      await fire(page,"datasetFinish",{});await text(panel,"Dataset format and SHA-256 checked.").waitFor();
      await panel.getByText("b".repeat(64),{exact:true}).waitFor();
      const recheck=role(panel,"Recheck same file");
      await recheck.press("Enter");await expectCalls(page,"training_data_recheck",1);
      assert.deepEqual(await calls(page,"training_data_recheck"),[["training_data_recheck",{id:"1".padStart(32,"0"),channel:true}]]);
      await fire(page,"datasetFinish",{});await text(panel,"The exact file identity and SHA-256 still match.").waitFor();
      await role(panel,"Discard review").press("Enter");await expectCalls(page,"training_data_cancel",1);
      assert.equal(await panel.locator("[data-dataset-digest]").textContent(),"");
      assert.equal(await panel.getByRole("button",{name:/start.*train/i}).count(),0);
    });
  }
  for(const width of [600,1200]){
    await test("training-observed-steps-and-result-"+width,{route:"training-data",width,cliAvailable:false},async({page})=>{
      const run=page.locator("#training-run"),refresh=role(run,"Refresh training status");
      await refresh.waitFor();await expectCalls(page,"training_run_status",1);
      const facts={schema:"rusty-training-text-jsonl/v1",bytes:120,records:4,longestLineBytes:30,sha256:"a".repeat(64)};
      const base={jobId:"1".repeat(32),attemptId:"2".repeat(32),revision:1,phase:"training",steps:4,step:1,dataset:facts,loss:0,tokens:12,
        checkpointReceiptSha256:null,stateSha256:null,resultReceiptSha256:null,adapterSha256:null,error:null,priorPause:null};
      const status=async(availability,job)=>{
        await page.evaluate(value=>{window.inferenceQa.trainingStatus=value;},{availability,job});
        await run.locator('[data-run-refresh][aria-disabled="false"]').waitFor();
        await refresh.press("Enter");
        await run.locator('[data-run-refresh][aria-disabled="false"]').waitFor();
      };
      await status("readyForReview",base);
      await run.locator("[data-run-samples-summary]").filter({hasText:/1 of 4 training steps/}).waitFor();
      await status("readyForReview",{...base,revision:3,step:3,loss:0.75,tokens:31});
      await run.locator("[data-run-samples-summary]").filter({hasText:/2 of 4 training steps/}).waitFor();
      await status("readyForReview",{...base,revision:4,phase:"publishing",step:4,loss:null,tokens:null});
      await run.locator("[data-run-metrics]").filter({hasText:/Loss: Not reported · Tokens in row: Not reported/}).waitFor();
      await run.locator("[data-run-samples] summary").press("Enter");
      const table=run.getByRole("table",{name:"Metrics observed in this app session for this attempt"});
      await table.waitFor();
      assert.deepEqual(await table.getByRole("rowheader").allTextContents(),["1","3"]);
      assert.deepEqual(await table.getByRole("cell").allTextContents(),["0","12","0.75","31"]);
      const completed={...base,revision:5,phase:"completed",step:4,loss:null,tokens:null,
        resultReceiptSha256:"c".repeat(64),adapterSha256:"d".repeat(64),stateSha256:"e".repeat(64)};
      await status("recheckRequired",{...completed,revision:6,phase:"failed",error:"recordUnavailable"});
      await run.locator("[data-run-result]").filter({hasText:/Observed receipt hashes; durable outcome not confirmed/}).waitFor();
      assert.match(await run.locator("[data-run-result]").textContent(),/Adapter SHA-256 d{64}/);
      await status("readyForReview",completed);
      await run.locator("[data-run-phase]").filter({hasText:/^Training completed with a verified result\.$/}).waitFor();
      assert.equal(await table.getByRole("row").count(),3);
      await run.getByText("Job and dataset identity",{exact:true}).press("Enter");
      await run.locator("[data-run-job-dataset]").filter({hasText:/SHA-256 a{64}/}).waitFor();
      await layout(page,"Training observed step receipts "+width);
      await snap(page,"training-observed-steps-"+width);
      // Read-only presentation is verified without constructing or starting a training plan.
      assert.deepEqual((await calls(page)).filter(([name])=>/^training_(?:run_(?!status)|setup_)/.test(name)),[]);
    });
  }
  await test("training-data-cancel-before-id",{route:"training-data"},async({page})=>{
    const panel=page.locator("#training-data");
    await page.evaluate(()=>window.inferenceQa.holdDatasetId=true);
    await role(panel,"Choose dataset file").press("Enter");await expectCalls(page,"training_data_select",1);
    await role(panel,"Cancel validation").press("Enter");
    assert.deepEqual(await calls(page,"training_data_cancel"),[]);
    await fire(page,"datasetStage");await expectCalls(page,"training_data_cancel",1);
    await text(panel,"Cancel requested. Waiting for validation to stop.").waitFor();
    await fire(page,"datasetFail",{kind:"canceled"});await text(panel,"Validation canceled. No dataset review was retained.").waitFor();
    assert.equal(await panel.locator("[data-dataset-digest]").textContent(),"");
  });
  await test("training-data-departed-reply",{route:"training-data"},async({page})=>{
    const panel=page.locator("#training-data");
    await page.evaluate(()=>window.inferenceQa.holdDatasetId=true);
    await role(panel,"Choose dataset file").press("Enter");await expectCalls(page,"training_data_select",1);
    await role(page,"Back to Core setup","link").press("Enter");await head(page,"Core environment setup").waitFor();
    await fire(page,"datasetStage");await expectCalls(page,"training_data_cancel",1);
    await fire(page,"datasetFinish",{});await expectCalls(page,"training_data_cancel",2);
    await role(page,"Local model training","link").press("Enter");await head(page,"Local model training").waitFor();
    await role(panel,"Choose dataset file").waitFor();
    assert.equal(await panel.locator("[data-dataset-digest]").textContent(),"");
    assert.deepEqual(await calls(page,"training_data_recheck"),[]);
  });
  await test("training-data-recheck-rejects-mismatched-receipt",{route:"training-data"},async({page})=>{
    const panel=page.locator("#training-data"),select=role(panel,"Choose dataset file");
    await select.press("Enter");await expectCalls(page,"training_data_select",1);await fire(page,"datasetFinish",{});
    await text(panel,"Dataset format and SHA-256 checked.").waitFor();
    await role(panel,"Recheck same file").press("Enter");await expectCalls(page,"training_data_recheck",1);
    await fire(page,"datasetFinish",{sha256:"c".repeat(64)});
    await text(panel,"Desktop returned an unverified dataset receipt. Choose the file again.").waitFor();
    assert.equal(await panel.locator("[data-dataset-digest]").textContent(),"");
    await select.press("Enter");await expectCalls(page,"training_data_select",2);
    await fire(page,"datasetFinish",{path:"fixture-secret"});await text(panel,"Desktop returned an unverified dataset receipt. Choose the file again.").waitFor();
    assert.equal(await panel.getByText(/fixture-secret/).count(),0);
  });
  for(const system of ["windows","wsl2","flatpak"]){
    await test("training-data-unsupported-"+system,{route:"training-data",system},async({page})=>{
      await role(page,"Dataset preparation unavailable","heading").waitFor();
      assert.equal(await role(page,"Choose dataset file").count(),0);
      assert.deepEqual(await calls(page,"training_data_select"),[]);
    });
  }
  for(const width of [600,1200]){
    await test("native-core-inventory-no-cli-"+width,{route:"overview",width,cliAvailable:false},async({page})=>{
      await page.locator("#connection-label").filter({hasText:"CLI not detected"}).waitFor();
      await openCore(page,"overview");
      const inventory=page.locator("#core-inventory"),check=role(inventory,"Check Core components");
      await check.waitFor();
      assert.deepEqual(await calls(page,"core_component_inventory"),[],"Opening the page reads no package records.");
      await page.evaluate(()=>window.inferenceQa.holdCoreResult=true);
      await check.press("Enter");
      await expectCalls(page,"core_component_inventory",1);
      await check.press("Enter");
      assert.deepEqual(await calls(page,"core_component_inventory"),[["core_component_inventory",null]]);
      await fire(page,"finishCoreResult");
      await role(inventory,"Rusty-managed default · ~/.mlstack/global","heading").waitFor();
      await text(inventory,"2.13.0+rocm7.2 · record found").waitFor();
      await text(inventory,"No environment seen at this location.").first().waitFor();
      await inventory.getByText(/not Python import, ABI, GPU or workload tests/).waitFor();
      assert.equal(await focused(check),true);
      await role(inventory,"Review local inference setup","link").press("Enter");
      await head(page,"Your first local answer").waitFor();
      assert.deepEqual((await calls(page)).filter(([key])=>[
        "open_host_terminal","run_check","core_python_workspace_prepare","inference_owner_install","inference_service_start"
      ].includes(key)),[]);
    });
  }
  await test("native-core-inventory-rejects-departed-or-invalid-result",{route:"core-setup",cliAvailable:false},async({page})=>{
    const inventory=page.locator("#core-inventory"),check=role(inventory,"Check Core components");
    await page.evaluate(()=>window.inferenceQa.holdCoreResult=true);
    await check.press("Enter");await expectCalls(page,"core_component_inventory",1);
    await role(page,"Back to guided setup","link").press("Enter");await head(page,"Guided setup").waitFor();
    await fire(page,"finishCoreResult");
    await page.goBack();await head(page,"Core environment setup").waitFor();
    await inventory.getByText("Check known local paths before deciding what you need.",{exact:true}).waitFor();
    assert.equal(await inventory.getByText(/2.13.0/).count(),0);
    await page.evaluate(()=>window.inferenceQa.malformedCoreResult=true);
    await check.press("Enter");
    await inventory.getByText(/could not verify this inventory response/).waitFor();
    assert.equal(await inventory.getByRole("heading",{name:/ROCm filesystem/}).count(),0);
  });
  for(const [width,outcome] of [[600,"stopped"],[1200,"preparedWithDiagnostics"]]){
    await test("native-mpi-recipe-reviewed-"+outcome,{route:"core-setup",width,cliAvailable:false},async({page})=>{
      const panel=workspaceSlot(page),control=panel.locator("#core-recipe");
      await control.press("End");
      assert.equal(await control.inputValue(),"mpi4py");
      await role(panel,"Check this computer").press("Enter");
      await role(panel,"Review MPI4Py installation","heading").waitFor();
      await text(panel,"Local CPython 3.12 → ~/.mlstack/envs/desktop-mpi4py").waitFor();
      await panel.getByText("Exact package and system library",{exact:true}).click();
      const information=panel.locator("[data-workspace-pin]");
      assert.match(await information.textContent(),/00f4cce8/);
      await layout(page,"MPI4Py explicit review "+width);
      assert.deepEqual(await calls(page,"core_python_workspace_prepare"),[]);
      assert.deepEqual(await calls(page,"core_python_workspace_review"),[["core_python_workspace_review",{recipe:"mpi4py"}]]);
      await role(panel,"Install reviewed MPI4Py").press("Enter");
      await page.waitForFunction(()=>typeof window.inferenceQa.finishWorkspace==="function");
      assert.equal(await focused(role(panel,"Stop preparation")),true);
      await page.evaluate(()=>window.inferenceQa.workspaceProgress.onmessage({stage:"downloadingComponent"}));
      await panel.getByRole("status").filter({hasText:"Fetching the reviewed"}).waitFor();
      if(outcome==="stopped"){
        await role(panel,"Stop preparation").press("Enter");
        await panel.getByRole("status").filter({hasText:"Waiting for the actual outcome"}).waitFor();
      }else{
        await page.evaluate(()=>window.inferenceQa.workspaceProgress.onmessage({stage:"verifyingComponent"}));
        await panel.getByRole("status").filter({hasText:"native MPI ABI"}).waitFor();
      }
      await fire(page,"finishWorkspace",outcome);
      await panel.getByRole("status").filter({hasText:outcome==="stopped"?"stopped before publication":"MPI library also emitted diagnostics"}).waitFor();
      assert.equal(await focused(role(panel,"Check again")),true);
      if(outcome!=="stopped"){
        const inventory=page.locator("#core-inventory");
        await role(inventory,"Check Core components").press("Enter");
        await text(inventory,"4.1.2 · record found").waitFor();
      }
      assert.deepEqual((await calls(page)).filter(([name])=>["open_host_terminal","preview_host_action","inference_service_start","run_check"].includes(name)),[]);
      assert.equal((await calls(page,"core_python_workspace_prepare")).length,1);
    });
  }
  await test("native-mpi-recipe-changed-or-malformed-review",{route:"core-setup",width:600,cliAvailable:false},async({page})=>{
    const panel=workspaceSlot(page),control=panel.locator("#core-recipe");
    await role(panel,"Check this computer").press("Enter");
    await role(panel,"Prepare reviewed workspace").waitFor();
    await control.press("End");
    await expectCalls(page,"core_python_workspace_discard",1);
    await page.evaluate(()=>window.inferenceQa.malformedMpi=true);
    await role(panel,"Check this computer").press("Enter");
    await text(panel,"The check returned an unverified result. Nothing was prepared.").waitFor();
    assert.equal(await role(panel,"Install reviewed MPI4Py").count(),0);
    assert.deepEqual(await calls(page,"core_python_workspace_prepare"),[]);
  });
  for(const [width,outcome] of [[600,"stopped"],[1200,"prepared"]]){
    await test("native-python-reviewed-offline-workspace-"+outcome,{route:"overview",width,cliAvailable:false},async({page})=>{
      await page.locator("#connection-label").filter({hasText:"CLI not detected"}).waitFor();
      let panel=await openCore(page,"overview");
      assert.deepEqual(await calls(page,"core_python_workspace_review"),[],"Opening this surface is read-only and lazy.");
      await role(panel,"Check this computer").press("Enter");
      await panel.getByText("Local CPython 3.12 → ~/.mlstack/envs/desktop-workspace",{exact:true}).waitFor();
      await role(panel,"Cancel review").press("Enter");
      assert.equal(await focused(role(panel,"Check again")),true);
      await expectCalls(page,"core_python_workspace_discard",1);
      assert.deepEqual(await calls(page,"core_python_workspace_prepare"),[]);
      await role(panel,"Check again").press("Enter");
      await role(panel,"Prepare reviewed workspace").press("Enter");
      await page.waitForFunction(()=>typeof window.inferenceQa.finishWorkspace==="function");
      assert.equal(await focused(role(panel,"Stop preparation")),true);
      await page.evaluate(()=>window.inferenceQa.workspaceProgress.onmessage({stage:"seedingPip"}));
      await panel.getByRole("status").filter({hasText:"local offline seed"}).waitFor();
      if(outcome==="stopped"){
        await role(panel,"Stop preparation").press("Enter");
        await panel.getByRole("status").filter({hasText:"Waiting for the actual outcome"}).waitFor();
        assert.equal(await focused(role(panel,"Stop requested")),true);
        assert.equal(await role(panel,"Stop requested").getAttribute("aria-disabled"),"true");
        await page.keyboard.press("Enter");
        assert.equal((await calls(page,"core_python_workspace_cancel")).length,1);
        await fire(page,"finishWorkspace",outcome);
        await panel.getByRole("status").filter({hasText:"stopped before publication"}).waitFor();
        assert.equal(await focused(role(panel,"Check again")),true);
      }else{
        await role(page,"Browse components","link").press("Enter");
        await head(page,"Component library").waitFor();
        await fire(page,"finishWorkspace",outcome);
        assert.equal(await page.locator("#view").evaluate(el=>el===document.activeElement),true);
        const checks=page.locator('nav [data-route="checks"]').first();
        await checks.press("Enter");panel=await openCore(page,"checks");
        await panel.getByRole("status").filter({hasText:"Its Python and pip ran successfully."}).waitFor();
        await role(panel,"Check again").press("Enter");
        await panel.getByRole("status").filter({hasText:"did not run Python or pip"}).waitFor();
        assert.equal(await role(panel,"Prepare reviewed workspace").count(),0);
      }
      const prepared=await calls(page,"core_python_workspace_prepare"),discard=await calls(page,"core_python_workspace_discard");
      assert.equal(prepared.length,1);assert.notEqual(prepared[0][1].id,discard[0][1].id);
      if(outcome==="stopped")assert.equal((await calls(page,"core_python_workspace_cancel"))[0][1].id,prepared[0][1].id);
      for(const name of ["open_host_terminal","preview_host_action","inference_service_start","inference_owner_install"])
        assert.deepEqual(await calls(page,name),[]);
      await layout(page,"Python workspace "+outcome+" "+width);
    });
  }
  await test("native-python-existing-or-abandoned-review-never-creates",{route:"core-setup",width:600,cliAvailable:false},async({page})=>{
    const panel=workspaceSlot(page);
    await page.evaluate(()=>window.inferenceQa.workspaceState="existingUnmanaged");await role(panel,"Check this computer").press("Enter");
    await panel.getByRole("status").filter({hasText:"already at this name"}).waitFor();
    assert.equal(await role(panel,"Prepare reviewed workspace").count(),0);
    await page.evaluate(()=>{window.inferenceQa.workspaceState="canPrepare";window.inferenceQa.holdWorkspaceReview=true;});
    await role(panel,"Check again").press("Enter");await page.waitForFunction(()=>!!window.inferenceQa.finishWorkspaceCheck);
    await role(page,"Back to guided setup","link").press("Enter");await head(page,"Guided setup").waitFor();
    await fire(page,"finishWorkspaceCheck");await expectCalls(page,"core_python_workspace_discard",1);
    assert.deepEqual(await calls(page,"core_python_workspace_prepare"),[]);
    assert.equal(await page.locator("#view").evaluate(el=>el===document.activeElement),true);
  });
  await test("native-guide-without-cli-offers-independent-python-and-first-answer",{route:"guide",width:600,cliAvailable:false},async({page})=>{
    await page.getByText(/This desktop app works on your Linux computer/).waitFor();
    assert.equal(await page.getByText(/cargo install rusty-stack/).count(),0);
    await role(page,"Continue").press("Enter");
    await page.getByRole("heading",{name:"Prepare your workspace",exact:true}).waitFor();
    await role(page,"First-answer walkthrough","link").waitFor();
    await role(page,"Prepare a Python workspace","link").press("Enter");
    await workspaceSlot(page).getByRole("button",{name:"Check this computer"}).waitFor();
    assert.deepEqual((await calls(page)).filter(([name])=>name.startsWith("core_python_workspace_")),[]);
    assert.deepEqual(await calls(page,"open_host_terminal"),[]);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
  await test("legacy-wrapper-only-is-not-a-missing-modern-stack",{route:"checks",width:1200},async({page})=>{
    await page.evaluate(()=>window.inferenceQa.legacyWrapperFixture=true);
    await role(page,"Run installation verification").press("Enter");
    const result=page.locator("#operation");
    await result.getByText("Optional wrapper not detected",{exact:true}).waitFor();
    await result.getByText("No modern component was checked. Optional legacy wrapper not detected.",{exact:true}).waitFor();
    assert.equal(await result.getByText("Components not detected",{exact:true}).count(),0);
    await role(result,"Prepare a Python workspace","link").press("Enter");
    let panel=workspaceSlot(page);await head(page,"Core environment setup").waitFor();
    await page.evaluate(()=>window.inferenceQa.workspaceState="destinationUnavailable");
    await role(panel,"Check this computer").press("Enter");
    await panel.getByRole("status").filter({hasText:"volume is unavailable"}).waitFor();
    assert.equal(await role(panel,"Prepare reviewed workspace").count(),0);
    assert.deepEqual(await calls(page,"core_python_workspace_prepare"),[]);
    assert.deepEqual(await calls(page,"open_host_terminal"),[]);
  });
  for(const system of ["windows","wsl2","flatpak"]){
    await test("native-python-workspace-refuses-"+system,{system,route:"core-setup"},async({page})=>{
      await page.getByRole("heading",{name:"Python workspace setup is unavailable here"}).waitFor();
      assert.equal(await page.locator("[data-workspace-check]").count(),0);
      assert.equal(await page.locator("[data-core-inventory-check]").count(),0);
      assert.deepEqual(await calls(page,"core_component_inventory"),[]);
      assert.deepEqual((await calls(page)).filter(([name])=>name.startsWith("core_python_")),[]);
    });
  }
  for (const [width,outcome] of [[600,"stopped"],[1200,"installed"]]) {
    await test("in-app-owner-install-review-and-"+outcome,{route:"overview",width,cliAvailable:false},async({page})=>{
      await page.locator("#connection-label").filter({hasText:"CLI not detected"}).waitFor();
      await role(page,"Set up local inference","link").press("Enter");
      const slot=page.locator("#runtime-owner-setup"),inspect=page.locator("#library-inspector-title");
      assert.equal(await inspect.evaluate(node=>node===document.activeElement),true);
      await role(slot,"Check this computer").press("Enter");
      await role(slot,"Install reviewed release").waitFor();
      assert.deepEqual(await calls(page,"inference_owner_install"),[]);
      await role(slot,"Install reviewed release").press("Enter");
      await page.waitForFunction(()=>typeof window.inferenceQa.finishOwnerInstall==="function");
      await page.evaluate(()=>window.inferenceQa.ownerProgress.onmessage({phase:"downloading",bytes:5242880,total:44403219}));
      await slot.getByText(/Downloading 5 MiB/).waitFor();
      if(outcome==="stopped"){
        await role(slot,"Stop installation").press("Enter");
        await slot.getByRole("status").filter({hasText:"Stop requested. Waiting for the actual install outcome."}).waitFor();
        const pending=role(slot,"Stop requested");
        assert.equal(await pending.getAttribute("aria-disabled"),"true");
        assert.equal(await focused(pending),true,"The pending Stop remains keyboard-readable.");
        await page.keyboard.press("Enter");
        assert.equal((await calls(page,"inference_owner_install_cancel")).length,1,"An acknowledged Stop cannot be duplicated.");
      }
      await fire(page,"finishOwnerInstall",outcome);
      await slot.getByText(outcome==="installed"?/^Installed\./:/^Installation stopped/).waitFor();
      await role(slot,"Check again").press("Enter");
      if(outcome==="installed"){
        await role(slot,"Open Inference services to verify files","link").waitFor();
        await role(slot,"Check runtime dependencies").waitFor();
      } else {
        await role(slot,"Install reviewed release").waitFor();
        assert.equal(await role(slot,"Check runtime dependencies").count(),0);
      }
      assert.equal((await calls(page,"inference_owner_install_review")).length,2,"Only the explicit recheck asked the native side to rescan.");
      assert.deepEqual(await calls(page,"preview_host_action"),[]);
      assert.equal((await calls(page,"inference_owner_install")).length,1);
      assert.deepEqual(await calls(page,"open_host_terminal"),[]);assert.deepEqual(await calls(page,"inference_service_start"),[]);
      await layout(page,"Owner runtime reviewed install "+width);
    });
  }
  for(const [width,existing] of [[600,false],[1200,true]]) {
    await test("owner-install-dependencies-to-model-setup-"+(existing?"existing":"fresh"),{route:"overview",width,cliAvailable:false},async({page})=>{
      await page.locator("#connection-label").filter({hasText:"CLI not detected"}).waitFor();
      if(existing)await page.evaluate(()=>{window.inferenceQa.ownerInstalled=true;});
      await role(page,"Set up local inference","link").press("Enter");
      const slot=page.locator("#runtime-owner-setup"),panel=slot.getByRole("region",{name:"Runtime dependency check"});
      assert.equal(await panel.count(),0,"Unchecked component does not offer runtime continuation.");
      await role(slot,"Check this computer").press("Enter");
      if(!existing){
        await role(slot,"Install reviewed release").press("Enter");
        await page.waitForFunction(()=>typeof window.inferenceQa.finishOwnerInstall==="function");
        assert.equal(await panel.count(),0,"No runtime check before the install receipt.");
        await fire(page,"finishOwnerInstall","installed");
      }
      const check=role(panel,"Check runtime dependencies"),next=role(panel,"Continue with checked runtime");
      await check.waitFor();
      assert.equal(await next.getAttribute("aria-disabled"),"true");
      assert.deepEqual(await calls(page,"inference_runtime_dependencies"),[]);
      await page.evaluate(()=>{window.inferenceQa.dependencyReceipt={
        state:"missingRocmDependency",missingDependency:"libamdhip64.so.7"};});
      await check.press("Enter");
      await panel.getByRole("status").filter({hasText:"The loader could not find libamdhip64.so.7"}).waitFor();
      assert.equal(await next.getAttribute("aria-disabled"),"true");
      await next.press("Enter");
      assert.equal(await page.evaluate(()=>location.hash),"#components");
      await page.evaluate(()=>{window.inferenceQa.dependencyReceipt={state:"resolvedAtCheck",missingDependency:null};});
      await role(panel,"Check runtime dependencies again").press("Enter");
      await panel.getByRole("status").filter({hasText:"No model or GPU was tested"}).waitFor();
      assert.equal(await next.getAttribute("aria-disabled"),"false");
      assert.equal(await page.evaluate(()=>location.hash),"#components");
      assert.deepEqual(await calls(page,"inference_runtime_dependencies"),Array(2).fill(["inference_runtime_dependencies",{channel:true}]));
      await next.press("Enter");
      await head(page,"Model marketplace").waitFor();
      assert.equal((await calls(page,"inference_owner_install")).length,existing?0:1);
      assert.deepEqual(await calls(page,"model_search"),[]);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
      assert.deepEqual(await calls(page,"open_host_terminal"),[]);
    });
  }
  await test("owner-loader-check-does-not-follow-a-departed-inspector",{route:"overview",width:1200,cliAvailable:false},async({page})=>{
    await page.locator("#connection-label").filter({hasText:"CLI not detected"}).waitFor();
    await page.evaluate(()=>{window.inferenceQa.ownerInstalled=true;window.inferenceQa.holdDependency=true;});
    await role(page,"Set up local inference","link").press("Enter");
    const slot=page.locator("#runtime-owner-setup");
    await role(slot,"Check this computer").press("Enter");
    await role(slot,"Check runtime dependencies").press("Enter");
    await page.waitForFunction(()=>!!window.inferenceQa.pendingDependency);
    await page.locator('nav [data-route="overview"]').press("Enter");
    await head(page,"Control room").waitFor();
    const id=await page.evaluate(()=>{const pending=window.inferenceQa.pendingDependency;
      pending.announce();return pending.id;});
    await expectCalls(page,"inference_runtime_dependencies_cancel",1);
    assert.deepEqual(await calls(page,"inference_runtime_dependencies_cancel"),[["inference_runtime_dependencies_cancel",{id}]]);
    await page.evaluate(()=>{window.inferenceQa.pendingDependency.finish();window.inferenceQa.holdDependency=false;});
    await role(page,"Set up local inference","link").press("Enter");
    assert.equal(await role(slot,"Continue with checked runtime").count(),0);
    await role(slot,"Check this computer").press("Enter");
    const next=role(slot,"Continue with checked runtime");
    await next.waitFor();
    assert.equal(await next.getAttribute("aria-disabled"),"true");
    assert.equal((await calls(page,"inference_runtime_dependencies")).length,1);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
  await test("departing-owner-stop-never-revives-with-catalog-return",{route:"overview",width:1200},async({page})=>{
    const open=async(route,title)=>{
      await page.locator("nav [data-route="+route+"]").press("Enter");
      await head(page,title).waitFor();
      assert.equal(await focused(page.locator("#view")),true);
    };
    await open("components","Component library");
    const inspect=page.locator('[data-library-open="llama-cpp"]');
    await inspect.press("Enter");
    const slot=page.locator("#runtime-owner-setup");
    await role(slot,"Check this computer").press("Enter");
    await role(slot,"Install reviewed release").press("Enter");
    await page.waitForFunction(()=>typeof window.inferenceQa.finishOwnerInstall==="function");
    const stop=role(slot,"Stop installation");
    const departed=await stop.elementHandle();
    assert.ok(departed);
    await stop.hover();
    await page.mouse.down();
    try {
      await open("overview","Control room");
      await open("components","Component library");
      assert.equal(await departed.evaluate(node=>node.isConnected),false);
      assert.equal(await slot.count(),0,"Returning does not re-open the old owner action");
    } finally { await page.mouse.up(); await departed.dispose(); }
    assert.deepEqual(await calls(page,"inference_owner_install_cancel"),[]);
    await inspect.press("Enter");
    await role(slot,"Stop installation").press("Enter");
    await slot.getByRole("status").filter({hasText:"Stop requested. Waiting for the actual install outcome."}).waitFor();
    assert.equal((await calls(page,"inference_owner_install_cancel")).length,1);
    await fire(page,"finishOwnerInstall","stopped");
    await slot.getByText(/^Installation stopped/).waitFor();
    assert.equal((await calls(page,"inference_owner_install")).length,1);
  });
  const modelSetupFixture={route:"models",runtimeProofFixture:"missing"};
  const setupMessage="Rusty Llama is not installed on this target. Your model choice is kept while you visit Components. After installing the pinned runtime, return here or select Refresh inventory.";
  const exactSetupLookup=["inference_model_lookup",{modelId:selectedID}];
  await test("explicit-setup-detour-preserves-pending-library-choice-without-trusting-old-lookup",modelSetupFixture,async({page})=>{
    await page.evaluate(()=>{window.inferenceQa.holdNextModelLookup=true;});
    await chooseVerifiedFixtureModel(page);
    await page.waitForFunction(()=>typeof window.inferenceQa.completeModelLookup==="function");
    await openRuntimeComponents(page);
    const inspector=page.locator("#runtime-owner-setup");
    await role(inspector,"Check this computer").waitFor();
    await page.evaluate(()=>{window.inferenceQa.completeModelLookup();window.inferenceQa.setupRuntimeDetected=true;});
    assert.deepEqual(await calls(page,"inference_owner_install"),[]);
    await choose(page,"services");
    await expectRestoredSetupChoice(page);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
  async function beginMissingRuntimeSetup(page){
    await chooseVerifiedFixtureModel(page);
    await text(page,setupMessage).waitFor();
    assert.equal(await model(page).inputValue(),"");
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    assert.deepEqual(await calls(page,"inference_model_lookup"),[exactSetupLookup]);
  }
  async function openRuntimeComponents(page){
    await role(page,"Review Rusty Llama setup","link").press("Enter");
    await head(page,"Component library").waitFor();
  }
  async function expectRestoredSetupChoice(page){
    await page.getByText("Selected from Model library: "+verifiedName+" · Q4_K_M.",{exact:true}).waitFor();
    assert.equal(await model(page).inputValue(),selectedID);
    await text(page,"Files found, not checked").waitFor();
    assert.deepEqual(await calls(page,"inference_model_lookup"),[exactSetupLookup,exactSetupLookup]);
    assert.deepEqual(await calls(page,"model_verify"),[["model_verify",{handle:selectedID}]]);
    assert.deepEqual((await calls(page)).filter(([name])=>/^inference_(runtime_verify|service_review|service_start)/.test(name)),[]);
  }
  await test("first-run-runtime-only-retry-does-not-split-an-exact-model-handoff",modelSetupFixture,async ({page})=>{
    await page.evaluate(()=>{window.inferenceQa.holdServiceModelPage=true;});
    await chooseVerifiedFixtureModel(page);
    await page.waitForFunction(()=>typeof window.inferenceQa.finishServiceModelPage==="function");
    const inventory=page.locator(".inference-backend-panel");
    await text(inventory,"Not found").waitFor();
    await expectCalls(page,"inference_model_lookup",1);
    assert.equal(await role(inventory,"Retry runtime discovery").count(),0);
    assert.equal(await role(inventory,"Refresh inventory").isDisabled(),true);
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    await page.evaluate(()=>window.inferenceQa.finishServiceModelPage("healthy"));
    await text(page,setupMessage).waitFor();
    assert.deepEqual(await calls(page,"inference_model_lookup"),[exactSetupLookup]);
    assert.deepEqual(await calls(page,"inference_service_review"),[]);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
  await test("first-run-services-refresh-keeps-exact-off-page-model",{...modelSetupFixture,width:600},async ({page})=>{
    await beginMissingRuntimeSetup(page);
    await page.evaluate(()=>{window.inferenceQa.setupRuntimeDetected=true;});
    await role(page,"Refresh inventory").press("Enter");
    await expectRestoredSetupChoice(page);
  });
  for(const removed of [false,true]){
    await test("first-run-services-components-detour-"+(removed?"removed":"detected"),
      {...modelSetupFixture,width:1000,height:700},async ({page})=>{
        await beginMissingRuntimeSetup(page);
        await openRuntimeComponents(page);
        await page.evaluate(({removed,id})=>{
          const api=window.inferenceQa;
          api.setupRuntimeDetected=true;
          if(removed)api.setupRemovedHandle=id;
          else api.holdNextModelLookup=true;
        },{removed,id:selectedID});
        await choose(page,"services");
        if(!removed){
          await page.waitForFunction(()=>!!window.inferenceQa.completeModelLookup);
          await model(page).waitFor();
          assert.equal(await model(page).inputValue(),"");
          assert.equal(await role(page,"Review service launch").isDisabled(),true);
          await fire(page,"completeModelLookup");
          await expectRestoredSetupChoice(page);
        }else{
          await page.getByText(/Model library selection is not available/).waitFor();
          assert.equal(await model(page).inputValue(),"");
          assert.equal(await role(page,"Review service launch").isDisabled(),true);
          assert.deepEqual(await calls(page,"inference_model_lookup"),[exactSetupLookup,exactSetupLookup]);
          assert.deepEqual(await calls(page,"inference_service_start"),[]);
        }
      });
  }
  async function followLlamaChecks(page,reviewMatching=false){
    await openRuntimeComponents(page);
    const inspect=page.locator('[data-library-open="llama-cpp"]');
    await inspect.press("Enter");
    const inspector=page.locator("#library-inspector");
    await inspector.waitFor();
    if(reviewMatching){
      const plan=inspector.locator("[data-rocm-plan]");
      await plan.getByRole("heading",{name:"Matching ROCm dependencies",level:3,exact:true}).waitFor();
      assert.equal(await plan.locator("[data-rocm-extra] > h4").count(),1);
      await page.evaluate(receipt=>{window.inferenceQa.rocmReceipt=receipt;},fixtureRocmReview());
      await role(plan,"Check matching ROCm packages").press("Enter");
      await plan.getByText(/The dry run matched/).waitFor();
    }
    const checks=role(inspector,"Open workstation checks","link");
    assert.equal(await checks.getAttribute("href"),"#checks");
    await checks.press("Enter");
    await head(page,"System checks").waitFor();
    const returning=role(page,"Return to Inference services","link");
    await returning.waitFor();
    await role(page,"Resume inference setup","region").getByText(/do not verify the pinned inference files/).waitFor();
    assert.equal(await focused(page.locator("#view")),true);
    assert.deepEqual(await calls(page,"inference_model_lookup"),[exactSetupLookup]);
    assert.deepEqual(await calls(page,"open_host_terminal"),[]);
    if(reviewMatching){
      const plan=page.locator("[data-rocm-plan]");
      await plan.getByRole("heading",{name:"Matching ROCm dependencies",level:2,exact:true}).waitFor();
      assert.equal(await plan.locator("[data-rocm-extra] > h3").count(),1);
      await role(plan,"Check matching ROCm packages").press("Enter");
      await plan.getByText(/The dry run matched/).waitFor();
      assert.equal((await calls(page,"inference_rocm_dependency_review")).length,2);
      assert.deepEqual(await calls(page,"inference_model_lookup"),[exactSetupLookup]);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
    }
    return returning;
  }
  await test("first-run-exact-model-resumes-from-owned-workstation-checks",
    {...modelSetupFixture,width:600,height:480},async ({page})=>{
      await beginMissingRuntimeSetup(page);
      const returning=await followLlamaChecks(page,true);
      await layout(page,"native inference setup return at 600×480");
      await page.evaluate(()=>{
        window.inferenceQa.setupRuntimeDetected=true;
        window.inferenceQa.holdNextModelLookup=true;
      });
      await returning.press("Enter");
      await page.waitForFunction(()=>typeof window.inferenceQa.completeModelLookup==="function");
      assert.equal(await model(page).inputValue(),"");
      assert.equal(await role(page,"Review service launch").isDisabled(),true);
      await fire(page,"completeModelLookup");
      await expectRestoredSetupChoice(page);
      assert.deepEqual(await calls(page,"open_host_terminal"),[]);
    });
  await test("first-run-owned-checks-permission-does-not-replay-via-rail",
    {...modelSetupFixture,width:1600,height:960},async ({page})=>{
      await beginMissingRuntimeSetup(page);
      await followLlamaChecks(page);
      await page.goBack();
      await head(page,"Component library").waitFor();
      await role(page,"Checks","link").press("Enter");
      await head(page,"System checks").waitFor();
      assert.equal(await role(page,"Resume inference setup","region").count(),0);
      await page.evaluate(()=>{window.inferenceQa.setupRuntimeDetected=true;});
      await expectNoPendingModel(page);
      assert.deepEqual(await calls(page,"inference_model_lookup"),[exactSetupLookup]);
      assert.deepEqual(await calls(page,"open_host_terminal"),[]);
    });
  await test("first-run-setup-cleared-by-cleanup-before-renewed-reads",modelSetupFixture,async ({page})=>{
    await beginMissingRuntimeSetup(page);
    await openRuntimeComponents(page);
    await page.evaluate(()=>{
      const api=window.inferenceQa;
      api.setupRuntimeDetected=true;api.holdSetupInventory=true;api.holdNextModelLookup=true;
    });
    await choose(page,"services");
    await page.waitForFunction(()=>!!window.inferenceQa.completeSetupInventory&&!!window.inferenceQa.completeModelLookup);
    await page.evaluate(()=>{
      const api=window.inferenceQa;
      api.watch.onmessage({kind:"cleanupPending",snapshot:null});
      api.watch.onmessage(null);
      api.completeSetupInventory();
      api.completeModelLookup();
    });
    await text(page,"Files found, not checked").waitFor();
    await role(page,"Refresh inventory").waitFor();
    await settle(page);
    assert.equal(await page.locator("#inference-model-handoff").textContent(),"");
    assert.equal(await model(page).inputValue(),"");
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    assert.deepEqual(await calls(page,"inference_model_lookup"),[exactSetupLookup,exactSetupLookup]);
    assert.deepEqual((await calls(page)).filter(([name])=>/^inference_(runtime_verify|service_review|service_start)/.test(name)),[]);
  });
  await test("first-run-setup-unverified-runtime-retains-only-explicit-retry",modelSetupFixture,async ({page})=>{
    await beginMissingRuntimeSetup(page);
    await openRuntimeComponents(page);
    await page.evaluate(()=>{window.inferenceQa.setupRuntimeBusy=true;});
    await choose(page,"services");
    await text(page,"Rusty Llama is not ready to review. Your model choice is kept in this view. Select Refresh inventory to check again.").waitFor();
    assert.equal(await model(page).inputValue(),"");
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    await page.evaluate(()=>{
      window.inferenceQa.setupRuntimeBusy=false;
      window.inferenceQa.setupRuntimeDetected=true;
    });
    await role(page,"Refresh inventory").press("Enter");
    await page.getByText("Selected from Model library: "+verifiedName+" · Q4_K_M.",{exact:true}).waitFor();
    assert.equal(await model(page).inputValue(),selectedID);
    assert.deepEqual(await calls(page,"inference_model_lookup"),[exactSetupLookup,exactSetupLookup,exactSetupLookup]);
    assert.deepEqual((await calls(page)).filter(([name])=>/^inference_(runtime_verify|service_review|service_start)/.test(name)),[]);
  });
  await test("first-run-setup-draft-does-not-survive-unrelated-route",modelSetupFixture,async ({page})=>{
    await beginMissingRuntimeSetup(page);
    await openRuntimeComponents(page);
    await openWorkspace(page);
    await page.evaluate(()=>{window.inferenceQa.setupRuntimeDetected=true;});
    await expectNoPendingModel(page);
    assert.deepEqual(await calls(page,"inference_model_lookup"),[exactSetupLookup]);
    assert.equal(await page.locator("#inference-model-handoff").textContent(),"");
  });
  const collectionError="The private model store could not be safely read or updated; no existing model is overwritten.";
  const inspectedModelHelp=page=>page.locator("#inference-model-help");
  const handoffReview=page=>role(page,"Review service launch");
  const selectedHandles=page=>model(page).locator("option").evaluateAll(options=>options.map(option=>option.value));
  async function expectExactChoiceMetadata(page,id){
    await text(page,collectionError+" Only this selected model’s saved metadata was read. Desktop checks the files at launch.").waitFor();
    assert.equal(await model(page).inputValue(),id,"The exact owned model is selected.");
    assert.deepEqual(await selectedHandles(page),["",id],"The failed collection does not add unrelated choices.");
  }
  async function expectExactChoiceWithUnreadableCollection(page,id){
    await expectExactChoiceMetadata(page,id);
    // Exact model metadata does not settle the independent owned Watch gate.
    await handoffReview(page).and(page.locator("button:enabled")).waitFor();
    assert.equal(await handoffReview(page).isEnabled(),true,"Review becomes usable after the owned observation.");
  }
  await test("stale-cpu-review-cannot-replace-new-model-or-reenter",
    {route:"models",cpuLaunchFixture:true},async ({page})=>{
      await chooseVerifiedFixtureModel(page);
      const cpu=role(page,"Review CPU-only launch"),dialog=role(page,"Review service launch","dialog");
      await page.waitForFunction(id=>document.querySelector("#inference-launch-model")?.value===id,selectedID);
      await page.evaluate(()=>{window.inferenceQa.holdNextServiceReview=true;});
      await cpu.press("Enter");
      await page.waitForFunction(()=>typeof window.inferenceQa.finishHeldServiceReview==="function");
      await dialog.waitFor();
      assert.equal(await role(dialog,"Start local service").isDisabled(),true);
      await page.keyboard.press("Escape");
      assert.equal(await cpu.evaluate(node=>document.activeElement===node),true);
      // The previously pinned off-page model is the first real option.
      // End selects a different, ordinary owned model from the current page.
      await model(page).press("End");
      const alternate=await model(page).inputValue();
      assert.ok(alternate&&alternate!==selectedID,"Trusted selection picks another owned model.");
      await handoffReview(page).press("Enter");
      await dialog.locator("#inference-review-start:enabled").waitFor();
      await page.evaluate(()=>window.inferenceQa.finishHeldServiceReview());
      await settle(page);
      const receipts=(await calls(page,"inference_service_review")).map(([,args])=>args.request);
      assert.deepEqual(receipts.map(r=>[r.modelId,r.settings]),[[selectedID,{gpuLayers:0}],[alternate,{}]]);
      await text(dialog,"Advanced settings").waitFor();
      assert.equal(await text(dialog,"Compute devices").count(),0);
      await page.goBack();
      await head(page,"Model library").waitFor();
      assert.equal(await dialog.count(),0);
      await choose(page,"services");
      await head(page,"Inference services").waitFor();
      assert.equal(await dialog.count(),0);
      assert.equal(await page.evaluate(()=>document.activeElement.id),"view");
      assert.equal((await calls(page,"inference_service_review")).length,2);
      assert.deepEqual(await calls(page,"inference_service_start"),[]);
    });
  await test("exact-library-choice-survives-unrelated-collection-failure",{route:"models"},async ({page})=>{
    await page.evaluate(()=>{window.inferenceQa.failServiceModelCollection=true;});
    await chooseVerifiedFixtureModel(page);
    await expectExactChoiceWithUnreadableCollection(page,selectedID);
    assert.deepEqual(await calls(page,"model_verify"),[["model_verify",{handle:selectedID}]]);
    assert.deepEqual(await calls(page,"inference_model_lookup"),[["inference_model_lookup",{modelId:selectedID}]]);
    assert.deepEqual(await calls(page,"inference_service_review"),[]);
    await handoffReview(page).press("Enter");
    const dialog=role(page,"Review service launch","dialog");
    await text(dialog,verifiedName).waitFor();
    await page.waitForFunction(()=>window.inferenceQa.calls.filter(([name])=>name==="inference_service_review").length===1);
    assert.equal((await calls(page,"inference_service_review"))[0][1].request.modelId,selectedID);
    await page.keyboard.press("Escape");
    await page.evaluate(()=>{window.inferenceQa.holdNextModelLookup=true;});
    await role(page,"Refresh inventory").press("Enter");
    await page.waitForFunction(()=>!!window.inferenceQa.completeModelLookup);
    assert.equal(await model(page).inputValue(),"");
    assert.equal(await handoffReview(page).isDisabled(),true);
    assert.equal(await role(page,"Refresh inventory").isDisabled(),true);
    await fire(page,"completeModelLookup");
    await expectExactChoiceWithUnreadableCollection(page,selectedID);
    await page.evaluate(id=>{window.inferenceQa.setupRemovedHandle=id;},selectedID);
    await role(page,"Refresh inventory").press("Enter");
    await text(page,"Could not confirm that exact Model library choice. Recheck it in Model Library before reviewing a launch.").waitFor();
    assert.equal(await model(page).inputValue(),"");
    assert.equal(await handoffReview(page).isDisabled(),true);
    assert.deepEqual(await calls(page,"inference_model_lookup"),Array.from({length:3},()=>["inference_model_lookup",{modelId:selectedID}]));
    assert.equal((await calls(page,"inference_service_review")).length,1);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
  await test("exact-library-choice-launch-requires-current-review-and-explicit-consent",{route:"models"},async ({page})=>{
    await page.evaluate(()=>{window.inferenceQa.failServiceModelCollection=true;});
    await chooseVerifiedFixtureModel(page);
    await expectExactChoiceWithUnreadableCollection(page,selectedID);
    await handoffReview(page).press("Enter");
    const dialog=role(page,"Review service launch","dialog"), start=role(dialog,"Start local service");
    const readyToConfirm=()=>page.locator("#inference-review-start:enabled").waitFor();
    await dialog.waitFor();
    await readyToConfirm();
    await page.goBack();
    await head(page,"Model library").waitFor();
    assert.equal(await dialog.count(),0);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    const card=page.locator('[data-model-owned="'+selectedID+'"]');
    await role(card,"Choose for Services").press("Enter");
    await expectExactChoiceWithUnreadableCollection(page,selectedID);
    await handoffReview(page).press("Enter");
    await dialog.waitFor();
    await readyToConfirm();
    const reviewed={backend:"rustyLlama",modelId:selectedID,settings:{},promptFormat:{kind:"modelMetadata"}};
    assert.deepEqual(await calls(page,"inference_service_review"),Array.from({length:2},()=>["inference_service_review",{request:reviewed}]));
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
    await start.press("Enter");
    await expectCalls(page,"inference_service_start",1);
    assert.deepEqual(await calls(page,"inference_service_start"),[["inference_service_start",{request:reviewed,
      consent:{confirmed:true,reviewId:"2".padStart(32,"0"),memoryAcknowledged:false}}]]);
    const exactReads=[["inference_model_lookup",{modelId:selectedID}],["inference_model_lookup",{modelId:selectedID}]];
    assert.deepEqual(await calls(page,"inference_model_lookup"),exactReads);
    // After the final review and consent, make another metadata lookup fail.
    // The real renderer must use the already reviewed facts for this exact
    // service; the fixture still requires the real-shaped native Watch.
    await page.evaluate(id=>{window.inferenceQa.setupRemovedHandle=id;},selectedID);
    await fire(page,"resolveLaunch");
    await role(page,"Ready for requests","heading").waitFor();
    const serviceModel=page.locator("#inference-service-model");
    await serviceModel.filter({hasText:verifiedName+" · Q4_K_M"}).waitFor();
    assert.equal(await serviceModel.textContent(),verifiedName+" · Q4_K_M");
    await role(page,"Open Playground","link").press("Enter");
    const status=page.locator("#inference-chat-route-status");
    await status.filter({hasText:/Inference-Fixture-25.*Ready for prompts/}).waitFor();
    assert.deepEqual(await calls(page,"inference_model_lookup"),exactReads,"The accepted service did not reread the same model.");
    assert.equal((await calls(page,"inference_service_start")).length,1);
    assert.deepEqual(await calls(page,"inference_runtime_verify"),[]);
    assert.deepEqual(await calls(page,"inference_chat_begin"),[]);
  });
  await test("exact-library-choice-review-cannot-save-or-survive-cleanup",{route:"models",presetFixture:true},async ({page})=>{
    await page.evaluate(()=>{window.inferenceQa.failServiceModelCollection=true;});
    await chooseVerifiedFixtureModel(page);
    await expectExactChoiceWithUnreadableCollection(page,selectedID);
    const stored=()=>page.evaluate(()=>localStorage.getItem("rusty-stack.inference-presets.v1"));
    const before=await stored();
    await handoffReview(page).press("Enter");
    const dialog=role(page,"Review service launch","dialog");
    const start=role(dialog,"Start local service");
    await page.locator("#inference-review-start:enabled").waitFor();
    assert.equal(await dialog.locator("#inference-preset-save").isHidden(),true);
    await start.focus();
    assert.equal(await focused(start),true);
    await page.evaluate(()=>{
      const watch=window.inferenceQa.watch;
      watch.onmessage({kind:"cleanupPending",snapshot:null});
      watch.onmessage(null);
    });
    await dialog.waitFor({state:"hidden"});
    await inspectedModelHelp(page).filter({hasText:collectionError}).waitFor();
    assert.equal(await model(page).inputValue(),"");
    assert.equal(await handoffReview(page).isDisabled(),true);
    assert.equal(await focused(page.locator("#inference-service-state-title")),true);
    assert.equal(await stored(),before);
    assert.deepEqual(await calls(page,"inference_runtime_verify"),[]);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
  await test("failed-model-collection-retains-only-the-current-exact-library-choice",
    {route:"models",width:1000,height:700,holdWatchReply:true},async ({page})=>{
      const review=handoffReview(page),form=page.locator("#inference-launch-form");
      const watch="inference_service_watch",list="model_list_owned";
      const lookup="inference_model_lookup";
      const exactLookups=id=>[selectedID,id].map(modelId=>[lookup,{modelId}]);
      const serviceActions=async()=> (await calls(page)).filter(([name])=>/^inference_service_(review|start)$/.test(name));
      await page.evaluate(()=>{
        window.inferenceQa.failServiceModelCollection=true;
        window.inferenceQa.holdNextModelLookup=true;
      });
      await chooseVerifiedFixtureModel(page);
      await page.waitForFunction(()=>typeof window.inferenceQa.completeModelLookup==="function"&&
        typeof window.inferenceQa.replyWatch==="function");
      await page.evaluate(()=>{
        window.inferenceQa.finishDepartedChoice=window.inferenceQa.completeModelLookup;
        window.inferenceQa.completeModelLookup=null;
      });

      await choose(page,"models");
      await page.locator("#model-library-results").waitFor();
      await form.waitFor({state:"detached"});
      await role(page,"Previous page").press("Enter");
      const first="gguf-"+"1".padStart(64,"0");
      const card=page.locator('[data-model-owned="'+first+'"]');
      await role(card,"Verify files").press("Enter");
      await role(card,"Choose for Services").press("Enter");
      await form.waitFor();
      await page.locator('#inference-service-target-state[data-available="true"]').waitFor();
      assert.equal(await page.locator("#inference-service-target-title").textContent(),"This native Linux app");
      await expectExactChoiceMetadata(page,first);
      await role(page,"Checking service status…","heading").waitFor();
      assert.equal(await review.isDisabled(),true,"Exact B metadata alone cannot enable Review while Watch is pending.");
      assert.deepEqual(await serviceActions(),[],"Receiving exact model metadata did not send a launch command.");

      await fire(page,"finishDepartedChoice");
      await settle(page);
      assert.equal(await model(page).inputValue(),first,"A's delayed receipt cannot replace the current exact choice B.");
      assert.deepEqual(await selectedHandles(page),["",first]);
      assert.deepEqual(await calls(page,lookup),exactLookups(first));
      assert.equal(await review.isDisabled(),true,"A's late reply cannot settle the independent Watch gate.");

      await fire(page,"replyWatch");
      await role(page,"No service running","heading").waitFor();
      await expectExactChoiceWithUnreadableCollection(page,first);
      assert.deepEqual(await calls(page,watch),[[watch,{channel:true}]],"One actual owned Watch served both live visits.");
      assert.deepEqual(await serviceActions(),[],"Qualified B allows Review, but never reviews or starts automatically.");

      const reads=(await calls(page,list)).length;
      await choose(page,"playground");
      await page.locator("#inference-chat-prompt").waitFor();
      await text(page,"No managed local service is ready. Start one from Inference services.").waitFor();
      await form.waitFor({state:"detached"});
      assert.equal((await calls(page,list)).length,reads,"Mounted Playground does not reread the model collection.");
      await choose(page,"services");
      await form.waitFor();
      await expectCalls(page,list,reads+1);
      await text(page,collectionError).waitFor();
      await role(page,"Refresh inventory").and(page.locator("button:enabled")).waitFor();
      await role(page,"No service running","heading").waitFor();
      assert.equal(await inspectedModelHelp(page).textContent(),collectionError,"Reentry shows the fresh failed collection, not the departed proof.");
      assert.equal(await model(page).inputValue(),"");
      assert.deepEqual(await selectedHandles(page),[""],"Without a new exact choice, no stale model returns on remount.");
      assert.equal(await review.isDisabled(),true,"Even with the owned Watch ready, the departed choice cannot authorize Review.");
      assert.deepEqual(await calls(page,lookup),exactLookups(first),"Return does not invent a new exact lookup.");
      assert.equal((await calls(page,watch)).length,1,"Return does not substitute a new native Watch.");
      assert.deepEqual(await serviceActions(),[]);
    });
  await test("stale-owned-handoff",{width:600,route:"models",staleLookup:true},async ({page})=>{
    await chooseVerifiedFixtureModel(page);
    await page.getByText(/Model library selection is not available/).waitFor();
    assert.equal(await model(page).inputValue(),"");
    assert.equal(await role(page,"Review service launch").isDisabled(),true);
    assert.deepEqual(await calls(page,"inference_service_start"),[]);
  });
}finally{
  try {await writeFile(join(out,engine+"-inference-entrypoint.json"),JSON.stringify(result,null,2));}
  finally {await browser.close();}
}
console.log(engine,result.cases.length,"production entrypoint cases;",result.issues.length,"findings");
for(const issue of result.issues)console.log(JSON.stringify(issue));
if(result.issues.length)process.exitCode=1;
