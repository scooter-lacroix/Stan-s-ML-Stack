import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {fixtureBrowserOptions,createFixtureSandboxWitness} from "./chromium-sandbox.mjs";

const {chromium,webkit}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright");
const modules=["inference-tuning.mjs","inference-eval.mjs","tuning-history.mjs","model-context-handoff.mjs","inference-tuning.css","text.mjs"];
const assets=new Map(await Promise.all(modules.map(async name=>["/"+name,{
  type:name.endsWith(".css")?"text/css":"text/javascript",
  data:await readFile(new URL("../../ui/"+name,import.meta.url)),
}])));
const axePath=process.env.AXE_CORE;
if(axePath)assets.set("/axe.js",{type:"text/javascript",data:await readFile(axePath)});
async function accessible(page,state){
  if(!axePath)return;
  if(!await page.evaluate(()=>Boolean(window.axe)))await page.addScriptTag({url:origin+"/axe.js"});
  const summary=await page.evaluate(async()=>{
    const report=await window.axe.run();
    return report.violations.map(v=>({id:v.id,nodes:v.nodes.map(n=>n.target)}));
  });
  assert.deepEqual(summary,[],state+" must have no automated accessibility violations");
}
assets.set("/",{type:"text/html",data:'<!doctype html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inference fixture</title><link rel="stylesheet" href="/inference-tuning.css"><script type="module" src="/fixture.mjs"></script></head><body><main id="view"></main></body></html>'});
assets.set("/fixture.mjs",{type:"text/javascript",data:
' import {createInferenceTuning} from "/inference-tuning.mjs";'+
' const view=createInferenceTuning({invoke(...args){return window.tuningFixture.invoke(...args)},channel:()=>({}),view:document.getElementById("view")});view.mount();'+
' window.tuningFixture.reenter=()=>{view.unmount();view.mount();};window.tuningFixture.block=value=>view.update({blocked:value});window.tuningFixture.scope=value=>view.update({targetLabel:value});'
});
const origin="http://rusty-tuning.test";
const engine=process.env.TUNING_TEST_ENGINE==="wpe"?"wpe":"chromium";
const browser=engine==="wpe"?await webkit.launch():await chromium.launch(fixtureBrowserOptions());
const witnessFixtureSandbox=createFixtureSandboxWitness(engine,browser);

async function open(width,empty,resourceState="healthy",targetChoices=null) {
  const page=await browser.newPage({viewport:{width,height:640},reducedMotion:"reduce"});
  page.setDefaultTimeout(5000);
  await page.route("**/*",async route=>{
    const url=new URL(route.request().url()),asset=url.origin===origin&&assets.get(url.pathname);
    if(!asset){await route.abort("blockedbyclient");return;}
    await route.fulfill({status:200,contentType:asset.type,
      headers:{"content-security-policy":"default-src 'self'; object-src 'none'; base-uri 'none'"},body:asset.data});
  });
  await page.addInitScript(({empty,resourceState,targetChoices})=>{
    const fingerprints={modelReceiptSha256:"a".repeat(64),runtimeSha256:"b".repeat(64),hardwareSha256:"c".repeat(64),environmentSha256:"d".repeat(64)};
    const fixed=(threads=8)=>({settings:[{parameter:"cpuThreads",value:threads}]});
    const target={id:"local-model",model:"Local fixture model",backend:"llamaCpp",runtime:"Verified fixture runtime",
      device:"Fixture CPU (not real)",fingerprint:fingerprints,maxContextTokens:1024,modelFileBytes:128*1048576,baseline:fixed(),
      parameters:[{parameter:"cpuThreads",values:[1,4,8]}]};
    const memory={modelFileBytes:target.modelFileBytes,
      hostAvailableBytes:resourceState==="unknown"?null:resourceState==="pressure"?8*1048576:4096*1048576,
      cgroupHeadroomBytes:resourceState==="pressure"?0:null,
      cgroupState:resourceState==="unknown"?"unavailable":resourceState==="pressure"?"limited":"noVisibleLimit",
      requiresAcknowledgement:resourceState!=="healthy"};
    let seq=0,latest=null,recent=null,profile=null,previousProfile=null,active=null,eligible=[target],pendingInventory=null,pendingBenchmarkHistory=null,pendingProfilePreview=null;
    function benchmarkArchive(n){
      const recordedMs=1700000000000+n, archiveId="benchmark-"+String(recordedMs).padStart(20,"0")+"-"+"a".repeat(32);
      const sample={promptTokens:128,generatedTokens:64,elapsedMs:100,firstOutputMs:20,firstTokenMs:null,
        requestTokensPerSecond:640,prefillTokensPerSecond:null,decodeTokensPerSecond:null};
      const distribution=value=>({count:3,min:value,median:value,max:value});
      const samples=Array.from({length:3},()=>({...sample}));
      const report={id:"tuning-1",target:{...(eligible[0]??target),id:eligible[0]?.id?.startsWith("native-")?eligible[0].id:"native-"+"b".repeat(64),
        observedSlotContextTokens:null,modelTrainingContextTokens:null},
        workload:{pattern:"prose",promptTokens:128,generateTokens:64,repeats:3},cancelled:false,invalidatedProfile:false,
        cases:[["baseline",8],["candidate",4],["baselineRepeat",8]].map(([kind,threads])=>({
          kind,profile:fixed(threads),status:"completed",reason:null,samples,effectiveContextTokens:1024,
          summary:{elapsedMs:distribution(100),firstOutputMs:distribution(20),firstTokenMs:null,
            requestTokensPerSecond:distribution(640),prefillTokensPerSecond:null,decodeTokensPerSecond:null},
          workerPeakRssBytes:17*1048576,comparable:true
        }))};
      if(fixture.benchmarkHistoryCompareFixture){
        // Exact synthetic historical wire records; independent observations,
        // no real benchmark. Keep the existing default archive fixtures intact.
        const explicit=threads=>({settings:[{parameter:"cpuThreads",value:threads},{parameter:"gpuLayers",value:0}]});
        report.target.id="native-"+n.toString(16).repeat(64);
        report.target.observedSlotContextTokens=1024;
        report.target.modelTrainingContextTokens=2048;
        if(n!==6){
          report.target.baseline=explicit(8);
          for(const [index,c] of report.cases.entries())c.profile=explicit(index===1?4:8);
        }
        if(n===7)report.target.fingerprint={...report.target.fingerprint,hardwareSha256:"f".repeat(64)};
        const summarize=values=>{
          const sorted=values.filter(v=>v!==null).sort((a,b)=>a-b),mid=Math.floor(sorted.length/2);
          return sorted.length?{count:sorted.length,min:sorted[0],max:sorted.at(-1),median:
            sorted.length%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2}:null;
        };
        report.cases.forEach((c,index)=>{
          const durations=n===8&&index===2?[210,220,230]:[90+n+index,100+n+index,110+n+index];
          c.samples=durations.map((elapsedMs,i)=>({promptTokens:128,generatedTokens:64,elapsedMs,
            firstOutputMs:i===1?null:10+i,firstTokenMs:null,requestTokensPerSecond:64000/elapsedMs,
            prefillTokensPerSecond:null,decodeTokensPerSecond:null}));
          c.summary=Object.fromEntries(Object.keys(c.summary).map(key=>[key,summarize(c.samples.map(v=>v[key]))]));
          if(n===8&&index===1)c.workerPeakRssBytes=null;
        });
      }
      return {version:1,archiveId,recordedMs,cleanupConfirmed:n!==10,report};
    }
    function benchmarkPage(before){
      const all=Array.from({length:10},(_,i)=>benchmarkArchive(10-i)).filter(row=>before===null||row.archiveId<before);
      const reports=all.slice(0,8);
      if(fixture.benchmarkHistoryMalformed&&reports.length)reports[0].report.cases[0].summary.elapsedMs.count=9;
      return {reports,before:all.length>8?reports.at(-1).archiveId:null,excludedReceipts:0,storedRecords:10,capacity:128};
    }
    const fixture=window.tuningFixture={
      empty,calls:[],previews:[],profilePreviews:[],pending:()=>active!==null,
      benchmarkHistoryHold:false,benchmarkHistoryMalformed:false,
      benchmarkHistoryWaiting:()=>pendingBenchmarkHistory!==null,
      releaseBenchmarkHistory(){const ready=pendingBenchmarkHistory;pendingBenchmarkHistory=null;ready();},
      refuseNextRun:false,preflightNextRun:false,omitLatestProfileRun:false,holdInventoryOnce:false,holdProfilePreviewOnce:false,profileApplyFault:null,profileInventoryFault:null,
      profilePreviewHeld:()=>pendingProfilePreview!==null,
      releaseProfilePreview(){const ready=pendingProfilePreview;pendingProfilePreview=null;ready();},
      inventoryHeld:()=>pendingInventory!==null,
      releaseInventory(){
        if(!pendingInventory)throw new Error("No eligible model snapshot held.");
        const ready=pendingInventory;pendingInventory=null;ready();
      },
      failAdmitted(message){
        if(!active||!active.preflight)throw new Error("No held benchmark admission.");
        const admitted=active;active=null;admitted.reject(message);
      },
      setTargets(entries) {
        eligible=entries.filter(([,context])=>context>=18)
          .map(([id,maxContextTokens,tokens])=>({...target,id,maxContextTokens,...tokens,model:"Fixture "+id}));
      },
      changeIdentity(){target.fingerprint={...target.fingerprint,environmentSha256:"e".repeat(64)};},
      finish({cancelled,shortened=false,malformed=false,capacity=null,invalidatedProfile,nativeRetirement=false,historyStorage,adviceFixture}){
        if(!active)throw new Error("No isolated test run");
        const finished=active;active=null;
        const samples=Array.from({length:finished.plan.workload.repeats},()=>({promptTokens:finished.plan.workload.promptTokens,generatedTokens:finished.plan.workload.generateTokens}));
        const report={...finished.plan,cancelled,...(historyStorage===undefined?{}:{historyStorage}),...(invalidatedProfile===undefined?{}:{invalidatedProfile}),
          cases:finished.plan.cases.map((entry,index)=>({
          ...entry,status:cancelled?"cancelled":"completed",reason:cancelled?"cancelled":null,
          effectiveContextTokens:cancelled?null:finished.plan.target.maxContextTokens,
          workerPeakRssBytes:cancelled||index===2?null:(index===0?85:80)*1048576,
          samples:cancelled?[]:shortened&&index===1?samples.map((sample,i)=>i===0
            ?{...sample,generatedTokens:sample.generatedTokens-1}:sample):samples,comparable:!cancelled&&!(shortened&&index===1),
          summary:cancelled?{}:{firstTokenMs:{count:samples.length,median:4,min:3,max:5},
            requestTokensPerSecond:{count:samples.length,median:100+index*10,min:90,max:120}}
        }))};
        if(capacity){
          for(const entry of report.cases)entry.effectiveContextTokens=512;
          if(capacity==="stopped"){
            Object.assign(report.cases[1],{status:"failed",reason:"effectiveContextChanged",samples:[],summary:{},
              effectiveContextTokens:null,workerPeakRssBytes:null});
            Object.assign(report.cases[2],{status:"skipped",reason:"effectiveContextChanged",samples:[],summary:{},
              effectiveContextTokens:null,workerPeakRssBytes:null});
            for(const entry of report.cases)entry.comparable=false;
          }else if(capacity==="forged")report.cases[1].effectiveContextTokens=513;
          else if(capacity==="wrongUniform")for(const entry of report.cases)entry.effectiveContextTokens=513;
          else if(capacity==="refusedWithoutProof"){
            report.cases.forEach((entry,index)=>Object.assign(entry,{status:index?"skipped":"failed",
              reason:"effectiveContextUnverified",effectiveContextTokens:null,samples:[],summary:{},comparable:false}));
          } else if(capacity==="partialBeforeDrift"){
            Object.assign(report.cases[1],{status:"failed",reason:"workerUnavailable",samples:samples.slice(0,1)});
            Object.assign(report.cases[2],{status:"skipped",reason:"workerUnavailable",effectiveContextTokens:null,samples:[],summary:{}});
            for(const entry of report.cases)entry.comparable=false;
          }
          else if(capacity==="forgedRepeat")report.cases[2].samples=[];
          else if(capacity==="forgedFailure")report.cases[1].reason="workerUnavailable";
          else if(capacity==="forgedNewTarget")report.target={...report.target,modelTrainingContextTokens:1024};
          else if(capacity==="forgedIdentity")
            Object.assign(report.cases[1],{status:"failed",reason:"identityChanged",samples:[],summary:{},
              effectiveContextTokens:null,workerPeakRssBytes:null,comparable:false});
        }
        if(adviceFixture){
          // This branch is an exact synthetic live RunReport fixture, not a
          // claim about real hardware. Existing older reply fixtures stay unchanged.
          delete report.memory;
          report.invalidatedProfile=false;
          report.cleanupConfirmed=adviceFixture!=="unclean";
          report.measuredAdvisory={state:"observedFaster",caseIndex:1};
          const distribution=values=>{
            const sorted=[...values].sort((a,b)=>a-b),mid=Math.floor(sorted.length/2);
            return sorted.length?{count:sorted.length,min:sorted[0],median:sorted.length%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2,max:sorted.at(-1)}:null;
          };
          report.cases.forEach((entry,index)=>{
            const temps=index===0?[150,140,160]:index===report.cases.length-1?[145,155,165]:index===1?[90,85,100]:[120,125,130];
            entry.samples=Array.from({length:report.workload.repeats},(_,i)=>{
              const elapsedMs=temps[i%temps.length],{promptTokens,generateTokens:generatedTokens}=report.workload;
              return {promptTokens,generatedTokens,elapsedMs,firstOutputMs:null,firstTokenMs:null,
                requestTokensPerSecond:generatedTokens*1000/elapsedMs,prefillTokensPerSecond:null,decodeTokensPerSecond:null};
            });
            entry.summary=Object.fromEntries(["elapsedMs","firstOutputMs","firstTokenMs","requestTokensPerSecond",
              "prefillTokensPerSecond","decodeTokensPerSecond"].map(key=>[key,distribution(entry.samples.map(s=>s[key]).filter(x=>x!==null))]));
          });
          if(adviceFixture==="malformed")report.cases[1].summary.requestTokensPerSecond.max+=1;
        }
        if(nativeRetirement){profile=null;previousProfile=null;}
        recent=cancelled||shortened||!report.cases.some(entry=>entry.kind==="candidate"&&entry.comparable)?null:report;
        finished.end(malformed?{...report,cancelled:null}:report);
      },
      invoke(command,args){
        fixture.calls.push(command);
        const copy=raw=>JSON.parse(JSON.stringify(raw));
        switch(command){
          case "inference_tuning_history": {
            const before=args.request.before;
            const snapshot=benchmarkPage(before);
            if(!fixture.benchmarkHistoryHold)return snapshot;
            fixture.benchmarkHistoryHold=false;
            return new Promise(resolve=>{pendingBenchmarkHistory=()=>resolve(snapshot);});
          }
          case "inference_tuning_inventory": {
            const forTarget=(id,fingerprint)=>!fixture.empty&&eligible.some(entry=>entry.id===id&&
              JSON.stringify(entry.fingerprint)===JSON.stringify(fingerprint));
            const current=recent&&forTarget(recent.target.id,recent.target.fingerprint)?recent.id:null;
            const receipts=profile&&forTarget(profile.targetId,profile.fingerprint)?[profile]:[];
            if(fixture.profileInventoryFault==="negative"&&receipts.length)
              receipts[0]={...receipts[0],active:{settings:[{parameter:"cpuThreads",value:-1}]}};
            fixture.profileInventoryFault=null;
            const snapshot={targets:fixture.empty?[]:eligible.map(copy),profiles:receipts,
              unavailable:fixture.empty?"noVerifiedTarget":eligible.length?null:"explicitContextRequired",
              ...(fixture.empty||fixture.omitLatestProfileRun?{}:{latestProfileRunId:current})};
            if(!fixture.holdInventoryOnce)return snapshot;
            fixture.holdInventoryOnce=false;
            return new Promise(resolve=>{pendingInventory=()=>resolve(snapshot);});
          }
          case "inference_tuning_preview": {
            const {request}=args, selected=eligible.find(item=>item.id===request.targetId);
            const {promptTokens,generateTokens,repeats}=request.workload;
            if(!selected||promptTokens+generateTokens>=selected.maxContextTokens||promptTokens<16||generateTokens<1||repeats<2)
              throw new Error("Bad fixture workload or scope");
            fixture.previews.push(copy(request));
            const cases=[{kind:"baseline",profile:fixed()}];
            if(request.search.kind==="sweep"){
              for(const threads of request.search.alternatives)cases.push({kind:"candidate",profile:fixed(threads)});
              cases.push({kind:"baselineRepeat",profile:fixed()});
            }
            const reviewed=copy(selected);
            if(fixture.nextReviewFacts){
              Object.assign(reviewed,fixture.nextReviewFacts);
              delete fixture.nextReviewFacts;
            }
            return latest={id:"tuning-"+(++seq),target:reviewed,cases,workload:request.workload,memory};
          }
          case "inference_tuning_run":{
            if(!args.confirmed||args.planId!==latest?.id||args.memoryAcknowledged!==latest.memory.requiresAcknowledgement)
              throw new Error("Missing exact fixture approval or required acknowledgement");
            if(fixture.refuseNextRun){fixture.refuseNextRun=false;throw new Error("Benchmark plan expired before admission.");}
            recent=null;
            const preflight=fixture.preflightNextRun;fixture.preflightNextRun=false;
            if(!preflight)args.progress.onmessage({runId:args.planId,stage:"measuring",recordedSamples:1,samplesPerCase:latest.workload.repeats,
              caseIndex:0,caseCount:latest.cases.length});
            return new Promise((resolve,reject)=>{active={plan:latest,end:resolve,reject,preflight};});
          }
          case "inference_tuning_cancel":{
            if(args.runId!==active?.plan?.id)throw new Error("Wrong active case");
            return true;
          }
          case "inference_tuning_profile_preview":{
            fixture.profilePreviews.push(copy(args.request));
            if(args.request.kind==="useCandidate"){
              const measured=recent?.id===args.request.runId&&recent.cases[args.request.caseIndex];
              if(!measured||measured.kind!=="candidate"||!measured.comparable)throw new Error("Incorrect measured candidate");
              const preview=latest={id:"tuning-"+(++seq),target:copy(recent.target),before:profile?.active??null,after:measured.profile,action:"apply"};
              if(!fixture.holdProfilePreviewOnce)return preview;
              fixture.holdProfilePreviewOnce=false;
              return new Promise(resolve=>{pendingProfilePreview=()=>resolve(preview);});
            }
            if(args.request.kind!=="revert"||!profile?.canRevert||args.request.targetId!==profile.targetId)
              throw new Error("Invalid profile revert");
            return latest={id:"tuning-"+(++seq),target:copy(eligible.find(item=>item.id===args.request.targetId)??target),
              before:profile.active,after:previousProfile,action:"revert"};
          }
          case "inference_tuning_profile_apply":{
            if(!args.confirmed||args.planId!==latest?.id)throw new Error("Missing exact profile approval");
            const canRevert=latest.action==="apply";
            const next={targetId:latest.target.id,fingerprint:latest.target.fingerprint,active:latest.after,canRevert};
            previousProfile=canRevert?latest.before:null;
            profile=latest.after?next:null;
            const fault=fixture.profileApplyFault;fixture.profileApplyFault=null;
            if(fault==="lost")throw Error("Synthetic native profile reply lost after mutation.");
            if(fault==="malformed")return {...next,targetId:"wrong-fixture-target"};
            return next;
          }
          default: throw new Error("Unexpected IPC "+command);
        }
      }
    };
    // Offline fixture: these receipts exist only inside this routed browser test.
    const taskIds=["sum-positive","negative-magnitude","garden-plan","dashboard-markup","landing-markup",
      "gallery-markup","watertight-obj","arrival-motion","market-data","preview-recovery"];
    const categories=["code","code","planning","html","html","html","geometry","motion","data","agentic"];
    const counts=[8,8,4,3,3,3,4,5,4,6];
    const roster=taskIds.map((id,i)=>({id,label:id==="preview-recovery"?"Recover a simulated artifact preview":id,
      category:categories[i],checks:counts[i],inputSha256:(i+1).toString(16).padStart(64,"0")}));
    const suite={version:"rusty-local-eval/3",sha256:"f".repeat(64),tasks:roster,repeats:[2,3]};
    const rankRow=row=>{
      const checks=row.cases.reduce((total,c)=>total+c.reading.score.checks,0);
      return {id:row.id,model:row.model,modelVariant:row.modelVariant,modelSha256:row.identity.modelSha256,
        passed:checks,checks};
    };
    const modelVariant={repository:"example/Registered-Model",revision:"a".repeat(40),entryFile:"registered-Q4_K_M.gguf",
      fileCount:1,filenameQuantization:"Q4_K_M"};
    let evaluation=null,evalRun=null,stored=null,refusals=1,holdEvalPreview=false,waitingPreview=null;
    fixture.evaluationPreviews=[];
    fixture.nextEvaluationReview=null;
    const damagedCursor="00000000000000000200-"+"b".repeat(32);
    let historyMode="healthy",holdHistory=false,snapshotHistory=false,resumeHistory=null;
    const savedHistoryFixture=[];
    fixture.historyRequests=[];
    fixture.setHistoryMode=mode=>{historyMode=mode;};
    fixture.holdHistory=(snapshot=false)=>{holdHistory=true;snapshotHistory=snapshot;};
    fixture.historyWaiting=()=>resumeHistory!==null;
    fixture.releaseHistory=()=>{
      if(!resumeHistory)throw new Error("No held history reply.");
      const reply=resumeHistory;resumeHistory=null;reply();
    };
    const historyReply=produce=>{
      if(!holdHistory)return produce();
      holdHistory=false;
      // Existing controls can change the fixture before releasing it. This
      // explicit mode instead captures the read before a later local save.
      const captured=snapshotHistory?produce():null;
      snapshotHistory=false;
      return new Promise((resolve,reject)=>{
        resumeHistory=()=>{try{resolve(captured??produce());}catch(error){reject(error);}};
      });
    };
    fixture.holdEvaluationPreview=()=>{holdEvalPreview=true;};
    fixture.releaseEvaluationPreview=()=>{ waitingPreview?.(evaluation);waitingPreview=null;holdEvalPreview=false;};
    const exactEval=()=>{
      if(!evaluation)throw new Error("No exact evaluation preview");
      return evaluation;
    };
    fixture.finishEvaluation=(state,save="saved",refusedContextTokens=null,swapVariant=false,workloadDrift=false)=>{
      if(!evalRun)throw new Error("No evaluation fixture is active.");
      const pending=evalRun;evalRun=null;
      const {plan}=pending, fp=plan.target.fingerprint;
      const index=historyMode==="freshness"?savedHistoryFixture.length:0;
      const receipt={
        id:String(123+index).padStart(20,"0")+"-"+(10+index).toString(16).repeat(32),startedMs:123+index,
        model:plan.target.model,modelVariant:swapVariant?
          {...plan.modelVariant,entryFile:"registered-Q8_0.gguf",filenameQuantization:"Q8_0"}:plan.modelVariant,
        state,cause:null,workerPeakRssBytes:1000,refusedContextTokens,
        identity:{origin:"ownedRustyLlama",suiteSha256:plan.suiteSha256,framing:plan.framing,sourceRevision:"b".repeat(40),
          runtimeSha256:fp.runtimeSha256,modelSha256:fp.modelReceiptSha256,tuningHardwareSha256:fp.hardwareSha256,
          environmentSha256:fp.environmentSha256,hostScopeSha256:"c".repeat(64),requestedContextTokens:plan.target.maxContextTokens,
           effectiveContextTokens:refusedContextTokens===null?plan.target.maxContextTokens:null,
          configuration:"{}",repeats:plan.repeats,protocol:"fixture-only",
          fixedWorkload:{schema:"objTenV3",inputSha256:plan.tasks.map((task,index)=>
            workloadDrift&&index===plan.tasksPerRound-1?"9".repeat(64):task.inputSha256)}},
        cases:state==="completed"?Array.from({length:plan.requests},(_,i)=>{
          const task=plan.tasks[i%plan.tasksPerRound];
          return {taskId:task.id,repeat:Math.floor(i/plan.tasksPerRound)+1,
            reading:{score:{passed:task.checks,checks:task.checks},...(task.id==="watertight-obj"?{artifact:{format:"wavefrontObj",bytes:124,sha256:"a924b1a62f6282aaa3703eec5b398d8d7ff2c78bd62da2407d85ff21cc274e74",content:"v 0 0 0\nv 2 0 0\nv 2 3 0\nv 0 3 0\nv 0 0 1\nv 2 0 1\nv 2 3 1\nv 0 3 1\nf 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 4 8 7 3\nf 1 5 8 4\nf 2 3 7 6\n"}}:{}),inputTokens:32,outputTokens:64,elapsedUs:3000,firstTextUs:1000},
            unavailable:null};
        }):[],
      };
      if(state==="completed"&&save==="saved"&&!swapVariant&&!workloadDrift){
        stored=receipt;
        if(historyMode==="freshness")savedHistoryFixture.push(receipt);
      }
      pending.end({reviewId:plan.id,report:receipt,storage:save});
    };
    const tuningInvoke=fixture.invoke.bind(fixture);
    fixture.invoke=(command,args)=>{
      if(!command.startsWith("inference_eval_"))return tuningInvoke(command,args);
      fixture.calls.push(command);
      switch(command){
        case "inference_eval_preview":{
          const selected=eligible.find(item=>item.id===args.request.targetId);
          if(!selected||![2,3].includes(args.request.repeats))throw new Error("Bad evaluation review");
          const repeats=args.request.repeats;
          fixture.evaluationPreviews.push({...args.request});
          const tasks=roster.map(task=>({...task})),tasksPerRound=tasks.length,requests=tasksPerRound*repeats;
          evaluation={id:"eval-"+(++seq).toString(16).padStart(32,"0"),target:selected,modelVariant,
            suiteVersion:suite.version,suiteSha256:suite.sha256,framing:"reviewedChatMl",tasksPerRound,tasks,
            repeats,requests,outputTokenBudgetPerRequest:512,maxOperationSeconds:180+45*(requests+1)+8,
            comparableHostAvailable:true,memory};
          const mutate=fixture.nextEvaluationReview;fixture.nextEvaluationReview=null;
          if(mutate==="legacy")Object.assign(evaluation,{suiteVersion:"rusty-local-eval/1",
            tasksPerRound:9,requests:9*repeats,tasks:tasks.slice(0,9)});
          else if(mutate==="count")evaluation.requests--;
          else if(mutate==="order")tasks.push(tasks.shift());
          else if(mutate==="missingHash")delete tasks.at(-1).inputSha256;
          return holdEvalPreview?new Promise(end=>{waitingPreview=end;}):evaluation;
        }
        case "inference_eval_run":{
          const plan=exactEval();
          if(!args.confirmed||args.reviewId!==plan.id||args.memoryAcknowledged!==plan.memory.requiresAcknowledgement||evalRun)
            throw new Error("Incorrect evaluation consent or overlapping run.");
          args.events.onmessage({id:plan.id+"stale",stage:"recording",recorded:plan.requests,total:plan.requests});
          args.events.onmessage({id:plan.id,stage:"running",recorded:1,total:plan.requests});
          return new Promise(end=>{evalRun={end,plan};});
        }
        case "inference_eval_cancel":{
          if(!evalRun||args.reviewId!==evalRun.plan.id)throw new Error("Wrong active evaluation");
          return --refusals<0;
        }
        case "inference_eval_history": {
          const {before,compareTo}=args.request;
          fixture.historyRequests.push({before,compareTo});
          return historyReply(()=>{
            if(historyMode==="unsafeDirectory"||fixture.failNextHistory){
              fixture.failNextHistory=false;
              throw new Error("The app-owned evaluation history directory could not be safely read.");
            }
            if(historyMode==="freshness"){
              const reports=[...savedHistoryFixture].reverse();
              if(before!==null||(compareTo!==null&&!reports.some(row=>row.id===compareTo)))throw new Error("Wrong freshness history scope");
              return {suite,page:{before:null,reports,excludedReceipts:0,comparisonIssue:null,ranking:compareTo?
                {cohortAnchor:compareTo,matchingCompleteRuns:reports.length,excludedReceipts:0,
                  entries:reports.map(rankRow)}:null}};
            }
            const alternatives=["00000000000000000124-"+"b".repeat(32),"00000000000000000122-"+"c".repeat(32)];
            const alternative=historyMode==="variants"&&alternatives.includes(compareTo);
            if((before!==null&&before!==damagedCursor)||(compareTo!==null&&compareTo!==stored?.id&&!alternative))
              throw new Error("Wrong history scope");
            if(historyMode==="damaged"&&before===null&&compareTo===null)
              return {suite,page:{before:damagedCursor,reports:[],excludedReceipts:12,ranking:null,comparisonIssue:null}};
            if(historyMode==="variants"&&stored){
              const alt={...stored,id:"00000000000000000124-"+"b".repeat(32),startedMs:124,
                modelVariant:{...modelVariant,entryFile:"registered-Q8_0.gguf",filenameQuantization:"Q8_0"},
                identity:{...stored.identity,modelSha256:"d".repeat(64)}};
              const legacy={...stored,id:alternatives[1],startedMs:122,
                identity:{...stored.identity,suiteSha256:"e".repeat(64)},
                cases:stored.cases.filter(c=>c.taskId!=="preview-recovery").map(c=>{
                  if(c.taskId!=="watertight-obj")return c;
                  const reading={...c.reading};delete reading.artifact;
                  return {...c,taskId:"watertight-box",reading};
                })};
              delete legacy.modelVariant;delete legacy.identity.fixedWorkload;
              const matching=compareTo===legacy.id?[legacy]:[alt,stored];
              return {suite,page:{before:null,reports:[alt,stored,legacy],excludedReceipts:0,comparisonIssue:null,
                ranking:compareTo?{cohortAnchor:compareTo,matchingCompleteRuns:matching.length,excludedReceipts:0,
                  entries:matching.map(rankRow)}:null}};
            }
            const excludedReceipts=historyMode==="healthy"?0:3;
            const comparisonIssue=historyMode==="staleAnchor"&&compareTo!==null?"anchorUnavailable":null;
            return {suite,page:{before:null,reports:stored?[stored]:[],excludedReceipts,comparisonIssue,ranking:compareTo&&!comparisonIssue?{
              cohortAnchor:stored.id,matchingCompleteRuns:1,excludedReceipts,entries:[rankRow(stored)],
            }:null}};
          });
        }
        default:throw new Error("Unexpected evaluation command");
      }
    };

    if(targetChoices)fixture.setTargets(targetChoices);
  },{empty,resourceState,targetChoices});
  await page.goto(origin);
  await page.locator("#page-title").waitFor();
  await witnessFixtureSandbox();
  return page;
}

const button=(page,name)=>page.getByRole("button",{name,exact:true});
const requested=async page=>page.evaluate(()=>window.tuningFixture.previews);
const model=page=>page.getByRole("combobox",{name:"Verified model",exact:true});
const suiteValues=page=>Promise.all(["promptTokens","generateTokens","repeats"].map(key=>page.locator("#tuning-"+key).inputValue()));
const workloadRequest=(targetId,promptTokens,generateTokens,repeats=3,pattern="prose")=>
  ({targetId,workload:{pattern,promptTokens,generateTokens,repeats},search:{kind:"baseline"}});
async function reviewWorkload(page,expected) {
  await button(page,"Review benchmark").press("Enter");
  const panel=page.getByRole("region",{name:"Review isolated benchmark",exact:true});
  const {promptTokens,generateTokens,repeats}=expected.workload;
  await panel.getByText(promptTokens+" prompt tokens · "+generateTokens+" requested output "
    +(generateTokens===1?"token":"tokens")+" · "+repeats+" measured repeats plus one warmup per case.",{exact:true}).waitFor();
  assert.deepEqual((await requested(page)).at(-1),expected);
  assert.equal(await page.evaluate(()=>window.tuningFixture.calls.some(command=>
    ["inference_tuning_run","inference_tuning_profile_apply"].includes(command))),false);
}
const savedReceiptRows=panel=>panel.locator("#eval-history > ol.evaluation-evidence > li");
const savedReceiptSummaries=rows=>rows.locator(":scope > details > summary");

async function openReceiptComparison(summary) {
  const receipt=summary.locator("xpath=..");
  if(!await receipt.evaluate(node=>node.open))await summary.press("Enter");
  assert.equal(await receipt.evaluate(node=>node.open),true);
  await receipt.getByRole("button",{name:"Compare against this run’s scope",exact:true}).press("Enter");
}

async function verifyVariantAttribution() {
  const page=await open(600,false,"pressure");
  try{
    const panel=page.locator("#tuning-evaluation"),review=panel.locator("#eval-review"),result=panel.locator("#eval-result");
    const title=panel.locator(":scope > summary");
    const runReview=async()=>{
      await button(page,"Review evaluation").press("Enter");
      await review.getByText(/example\/Registered-Model.*registered-Q4_K_M\.gguf.*filename label/).waitFor();
      await review.getByText(/Model repository revision: a{40}/).waitFor();
      await review.getByRole("checkbox",{name:"I understand the memory advisory and want to continue."}).press("Space");
      await button(page,"Start reviewed evaluation").press("Enter");
      await panel.getByText(/1 \/ 20 task attempts/).waitFor();
    };
    await model(page).waitFor();
    await title.press("Enter");
    await runReview();
    await page.evaluate(()=>window.tuningFixture.finishEvaluation("completed","saved",null,true));
    await panel.locator("#eval-error").filter({hasText:"No result was verified for the reviewed model and suite."}).waitFor();
    assert.equal(await result.isVisible(),false,"An unsolicited, otherwise plausible variant is not the reviewed result.");
    await runReview();
    await page.evaluate(()=>window.tuningFixture.finishEvaluation("completed"));
    await result.getByText(/example\/Registered-Model.*registered-Q4_K_M\.gguf.*filename label/).waitFor();
    await page.evaluate(()=>window.tuningFixture.setHistoryMode("variants"));
    await button(page,"Show local history").press("Enter");
    const summaries=savedReceiptSummaries(savedReceiptRows(panel));
    await summaries.filter({hasText:"variant not recorded"}).waitFor();
    assert.equal(await summaries.count(),3,"Exactly three saved receipts, excluding the nested evidence disclosures.");
    const q4=summaries.filter({hasText:"registered-Q4_K_M.gguf"});
    const legacy=summaries.filter({hasText:"variant not recorded"});
    const historyTitle=panel.getByRole("heading",{name:"Local evaluation history",exact:true});
    const rank=panel.getByRole("region",{name:"Comparable run leaderboard"});
    const focused=locator=>locator.evaluate(node=>node===document.activeElement);
    const beginHeldComparison=async()=>{
      await page.evaluate(()=>window.tuningFixture.holdHistory());
      await openReceiptComparison(q4);
      await page.waitForFunction(()=>window.tuningFixture.historyWaiting());
    };
    const finishHeldComparison=async()=>{
      await page.evaluate(()=>window.tuningFixture.releaseHistory());
      await panel.getByText("Comparable runs shown.",{exact:true}).waitFor();
    };
    await openReceiptComparison(q4);
    await rank.getByText(/2 verified matching complete runs/).waitFor();
    assert.equal(await focused(historyTitle),true,"Positive handoff when the activation owns focus.");
    const q4Task=q4.locator("xpath=..").locator(":scope > details > summary").filter({hasText:"Per-task evidence"});
    await q4Task.press("Enter");
    const q4Receipt=q4.locator("xpath=..");
    const identity=q4Receipt.locator(":scope > details > summary").filter({hasText:"Reproducibility identity"});
    const artifacts=q4Task.locator("xpath=..").locator('details[data-eval-history-part^="artifact:"] > summary');
    const firstArtifact=artifacts.nth(0),lastArtifact=artifacts.nth(1);
    assert.equal(await artifacts.count(),2,"Both verified OBJ rounds are keyboard-visible inside per-task evidence.");
    await beginHeldComparison();
    await page.keyboard.press("Shift+Tab");
    assert.equal(await focused(identity),true,"Keyboard moves from Compare to reproducibility identity.");
    await page.keyboard.press("Shift+Tab");
    assert.equal(await focused(lastArtifact),true,"Keyboard reaches the second OBJ round.");
    await page.keyboard.press("Enter");
    assert.equal(await lastArtifact.locator("xpath=..").evaluate(node=>node.open),true);
    await finishHeldComparison();
    assert.equal(await focused(lastArtifact),true,"The same OBJ evidence still owns focus after the reply.");
    assert.equal(await lastArtifact.locator("xpath=..").evaluate(node=>node.open),true,"Its nested disclosure remains open.");
    await page.keyboard.press("Enter");
    assert.equal(await lastArtifact.locator("xpath=..").evaluate(node=>node.open),false);

    await beginHeldComparison();
    await page.keyboard.press("Shift+Tab");
    assert.equal(await focused(identity),true);
    await page.keyboard.press("Shift+Tab");
    assert.equal(await focused(lastArtifact),true);
    await page.keyboard.press("Shift+Tab");
    assert.equal(await focused(firstArtifact),true,"Keyboard reaches the first OBJ round.");
    await page.keyboard.press("Shift+Tab");
    assert.equal(await focused(q4Task),true,"Keyboard moved to nested evidence before the reply.");
    await finishHeldComparison();
    assert.equal(await focused(q4Task),true,"The same nested evidence still owns focus.");
    assert.equal(await q4Task.locator("xpath=..").evaluate(node=>node.open),true,"Its disclosure remains open.");

    await beginHeldComparison();
    await page.keyboard.press("Tab");
    assert.equal(await focused(legacy),true,"Keyboard moved to a sibling receipt before the reply.");
    await finishHeldComparison();
    assert.equal(await focused(legacy),true,"A stable sibling keeps focus.");

    await beginHeldComparison();
    await page.keyboard.press("Tab");
    assert.equal(await focused(legacy),true);
    await page.evaluate(()=>window.tuningFixture.setHistoryMode("healthy"));
    await finishHeldComparison();
    await rank.getByText(/1 verified matching complete runs/).waitFor();
    assert.equal(await legacy.count(),0);
    assert.equal(await focused(historyTitle),true,"If the receipt disappears, focus falls back inside history.");

    await page.evaluate(()=>window.tuningFixture.setHistoryMode("variants"));
    await openReceiptComparison(q4);
    await rank.getByText(/2 verified matching complete runs/).waitFor();
    for(const [name,digest] of [["Q4_K_M","a"],["Q8_0","d"]]){
      const ranked=rank.locator(":scope > ul > li > details > summary").filter({hasText:"registered-"+name+".gguf"});
      await ranked.press("Enter");
      await ranked.locator("xpath=..").getByText(new RegExp("^"+digest+"{64}$")).waitFor();
    }
    const historyCount=()=>page.evaluate(()=>window.tuningFixture.historyRequests.length);
    const remount=async()=>{
      await page.evaluate(()=>window.tuningFixture.reenter());
      if(!await panel.evaluate(node=>node.open))await title.press("Enter");
      await historyTitle.waitFor();
    };
    await beginHeldComparison();
    const firstCount=await historyCount();
    await remount();
    await openReceiptComparison(q4);
    await panel.getByText("Reading local receipts…",{exact:true}).waitFor();
    assert.equal(await historyCount(),firstCount,"The same anchor reattaches to its one unfinished read.");
    await finishHeldComparison();
    assert.equal(await focused(historyTitle),true,"Only the current visit gets the focus handoff.");

    await beginHeldComparison();
    const secondCount=await historyCount();
    await remount();
    const q8=summaries.filter({hasText:"registered-Q8_0.gguf"});
    const q8Compare=q8.locator("xpath=..").getByRole("button",{name:"Compare against this run’s scope",exact:true});
    await openReceiptComparison(q8);
    const busy="A previous evaluation history read is still finishing. Try again shortly.";
    await panel.getByText(busy,{exact:true}).waitFor();
    assert.equal(await historyCount(),secondCount,"A different anchor does not inherit or queue the older read.");
    await page.evaluate(async()=>{
      window.tuningFixture.setHistoryMode("unsafeDirectory");
      window.tuningFixture.releaseHistory();
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      window.tuningFixture.setHistoryMode("variants");
    });
    assert.equal(await panel.locator("#eval-status").textContent(),busy);
    assert.equal(await panel.locator("#eval-error").textContent(),"");
    assert.equal(await focused(q8Compare),true);
    await openReceiptComparison(q8);
    await panel.getByText("Comparable runs shown.",{exact:true}).waitFor();
    assert.equal(await historyCount(),secondCount+1);
    assert.deepEqual(await page.evaluate(()=>window.tuningFixture.historyRequests.at(-1)),
      {before:null,compareTo:"00000000000000000124-"+"b".repeat(32)});
    await accessible(page,"Variant proof distinguishes two exact manifests for one repository");
  }finally{await page.close();}
}

async function verifyEvaluationHistoryFreshness(){
  const page=await open(600,false);
  try{
    const panel=page.locator("#tuning-evaluation"),history=panel.locator("#eval-history");
    const freshness=panel.locator("#eval-history-freshness"),result=panel.locator("#eval-result");
    const refresh=history.getByRole("button",{name:"Refresh this history view",exact:true});
    const heading=history.getByRole("heading",{name:"Local evaluation history",exact:true});
    const rank=history.getByRole("region",{name:"Comparable run leaderboard",exact:true});
    const read=()=>page.evaluate(()=>window.tuningFixture.historyRequests);
    const focus=locator=>locator.evaluate(node=>node===document.activeElement);
    const preview=async()=>{
      await button(page,"Review evaluation").press("Enter");
      await panel.getByRole("heading",{name:"Review this model evaluation",exact:true}).waitFor();
    };
    const start=async()=>{
      await button(page,"Start reviewed evaluation").press("Enter");
      await panel.locator("#eval-progress-label").filter({hasText:/1 \/ 20 task attempts/}).waitFor();
    };
    const save=()=>page.evaluate(()=>window.tuningFixture.finishEvaluation("completed"));
    const first={before:null,compareTo:null};
    const anchor="00000000000000000123-"+"a".repeat(32);
    const cohort={before:null,compareTo:anchor};
    await model(page).waitFor();
    await panel.locator(":scope > summary").press("Enter");
    await page.evaluate(()=>window.tuningFixture.setHistoryMode("freshness"));
    await button(page,"Show local history").press("Enter");
    await history.getByText("No saved evaluations are on this page.",{exact:true}).waitFor();
    await preview();await start();await save();
    await result.getByText(/Saved in desktop history/).waitFor();
    await freshness.filter({hasText:/saved after this history was read/}).waitFor();
    assert.equal(await freshness.getAttribute("role"),"status");
    assert.deepEqual(await read(),[first]);
    await refresh.press("Enter");
    await savedReceiptSummaries(savedReceiptRows(panel)).waitFor();
    assert.equal(await focus(heading),true);
    assert.equal(await freshness.textContent(),"");
    assert.deepEqual(await read(),[first,first]);

    const old=history.locator('[data-eval-history-part="receipt:'+anchor+'"]');
    const oldSummary=old.locator(":scope > summary");
    await openReceiptComparison(oldSummary);
    await rank.getByText(/1 verified matching complete runs/).waitFor();
    await preview();
    await page.evaluate(()=>window.tuningFixture.holdHistory(true));
    await openReceiptComparison(oldSummary);
    await page.waitForFunction(()=>window.tuningFixture.historyWaiting());
    await start();await save();
    const outcome=result.getByRole("heading",{name:"Latest evaluation result",exact:true});
    await freshness.filter({hasText:/previous read/}).waitFor();
    assert.equal(await focus(outcome),true);
    await page.evaluate(()=>window.tuningFixture.releaseHistory());
    await page.waitForFunction(()=>document.querySelector('[data-eval="history-refresh"]')?.getAttribute("aria-disabled")==="false");
    assert.match(await rank.textContent(),/1 verified matching complete runs/);
    assert.match(await freshness.textContent(),/previous read/);
    assert.equal(await focus(outcome),true);
    assert.deepEqual(await read(),[first,first,cohort,cohort]);

    await page.evaluate(()=>{window.tuningFixture.failNextHistory=true;});
    await refresh.press("Enter");
    await panel.locator("#eval-error").filter({hasText:/could not be safely read/}).waitFor();
    assert.equal(await focus(refresh),true,"A failed current refresh retains the exact retry control.");
    assert.match(await freshness.textContent(),/previous read/);
    assert.match(await rank.textContent(),/1 verified matching complete runs/);

    await page.evaluate(()=>window.tuningFixture.holdHistory());
    await refresh.press("Enter");
    await page.waitForFunction(()=>window.tuningFixture.historyWaiting());
    assert.equal(await refresh.getAttribute("aria-disabled"),"true");
    await page.keyboard.press("Tab"); // Fixed suite disclosure
    await page.keyboard.press("Tab"); // Old receipt disclosure
    assert.equal(await focus(oldSummary),true);
    await page.keyboard.press("Tab");
    const oldCases=old.locator(':scope > details[data-eval-history-part^="cases:"] > summary');
    assert.equal(await focus(oldCases),true);
    await page.evaluate(()=>window.tuningFixture.releaseHistory());
    await rank.getByText(/2 verified matching complete runs/).waitFor();
    assert.equal(await freshness.textContent(),"");
    assert.equal(await refresh.isVisible(),false);
    assert.equal(await focus(oldCases),true,"Exact receipt evidence owns focus after a successful refresh.");
    assert.equal(await old.evaluate(node=>node.open),true);
    assert.deepEqual(await read(),[first,first,cohort,cohort,cohort,cohort]);
  }finally{await page.close();}
}

async function verifyIndependentEvaluation(){
  for(const [width,reason] of [[600,"modelTrainingContextUnverified"],[1440,"slotContextInconsistent"]]){
    const page=await open(width,false);
    try {
      await page.getByLabel("Verified model").waitFor();
      await page.evaluate(reason=>{
        const f=window.tuningFixture,prior=f.invoke.bind(f),target=prior("inference_tuning_inventory").targets[0];
        f.evalReason=reason;
        f.invoke=(command,args)=>{
          if(command!=="inference_tuning_inventory")return prior(command,args);
          f.calls.push(command);
          return {targets:[],profiles:[],unavailable:f.evalReason,
            evaluationOnlyTarget:{...target,maxContextTokens:f.aboveTrain?2048:target.maxContextTokens,
              observedSlotContextTokens:2048,modelTrainingContextTokens:reason==="slotContextInconsistent"?1024:null}};
        };
      },reason);
      const refresh=button(page,"Refresh eligible models");
      await refresh.press("Enter");
      await page.getByRole("heading",{name:"No eligible local benchmark",exact:true}).waitFor();
      assert.equal(await page.locator('[data-tuning-action="preview"]').count(),0);
      const panel=page.locator("#tuning-evaluation");
      await panel.locator(":scope > summary").press("Enter");
      await panel.getByText(/Speed tuning is unavailable. This evaluation checks its own live context/).waitFor();
      await panel.getByRole("button",{name:"Review evaluation",exact:true}).press("Enter");
      await panel.getByRole("heading",{name:"Review this model evaluation",exact:true}).waitFor();
      assert.deepEqual(await page.evaluate(()=>window.tuningFixture.evaluationPreviews),
        [{targetId:"local-model",repeats:2}]);
      if(width===600){
        await button(page,"Start reviewed evaluation").press("Enter");
        await panel.getByText(/1 \/ 20 task attempts/).waitFor();
        await page.evaluate(()=>window.tuningFixture.finishEvaluation("completed"));
        await panel.getByRole("heading",{name:"Latest evaluation result",exact:true}).waitFor();
      }else{
        await page.keyboard.press("Escape");
        await panel.locator("#eval-review").waitFor({state:"hidden"});
        await page.evaluate(()=>{window.tuningFixture.aboveTrain=true;});
        await refresh.press("Enter");
        await panel.getByText(/Choose a context within the verified model training limit/).waitFor();
        assert.equal(await button(page,"Review evaluation").isDisabled(),true);
      }
      // A read-only projection cannot keep an evaluation actionable once
      // native reports a reason shared with the rest of the workstation.
      await page.evaluate(()=>{window.tuningFixture.evalReason="activeService";});
      await refresh.press("Enter");
      await page.getByRole("alert").filter({hasText:"did not confirm the separate evaluation target"}).waitFor();
      assert.equal(await button(page,"Review evaluation").isDisabled(),true);
      await button(page,"Show local history").press("Enter");
      await panel.getByRole("heading",{name:"Local evaluation history",exact:true}).waitFor();
      const calls=await page.evaluate(()=>window.tuningFixture.calls);
      assert.equal(calls.filter(x=>x==="inference_eval_run").length,width===600?1:0);
      assert.equal(calls.find(x=>["inference_tuning_preview","inference_tuning_run","inference_tuning_profile_apply"].includes(x)),undefined);
    } finally {await page.close();}
  }
}

async function verifyEvaluationRouteAdmission(){
  for(const width of [600,1440]){
    const pressure=width===600,page=await open(width,false,pressure?"pressure":"healthy");
    try{
      const panel=page.locator("#tuning-evaluation"),review=panel.locator("#eval-review");
      const summary=panel.locator(":scope > summary"),preview=button(page,"Review evaluation");
      const start=button(page,"Start reviewed evaluation");
      const commands=()=>page.evaluate(()=>window.tuningFixture.calls.filter(c=>c.startsWith("inference_eval_")));
      const originalHash=await page.evaluate(()=>location.hash);
      assert.notEqual(originalHash,"#overview");
      const restoreHash=()=>page.evaluate(hash=>{location.hash=hash;},originalHash);
      async function departWith(control){
        // The trusted click is already targeted at the old pane. Update the
        // raw hash in its capture phase, before the delegated action.
        await control.evaluate(node=>{
          window.tuningFixture.evalDeparture=null;
          node.addEventListener("click",event=>{
            location.hash="overview";
            window.tuningFixture.evalDeparture={trusted:event.isTrusted,attached:node.isConnected,hash:location.hash};
          },{capture:true,once:true});
        });
        await control.press("Enter");
        assert.deepEqual(await page.evaluate(()=>window.tuningFixture.evalDeparture),
          {trusted:true,attached:true,hash:"#overview"});
      }

      await summary.press("Enter");
      await page.waitForFunction(()=>{
        const control=document.querySelector('#tuning-evaluation button[data-eval="preview"]');
        return control&&!control.disabled&&control.getAttribute("aria-disabled")==="false";
      });
      await departWith(preview);
      assert.deepEqual(await commands(),[],"Departing Preview does not request a native review.");
      assert.equal(await review.isVisible(),false);
      await restoreHash();
      await preview.press("Enter");
      await review.getByRole("heading",{name:"Review this model evaluation",exact:true}).waitFor();
      await review.getByText(/^20 measured requests/).waitFor();
      assert.deepEqual(await commands(),["inference_eval_preview"]);
      if(pressure)await review.getByRole("checkbox",{name:"I understand the memory advisory and want to continue.",exact:true}).press("Space");
      assert.equal(await start.isEnabled(),true);
      await departWith(start);
      assert.deepEqual(await commands(),["inference_eval_preview"],"Departing Start never dispatches the reviewed full run.");
      assert.equal(await review.isVisible(),true,"The raw departure alone does not erase the unsubmitted review.");
      await restoreHash();
      assert.deepEqual(await commands(),["inference_eval_preview"],"Returning does not start a run.");
      await start.press("Enter");
      await panel.getByText(/1 \/ 20 task attempts/).waitFor();
      assert.deepEqual(await commands(),["inference_eval_preview","inference_eval_run"]);

      // Only the initial admission is route-bound. The existing typed
      // result must settle even when the admitted run finishes off-route.
      await page.evaluate(()=>{
        location.hash="overview";
        window.tuningFixture.finishEvaluation("completed");
      });
      await restoreHash();
      await page.evaluate(()=>window.tuningFixture.reenter());
      if(!await panel.evaluate(node=>node.open))await summary.press("Enter");
      await panel.locator("#eval-result").getByText("Completed · Saved in desktop history. · 96 of 96 rubric checks passed.",{exact:true}).waitFor();
      const result=panel.locator("#eval-result");
      await result.getByText("Per-task evidence",{exact:true}).press("Enter");
      const artifact=result.getByText("Verified OBJ body · 124 ASCII bytes",{exact:true}).first();
      await artifact.press("Enter");
      await result.getByText("a924b1a62f6282aaa3703eec5b398d8d7ff2c78bd62da2407d85ff21cc274e74",{exact:true}).first().waitFor();
      assert.match(await result.locator("pre.output").first().textContent(),/^v 0 0 0/);
      assert.deepEqual(await commands(),["inference_eval_preview","inference_eval_run"]);
    }finally{await page.close();}
  }
}

async function verifyLocalEvaluation(){
  const page=await open(600,false,"pressure");
  try{
    const panel=page.locator("#tuning-evaluation"),
      summary=panel.locator(":scope > summary"),
      preview=button(page,"Review evaluation"),
      start=button(page,"Start reviewed evaluation");
    await model(page).waitFor();
    assert.deepEqual(await page.evaluate(()=>window.tuningFixture.calls.filter(c=>c.startsWith("inference_eval_"))),[]);
    await summary.press("Enter");
    const rounds=panel.getByRole("combobox",{name:"Measured rounds"});
    // Playwright selectOption dispatches synthetic DOM events rather
    // than trusted native input. Exercise the real keyboard contract.
    await rounds.press("End");
    assert.equal(await rounds.inputValue(),"3");
    await page.evaluate(()=>window.tuningFixture.holdEvaluationPreview());
    await preview.press("Enter");
    await panel.getByText(/Reviewing the selected local model/).waitFor();
    assert.deepEqual(await page.evaluate(()=>window.tuningFixture.evaluationPreviews.at(-1)),
      {targetId:"local-model",repeats:3});
    await page.evaluate(()=>{window.tuningFixture.block(true);window.tuningFixture.releaseEvaluationPreview();});
    await panel.getByText(/The run setup changed during review/).waitFor();
    await page.evaluate(()=>window.tuningFixture.block(false));
    await preview.press("Enter");
    await panel.getByRole("heading",{name:"Review this model evaluation"}).waitFor();
    await panel.getByText(/30 measured requests/).waitFor();
    await page.evaluate(()=>window.tuningFixture.block(true));
    await panel.getByText(/This review is no longer valid/).waitFor();
    assert.equal(await panel.locator("#eval-status").evaluate(node=>node===document.activeElement),true);
    await page.evaluate(()=>window.tuningFixture.block(false));
    await preview.press("Enter");
    await panel.getByText(/30 measured requests/).waitFor();
    assert.equal(await button(page,"Review benchmark").isDisabled(),true);
    assert.equal(await start.isDisabled(),true);
    assert.equal(await page.evaluate(()=>window.tuningFixture.calls.includes("inference_eval_run")),false);
    const ack=panel.getByRole("checkbox",{name:"I understand the memory advisory and want to continue."});
    await ack.press("Space");
    assert.equal(await start.isEnabled(),true);
    await start.press("Enter");
    await panel.getByText(/1 \/ 30 task attempts/).waitFor();
    assert.equal(await page.locator("#eval-progress-title").evaluate(node=>node===document.activeElement),true);
    // First refusal cannot unlock tuning or claim a successful cancel.
    await button(page,"Cancel evaluation").press("Enter");
    await panel.getByText(/Stop was not confirmed/).waitFor();
    assert.match(await panel.getByRole("alert").textContent(),/Stop was not confirmed/);
    assert.equal(await button(page,"Review benchmark").isDisabled(),true);
    await button(page,"Cancel evaluation").press("Enter");
    await panel.getByText(/Stop requested. The app is still waiting/).waitFor();
    assert.equal(await button(page,"Review benchmark").isDisabled(),true);
    await page.evaluate(()=>window.tuningFixture.reenter());
    const pendingStop=button(page,"Stop requested");
    await pendingStop.waitFor();
    await pendingStop.focus();
    await page.evaluate(()=>window.tuningFixture.finishEvaluation("canceled","notSaved"));
    assert.equal(await panel.locator("#eval-result-title").evaluate(node=>node===document.activeElement),true,
      "a remounted focused stop hands off to the current result");
    await panel.getByText(/Canceled · Not saved in desktop history/).waitFor();
    await button(page,"Review benchmark").waitFor();
    assert.equal(await button(page,"Review benchmark").isEnabled(),true);
    await rounds.press("Home");
    assert.equal(await rounds.inputValue(),"2");
    await preview.press("Enter");
    await panel.getByText(/20 measured requests/).waitFor();
    assert.deepEqual(await page.evaluate(()=>window.tuningFixture.evaluationPreviews.at(-1)),
      {targetId:"local-model",repeats:2});
    await ack.press("Space");
    await start.press("Enter");
    await panel.getByText(/1 \/ 20 task attempts/).waitFor();
    await summary.focus();
    await page.evaluate(()=>window.tuningFixture.finishEvaluation("completed"));
    await panel.getByText(/Completed · Saved in desktop history/).waitFor();
    assert.equal(await summary.evaluate(node=>node===document.activeElement),true,"a moved focus is not stolen");
    const history=button(page,"Show local history");
    await history.press("Enter");
    await panel.getByRole("heading",{name:"Local evaluation history"}).waitFor();
    await openReceiptComparison(savedReceiptSummaries(savedReceiptRows(panel)));
    await panel.getByRole("heading",{name:"Comparable run leaderboard"}).waitFor();
    await panel.getByText(/1 verified matching complete runs/).waitFor();
    await accessible(page,"Model evaluation results and local leaderboard");
    await preview.press("Enter");
    await ack.press("Space");
    await start.press("Enter");
    await page.evaluate(()=>window.tuningFixture.finishEvaluation("incomplete","saved",512));
    await panel.getByText(/Context requested: 1024 tokens. Worker reported 512 tokens. No task was submitted/).waitFor();
    await panel.locator("#eval-result").getByText(/Not ranked/).waitFor();
    assert.equal(await panel.locator("#eval-result").getByText(/rubric checks passed/).count(),0);
    await page.evaluate(()=>window.tuningFixture.setHistoryMode("damaged"));
    await history.press("Enter");
    await panel.getByText("No receipts on this page could be verified.",{exact:true}).waitFor();
    await panel.getByText(/12 receipts on this page were excluded/).waitFor();
    assert.equal(await savedReceiptRows(panel).count(),0);
    await button(page,"Older results").press("Enter");
    await panel.getByText(/3 receipts on this page were excluded/).waitFor();
    await openReceiptComparison(savedReceiptSummaries(savedReceiptRows(panel)));
    const board=panel.getByRole("region",{name:"Comparable run leaderboard"});
    await board.getByText(/3 receipts were excluded.*scope is unknown/).waitFor();
    await board.getByText(/best verified runs; local history is incomplete/).waitFor();
    await board.getByText(/96 of 96 checks/).waitFor();
    await page.evaluate(()=>window.tuningFixture.setHistoryMode("staleAnchor"));
    await openReceiptComparison(savedReceiptSummaries(savedReceiptRows(panel)));
    await panel.locator("#eval-history").getByText("The selected comparison receipt could not be verified. No ranking was made.",{exact:true}).waitFor();
    assert.equal(await board.count(),0);
    assert.equal(await savedReceiptSummaries(savedReceiptRows(panel)).count(),1);
    await page.evaluate(()=>window.tuningFixture.setHistoryMode("unsafeDirectory"));
    await history.press("Enter");
    await panel.getByText(/history directory could not be safely read/).waitFor();
    assert.equal(await panel.locator("#eval-history").isVisible(),false);
    const counts=await page.evaluate(()=>window.tuningFixture.calls.filter(c=>c.startsWith("inference_eval_")));
    assert.deepEqual(counts,["inference_eval_preview","inference_eval_preview","inference_eval_preview","inference_eval_run","inference_eval_cancel","inference_eval_cancel",
      "inference_eval_preview","inference_eval_run","inference_eval_history","inference_eval_history",
      "inference_eval_preview","inference_eval_run","inference_eval_history","inference_eval_history",
      "inference_eval_history","inference_eval_history","inference_eval_history"]);
  } finally {await page.close();}
}

async function verifyFixedAgenticRoster() {
  const page=await open(600,false);
  try {
    const panel=page.locator("#tuning-evaluation"),review=panel.locator("#eval-review"),
      result=panel.locator("#eval-result"),alert=panel.getByRole("alert");
    const preview=button(page,"Review evaluation"),start=button(page,"Start reviewed evaluation");
    const evalRuns=()=>page.evaluate(()=>window.tuningFixture.calls.filter(name=>name==="inference_eval_run").length);
    const finish=drift=>page.evaluate(drift=>window.tuningFixture.finishEvaluation("completed","saved",null,false,drift),drift);
    const readDigests=async where=>{
      const summary=where.getByText("Per-task input SHA-256 digests",{exact:true});
      const group=summary.locator("xpath=..");
      const reads=await page.evaluate(()=>window.tuningFixture.calls.slice());
      assert.equal(await group.evaluate(node=>node.open),false);
      await summary.press("Enter");
      const expected=Array.from({length:10},(_,i)=>(i+1).toString(16).padStart(64,"0"));
      assert.deepEqual(await group.locator("code").allTextContents(),expected);
      assert.equal(await summary.evaluate(node=>node===document.activeElement),true);
      await group.locator("code").last().selectText();
      assert.equal(await page.evaluate(()=>window.getSelection().toString()),expected.at(-1));
      assert.deepEqual(await page.evaluate(()=>window.tuningFixture.calls),reads);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth===document.documentElement.clientWidth),true);
      return group;
    };
    await model(page).waitFor();
    await panel.locator(":scope > summary").press("Enter");
    await panel.getByRole("combobox",{name:"Measured rounds",exact:true}).press("End");
    for(const fake of ["legacy","count","order","missingHash"]){
      await page.evaluate(fake=>{window.tuningFixture.nextEvaluationReview=fake;},fake);
      await preview.press("Enter");
      await alert.filter({hasText:"did not confirm this review"}).waitFor();
      assert.equal(await review.isHidden(),true);
      assert.equal(await evalRuns(),0);
    }
    async function approvedReview(){
      await preview.press("Enter");
      await review.getByText(/30 measured requests: 10 tasks × 3 rounds/).waitFor();
      await review.getByText(/No tools are called, no preview is opened/).waitFor();
      await review.getByText(/Allow about 27 minutes/).waitFor();
      await review.getByText("Review the 10 fixed tasks and checks",{exact:true}).press("Enter");
      await review.getByText("Agentic planning: Recover a simulated artifact preview (6 checks)",{exact:true}).waitFor();
      assert.equal(await review.getByRole("listitem").count(),10);
      const digests=await readDigests(review);
      await digests.getByText("Recover a simulated artifact preview",{exact:true}).waitFor();
      await start.press("Enter");
      await panel.getByText(/1 \/ 30 task attempts/).waitFor();
    }
    await approvedReview();await finish(true);
    await alert.filter({hasText:"No result was verified for the reviewed model and suite."}).waitFor();
    assert.equal(await result.isHidden(),true);
    await approvedReview();await finish(false);
    await result.getByText(/144 of 144 rubric checks passed/).waitFor();
    assert.equal(await evalRuns(),2);
    await result.getByText("Per-task evidence",{exact:true}).press("Enter");
    await result.locator("strong").filter({hasText:/^Recover a simulated artifact preview$/}).waitFor();
    assert.equal(await result.getByText(/: 6 \/ 6 checks;/).count(),3);

    await page.evaluate(()=>window.tuningFixture.setHistoryMode("variants"));
    await button(page,"Show local history").press("Enter");
    const items=savedReceiptSummaries(savedReceiptRows(panel));
    const saved=items.filter({hasText:"registered-Q4_K_M.gguf"});
    await saved.press("Enter");
    const savedDetails=saved.locator("xpath=..");
    await savedDetails.getByText("Reproducibility identity",{exact:true}).press("Enter");
    const savedDigests=await readDigests(savedDetails);
    await savedDigests.getByText("Recover a simulated artifact preview",{exact:true}).waitFor();

    const legacy=items.filter({hasText:"variant not recorded"});
    await legacy.press("Enter");
    const legacyDetails=legacy.locator("xpath=..");
    await legacyDetails.getByText(/legacy nine-task suite.*126 of 126 rubric checks passed/).waitFor();
    await legacyDetails.getByText("Reproducibility identity",{exact:true}).press("Enter");
    await legacyDetails.getByText("Per-task input SHA-256 digests were not recorded for this legacy run.",{exact:true}).waitFor();
    assert.equal(await legacyDetails.locator("code").count(),0);
    await legacyDetails.getByText("Per-task evidence",{exact:true}).press("Enter");
    assert.equal(await legacyDetails.getByText(/preview recovery/).count(),0);
    await legacyDetails.getByRole("button",{name:"Compare against this run’s scope",exact:true}).press("Enter");
    const board=panel.getByRole("region",{name:"Comparable run leaderboard",exact:true});
    await board.getByText(/126 of 126 checks/).waitFor();
    assert.equal(await board.getByText(/144 of 144 checks/).count(),0);
    assert.equal(await savedDigests.evaluate(node=>node.open),true,"Appending a ranking keeps an unrelated digest disclosure open.");
  } finally {await page.close();}
}

async function verifyEffectiveCapacityReports(){
  const page=await open(600,false);
  try{
    const action=name=>button(page,name);
    const review=async()=>{
      const mode=page.getByRole("combobox",{name:"Test type",exact:true});
      await mode.press("Home");await mode.press("End");
      const select=page.getByRole("checkbox",{name:"4",exact:true});
      if(!await select.isChecked())await select.press("Space");
      await action("Review benchmark").press("Enter");
      await action("Start reviewed benchmark").press("Enter");
      await page.waitForFunction(()=>window.tuningFixture.pending());
    };
    const finish=capacity=>page.evaluate(capacity=>window.tuningFixture.finish({cancelled:false,capacity}),capacity);
    const proof=page.locator("#tuning-results");
    const candidate=action("Review this measured profile");
    await model(page).waitFor();
    await review();await finish("stopped");
    await proof.getByRole("heading",{name:"Candidate · Failed",exact:true}).waitFor();
    await proof.getByText(/3 of 3 measured samples.*Worker reported 512 context tokens/).waitFor();
    assert.equal(await candidate.count(),0,"Earlier readings remain descriptive after effective capacity changes.");
    await action("Refresh eligible models").press("Enter");
    assert.equal(await candidate.count(),0);
    for(const claim of ["forged","forgedRepeat","forgedFailure","forgedIdentity","forgedNewTarget"]){
      await review();await finish(claim);
      await page.getByRole("alert").getByText("No benchmark report could be verified for this plan.",{exact:true}).waitFor();
      assert.equal(await candidate.count(),0,"A contradictory comparable bit cannot create profile authority.");
    }
    await review();await finish("uniform");
    await candidate.waitFor();
    assert.equal(await proof.getByText(/Worker reported 512 context tokens/).count(),3);
    assert.deepEqual(await page.evaluate(()=>window.tuningFixture.previews.map(r=>r.workload)),
      Array(7).fill({pattern:"prose",promptTokens:128,generateTokens:64,repeats:3}));
    const fingerprints=proof.locator("details").first();
    await fingerprints.locator("summary").press("Enter");
    const evidence=await fingerprints.elementHandle();
    // The fixture still advertises the older run ID (identical id and
    // fingerprint), but its new capacity facts are outside that authority.
    await rewriteTargets(page,[["local-model",1024,{modelTrainingContextTokens:1024}]],1024);
    await proof.getByText(/no longer matches this report/).waitFor();
    assert.equal(await candidate.count(),0);
    assert.equal(await evidence.evaluate(node=>node.isConnected&&node.open),true);
    await evidence.dispose();
    assert.deepEqual(await page.evaluate(()=>window.tuningFixture.profilePreviews),[]);
  } finally {await page.close();}
}

async function verifyOwnerProfileRetirement() {
  const page=await open(600,false,"healthy",[["local-model",1024,{observedSlotContextTokens:512,modelTrainingContextTokens:1024}]]);
  try {
    const action=name=>button(page,name);
    const comparison=page.getByRole("combobox",{name:"Test type",exact:true});
    const status=page.locator("#tuning-profile-result"),results=page.locator("#tuning-results");
    const applied="Applied the profile for the next matching app-owned launch.";
    const withdrawn="The runtime withdrew the previous session profile. Review a new comparable benchmark before applying one.";
    const revert=action("Review profile revert"),candidate=action("Review this measured profile");
    const mid=()=>page.getByRole("checkbox",{name:"4",exact:true});
    const run=async receipt=>{
      await action("Review benchmark").press("Enter");
      await page.locator("#tuning-review-title").waitFor();
      await action("Start reviewed benchmark").press("Enter");
      await page.waitForFunction(()=>window.tuningFixture.pending());
      await page.evaluate(receipt=>window.tuningFixture.finish({cancelled:false,...receipt}),receipt);
      await page.locator("#tuning-progress").waitFor({state:"hidden"});
    };
    await model(page).waitFor();
    await comparison.press("End");await mid().press("Space");
    await run({capacity:"uniform",invalidatedProfile:false});
    await candidate.press("Enter");
    await action("Apply for future launch").press("Enter");
    await status.getByText(applied,{exact:true}).waitFor();
    await revert.waitFor();

    const disclosure=results.locator("details > summary").first();
    await disclosure.press("Enter");
    const earlier=await disclosure.elementHandle();
    await run({capacity:"wrongUniform",invalidatedProfile:true});
    await page.getByRole("alert").getByText("No benchmark report could be verified for this plan.",{exact:true}).waitFor();
    assert.equal(await earlier.evaluate(el=>el.isConnected&&el.parentElement.open),true);
    await earlier.dispose();
    assert.equal(await candidate.count(),0,"Uniform but unreviewed slot cannot restore a comparison.");
    await revert.waitFor();
    assert.equal(await status.textContent(),applied);

    await run({capacity:"refusedWithoutProof",invalidatedProfile:false});
    await results.getByText(/did not verify the slot context for this request/).waitFor();
    assert.equal(await status.textContent(),applied);
    await revert.waitFor();

    await run({capacity:"partialBeforeDrift",invalidatedProfile:true,nativeRetirement:true});
    await status.getByText(withdrawn,{exact:true}).waitFor();
    await results.getByText(/1 of 3 measured samples.*Worker reported 512 context tokens per slot/).waitFor();
    assert.equal(await candidate.count(),0);
    assert.equal(await revert.count(),0);
    assert.equal(await page.locator("#tuning-results-title").evaluate(node=>node===document.activeElement),true,
      "An exact retirement updates status without stealing result focus.");
    assert.equal(await page.locator("#tuning-profile-settings").textContent(),"Unmodified backend template");
    await action("Refresh eligible models").press("Enter");
    assert.equal(await revert.count(),0);
    assert.deepEqual(await requested(page),Array(4).fill({...workloadRequest("local-model",128,64),
      search:{kind:"sweep",parameter:"cpuThreads",alternatives:[4]}}));
  } finally {await page.close();}
}

async function verifyProfileRunOwnership() {
  const page=await open(600,false);
  try {
    const action=name=>button(page,name);
    const comparison=async value=>{
      const mode=page.getByRole("combobox",{name:"Test type",exact:true});
      await mode.press("Home");
      await mode.press("End");
      await page.getByRole("checkbox",{name:String(value),exact:true}).press("Space");
      await action("Review benchmark").press("Enter");
      await page.getByRole("heading",{name:"Review isolated benchmark",exact:true}).waitFor();
    };
    const start=()=>action("Start reviewed benchmark").press("Enter");
    const finish=()=>page.evaluate(()=>window.tuningFixture.finish({cancelled:false}));
    const candidate=action("Review this measured profile");
    const refresh=action("Refresh eligible models");
    const profile=page.locator("#tuning-profile-settings");
    const metrics=page.getByRole("region",{name:"Benchmark results",exact:true});
    const unknown=metrics.getByText(/profile eligibility is unconfirmed/);
    const historical=metrics.getByText(/This is a historical report/);
    await model(page).waitFor();

    await comparison(4);await start();
    await page.waitForFunction(()=>window.tuningFixture.pending());await finish();await candidate.waitFor();
    await candidate.press("Enter");
    await action("Apply for future launch").press("Enter");
    await profile.filter({hasText:/^CPU threads: 4$/}).waitFor();
    await comparison(1);await action("Cancel review").press("Enter");await candidate.waitFor();

    await page.evaluate(()=>{window.tuningFixture.refuseNextRun=true;});
    await comparison(1);await start();
    await page.getByRole("alert").getByText(/expired before admission/).waitFor();
    await unknown.waitFor();
    assert.equal(await candidate.count(),0);
    await page.evaluate(()=>{window.tuningFixture.omitLatestProfileRun=true;});
    await refresh.press("Enter");
    await page.getByText(/Checking eligible models/).waitFor({state:"hidden"});
    assert.equal(await candidate.count(),0,"Missing evidence cannot restore a profile action.");
    await page.evaluate(()=>{window.tuningFixture.omitLatestProfileRun=false;});
    await refresh.press("Enter");await candidate.waitFor();
    assert.equal(await refresh.evaluate(node=>node===document.activeElement),true);

    await page.evaluate(()=>{window.tuningFixture.preflightNextRun=true;});
    await comparison(1);await start();
    await page.waitForFunction(()=>window.tuningFixture.pending());
    await action("Cancel benchmark").press("Enter");
    await page.evaluate(()=>window.tuningFixture.failAdmitted("The benchmark was canceled."));
    await page.getByRole("alert").getByText("The benchmark was canceled.",{exact:true}).waitFor();
    await unknown.waitFor();
    assert.equal(await candidate.count(),0);
    await refresh.press("Enter");await historical.waitFor();
    assert.equal(await candidate.count(),0);
    await profile.filter({hasText:/^CPU threads: 4$/}).waitFor();
    await action("Review profile revert").waitFor();

    await comparison(1);await start();
    await page.waitForFunction(()=>window.tuningFixture.pending());await finish();await candidate.waitFor();
    await candidate.press("Enter");
    await page.getByRole("region",{name:"Review measured profile",exact:true}).getByText("CPU threads: 1",{exact:true}).waitFor();
    assert.deepEqual(await page.evaluate(()=>window.tuningFixture.profilePreviews),
      [{kind:"useCandidate",runId:"tuning-1",caseIndex:1},{kind:"useCandidate",runId:"tuning-6",caseIndex:1}]);
    await action("Apply for future launch").press("Enter");
    await profile.filter({hasText:/^CPU threads: 1$/}).waitFor();
    await action("Review profile revert").press("Enter");
    await action("Revert for future launch").press("Enter");
    await profile.filter({hasText:/^CPU threads: 4$/}).waitFor();
  } finally {await page.close();}
}

async function verifyPersistentBenchmarkHistory() {
  for(const width of [600,1100]){
    const native="native-"+"b".repeat(64),page=await open(width,false,"healthy",[[native,1024,{observedSlotContextTokens:null,modelTrainingContextTokens:null}]]);
    try {
      const history=page.locator("#tuning-history"),rows=history.locator(".tuning-history-rows > li");
      const load=history.getByRole("button",{name:"Load benchmark history",exact:true});
      await model(page).waitFor();
      assert.equal(await page.evaluate(()=>window.tuningFixture.calls.includes("inference_tuning_history")),false);
      await history.locator(":scope > summary").press("Enter");
      await load.evaluate(node=>node.click());
      assert.equal(await page.evaluate(()=>window.tuningFixture.calls.includes("inference_tuning_history")),false);
      await load.press("Enter");
      await history.getByText(/8 reports shown/).waitFor();
      assert.equal(await rows.count(),8);
      await history.getByRole("button",{name:"Inspect benchmark receipt 1",exact:true}).press("Enter");
      const heading=history.getByRole("heading",{name:"Historical benchmark details",exact:true});
      await heading.waitFor();assert.equal(await heading.evaluate(node=>node===document.activeElement),true);
      await history.getByText(/Worker cleanup was not confirmed at recording/).waitFor();
      assert.equal(await history.locator('[data-tuning-profile-candidate],[data-tuning-action]').count(),0);
      await history.getByRole("button",{name:"Next history page",exact:true}).press("Enter");
      await history.getByText(/2 reports shown/).waitFor();
      assert.equal(await rows.count(),2);
      await history.getByRole("button",{name:"Previous history page",exact:true}).press("Enter");
      await history.getByText(/8 reports shown/).waitFor();
      const mode=page.getByRole("combobox",{name:"Test type",exact:true});
      await mode.press("Home");await mode.press("End");
      await page.getByRole("checkbox",{name:"4",exact:true}).press("Space");
      await button(page,"Review benchmark").press("Enter");
      await button(page,"Start reviewed benchmark").press("Enter");
      await page.waitForFunction(()=>window.tuningFixture.pending());
      await page.evaluate(()=>window.tuningFixture.finish({cancelled:false,historyStorage:"full"}));
      const current=page.locator("#tuning-results");
      const apply=current.getByRole("button",{name:"Review this measured profile",exact:true});
      await apply.waitFor();
      await current.getByText(/history is full. This report was not saved/i).waitFor();
      await history.getByRole("button",{name:"Inspect benchmark receipt 1",exact:true}).press("Enter");
      assert.equal(await apply.count(),1,"Prior history never replaces the live report, even with the same session run ID.");
      assert.equal(await history.getByRole("button",{name:"Review this measured profile",exact:true}).count(),0);
      assert.equal(await page.evaluate(()=>window.tuningFixture.profilePreviews.length),0);
      const liveTradeoffs=current.getByRole("region",{name:"Current benchmark measured tradeoffs",exact:true});
      const savedTradeoffs=ordinal=>history.getByRole("region",{name:"Measured tradeoffs for saved benchmark receipt "+ordinal,exact:true});
      async function checkTradeoffLandmarks(ordinal) {
        await liveTradeoffs.waitFor();await savedTradeoffs(ordinal).waitFor();
        const refs=await page.locator(".tuning-tradeoffs").evaluateAll(nodes=>nodes.map(node=>{
          const id=node.getAttribute("aria-labelledby");
          const targets=[...document.querySelectorAll("[id]")].filter(item=>item.id===id);
          return {id,targets:targets.length,owned:targets.length===1&&node.contains(targets[0]),title:targets[0]?.textContent};
        }));
        assert.equal(refs.length,2);
        assert.equal(new Set(refs.map(ref=>ref.id)).size,2);
        assert.ok(refs.every(ref=>ref.targets===1&&ref.owned));
        assert.deepEqual(refs.map(ref=>ref.title).sort(),
          ["Current benchmark measured tradeoffs","Measured tradeoffs for saved benchmark receipt "+ordinal].sort());
      }
      await checkTradeoffLandmarks(1);
      await accessible(page,"saved benchmark history");
      await history.getByRole("button",{name:"Inspect benchmark receipt 2",exact:true}).press("Enter");
      await checkTradeoffLandmarks(2);
      assert.equal(await savedTradeoffs(1).count(),0);
      assert.equal(await heading.evaluate(node=>node===document.activeElement),true);
      assert.equal(await apply.count(),1);
      await accessible(page,"second saved benchmark history");
      // Old default-profile archives stay independently inspectable but
      // cannot be paired; their comparison cannot replace live Apply.
      await history.getByRole("button",{name:"Select receipt 2 for comparison",exact:true}).press("Enter");
      await history.getByRole("button",{name:"Select receipt 3 for comparison",exact:true}).press("Enter");
      await history.getByRole("button",{name:"Compare selected receipts",exact:true}).press("Enter");
      await history.getByText(/missing\/default or unsupported recorded settings/).waitFor();
      assert.equal(await history.locator(".tuning-history-paired-case").count(),0);
      assert.equal(await apply.count(),1);assert.equal(await page.evaluate(()=>window.tuningFixture.profilePreviews.length),0);
      await page.evaluate(()=>{window.tuningFixture.benchmarkHistoryMalformed=true;});
      await history.getByRole("button",{name:"Refresh benchmark history",exact:true}).press("Enter");
      await history.getByText(/history could not be read/).waitFor();
      assert.equal(await apply.count(),1);
      await page.evaluate(()=>{window.tuningFixture.benchmarkHistoryMalformed=false;window.tuningFixture.benchmarkHistoryHold=true;});
      await history.getByRole("button",{name:"Refresh benchmark history",exact:true}).press("Enter");
      await page.waitForFunction(()=>window.tuningFixture.benchmarkHistoryWaiting());
      await page.evaluate(()=>{window.tuningFixture.reenter();window.tuningFixture.releaseBenchmarkHistory();});
      await history.locator(":scope > summary").press("Enter");
      await history.getByText("No history loaded.",{exact:true}).waitFor();
      assert.equal(await history.locator('[data-tuning-profile-candidate],[data-tuning-action]').count(),0);
      await history.getByRole("button",{name:"Load benchmark history",exact:true}).press("Enter");
      await history.getByText(/8 reports shown/).waitFor();
      assert.equal(await page.evaluate(()=>window.tuningFixture.calls.filter(command=>command==="inference_tuning_run").length),1);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth===document.documentElement.clientWidth),true);
    }finally{await page.close();}
  }
}

async function verifySavedBenchmarkComparison() {
  for(const width of [600,1440]){
    const native="native-"+"b".repeat(64),page=await open(width,false,"healthy",[[native,1024,{observedSlotContextTokens:null,modelTrainingContextTokens:null}]]);
    try{
      const history=page.locator("#tuning-history"),summary=history.locator(":scope > summary"),
        controls=history.locator("[data-history-compare-controls]"),comparison=history.locator("[data-history-compare-result]"),
        select=n=>history.getByRole("button",{name:"Select receipt "+n+" for comparison",exact:true}),
        compare=history.getByRole("button",{name:"Compare selected receipts",exact:true}),
        refresh=history.getByRole("button",{name:"Refresh benchmark history",exact:true}),
        status=history.locator("[data-history-compare-status]");
      await model(page).waitFor();
      await page.evaluate(()=>{window.tuningFixture.benchmarkHistoryCompareFixture=true;});
      await summary.press("Enter");
      await history.getByRole("button",{name:"Load benchmark history",exact:true}).press("Enter");
      await history.getByText(/8 reports shown/).waitFor();
      const before=await page.evaluate(()=>window.tuningFixture.calls.slice());
      await select(2).evaluate(node=>node.click());
      assert.equal(await select(2).getAttribute("aria-pressed"),"false");
      assert.equal(await compare.getAttribute("aria-disabled"),"true");
      await select(2).press("Enter");assert.equal(await select(2).evaluate(node=>node===document.activeElement),true);
      await select(3).press("Space");assert.equal(await select(3).evaluate(node=>node===document.activeElement),true);
      assert.equal(await select(2).getAttribute("aria-pressed"),"true");
      assert.equal(await select(3).getAttribute("aria-pressed"),"true");
      assert.equal(await select(4).getAttribute("aria-disabled"),"true");
      assert.match(await status.textContent(),/A: receipt 2 · B: receipt 3/);
      await compare.evaluate(node=>node.click());assert.equal(await comparison.isVisible(),false);
      await compare.press("Enter");
      const heading=comparison.getByRole("heading",{name:"Saved benchmark comparison",exact:true});
      await heading.waitFor();assert.equal(await heading.evaluate(node=>node===document.activeElement),true);
      await comparison.getByText("Matching recorded conditions only; separate historical observations.",{exact:true}).waitFor();
      await comparison.getByText(/Different stopped-service generations/).waitFor();
      await comparison.getByText(/starting and repeat baseline ranges do not overlap/).waitFor();
      assert.equal(await comparison.locator(".tuning-history-paired-case").count(),3);
      assert.equal(await comparison.getByText("Time to first observed token",{exact:true}).count(),6);
      assert.equal(await comparison.getByText("Not observed",{exact:true}).count(),6);
      assert.equal(await comparison.getByText("Attributed VRAM",{exact:true}).count(),6);
      assert.equal(await comparison.locator("button,[data-tuning-action],[data-tuning-profile-candidate]").count(),0);
      await comparison.locator("summary").filter({hasText:"Recorded identity for A"}).press("Enter");
      assert.equal(await comparison.locator("code").filter({hasText:/benchmark-00000001700000000009-/}).count(),1);
      await comparison.locator("summary").filter({hasText:"Recorded identity for A"}).press("Enter");
      await history.getByRole("button",{name:"Inspect benchmark receipt 2",exact:true}).press("Enter");
      await history.getByRole("heading",{name:"Historical benchmark details",exact:true}).waitFor();
      assert.equal(await comparison.isVisible(),true);
      await accessible(page,"paired saved benchmark receipts "+width);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth===document.documentElement.clientWidth),true);
      assert.deepEqual(await page.evaluate(()=>window.tuningFixture.calls),before,"Pairing and existing inspection make no IPC calls");

      await select(3).press("Enter");assert.equal(await comparison.isVisible(),false);
      await select(4).click();
      await compare.press("Enter");
      await comparison.getByText("Recorded visible hardware-scope fingerprint differs.",{exact:true}).waitFor();
      assert.equal(await comparison.locator(".tuning-history-paired-case").count(),0);

      // An errored refresh retires the pair and cannot re-enable it on the
      // retained old inspector. Only an admitted new page restores selection.
      await page.evaluate(()=>{window.tuningFixture.benchmarkHistoryMalformed=true;});
      await refresh.press("Enter");
      await history.getByText(/history could not be read/).waitFor();
      assert.equal(await comparison.isVisible(),false);
      assert.equal(await compare.getAttribute("aria-disabled"),"true");
      assert.equal(await select(2).getAttribute("aria-disabled"),"true");
      await history.getByRole("heading",{name:"Historical benchmark details",exact:true}).waitFor();
      await page.evaluate(()=>{window.tuningFixture.benchmarkHistoryMalformed=false;window.tuningFixture.benchmarkHistoryHold=true;});
      await refresh.press("Enter");
      await page.waitForFunction(()=>window.tuningFixture.benchmarkHistoryWaiting());
      const outside=page.getByRole("button",{name:"Review benchmark",exact:true});
      await outside.focus();await page.evaluate(()=>window.tuningFixture.releaseBenchmarkHistory());
      await history.getByText(/8 reports shown/).waitFor();
      assert.equal(await outside.evaluate(node=>node===document.activeElement),true);
      assert.equal(await select(2).getAttribute("aria-pressed"),"false");
      await select(2).press("Enter");await select(3).press("Enter");await compare.press("Enter");
      await heading.waitFor();
      await summary.press("Enter");assert.equal(await comparison.isVisible(),false);
      await summary.press("Enter");assert.equal(await select(2).getAttribute("aria-pressed"),"false");
      assert.equal(await compare.getAttribute("aria-disabled"),"true");

      await select(2).press("Enter");await select(3).press("Enter");await compare.press("Enter");
      await history.getByRole("button",{name:"Next history page",exact:true}).press("Enter");
      await history.getByText(/2 reports shown/).waitFor();
      assert.equal(await comparison.isVisible(),false);
      assert.equal(await compare.getAttribute("aria-disabled"),"true");
      assert.equal(await select(1).getAttribute("aria-pressed"),"false");
      await history.getByRole("button",{name:"Previous history page",exact:true}).press("Enter");
      await history.getByText(/8 reports shown/).waitFor();
      await select(2).press("Enter");await select(3).press("Enter");await compare.press("Enter");
      await page.evaluate(()=>{window.tuningFixture.benchmarkHistoryHold=true;});
      await refresh.press("Enter");await page.waitForFunction(()=>window.tuningFixture.benchmarkHistoryWaiting());
      await page.evaluate(()=>{window.tuningFixture.scope("different recorded target");window.tuningFixture.scope(undefined);
        window.tuningFixture.releaseBenchmarkHistory();});
      await history.getByText("No history loaded.",{exact:true}).waitFor();
      assert.equal(await controls.isVisible(),false);
      assert.equal(await comparison.isVisible(),false);
      assert.equal(await select(2).count(),0);
      assert.equal(await page.evaluate(()=>window.tuningFixture.calls.some(command=>
        ["inference_tuning_run","inference_tuning_preview","inference_tuning_profile_apply","inference_tuning_profile_preview"].includes(command))),false);
    }finally{await page.close();}
  }
}

async function verifyMeasuredAdvisory() {
  const pin=/RUSTY_LLAMA_ARCHIVE_SHA256: &str =\s*"([a-f0-9]{64})"/.exec(
    await readFile(new URL("../../engine/src/inference_service/mod.rs",import.meta.url),"utf8"))?.[1];
  assert.match(pin??"",/^[a-f0-9]{64}$/);
  for(const width of [600,1100]){
    const native="native-"+"c".repeat(64),fingerprint={modelReceiptSha256:"a".repeat(64),runtimeSha256:pin,
      hardwareSha256:"c".repeat(64),environmentSha256:"d".repeat(64)};
    const page=await open(width,false,"healthy",[[native,1024,{observedSlotContextTokens:null,modelTrainingContextTokens:null,fingerprint}]]);
    try{
      const result=page.locator("#tuning-results"),advice=result.locator(".tuning-advisory");
      const recommendation=result.getByRole("button",{name:"Review recommended measured profile",exact:true});
      const heading=page.getByRole("heading",{name:"Review measured profile",exact:true});
      const review=async()=>{
        const mode=page.getByRole("combobox",{name:"Test type",exact:true});
        await mode.press("Home");await mode.press("End");
        await page.getByRole("checkbox",{name:"1",exact:true}).press("Space");
        await page.getByRole("checkbox",{name:"4",exact:true}).press("Space");
        await button(page,"Review benchmark").press("Enter");
        await button(page,"Start reviewed benchmark").press("Enter");
        await page.waitForFunction(()=>window.tuningFixture.pending());
      };
      const finish=(adviceFixture,historyStorage="full")=>page.evaluate(({adviceFixture,historyStorage})=>
        window.tuningFixture.finish({cancelled:false,adviceFixture,historyStorage}),{adviceFixture,historyStorage});
      const applyCalls=()=>page.evaluate(()=>window.tuningFixture.calls.filter(name=>name==="inference_tuning_profile_apply").length);
      await model(page).waitFor();await review();await finish("winner");
      await recommendation.waitFor();
      await advice.getByText(/highest observed output rate among these tested profiles for this workload/).waitFor();
      await advice.getByText("Starting baseline range",{exact:true}).waitFor();
      await advice.getByText("Repeat baseline range",{exact:true}).waitFor();
      await recommendation.evaluate(node=>node.click());
      assert.deepEqual(await page.evaluate(()=>window.tuningFixture.profilePreviews),[]);
      assert.equal(await applyCalls(),0);
      await recommendation.press("Enter");await heading.waitFor();
      assert.deepEqual(await page.evaluate(()=>window.tuningFixture.profilePreviews),
        [{kind:"useCandidate",runId:"tuning-1",caseIndex:1}]);
      assert.equal(await applyCalls(),0);
      await button(page,"Cancel review").press("Enter");
      assert.equal(await recommendation.evaluate(node=>node===document.activeElement),true);
      await page.evaluate(()=>{window.tuningFixture.holdInventoryOnce=true;});
      await button(page,"Refresh eligible models").press("Enter");
      await page.waitForFunction(()=>window.tuningFixture.inventoryHeld());
      assert.equal(await recommendation.count(),0);
      await advice.getByText(/highest observed output rate/).waitFor();
      await page.evaluate(()=>window.tuningFixture.releaseInventory());
      await recommendation.waitFor();

      // Same final scope label does not revive a held inventory from an old
      // generation. The readable measurement remains, without advice authority.
      await page.evaluate(()=>{window.tuningFixture.holdInventoryOnce=true;});
      await button(page,"Refresh eligible models").press("Enter");
      await page.waitForFunction(()=>window.tuningFixture.inventoryHeld());
      await page.evaluate(()=>{window.tuningFixture.scope("temporary");window.tuningFixture.scope(undefined);window.tuningFixture.releaseInventory();});
      await page.getByRole("alert").getByText(/benchmark setup changed while checking eligible models/).waitFor();
      assert.equal(await recommendation.count(),0);
      await advice.getByText(/highest observed output rate/).waitFor();
      await button(page,"Refresh eligible models").press("Enter");await recommendation.waitFor();

      // A late recommendation preview cannot cross a scope change.
      await page.evaluate(()=>{window.tuningFixture.holdProfilePreviewOnce=true;});
      await recommendation.press("Enter");await page.waitForFunction(()=>window.tuningFixture.profilePreviewHeld());
      await page.evaluate(()=>{window.tuningFixture.scope("changed-scope");window.tuningFixture.releaseProfilePreview();});
      await page.getByRole("alert").getByText(/recommended measured profile is no longer verified/).waitFor();
      assert.equal(await heading.count(),0);assert.equal(await recommendation.count(),0);assert.equal(await applyCalls(),0);
      await advice.getByText(/highest observed output rate/).waitFor();
      await button(page,"Refresh eligible models").press("Enter");await recommendation.waitFor();

      // A pending owned run also belongs to its initial scope generation,
      // even if the visible scope label returns before the result arrives.
      await review();assert.equal(await recommendation.count(),0);
      await page.evaluate(()=>{window.tuningFixture.scope("temporary-run");window.tuningFixture.scope("changed-scope");});
      await finish("winner");
      await page.locator("#tuning-progress").waitFor({state:"hidden"});
      await advice.getByText(/highest observed output rate/).waitFor();
      assert.equal(await recommendation.count(),0);
      await button(page,"Refresh eligible models").press("Enter");await recommendation.waitFor();

      // Admission of another run revokes the old advice; late completion in
      // a new visit keeps the measurement readable, not the old authority.
      await review();assert.equal(await recommendation.count(),0);
      await page.evaluate(()=>window.tuningFixture.reenter());
      await finish("winner");
      await page.locator("#tuning-progress").waitFor({state:"hidden"});
      await advice.getByText(/highest observed output rate/).waitFor();
      assert.equal(await recommendation.count(),0);
      await button(page,"Refresh eligible models").press("Enter");await recommendation.waitFor();
      await recommendation.press("Enter");await heading.waitFor();
      const requests=await page.evaluate(()=>window.tuningFixture.profilePreviews);
      assert.equal(requests.at(-1).caseIndex,1);
      assert.notEqual(requests.at(-1).runId,"tuning-1");
      assert.equal(await applyCalls(),0);
      // Native may have changed its profile before the reply was lost.
      await page.evaluate(()=>{window.tuningFixture.profileApplyFault="lost";});
      await button(page,"Apply for future launch").press("Enter");
      await page.waitForFunction(()=>document.querySelector("#tuning-profile-result")?.textContent.includes("Could not confirm the profile change"));
      await page.waitForFunction(()=>document.querySelector("#tuning-profile-settings")?.textContent.includes("Session profile is unconfirmed"));
      assert.equal(await applyCalls(),1);assert.equal(await recommendation.count(),0);
      assert.equal(await result.getByRole("button",{name:"Review this measured profile",exact:true}).count(),0);
      assert.equal(await button(page,"Review profile revert").count(),0);
      await advice.getByText(/highest observed output rate/).waitFor();
      // Matching native target/fingerprint is insufficient: this impossible
      // signed CPU-thread receipt cannot resolve the uncertain Apply.
      await page.evaluate(()=>{window.tuningFixture.profileInventoryFault="negative";});
      await button(page,"Refresh eligible models").press("Enter");
      await page.locator("#tuning-status").filter({hasText:/Checking eligible models/}).waitFor({state:"hidden"});
      await page.waitForFunction(()=>document.querySelector("#tuning-profile-settings")?.textContent.includes("Session profile is unconfirmed"));
      assert.equal(await recommendation.count(),0);
      assert.equal(await result.getByRole("button",{name:"Review this measured profile",exact:true}).count(),0);
      assert.equal(await button(page,"Review profile revert").count(),0);
      await button(page,"Refresh eligible models").press("Enter");
      await page.waitForFunction(()=>document.querySelector("#tuning-profile-settings")?.textContent==="CPU threads: 1");
      assert.equal(await recommendation.count(),0);

      // A malformed Revert receipt is likewise not proof of current state.
      await button(page,"Review profile revert").press("Enter");
      await page.getByRole("heading",{name:"Review profile revert",exact:true}).waitFor();
      await page.evaluate(()=>{window.tuningFixture.profileApplyFault="malformed";});
      await button(page,"Revert for future launch").press("Enter");
      await page.waitForFunction(()=>document.querySelector("#tuning-profile-result")?.textContent.includes("Could not confirm the profile change"));
      assert.equal(await applyCalls(),2);assert.equal(await recommendation.count(),0);
      await button(page,"Refresh eligible models").press("Enter");await recommendation.waitFor();

      // A valid receipt still follows the original explicit native review
      // and confirmation, without an automatic retry of earlier mutations.
      await recommendation.press("Enter");await heading.waitFor();
      assert.equal(await applyCalls(),2);
      await button(page,"Apply for future launch").press("Enter");
      await page.waitForFunction(()=>document.querySelector("#tuning-profile-settings")?.textContent==="CPU threads: 1");
      assert.equal(await applyCalls(),3);
      assert.equal(await recommendation.count(),0);

      // A positive native claim without cleanup or with corrupt raw/summary
      // evidence must not offer the recommendation, even when storage says saved.
      await review();await finish("unclean","saved");
      await advice.getByText(/No recommendation. The owned worker's cleanup was not confirmed/).waitFor();
      assert.equal(await recommendation.count(),0);
      await review();await finish("malformed","saved");
      await advice.getByText(/No recommendation. A verified live measured recommendation was not returned/).waitFor();
      assert.equal(await recommendation.count(),0);
      const history=page.locator("#tuning-history");
      await history.locator(":scope > summary").press("Enter");
      await history.getByRole("button",{name:"Load benchmark history",exact:true}).press("Enter");
      await history.getByRole("button",{name:"Inspect benchmark receipt 1",exact:true}).press("Enter");
      assert.equal(await history.locator("[data-tuning-recommendation]").count(),0);
      assert.equal(await history.getByText("Measured recommendation",{exact:true}).count(),0);
      await accessible(page,"measured recommendation and saved history");
    }finally{await page.close();}
  }
}

async function verifyRetainedBenchmarkEvidence() {
  const page=await open(600,false);
  try {
    const action=name=>button(page,name);
    const review=async value=>{
      const mode=page.getByRole("combobox",{name:"Test type",exact:true});
      await mode.press("Home");await mode.press("End");
      await page.getByRole("checkbox",{name:String(value),exact:true}).press("Space");
      await action("Review benchmark").press("Enter");
      await page.getByRole("heading",{name:"Review isolated benchmark",exact:true}).waitFor();
      await action("Start reviewed benchmark").press("Enter");
      await page.waitForFunction(()=>window.tuningFixture.pending());
    };
    const finish=()=>page.evaluate(()=>window.tuningFixture.finish({cancelled:false}));
    const result=page.getByRole("region",{name:"Benchmark results",exact:true});
    const fingerprints=result.locator(":scope > details > summary");
    const samples=result.getByRole("article").filter({has:page.getByRole("heading",{name:"Candidate · Completed",exact:true})})
      .locator("summary").filter({hasText:"Observed prompt and output lengths"});
    const oldApply=action("Review this measured profile");
    const assertReading=()=>page.evaluate(()=> {
      const [fingerprints,samples]=window.tuningFixture.reading;
      return fingerprints.isConnected&&samples.isConnected&&fingerprints.parentElement.open&&
        samples.parentElement.open&&document.activeElement===samples;
    });
    const refreshAndRead=async()=>{
      await page.evaluate(()=>{window.tuningFixture.holdInventoryOnce=true;});
      await action("Refresh eligible models").press("Enter");
      await page.waitForFunction(()=>window.tuningFixture.inventoryHeld());
      await samples.focus();
      await page.evaluate(()=>window.tuningFixture.releaseInventory());
      await page.locator("#tuning-status").filter({hasText:/Checking eligible models/}).waitFor({state:"hidden"});
      assert.equal(await assertReading(),true);
    };
    await model(page).waitFor();
    await review(4);await finish();await oldApply.waitFor();
    await fingerprints.press("Enter");await samples.press("Enter");
    await page.evaluate(()=>{
      const report=document.querySelector("#tuning-results");
      const candidate=report.querySelector('[data-tuning-action="apply"]').closest("article");
      window.tuningFixture.reading=[report.querySelector(":scope > details > summary"),
        candidate.querySelector(".tuning-samples > summary")];
    });

    await refreshAndRead();
    await oldApply.waitFor();
    await page.evaluate(()=>{window.tuningFixture.preflightNextRun=true;});
    await review(1);await action("Cancel benchmark").press("Enter");await samples.focus();
    await page.evaluate(()=>window.tuningFixture.failAdmitted("The benchmark was canceled."));
    await result.getByText(/profile eligibility is unconfirmed/).waitFor();
    assert.equal(await assertReading(),true);
    assert.equal(await oldApply.count(),0);

    await refreshAndRead();
    await result.getByText(/This is a historical report/).waitFor();
    await page.evaluate(()=>window.tuningFixture.changeIdentity());
    await refreshAndRead();
    await result.getByText(/no longer matches this report/).waitFor();
    assert.equal(await oldApply.count(),0);
    assert.deepEqual(await page.evaluate(()=>window.tuningFixture.profilePreviews),[]);

    await review(1);await finish();
    await oldApply.waitFor();
    assert.equal(await page.evaluate(()=>window.tuningFixture.reading.every(node=>!node.isConnected)),true);
    assert.equal(await fingerprints.evaluate(node=>node.parentElement.open),false);
    await oldApply.press("Enter");
    assert.deepEqual(await page.evaluate(()=>window.tuningFixture.profilePreviews),
      [{kind:"useCandidate",runId:"tuning-3",caseIndex:1}]);
  } finally {await page.close();}
}

async function rewriteTargets(page,targets,tokens) {
  await page.evaluate(targets=>window.tuningFixture.setTargets(targets),targets);
  await button(page,"Refresh eligible models").press("Enter");
  await page.locator("#tuning-form-slot").getByText("Requested launch context",{exact:true})
    .locator("xpath=following-sibling::dd[1]").filter({hasText:tokens.toLocaleString()+" tokens"}).waitFor();
}
const reservedContext=/must leave one unused token in the benchmark context/;
async function verifyContextPresets() {
  const tooSmall=await open(600,false,"healthy",[["no-room",17]]);
  try {
    await tooSmall.getByText(/choose an explicit context size of 18 tokens or more/).waitFor();
    assert.equal(await button(tooSmall,"Review benchmark").count(),0);
    assert.deepEqual(await requested(tooSmall),[]);
  } finally {await tooSmall.close();}
  for (const [context,prompt,output] of [[18,16,1],[64,42,21],[128,84,43],[191,126,64],[192,127,64],[193,128,64]]) {
    const page=await open(600,false,"healthy",[["eligible",context]]);
    try {
      await model(page).waitFor();
      const expected=workloadRequest("eligible",prompt,output);
      assert.deepEqual(await suiteValues(page),[String(prompt),String(output),"3"]);
      assert.match(await page.locator("#tuning-quick-workload").textContent(),
        new RegExp("^"+(context>=193?"Quick":"Compact quick")+" baseline: "+prompt+" prompt tokens, "+output+" output tokens? and 3 measured repeats"));
      await reviewWorkload(page,expected);
      await page.keyboard.press("Escape");
      await page.locator("#tuning-repeats").fill("5");
      await button(page,"Reset to quick baseline").press("Enter");
      assert.deepEqual(await suiteValues(page),[String(prompt),String(output),"3"]);
      assert.equal(await button(page,"Reset to quick baseline").evaluate(node=>node===document.activeElement),true);
      assert.deepEqual(await requested(page),[expected],"Reset must never issue a preview or run.");
      await reviewWorkload(page,expected);
      assert.deepEqual(await requested(page),[expected,expected]);
      if (context===18) {
        await button(page,"Start reviewed benchmark").press("Enter");
        await page.getByText(/Measuring the requested workload/).waitFor();
        await page.evaluate(()=>window.tuningFixture.finish({cancelled:false}));
        const results=page.getByRole("region",{name:"Benchmark results",exact:true});
        const note=results.getByText("Requested workload: 16 prompt tokens and 1 output token. One-token results cannot show sustained throughput.",{exact:true});
        await note.waitFor();
        await rewriteTargets(page,[["different",193]],193);
        await note.waitFor();
        assert.deepEqual(await suiteValues(page),["128","64","3"]);
        assert.equal(await page.evaluate(()=>window.tuningFixture.calls.filter(command=>command==="inference_tuning_run").length),1);
        assert.equal(await page.evaluate(()=>window.tuningFixture.calls.includes("inference_tuning_profile_apply")),false);
      }
    } finally {await page.close();}
  }
  const page=await open(600,false,"healthy",[["tight",64],["wide",193]]);
  try {
    await model(page).waitFor();
    await model(page).press("End");
    assert.equal(await model(page).inputValue(),"wide");
    assert.deepEqual(await suiteValues(page),["128","64","3"]);
    await model(page).press("Home");
    assert.equal(await model(page).inputValue(),"tight");
    assert.deepEqual(await suiteValues(page),["42","21","3"]);
    await page.getByRole("combobox",{name:"Synthetic prompt family",exact:true}).press("End");
    await page.locator("#tuning-promptTokens").fill("65");
    await page.locator("#tuning-generateTokens").fill("2");
    await page.locator("#tuning-repeats").fill("");
    await rewriteTargets(page,[["tight",128],["wide",193]],128);
    assert.deepEqual(await suiteValues(page),["65","2",""]);
    await button(page,"Review benchmark").press("Enter");
    assert.deepEqual(await requested(page),[],"A blank edited field is still blank and cannot be reviewed.");
    await page.locator("#tuning-repeats").fill("4");
    await rewriteTargets(page,[["replacement",64],["wide",193]],64);
    assert.equal(await model(page).inputValue(),"replacement");
    assert.deepEqual(await suiteValues(page),["65","2","4"]);
    await button(page,"Review benchmark").press("Enter");
    await page.getByRole("alert").getByText(reservedContext).waitFor();
    assert.deepEqual(await requested(page),[],"An out-of-context draft is never silently shortened.");
    await model(page).press("End");
    assert.deepEqual(await suiteValues(page),["65","2","4"]);
    const expected=workloadRequest("wide",65,2,4,"table");
    await reviewWorkload(page,expected);
    assert.deepEqual(await requested(page),[expected]);
    await page.keyboard.press("Escape");
    await button(page,"Reset to quick baseline").press("Enter");
    assert.deepEqual(await suiteValues(page),["128","64","3"]);
    assert.equal(await page.getByRole("combobox",{name:"Synthetic prompt family",exact:true}).inputValue(),"prose");
  } finally {await page.close();}
}

async function verifyContextCorrection() {
  const page=await open(600,false,"healthy",[["eligible",192]]);
  try {
    await model(page).waitFor();
    const prompt=page.getByLabel("Prompt length (tokens)",{exact:true});
    const output=page.getByLabel("Generated length (tokens)",{exact:true});
    const alert=page.getByRole("alert").getByText(reservedContext);
    await prompt.fill("191");
    await button(page,"Review benchmark").press("Enter");
    await alert.waitFor();
    assert.deepEqual(await requested(page),[]);
    await output.fill("");
    await alert.waitFor({state:"hidden"});
    assert.equal(await output.evaluate(input=>input.validity.valueMissing),true);
    await button(page,"Review benchmark").press("Enter");
    assert.deepEqual(await requested(page),[]);
    await output.fill("0");
    assert.equal(await output.evaluate(input=>input.validity.rangeUnderflow),true);
    assert.equal(await alert.count(),0);
    await output.fill("2");
    await alert.waitFor();
    assert.equal(await output.evaluate(input=>input===document.activeElement),true);
    assert.equal(await output.inputValue(),"2");
    assert.deepEqual(await requested(page),[]);
    await output.fill("1");
    await alert.waitFor();
    await button(page,"Review benchmark").press("Enter");
    assert.deepEqual(await requested(page),[],"A workload that fills the requested context leaves no final slot.");
    assert.equal(await output.inputValue(),"1");
    await prompt.fill("190");
    await alert.waitFor({state:"hidden"});
    const expected=workloadRequest("eligible",190,1);
    await reviewWorkload(page,expected);
    assert.deepEqual(await requested(page),[expected]);
  } finally {await page.close();}
}

async function rejectShiftedReviewContext() {
  const page=await open(600,false,"healthy",[["eligible",193,{observedSlotContextTokens:193,modelTrainingContextTokens:384}]]);
  try {
    await model(page).waitFor();
    const preview=button(page,"Review benchmark");
    const expected=workloadRequest("eligible",128,64);
    for(const [index,facts] of [{maxContextTokens:192},{observedSlotContextTokens:null},{modelTrainingContextTokens:512}].entries()){
      await page.evaluate(facts=>{window.tuningFixture.nextReviewFacts=facts;},facts);
      await preview.press("Enter");
      await page.getByRole("alert").filter({hasText:/benchmark context changed before review/}).waitFor();
      assert.equal(await preview.evaluate(node=>node===document.activeElement),true);
      assert.equal(await button(page,"Start reviewed benchmark").count(),0);
      assert.deepEqual(await requested(page),Array(index+1).fill(expected));
      assert.equal(await page.evaluate(()=>window.tuningFixture.calls.includes("inference_tuning_run")),false);
    }
  } finally {await page.close();}
}

async function rejectMalformedOrTooSmallSetup(){
  const page=await open(600,false,"healthy",[["eligible",193]]);
  try{
    await model(page).waitFor();
    await page.locator("#tuning-promptTokens").fill("129");
    const refresh=button(page,"Refresh eligible models"),review=button(page,"Review benchmark");
    await page.evaluate(()=>window.tuningFixture.setTargets([["eligible",193,{observedSlotContextTokens:17,modelTrainingContextTokens:128}]]));
    await refresh.press("Enter");
    await page.getByText("No eligible workload",{exact:false}).waitFor();
    assert.equal(await review.isDisabled(),true);
    assert.equal(await button(page,"Reset to quick baseline").isDisabled(),true);
    assert.deepEqual(await suiteValues(page),["129","64","3"]);

    for(const facts of [{observedSlotContextTokens:"17"},{observedSlotContextTokens:129,modelTrainingContextTokens:128},
      {modelTrainingContextTokens:4294967296}]){
      await page.evaluate(facts=>window.tuningFixture.setTargets([["eligible",193,facts]]),facts);
      await refresh.press("Enter");
      await page.getByRole("alert").filter({hasText:"did not return verified benchmark targets"}).waitFor();
      assert.equal(await review.count(),0);
    }
    await page.evaluate(()=>window.tuningFixture.setTargets([["eligible",256]]));
    await refresh.press("Enter");await review.waitFor();
    assert.deepEqual(await suiteValues(page),["129","64","3"]);
    assert.deepEqual(await requested(page),[]);
  } finally {await page.close();}
}

let empty;
try {
  await verifyContextPresets();
  await verifyContextCorrection();
  await rejectShiftedReviewContext();
  await rejectMalformedOrTooSmallSetup();
  empty=await open(360,true);
  await empty.getByText("No verified runtime and model can start an isolated benchmark yet.",{exact:true}).waitFor();
  assert.deepEqual(await empty.evaluate(()=>window.tuningFixture.calls),["inference_tuning_inventory"]);
  assert.equal(await empty.getByRole("button",{name:"Review benchmark"}).count(),0);
  await accessible(empty,"empty native-authority fixture");
  await empty.close();empty=null;
  for(const width of [360,1350]) {
    const page=await open(width,false);
    const errors=[];
    page.on("pageerror",error=>errors.push(error.message));
    const action=name=>page.getByRole("button",{name,exact:true});
    const plan=page.locator("#tuning-review");
    try {
      await page.getByRole("heading",{name:"Benchmark & Tune",exact:true}).waitFor();
      await page.getByLabel("Verified model").waitFor();
      await accessible(page,"workload "+width);
      await page.getByLabel("Prompt length (tokens)").fill("1024");
      await action("Review benchmark").click();
      await page.getByRole("alert").getByText(reservedContext).waitFor();
      await action("Reset to quick baseline").click();
      await page.getByLabel("Test type").press("End");
      await page.getByRole("checkbox",{name:"4",exact:true}).check();
      await action("Review benchmark").click();
      await plan.getByText("Candidate: CPU threads: 4",{exact:true}).waitFor();
      await accessible(page,"review "+width);
      assert.equal(await page.locator("#tuning-review-title").evaluate(node=>node===document.activeElement),true);
      assert.equal(await page.evaluate(()=>window.tuningFixture.calls.includes("inference_tuning_run")),false);
      await page.keyboard.press("Escape");
      assert.equal(await action("Review benchmark").evaluate(node=>node===document.activeElement),true);
      await action("Review benchmark").click();
      await action("Start reviewed benchmark").click();
      await page.getByText("Measuring the requested workload. Case 1 of 3.",{exact:true}).waitFor();
      await page.evaluate(()=>window.tuningFixture.finish({cancelled:false}));
      await page.getByRole("heading",{name:"Candidate · Completed",exact:true}).waitFor();
      const proofs=page.locator("#tuning-results");
      await accessible(page,"completed results "+width);
      const details=proofs.locator(".tuning-case");
      assert.equal(await details.getByText("Not available",{exact:true}).count(),12);
      assert.equal(await details.getByText("Not measured",{exact:true}).count(),4);
      const summary=proofs.getByRole("list",{name:"Benchmark case comparison"});
      assert.equal(await summary.getByRole("listitem").count(),3);
      await summary.getByText("Observed speed ranges overlap; no speed difference is established.",{exact:true}).waitFor();
      assert.equal(await proofs.getByText(/Median end-to-end output \+/).count(),0);
      await proofs.getByText("Worker peak RSS -5 MiB",{exact:true}).waitFor();
      await proofs.getByText(/85 MiB.*Worker RSS/).first().waitFor();
      await proofs.getByText("Exact model, runtime, hardware and environment fingerprints",{exact:true}).click();
      await proofs.locator("dt").getByText("Model receipt SHA-256",{exact:true}).waitFor();
      assert.equal(await proofs.locator("dd code").getByText("a".repeat(64),{exact:true}).count(),1);
      await proofs.getByText(/not a weight-file hash/).waitFor();
      await action("Review this measured profile").click();
      await plan.getByText("CPU threads: 4",{exact:true}).waitFor();
      assert.equal(await page.evaluate(()=>window.tuningFixture.calls.includes("inference_tuning_profile_apply")),false);
      await action("Apply for future launch").click();
      await action("Review profile revert").waitFor();
      await action("Review profile revert").click();
      await action("Revert for future launch").click();
      await action("Review profile revert").waitFor({state:"detached"});
      await action("Review benchmark").click();
      await action("Start reviewed benchmark").click();
      await page.evaluate(()=>window.tuningFixture.finish({cancelled:false,shortened:true}));
      await summary.getByText("Incomplete or mismatched samples; do not compare this case.",{exact:true}).waitFor();
      assert.equal(await action("Review this measured profile").count(),0,"Shortened samples remain inspectable but cannot become a profile.");
      await page.evaluate(()=>window.tuningFixture.changeIdentity());
      await action("Refresh eligible models").click();
      await proofs.getByText(/no longer matches this report/).waitFor();
      assert.equal(await action("Review this measured profile").count(),0);
      await action("Review benchmark").click();
      await action("Start reviewed benchmark").click();
      await action("Cancel benchmark").click();
      await page.getByText(/Waiting for local work to stop/).waitFor();
      assert.equal(await action("Review benchmark").isDisabled(),true);
      await page.evaluate(()=>window.tuningFixture.finish({cancelled:true}));
      await page.getByRole("heading",{name:"Canceled benchmark",exact:true}).waitFor();
      const canceled=page.getByRole("list",{name:"Benchmark case comparison"});
      assert.ok(await canceled.getByText(/Incomplete or mismatched samples/).count()>0);
      assert.equal(await action("Review this measured profile").count(),0);
      assert.equal(await action("Review benchmark").isDisabled(),false);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth===document.documentElement.clientWidth),true);
      assert.deepEqual(errors,[]);
    } finally {await page.close();}
  }
  for(const resourceState of ["pressure","unknown"]){
    const page=await open(600,false,resourceState);
    const review=page.locator("#tuning-review");
    const run=page.getByRole("button",{name:"Start reviewed benchmark",exact:true});
    const choose=page.getByRole("button",{name:"Review benchmark",exact:true});
    const check=review.getByRole("checkbox",{name:"I understand this benchmark may use significant memory or fail."});
    try{
      await choose.click();
      await review.getByText("Local model files",{exact:true}).waitFor();
      await review.getByText("Linux available RAM",{exact:true}).waitFor();
      await review.getByText("App group RAM headroom",{exact:true}).waitFor();
      await review.getByText(resourceState==="pressure"?
        /model files are larger than at least one current RAM reading/:/At least one memory reading is unavailable/).waitFor();
      await accessible(page,resourceState+" memory review");
      assert.equal(await run.isDisabled(),true);
      assert.equal(await check.isChecked(),false);
      await check.evaluate(node=>{
        node.checked=true;node.dispatchEvent(new InputEvent("input",{bubbles:true}));node.checked=false;
      });
      assert.equal(await run.isDisabled(),true);
      assert.equal(await page.evaluate(()=>window.tuningFixture.calls.includes("inference_tuning_run")),false);
      await check.focus();
      await page.keyboard.press("Space");
      assert.equal(await run.isEnabled(),true);
      await review.getByRole("button",{name:"Cancel review",exact:true}).click();
      await choose.click();
      await check.waitFor();
      assert.equal(await run.isDisabled(),true);
      assert.equal(await check.isChecked(),false);
      await check.check();
      await run.click();
      await page.getByText(/Measuring the requested workload/).waitFor();
      await page.evaluate(()=>window.tuningFixture.finish({cancelled:false}));
      await page.getByRole("heading",{name:"Benchmark results",exact:true}).waitFor();
      assert.equal(await page.evaluate(()=>window.tuningFixture.calls.filter(v=>v==="inference_tuning_run").length),1);
    }finally{await page.close();}
  }
  await verifyEffectiveCapacityReports();
  await verifyOwnerProfileRetirement();
  await verifyProfileRunOwnership();
  await verifyRetainedBenchmarkEvidence();
  await verifyPersistentBenchmarkHistory();
  await verifySavedBenchmarkComparison();
  await verifyMeasuredAdvisory();
  await verifyIndependentEvaluation();
  await verifyEvaluationRouteAdmission();
  await verifyLocalEvaluation();
  await verifyFixedAgenticRoster();
  await verifyVariantAttribution();
  await verifyEvaluationHistoryFreshness();
  console.log("Benchmark & Tune owned-worker UI fixture passed: no eligible target, bounds, explicit preview, focus and Escape, optional evidence, apply/revert, stale identity, cancellation and compact/wide layout.");
} finally {
  await empty?.close();
  await browser.close();
}
