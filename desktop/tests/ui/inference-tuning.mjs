import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {createRequire} from "node:module";

const {chromium,webkit}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright");
const modules=["inference-tuning.mjs","inference-tuning.css","text.mjs"];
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
' const view=createInferenceTuning({invoke(...args){return window.tuningFixture.invoke(...args)},channel:()=>({}),view:document.getElementById("view")});view.mount();'
});
const origin="http://rusty-tuning.test";
const browser=process.env.TUNING_TEST_ENGINE==="wpe"?await webkit.launch():
  await chromium.launch({executablePath:process.env.CHROMIUM_BIN||undefined,args:["--disable-dev-shm-usage"]});

async function open(width,empty,resourceState="healthy") {
  const page=await browser.newPage({viewport:{width,height:640},reducedMotion:"reduce"});
  page.setDefaultTimeout(5000);
  await page.route("**/*",async route=>{
    const url=new URL(route.request().url()),asset=url.origin===origin&&assets.get(url.pathname);
    if(!asset){await route.abort("blockedbyclient");return;}
    await route.fulfill({status:200,contentType:asset.type,
      headers:{"content-security-policy":"default-src 'self'; object-src 'none'; base-uri 'none'"},body:asset.data});
  });
  await page.addInitScript(({empty,resourceState})=>{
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
    let seq=0,latest=null,profile=null,active=null;
    const fixture=window.tuningFixture={
      empty,calls:[], pending:()=>active!==null,
      changeIdentity(){target.fingerprint={...target.fingerprint,environmentSha256:"e".repeat(64)};},
      finish({cancelled,shortened=false}){
        if(!active)throw new Error("No isolated test run");
        const finished=active;active=null;
        const samples=Array.from({length:finished.plan.workload.repeats},()=>({promptTokens:finished.plan.workload.promptTokens,generatedTokens:finished.plan.workload.generateTokens}));
        finished.end({...finished.plan,cancelled,cases:finished.plan.cases.map((entry,index)=>({
          ...entry,status:cancelled?"cancelled":"completed",reason:cancelled?"cancelled":null,
          workerPeakRssBytes:cancelled||index===2?null:(index===0?85:80)*1048576,
          samples:cancelled?[]:shortened&&index===1?samples.map((sample,i)=>i===0
            ?{...sample,generatedTokens:sample.generatedTokens-1}:sample):samples,comparable:!cancelled,
          summary:cancelled?{}:{firstTokenMs:{count:samples.length,median:4,min:3,max:5},
            requestTokensPerSecond:{count:samples.length,median:100+index*10,min:90,max:120}}
        }))});
      },
      invoke(command,args){
        fixture.calls.push(command);
        const copy=raw=>JSON.parse(JSON.stringify(raw));
        switch(command){
          case "inference_tuning_inventory": return fixture.empty?{targets:[],unavailable:"noVerifiedTarget",profiles:[]}:
            {targets:[copy(target)],profiles:profile?[profile]:[],unavailable:null};
          case "inference_tuning_preview": {
            const {request}=args;
            if(request.targetId!==target.id)throw new Error("Bad fixture scope");
            const cases=[{kind:"baseline",profile:fixed()}];
            if(request.search.kind==="sweep"){
              for(const threads of request.search.alternatives)cases.push({kind:"candidate",profile:fixed(threads)});
              cases.push({kind:"baselineRepeat",profile:fixed()});
            }
            return latest={id:"tuning-"+(++seq),target:copy(target),cases,workload:request.workload,memory};
          }
          case "inference_tuning_run":{
            if(!args.confirmed||args.planId!==latest?.id||args.memoryAcknowledged!==latest.memory.requiresAcknowledgement)
              throw new Error("Missing exact fixture approval or required acknowledgement");
            args.progress.onmessage({runId:args.planId,stage:"measuring",recordedSamples:1,samplesPerCase:latest.workload.repeats,
              caseIndex:0,caseCount:latest.cases.length});
            return new Promise(resolve=>{active={plan:latest,end:resolve};});
          }
          case "inference_tuning_cancel":{
            if(args.runId!==active?.plan?.id)throw new Error("Wrong active case");
            return true;
          }
          case "inference_tuning_profile_preview":{
            if(!(args.request.kind==="useCandidate"||args.request.kind==="revert"))throw new Error("Invalid profile request");
            if(args.request.kind==="useCandidate" && args.request.caseIndex!==1)throw new Error("Incorrect measured candidate");
            return latest={id:"tuning-"+(++seq),target:copy(target),before:profile?.active??null,
              after:args.request.kind==="revert"?null:fixed(4)};
          }
          case "inference_tuning_profile_apply":{
            if(!args.confirmed||args.planId!==latest?.id)throw new Error("Missing exact profile approval");
            const next={targetId:target.id,fingerprint:latest.target.fingerprint,active:latest.after,canRevert:!!latest.after};
            profile=latest.after?next:null;return next;
          }
          default: throw new Error("Unexpected IPC "+command);
        }
      }
    };
  },{empty,resourceState});
  await page.goto(origin);
  return page;
}

let empty;
try {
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
      await page.getByRole("alert").getByText(/exceed the verified model context/).waitFor();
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
      assert.equal(await action("Review this measured profile").count(),0,"Shortened samples cannot promote even with a stale comparable bit.");
      await page.evaluate(()=>window.tuningFixture.changeIdentity());
      await action("Refresh eligible models").click();
      await proofs.getByText(/no longer matches this report/).waitFor();
      assert.equal(await action("Review this measured profile").count(),0);
      await action("Review benchmark").click();
      await action("Start reviewed benchmark").click();
      await action("Cancel benchmark").click();
      await page.getByText(/Waiting for the worker to stop/).waitFor();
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
  console.log("Benchmark & Tune owned-worker UI fixture passed: no eligible target, bounds, explicit preview, focus and Escape, optional evidence, apply/revert, stale identity, cancellation and compact/wide layout.");
} finally {
  await empty?.close();
  await browser.close();
}
