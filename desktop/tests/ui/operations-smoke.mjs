// Disposable loopback fixture. No CLI, terminal, package or external service is called.
import assert from "node:assert/strict";
import {readFile,mkdir} from "node:fs/promises";
import {createServer} from "node:http";
import {createRequire} from "node:module";
import {fixtureBrowserOptions} from "./chromium-sandbox.mjs";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const {chromium}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright");
const ui=fileURLToPath(new URL("../../ui/",import.meta.url));
const fixture=`<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Operations fixture</title><link rel="stylesheet" href="/app.css"><link rel="stylesheet" href="/operations.css"><link rel="stylesheet" href="/preferences.css"><script type="module" src="/fixture.mjs"></script>
</head><body><main class="view"><header class="page-head"><h1>System checks</h1><p>Host operations fixture.</p></header>
<div id="operations"></div></main><div class="announcer" id="announcer" role="status"></div></body></html>`;
const fixtureScript=`
import {createOperations} from "/operations-view.mjs";
let pending,pendingCancel,evidence=1;
window.advanceEvidence=()=>{evidence++;view.clearHostEvidence();view.update(ctx);};
const ctx={scope:"linux",targetLabel:"this Linux machine",ready:true,terminal:true,blocked:false,catalog:[
  {id:"pytorch"},{id:"rocm"},{id:"flash-attn-ck",exclusiveGroup:"Flash Attention"},{id:"flash-attn-triton",exclusiveGroup:"Flash Attention"}, {id:"bad-name\\n"}]};
window.calls=[];
window.receipt=(detail)=>window.channel.onmessage({detail});
window.complete=(value,error=false)=>{ const request=pending; pending=null; if (!request) throw Error("No pending fixture operation");
  if (error) request.reject(value); else request.resolve(value); };
window.fixtureDefault=undefined;
window.completeCancel=()=>{pendingCancel(true);pendingCancel=null;};
const view=createOperations({
  invoke(command,args) {
    window.calls.push([command,command==="open_host_terminal"?{request:args.request,confirmed:args.confirmed,target:args.target}:args??null]);
    if (command==="cancel_check") return window.deferCancellation ? new Promise(resolve=>{pendingCancel=resolve;}) : Promise.resolve(true);
    if (command==="open_host_terminal") {
      window.channel=args.receipt;
      if (window.fixtureEarlyReceipt) window.receipt(window.fixtureEarlyReceipt);
    }
    if (pending) throw Error("Concurrent fixture call not expected");
    return new Promise((resolve,reject)=>{pending={resolve,reject}});
  },
  announce(text) { document.getElementById("announcer").textContent=text; },
  createReceipt:()=>({}),
  beginObservation:()=>evidence,
  onObservation:ticket=>ticket===evidence?"observed":"stale",
  receiptCurrent:target=>window.fixtureRejectReceipt!==true,
  defaultsFor:scope=>scope==="wsl2"?{verifyMode:"build",benchmarkName:"memory-bandwidth",installTarget:{kind:"named",name:"qa-lab"}}:window.fixtureDefault
});
window.shellBusy=()=>view.blocksHostActions();
window.patchContext=patch=>view.update(Object.assign(ctx,patch));
window.leave=()=>view.unmount();
window.enter=()=>view.mount(document.getElementById("operations"));
window.patchContext({});
window.enter();`;
const assets=new Map(await Promise.all(["app.css","operations.css","preferences.css","operations-view.mjs","advanced-install.mjs","reports.mjs","text.mjs","host-plan.mjs"].map(async name=>
  ["/"+name,{type:name.endsWith(".css")?"text/css":"text/javascript",content:await readFile(join(ui,name))}])));
assets.set("/",{type:"text/html",content:fixture});
assets.set("/fixture.mjs",{type:"text/javascript",content:fixtureScript});
const server=createServer((req,res)=>{
  const asset=assets.get(req.url);
  if (!asset) { res.writeHead(404).end(); return; }
  res.writeHead(200,{"Content-Type":asset.type,"Content-Security-Policy":"default-src 'self'; object-src 'none'; base-uri 'none'"}).end(asset.content);
});
await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
const url="http://127.0.0.1:"+server.address().port;
const browser=await chromium.launch(fixtureBrowserOptions());
const button=(page,name)=>page.getByRole("button",{name,exact:true});
const text=(page,value)=>page.getByText(value,{exact:true});
// The settled result must expose its exact status as a paragraph in the
// named result region, not only as visually present generic inline text.
const outcome=(page,title,value)=>page.getByRole("region",{name:title,exact:true})
  .getByRole("paragraph").filter({hasText:value}).and(page.getByText(value,{exact:true}));
const waitCall=(page,command,count)=>page.waitForFunction(([command,count])=>window.calls.filter(([name])=>name===command).length===count,[command,count]);
const complete=(page,value,error=false)=>page.evaluate(([value,error])=>window.complete(value,error),[value,error]);
const blocked=page=>page.evaluate(()=>window.shellBusy());
const request={kind:"verify",mode:"enhanced"};
const report=(mode,label)=>({
  ok:false,exitCode:1,diagnostics:"<bad>literal</bad>",
  output:JSON.stringify({mode,items:[{component_id:"fixture-tool",label,installed:false}],passed:0,failed:1,total:1,all_passed:false})
});
const plan=(disposition,target=disposition==="terminal"?{kind:"linux"}:null)=>({disposition,target,commands:["rusty-stack <literal>"],effects:["Effect <b>literal</b>."],cautions:["Review before running."]});
const installPlan=(disposition,name,target)=>({...plan(disposition,target),
  commands:["rusty-stack install --env "+name+(disposition==="terminal"?" --reviewed-target":"")]});
const output=process.env.QA_OUTPUT;
async function openPage(width,forcedColors="none") {
  const page=await browser.newPage({viewport:{width,height:850},forcedColors,reducedMotion:"reduce"});
  page.setDefaultTimeout(6000);
  if (process.env.AXE_CORE) await page.addInitScript({path:process.env.AXE_CORE});
  await page.goto(url);
  await page.locator("#host-op-mode").waitFor();
  return page;
}
try {
  if (output) await mkdir(output,{recursive:true});
  const page=await openPage(1440);
  const browserErrors=[];
  page.on("pageerror",error=>browserErrors.push(error.message));
  assert.deepEqual(await page.evaluate(()=>window.calls),[],"passive screen must not invoke native commands");
  const verification=button(page,"Run verification");
  await page.getByLabel("Check depth").selectOption("enhanced");
  await verification.click();
  await waitCall(page,"run_host_check",1);
  assert.deepEqual(await page.evaluate(()=>window.calls[0]),["run_host_check",{request}]);
  assert.equal(await blocked(page),true);
  await page.evaluate(()=>{ window.leave(); window.enter(); });
  await button(page,"Cancel check").waitFor();
  await text(page,"rusty-stack verify --enhanced --json").first().waitFor();
  await complete(page,report("enhanced","PyTorch <sample>"));
  await text(page,"PyTorch <sample>").waitFor();
  await outcome(page,"Enhanced runtime checks","Components not detected").waitFor();
  assert.equal(await blocked(page),false);
  assert.equal(await page.locator("pre").count(),0);
  await text(page,"CLI diagnostics").click();
  const raw=text(page,"<bad>literal</bad>");
  await raw.waitFor();
  assert.equal(await raw.evaluate(node=>getComputedStyle(node).whiteSpace),"pre-wrap");
  await page.evaluate(()=>{document.documentElement.dataset.preferenceReportWrap="scroll";});
  assert.equal(await raw.evaluate(node=>getComputedStyle(node).whiteSpace),"pre","Preferences must change the new report streams.");
  await page.evaluate(()=>{document.documentElement.dataset.preferenceReportWrap="wrapped";});
  assert.equal(await page.locator("bad").count(),0);
  await button(page,"Run this check again").click();
  await waitCall(page,"run_host_check",2);
  await complete(page,report("build","Mismatched mode"));
  await outcome(page,"Enhanced runtime checks","Check failed").waitFor();
  assert.equal(await text(page,"Mismatched mode").count(),0,"Do not parse a report for a different session request.");
  await page.getByLabel("Benchmark",{exact:true}).selectOption("tensor-core");
  await button(page,"Run benchmark").click();
  await waitCall(page,"run_host_check",3);
  await complete(page,{ok:false,exitCode:1,output:JSON.stringify({name:"tensor-core",success:false,execution_time_ms:12,errors:["Fixture host missing prerequisite."]})});
  await outcome(page,"Tensor operation throughput","Benchmark did not complete").waitFor();
  await text(page,"Fixture host missing prerequisite.").waitFor();

  await page.getByLabel("Scan scope").selectOption("selected");
  const scan=button(page,"Scan for updates");
  const update=button(page,"Review selected updates");
  assert.equal(await scan.isDisabled(),true);
  await page.getByLabel("rocm",{exact:true}).check();
  await page.getByLabel("pytorch",{exact:true}).check();
  await page.getByLabel("flash-attn-ck").check();
  await page.getByLabel("flash-attn-triton").check();
  await text(page,"These components are alternatives in Flash Attention. Choose only one.").waitFor();
  assert.equal(await update.isDisabled(),true);
  assert.equal(await scan.isDisabled(),true);
  await page.getByLabel("flash-attn-ck").uncheck();
  await page.getByLabel("flash-attn-triton").uncheck();
  await scan.click();
  await waitCall(page,"run_host_check",4);
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)),["run_host_check",{request:{kind:"scanUpdates",components:["pytorch","rocm"]}}]);
  await page.evaluate(()=>{window.deferCancellation=true;});
  await button(page,"Cancel check").click();
  await button(page,"Stopping…").waitFor();
  assert.equal(await blocked(page),true,"Cancellation request is not completion.");
  await complete(page,{kind:"canceled",message:"Fixture job was stopped."},true);
  await text(page,"Cancelled").waitFor();
  assert.equal(await blocked(page),true,"A delayed unscoped cancellation cannot leak into a newer check.");
  assert.equal(await button(page,"Run this check again").isDisabled(),true);
  await page.evaluate(()=>window.completeCancel());
  assert.equal(await blocked(page),false);
  await page.getByLabel("Scan scope").selectOption("all");
  await scan.click();
  await waitCall(page,"run_host_check",5);
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)),["run_host_check",{request:{kind:"scanUpdates"}}]);
  await complete(page,{ok:true,exitCode:0,output:"<not structured>"});
  await text(page,"Command finished").waitFor();

  await page.getByLabel("Include experimental entries in the scan only").check();
  await scan.click();
  await waitCall(page,"run_host_check",6);
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)),["run_host_check",{request:{kind:"scanUpdates",includeExperimental:true}}]);
  await complete(page,{ok:true,exitCode:0,output:"Fixture experimental scan."});
  await text(page,"Command finished").waitFor();
  await button(page,"Check CLI release").click();
  await waitCall(page,"run_host_check",7);
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)),["run_host_check",{request:{kind:"upgradeCheck"}}]);
  await complete(page,{ok:true,exitCode:0,output:"Current version is up to date."});
  await text(page,"Command finished").waitFor();

  const environment=page.getByLabel("Installer environment");
  await environment.selectOption("named");
  const install=button(page,"Review install plan");
  const environmentName=page.getByLabel("Environment name");
  await environmentName.fill("Global");
  assert.equal(await install.isDisabled(),true);
  await environmentName.fill("--unsafe");
  assert.equal(await install.isDisabled(),true);
  await environmentName.fill("vision-lab");
  await install.click();
  await waitCall(page,"preview_host_action",1);
  const dialog=page.getByRole("dialog");
  await dialog.waitFor();
  assert.equal(await button(page,"Cancel").evaluate(node=>document.activeElement===node),true);
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)),["preview_host_action",{request:{kind:"install",target:{kind:"named",name:"vision-lab"}}}]);
  assert.equal(await blocked(page),true);
  await page.keyboard.press("Escape");
  await dialog.waitFor({state:"hidden"});
  assert.equal(await install.evaluate(node=>document.activeElement===node),true);
  assert.equal(await blocked(page),false);
  await complete(page,installPlan("terminal","vision-lab"));
  assert.equal(await page.evaluate(()=>window.calls.filter(([command])=>command==="open_host_terminal").length),0);
  await install.click();
  await waitCall(page,"preview_host_action",2);
  await complete(page,installPlan("terminal","vision-lab"));
  await text(page,"rusty-stack install --env vision-lab --reviewed-target").waitFor();
  assert.equal(await page.locator("b").count(),0);
  if (output) await page.screenshot({path:join(output,"operations-install-dialog.png"),animations:"disabled"});
  await page.evaluate(()=>{ window.fixtureEarlyReceipt="Synthetic launcher failure after start."; });
  await button(page,"Open terminal").click();
  await waitCall(page,"open_host_terminal",1);
  assert.equal(await blocked(page),true);
  await complete(page,null);
  await dialog.waitFor({state:"hidden"});
  await text(page,"Synthetic launcher failure after start.").waitFor();
  assert.deepEqual(await page.evaluate(()=>window.calls.at(-1)),["open_host_terminal",{request:{kind:"install",target:{kind:"named",name:"vision-lab"}},confirmed:true,target:{kind:"linux"}}]);
  assert.equal(await blocked(page),false);

  await update.click();
  await waitCall(page,"preview_host_action",3);
  await complete(page,plan("terminal"));
  await button(page,"Open terminal").click();
  await waitCall(page,"open_host_terminal",2);
  await complete(page,"Host command denied.",true);
  await text(page,"Host command denied.").waitFor();
  assert.equal(await blocked(page),true,"A failed handoff retains the review to show the reason.");
  assert.equal(await button(page,"Open terminal").count(),0,"Retry requires a fresh review.");
  await button(page,"Cancel").click();
  assert.equal(await blocked(page),false);
  await page.getByText("Removal and reinstall impact").click();
  await button(page,"Review removal impact").click();
  await waitCall(page,"preview_host_action",4);
  await complete(page,plan("terminal"));
  await text(page,"The host returned an unexpected plan. Nothing was run.").waitFor();
  assert.equal(await button(page,"Open terminal").isVisible(),false);
  await button(page,"Cancel").click();
  await button(page,"Review reinstall impact").click();
  await waitCall(page,"preview_host_action",5);
  await complete(page,plan("manualOnly"));
  await text(page,"Manual only in this Linux machine. Rusty Stack Desktop will not run these commands.").waitFor();
  assert.equal(await button(page,"Open terminal").isVisible(),false);
  await button(page,"Close").click();

  await page.evaluate(()=>{ window.leave(); window.fixtureDefault={verifyMode:"core",benchmarkName:"gemm"}; window.enter(); });
  assert.equal(await page.getByLabel("Check depth").inputValue(),"enhanced","A changed benchmark preference does not overwrite the session verification choice.");
  assert.equal(await page.getByLabel("Benchmark",{exact:true}).inputValue(),"gemm");
  await page.evaluate(()=>window.patchContext({ready:false,terminal:false,scope:"wsl2",targetLabel:"the default WSL 2 distribution"}));
  assert.equal(await verification.isDisabled(),true);
  assert.equal(await page.getByLabel("Check depth").inputValue(),"build");
  assert.equal(await page.getByLabel("Benchmark",{exact:true}).inputValue(),"memory-bandwidth");
  assert.equal(await environmentName.inputValue(),"qa-lab");
  await install.click();
  await waitCall(page,"preview_host_action",6);
  await complete(page,installPlan("manualOnly","qa-lab"));
  await dialog.getByRole("heading",{name:"Manual install with this CLI",exact:true}).waitFor();
  const commandList=dialog.getByRole("list",{name:"Exact command",exact:true});
  assert.equal(await commandList.locator("code").count(),1);
  assert.equal(await commandList.locator("code").textContent(),"rusty-stack install --env qa-lab");
  assert.equal(await dialog.getByRole("alert").count(),0);
  assert.equal(await button(page,"Open terminal").isVisible(),false);
  await button(page,"Close").click();
  await page.evaluate(()=>window.patchContext({ready:true,terminal:true}));
  await install.click();
  await waitCall(page,"preview_host_action",7);
  await complete(page,installPlan("terminal","qa-lab",{kind:"wsl2",distribution:"Ubuntu QA"}));
  await text(page,"Review this plan for WSL 2 distribution Ubuntu QA. Opening a terminal does not verify the outcome.").waitFor();
  await button(page,"Open terminal").click();
  await waitCall(page,"open_host_terminal",3);
  assert.deepEqual((await page.evaluate(()=>window.calls.at(-1)))[1].target,{kind:"wsl2",distribution:"Ubuntu QA"});
  await complete(page,"The execution target changed. Close this review and prepare a new plan before opening a terminal.",true);
  await text(page,"The execution target changed. Close this review and prepare a new plan before opening a terminal.").waitFor();
  await button(page,"Cancel").click();
  const picked=page.getByLabel("rocm",{exact:true});
  if (!await picked.isVisible()) await page.locator("#host-op-component-picker summary").click();
  await picked.check();
  await update.click();
  await waitCall(page,"preview_host_action",8);
  await complete(page,plan("manualOnly"));
  await dialog.getByRole("alert").getByText("The host returned an unexpected plan. Nothing was run.").waitFor();
  assert.equal(await dialog.getByRole("heading",{name:"Manual install with this CLI"}).count(),0);
  assert.equal(await dialog.getByRole("button",{name:"Open terminal"}).count(),0);
  await page.keyboard.press("Escape");
  await page.evaluate(()=>window.patchContext({scope:"windows-native",targetLabel:"this Windows PC"}));
  assert.equal(await verification.isDisabled(),true);
  assert.deepEqual(browserErrors,[]);
  await page.close();

  for (const width of [300,600,1440]) {
    const responsive=await openPage(width,width===300?"active":"none");
    if (output) await responsive.screenshot({path:join(output,"operations-"+width+".png"),fullPage:true,animations:"disabled"});
    const fits=await responsive.evaluate(()=>document.documentElement.scrollWidth <= innerWidth);
    assert.equal(fits,true,"Host controls must reflow at "+width+" CSS px");
    // Actual production parser/render path, fixed synthetic CLI wire.
    // Each click is deliberate; no change to benchmark dispatch or result gate.
    const sample=(name,metrics,{success=true,errors=[]}={})=>({ok:success,exitCode:success?0:1,output:JSON.stringify({
      name,success,execution_time_ms:42,errors,results:{name:name==="gpu-capability"?"gpu-info":name,
        success,execution_time_ms:42,metrics,errors:[...errors]}
    })});
    const gpu={gpu_runtime_stable:false,probe_available:true,probe_gcn_arch:"gfx1100",gpus:[{index:1,local_index:0,
      gpu_model:"<Fixture GPU>",gcn_arch:"gfx1100",vram_gb:24,compute_units:96}]};
    const cases=[
      ["gpu-capability",sample("gpu-capability",gpu,{errors:["Probe failed"]}),"Reported device inventory",0],
      ["memory-bandwidth",sample("memory-bandwidth",{hbm_peak_gb_s:135,hbm_samples_gbps:[120,125,135,130],
        system_peak_gb_s:999,hbm_ratio:0.135}),"Device read + write rate",4],
      ["tensor-core",sample("tensor-core",{fp16_tflops:3.4,fp16_samples_tflops:[1.2,2.3,3.4],bf16_tflops:0,
        fp32_tflops:1.1,tf32_tflops:0}),"FP16 matrix multiplication rate",3],
      ["gemm",sample("gemm",{fp16_peak_gflops:175.25,fp16_samples_gflops:[125,175.25,161]}),"FP16 GEMM rate",3]
    ];
    for(const [i,[name,reply,heading,meters]] of cases.entries()){
      await responsive.getByLabel("Benchmark",{exact:true}).selectOption(name);
      await button(responsive,"Run benchmark").press("Enter");
      await waitCall(responsive,"run_host_check",i+1);
      assert.deepEqual(await responsive.evaluate(()=>window.calls.at(-1)),["run_host_check",{request:{kind:"benchmark",name}}]);
      await complete(responsive,reply);
      const section=responsive.locator("#host-op-result");
      await section.getByRole("heading",{name:heading,exact:true}).waitFor();
      assert.equal(await section.locator("meter").count(),meters);
      if(name==="gpu-capability") {
        assert.equal(await section.getByText("<Fixture GPU>",{exact:true}).isVisible(),true);
        assert.match(await section.textContent(),/did not establish readiness/);
      }
      if(name==="memory-bandwidth"){
        assert.equal(await section.getByRole("table",{name:"Device read + write rate by workload"}).isVisible(),true);
        assert.equal(await section.getByRole("rowheader",{name:"64 MiB",exact:true}).isVisible(),true);
        assert.doesNotMatch(await section.textContent(),/999/);
      }
      if(name==="tensor-core")assert.match(await section.textContent(),/BF16 highest reported rateNot measured/);
      assert.equal(await responsive.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true,"Benchmark readings must fit at "+width);
      if(process.env.AXE_CORE){
        const findings=await responsive.evaluate(async ()=>(await window.axe.run()).violations.map(item=>[item.id,item.nodes.map(node=>node.target)]));
        assert.deepEqual(findings,[],"Axe findings in "+name+" at "+width+": "+JSON.stringify(findings));
      }
    }
    await button(responsive,"Run this check again").press("Enter");
    await waitCall(responsive,"run_host_check",5);
    await complete(responsive,sample("gemm",{fp16_peak_gflops:0,fp16_samples_gflops:[],mode:"degraded",
      component:"gemm",reason:"Probe unavailable",gpu_runtime_stable:false},{success:false,errors:["Probe unavailable"]}));
    await text(responsive,"The CLI reported an unavailable compute runtime. No performance measurement is shown.").waitFor();
    assert.equal(await responsive.locator("#host-op-result meter").count(),0);
    await button(responsive,"Run this check again").press("Enter");
    await waitCall(responsive,"run_host_check",6);
    await complete(responsive,sample("gemm",{fp16_peak_gflops:175.25,fp16_samples_gflops:[125,175.25,0]}));
    await text(responsive,"No usable structured performance metrics were returned. The CLI output remains available below.").waitFor();
    assert.equal(await responsive.locator("#host-op-result meter").count(),0);
    if (process.env.AXE_CORE) {
      const findings=await responsive.evaluate(async ()=>(await window.axe.run()).violations.map(item=>[item.id,item.nodes.map(node=>node.target)]));
      assert.deepEqual(findings,[],"Axe findings at "+width+" CSS px: "+JSON.stringify(findings));
    }
    // Read-only notebook is explicit. The fake native replies contain closed
    // synthetic observations, not any real GPU/companion/run history.
    const notebook=responsive.locator("#host-op-notebook");
    const load=()=>notebook.getByRole("button",{name:/^(Load|Refresh latest) observations$/});
    const archive=n=>"cli-observation-"+String(n).padStart(20,"0")+"-"+"a".repeat(32);
    const savedRow=(n,name,outcome)=>({version:1,archiveId:archive(n),recordedMs:n,benchmark:name,
      sourceScope:"linux",transport:"bridgeCompleted",cliIdentity:"unverified",workerCleanup:"unconfirmed",
      outputTruncated:false,diagnosticsTruncated:false,outcome});
    const saved=savedRow(107,"gemm",{status:"gemm",durationMs:42,peak:175.25,samples:[125,175.25,161]});
    const failed=savedRow(106,"gpu-capability",{status:"failed"});
    const page={records:[saved,failed],before:archive(100),storedRecords:9,excludedRecords:6,capacity:128};
    const historyCount=()=>responsive.evaluate(()=>window.calls.filter(([command])=>command==="host_benchmark_history").length);
    assert.equal(await historyCount(),0,"No automatic notebook reads");
    await notebook.locator(":scope > summary").press("Enter");
    assert.equal(await historyCount(),0);
    await load().press("Enter");await waitCall(responsive,"host_benchmark_history",1);
    assert.deepEqual(await responsive.evaluate(()=>window.calls.at(-1)),["host_benchmark_history",{request:{before:null}}]);
    await complete(responsive,page);
    await text(responsive,"Observation notebook page loaded.").waitFor();
    assert.equal(await notebook.locator(".host-op-notebook-list > li").count(),2);
    assert.equal(await notebook.getByText(/CLI identity unverified • helper cleanup not confirmed/).count(),4);
    await notebook.locator(".host-op-notebook-list > li:first-child summary").press("Enter");
    await notebook.getByText("Reported peak: 175.25 GFLOPS",{exact:true}).waitFor();
    assert.equal(await notebook.locator(".host-op-notebook-list button,.host-op-notebook-list a").count(),0);
    assert.equal(await responsive.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
    if(process.env.AXE_CORE){
      const findings=await responsive.evaluate(async ()=>(await window.axe.run()).violations.map(item=>[item.id,item.nodes.map(node=>node.target)]));
      assert.deepEqual(findings,[],"Axe findings in notebook at "+width+": "+JSON.stringify(findings));
    }
    await notebook.getByRole("button",{name:"Older observations"}).press("Enter");
    await waitCall(responsive,"host_benchmark_history",2);
    assert.deepEqual(await responsive.evaluate(()=>window.calls.at(-1)),["host_benchmark_history",{request:{before:archive(100)}}]);
    await complete(responsive,{records:[savedRow(99,"gpu-capability",{status:"inventory",probeReported:false,
      devices:[{index:2,memoryGb:24,computeUnits:96}]})],before:null,storedRecords:9,excludedRecords:0,capacity:128});
    await notebook.getByText(/Reported device inventory/).waitFor();
    assert.equal(await notebook.getByRole("button",{name:"Older observations"}).isVisible(),false);
    assert.equal(await load().evaluate(node=>document.activeElement===node),true,"Final older page returns focus to Refresh");
    await load().press("Enter");await waitCall(responsive,"host_benchmark_history",3);
    const oldRow=notebook.locator(".host-op-notebook-list > li:first-child summary");
    await oldRow.press("Enter");
    assert.equal(await oldRow.evaluate(node=>document.activeElement===node),true,"Inspect an old row while Refresh is pending");
    await complete(responsive,page);
    await text(responsive,"Observation notebook page loaded.").waitFor();
    assert.equal(await load().evaluate(node=>document.activeElement===node),true,"Replacing a focused old row returns focus to Refresh");
    await load().press("Enter");await waitCall(responsive,"host_benchmark_history",4);
    const unrelated=responsive.getByLabel("Benchmark",{exact:true});
    await unrelated.press("Escape");
    assert.equal(await unrelated.evaluate(node=>document.activeElement===node),true);
    await complete(responsive,page);
    await text(responsive,"Observation notebook page loaded.").waitFor();
    assert.equal(await unrelated.evaluate(node=>document.activeElement===node),true,"Late page must not steal unrelated focus");
    await button(responsive,"Run this check again").press("Enter");await waitCall(responsive,"run_host_check",7);
    await complete(responsive,{...sample("gemm",{fp16_peak_gflops:175.25,fp16_samples_gflops:[125,175.25,161]}),
      benchmarkHistoryStorage:"saved"});
    await text(responsive,"Saved a local CLI-reported observation. CLI identity unverified • helper cleanup not confirmed.").waitFor();
    await notebook.getByText("A benchmark was requested since this page was read. Refresh for current saved entries.",{exact:true}).waitFor();
    assert.equal(await historyCount(),4);
    await load().press("Enter");await waitCall(responsive,"host_benchmark_history",5);
    await responsive.evaluate(()=>{window.patchContext({scope:"wsl2",targetLabel:"fixture distribution",ready:false});
      window.patchContext({scope:"linux",targetLabel:"fixture Linux",ready:true});});
    await complete(responsive,page);
    await responsive.evaluate(async()=>{await Promise.resolve();await Promise.resolve();});
    assert.equal(await notebook.locator(".host-op-notebook-list").count(),0,"Scope roundtrip discards a late old read");
    await load().press("Enter");await waitCall(responsive,"host_benchmark_history",6);
    await responsive.evaluate(()=>{window.leave();window.enter();});
    await complete(responsive,page);
    await responsive.evaluate(async()=>{await Promise.resolve();await Promise.resolve();});
    assert.equal(await notebook.locator(".host-op-notebook-list").count(),0,"Route departure discards a late old read");
    assert.equal(await historyCount(),6);
    await responsive.close();
  }
  // Each suite action is an explicit trusted single-workload request. A
  // cancelled, malformed or failed report cannot start the next workload.
  for(const width of [390,1440]) {
    const page=await openPage(width);
    const suite=page.locator("#host-op-suite");
    const row=id=>suite.locator('[data-suite-case="'+id+'"]');
    const control=id=>row(id).getByRole("button");
    const status=id=>row(id).locator("[data-suite-result]");
    const calls=()=>page.evaluate(()=>window.calls);
    const assertStatus=async(id,expected)=>{await page.waitForFunction(([id,expected])=>
      document.querySelector('[data-suite-case="'+id+'"] [data-suite-result]').textContent===expected,[id,expected]);};
    await suite.locator("summary").press("Enter");
    assert.deepEqual(await calls(),[]);
    await control("gemm").evaluate(node=>node.click());
    assert.deepEqual(await calls(),[],"Untrusted click cannot run a suite workload");
    await control("memory-bandwidth").press("Enter");
    await waitCall(page,"run_host_check",1);
    assert.deepEqual(await calls(),[["run_host_check",{request:{kind:"benchmark",name:"memory-bandwidth"}}]]);
    await assertStatus("memory-bandwidth","Attempt in progress");
    assert.equal(await control("gemm").isDisabled(),true);
    const measured={name:"memory-bandwidth",success:true,execution_time_ms:42,errors:[],results:{name:"memory-bandwidth",success:true,execution_time_ms:42,errors:[],metrics:{hbm_peak_gb_s:135,hbm_samples_gbps:[120,125,135,130]}}};
    await complete(page,{ok:true,exitCode:0,output:JSON.stringify(measured),benchmarkHistoryStorage:"saved"});
    await assertStatus("memory-bandwidth","Highest CLI-reported rate: 135 GB/s");
    await row("memory-bandwidth").getByText(/Notebook: Saved a local CLI-reported observation/).waitFor();
    assert.equal((await calls()).length,1,"Completion never starts another workload");
    await page.evaluate(()=>{window.leave();window.enter();});
    await suite.locator("summary").press("Enter");
    await assertStatus("memory-bandwidth","Highest CLI-reported rate: 135 GB/s");
    await control("gemm").press("Enter");
    await waitCall(page,"run_host_check",2);
    await page.evaluate(()=>{window.deferCancellation=true;});
    await button(page,"Cancel check").press("Enter");
    await complete(page,{kind:"canceled",message:"Stopped"},true);
    await assertStatus("gemm","Attempt cancelled");
    assert.equal(await control("gpu-capability").isDisabled(),true);
    await page.evaluate(()=>window.completeCancel());
    assert.equal(await control("gpu-capability").isDisabled(),false);
    assert.deepEqual(await calls(),[["run_host_check",{request:{kind:"benchmark",name:"memory-bandwidth"}}],
      ["run_host_check",{request:{kind:"benchmark",name:"gemm"}}],["cancel_check",null]]);
    assert.match(await row("memory-bandwidth").locator("[data-suite-notebook]").textContent(),/Saved a local CLI-reported observation/);
    await control("memory-bandwidth").press("Enter");
    await waitCall(page,"run_host_check",3);
    await assertStatus("memory-bandwidth","Attempt in progress");
    await complete(page,{ok:true,exitCode:0,output:"not a report"});
    await assertStatus("memory-bandwidth","No usable reading from latest attempt");
    assert.equal(await status("gemm").textContent(),"Attempt cancelled");
    assert.equal((await calls()).length,4,"Retry is a single explicit request");
    await control("gpu-capability").press("Enter");await waitCall(page,"run_host_check",4);
    assert.deepEqual((await calls()).at(-1),["run_host_check",{request:{kind:"benchmark",name:"gpu-capability"}}]);
    const gpu={name:"gpu-capability",success:true,execution_time_ms:42,errors:["Probe failed"],results:{name:"gpu-info",success:true,execution_time_ms:42,errors:["Probe failed"],metrics:{gpu_runtime_stable:false,probe_available:true,probe_gcn_arch:"gfx1100",gpus:[]}}};
    await complete(page,{ok:true,exitCode:0,output:JSON.stringify(gpu),benchmarkHistoryStorage:"full"});
    await assertStatus("gpu-capability","Inventory reported · runtime probe not confirmed");
    assert.match(await row("gpu-capability").locator("[data-suite-notebook]").textContent(),/full/i);
    await control("tensor-core").press("Enter");await waitCall(page,"run_host_check",5);
    assert.deepEqual((await calls()).at(-1),["run_host_check",{request:{kind:"benchmark",name:"tensor-core"}}]);
    await complete(page,{kind:"timeout",message:"Fixture timeout"},true);
    await assertStatus("tensor-core","Attempt timed out");
    assert.match(await row("gpu-capability").locator("[data-suite-notebook]").textContent(),/full/i);
    await control("gemm").press("Enter");await waitCall(page,"run_host_check",6);
    await page.evaluate(()=>{window.fixtureRejectReceipt=true;});
    await complete(page,{ok:true,exitCode:0,output:JSON.stringify({...measured,name:"gemm",results:{...measured.results,name:"gemm",metrics:{fp16_peak_gflops:175.25,fp16_samples_gflops:[125,175.25,161]}}})});
    await assertStatus("gemm","Not attempted");
    await page.evaluate(()=>{window.fixtureRejectReceipt=false;});
    await control("tensor-core").press("Enter");await waitCall(page,"run_host_check",7);
    await page.evaluate(()=>window.advanceEvidence());
    await assertStatus("tensor-core","Not attempted");
    await complete(page,{ok:false,exitCode:1,output:JSON.stringify({name:"tensor-core",success:false,execution_time_ms:12,errors:["Fixture"]})});
    for(const id of ["gpu-capability","gemm","memory-bandwidth","tensor-core"])await assertStatus(id,"Not attempted");
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
    if(process.env.AXE_CORE){const findings=await page.evaluate(async()=> (await window.axe.run()).violations.map(item=>[item.id,item.nodes.map(node=>node.target)]));assert.deepEqual(findings,[]);}
    await page.evaluate(()=>{window.patchContext({scope:"wsl2",targetLabel:"fixture WSL",ready:false});window.patchContext({scope:"linux",targetLabel:"fixture Linux",ready:true});});
    await assertStatus("memory-bandwidth","Not attempted");await assertStatus("gemm","Not attempted");
    assert.equal((await calls()).length,8);
    await page.close();
  }
  console.log("Operations typed IPC, outcomes, cancellation, modal/focus, and responsive fixture passed.");
} finally {
  await browser.close();
  server.close();
}
