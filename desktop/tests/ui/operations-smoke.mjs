// Disposable loopback fixture. No CLI, terminal, package or external service is called.
import assert from "node:assert/strict";
import {readFile,mkdir} from "node:fs/promises";
import {createServer} from "node:http";
import {createRequire} from "node:module";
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
let pending,pendingCancel;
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
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_BIN||undefined,args:["--disable-dev-shm-usage"]});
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
    if (process.env.AXE_CORE) {
      const findings=await responsive.evaluate(async ()=>(await window.axe.run()).violations.map(item=>[item.id,item.nodes.map(node=>node.target)]));
      assert.deepEqual(findings,[],"Axe findings at "+width+" CSS px: "+JSON.stringify(findings));
    }
    await responsive.close();
  }
  console.log("Operations typed IPC, outcomes, cancellation, modal/focus, and responsive fixture passed.");
} finally {
  await browser.close();
  server.close();
}
