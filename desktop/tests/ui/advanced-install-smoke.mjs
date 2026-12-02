// Trusted keyboard/controller fixture for the real Operations UI. This does not
// start a native process, open terminals, or prove compatibility of a companion.
import assert from "node:assert/strict";
import {createServer} from "node:http";
import {readFile,mkdir} from "node:fs/promises";
import {createRequire} from "node:module";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const playwright = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright");
const engine = process.env.PLAYWRIGHT_ENGINE||"chromium";
const ui = fileURLToPath(new URL("../../ui/",import.meta.url));
const pageHtml = `<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Installer options fixture</title>
<link rel="stylesheet" href="/app.css"><link rel="stylesheet" href="/operations.css">
<link rel="stylesheet" href="/advanced-install.css"><script type="module" src="/fixture.mjs"></script>
</head><body><main class="view"><h1>System checks</h1><div id="ops"></div></main></body></html>`;
const fixture = `
import {createOperations} from "/operations-view.mjs";
const host=document.querySelector("#ops");
const context={scope:"linux",targetLabel:"this Linux machine",ready:true,terminal:true,blocked:false,catalog:[]};
const target=()=>context.scope==="wsl2"?{kind:"wsl2",distribution:"Ubuntu"}:{kind:"linux"};
const command="rusty-stack install --env vision-lab --reviewed-target --onnx-method migraphx --onnx-version 1.27.1 --vllm-version-lag 0 --vllm-min-age-days 30";
const plain=(target)=>"rusty-stack install "+(target.kind==="named"?"--env "+target.name:"--global");
window.calls=[];
window.outcome="ready";
const operations=createOperations({
  async invoke(name,{request,receipt:channel,...args}) {
    window.calls.push({name,request,...args});
    if (name==="preview_host_action") {
      const manual=window.outcome==="legacy"||window.outcome==="unsafeLegacy";
      const actual=manual ? plain(request.target)+(window.outcome==="unsafeLegacy"?" --reviewed-target":"")
        : window.outcome==="mismatch" ? plain(request.target)+" --reviewed-target"
        : request.options ? command : plain(request.target)+" --reviewed-target";
      return {disposition:manual?"manualOnly":"terminal",target:manual?null:target(),commands:[actual],
        effects:[manual?"Continue in your own terminal.":"Open the interactive installer."],cautions:["Review dependencies in the terminal."]};
    }
    if (name==="open_host_terminal") { channel.onmessage({detail:null}); return; }
    throw new Error("Unexpected bridge operation");
  },
  createReceipt:()=>({})
});
window.setScope=(scope,ready=true)=>{
  Object.assign(context,{scope,targetLabel:scope==="wsl2"?"the default WSL 2 distribution":"this Linux machine",ready});
  operations.update(context);
};
window.reenter=()=>{operations.unmount();operations.mount(host);};
window.setScope("linux");
operations.mount(host);
`;
const allowed = new Set(["app.css","operations.css","advanced-install.css","advanced-install.mjs",
  "operations-view.mjs","reports.mjs","text.mjs","host-plan.mjs"]);
const server = createServer(async (req,res)=>{
  const name=req.url?.slice(1);
  let body;
  if (name==="") body=pageHtml;
  else if (name==="fixture.mjs") body=fixture;
  else if (allowed.has(name)) body=await readFile(join(ui,name));
  else {res.writeHead(404).end(); return;}
  const type=name===""?"text/html":name.endsWith(".css")?"text/css":"text/javascript";
  res.writeHead(200,{"Content-Type":type,"Content-Security-Policy":"default-src 'self'; object-src 'none'; base-uri 'none'"}).end(body);
});
await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
const url="http://127.0.0.1:"+server.address().port;
const options=engine==="chromium"?{executablePath:process.env.CHROMIUM_BIN||undefined,args:["--disable-dev-shm-usage"]}:{};
const browser=await playwright[engine].launch(options);
const evidence=process.env.QA_OUTPUT;
const advanced=page=>page.locator(".advanced-install");
const disclosure=page=>advanced(page).locator(":scope > summary");
const choice=(page,label)=>page.getByRole("combobox",{name:label,exact:true});
const button=(page,name)=>page.getByRole("button",{name,exact:true});
const plan=page=>page.getByRole("dialog",{name:"Review installation"});
const exact=(page,message)=>page.getByText(message,{exact:true});
const readCalls=page=>page.evaluate(()=>window.calls);
const choose=async(page,label,index)=>{
  const select=choice(page,label);
  await select.focus();
  await select.press("Home");
  for(let i=0;i<index;i++) await select.press("ArrowDown");
};

async function openPage(width,extra={}) {
  const page=await browser.newPage({viewport:{width,height:900},reducedMotion:"reduce",...extra});
  page.setDefaultTimeout(6500);
  if (process.env.AXE_CORE) await page.addInitScript({path:process.env.AXE_CORE});
  await page.goto(url);
  await disclosure(page).waitFor();
  return page;
}

async function review(page) {
  await button(page,"Review install plan").click();
  await plan(page).waitFor();
}

async function testLayout(page,name) {
  const panel=advanced(page);
  const summary=disclosure(page);
  await summary.focus();
  await page.keyboard.press("Enter");
  const guide=panel.getByRole("region",{name:"In the terminal",exact:true});
  await guide.waitFor();
  assert.equal(await summary.evaluate(node=>node===document.activeElement),true,"open details in place");
  await page.keyboard.press("Tab");
  assert.equal(await choice(page,"ONNX installation method").evaluate(node=>node===document.activeElement),true);
  assert.equal(await choice(page,"MIGraphX wheel version").isDisabled(),true);
  for (const [label,pair] of [
    ["ONNX Runtime",["ONNX installation method","MIGraphX wheel version"]],
    ["vLLM source releases",["vLLM version lag","vLLM minimum release age"]]
  ]) {
    const group=panel.getByRole("group",{name:label,exact:true});
    assert.equal(await group.getByRole("combobox").count(),2);
    for (const field of pair) assert.ok(await group.getByRole("combobox",{name:field,exact:true}).isVisible());
  }
  const shape=await panel.evaluate(node=>({
    panel:node.clientWidth,scroll:node.scrollWidth,root:document.documentElement.clientWidth,rootScroll:document.documentElement.scrollWidth,
    cards:getComputedStyle(node.querySelector(".advanced-install-fields")).gridTemplateColumns.split(" ").length,
    pairColumns:[...node.querySelectorAll(".advanced-install-pair-fields")].map(pair=>getComputedStyle(pair).gridTemplateColumns.split(" ").length),
    running:node.getAnimations({subtree:true}).filter(animation=>animation.playState==="running").length
  }));
  assert.ok(shape.scroll<=shape.panel+1&&shape.rootScroll<=shape.root+1,JSON.stringify(shape));
  assert.equal(shape.cards,name==="wide"?2:1,JSON.stringify(shape));
  assert.deepEqual(shape.pairColumns,name.startsWith("compact")?[2,2]:[1,1],JSON.stringify(shape));
  assert.equal(shape.running,0);
  const steps=guide.locator("details > summary");
  assert.equal(await steps.count(),3);
  assert.equal(await guide.locator("details[open]").count(),0);
  await guide.getByText("Version lag",{exact:true}).waitFor({state:"hidden"});
  if (evidence) await panel.screenshot({path:join(evidence,engine+"-"+name+".png")});
  const beforeHelp=await readCalls(page);
  const clear=button(page,"Clear advanced choices");
  await clear.focus();
  await page.keyboard.press("Tab");
  assert.equal(await steps.nth(0).evaluate(node=>node===document.activeElement),true,"steps follow the settings on Tab");
  await page.keyboard.press("Enter");
  await guide.getByText(/CLI can create the selected Python environment/).waitFor();
  await page.keyboard.press("Tab");
  assert.equal(await steps.nth(1).evaluate(node=>node===document.activeElement),true);
  await page.keyboard.press("Space");
  await guide.getByText(/can use its pinned fallback/).waitFor();
  await page.keyboard.press("Tab");
  assert.equal(await steps.nth(2).evaluate(node=>node===document.activeElement),true);
  await page.keyboard.press("Enter");
  await guide.getByText(/Desktop doesn’t switch Python tools/).waitFor();
  await page.keyboard.press("Enter");
  await guide.getByText(/Desktop doesn’t switch Python tools/).waitFor({state:"hidden"});
  assert.equal(await steps.nth(2).evaluate(node=>node===document.activeElement),true,"collapsing keeps focus");
  assert.deepEqual(await readCalls(page),beforeHelp,"help cannot change or run the plan");
  if (process.env.AXE_CORE) {
    const violations=await page.evaluate(async()=>(await axe.run(document.querySelector(".advanced-install"))).violations.map(item=>item.id));
    assert.deepEqual(violations,[]);
  }
  if (evidence && name==="wide") await guide.screenshot({path:join(evidence,engine+"-terminal-guide.png")});
  await steps.nth(0).press("Enter");
  await steps.nth(1).press("Enter");
  assert.equal(await guide.locator("details[open]").count(),0);
}

try {
  if (evidence) await mkdir(evidence,{recursive:true});
  const page=await openPage(1440);
  const errors=[];
  page.on("pageerror",error=>errors.push(error.message));
  assert.equal(await advanced(page).evaluate(node=>node.open),false);
  assert.equal(await advanced(page).locator("select").count(),0,"closed unused advanced controls do not allocate a form");
  assert.deepEqual(await readCalls(page),[]);

  await review(page);
  await plan(page).getByText("rusty-stack install --global --reviewed-target",{exact:true}).waitFor();
  assert.deepEqual((await readCalls(page)).at(-1),{name:"preview_host_action",request:{kind:"install",target:{kind:"managedGlobal"}}});
  await page.keyboard.press("Escape");
  assert.equal(await button(page,"Review install plan").evaluate(node=>node===document.activeElement),true);

  await testLayout(page,"wide");
  await choose(page,"ONNX installation method",1);
  await choose(page,"MIGraphX wheel version",2);
  await choose(page,"vLLM version lag",1); // explicit zero, not inherit.
  await choose(page,"vLLM minimum release age",4);
  await exact(page,"4 advanced choices to check in this review.").waitFor();
  await choose(page,"ONNX installation method",3);
  assert.equal(await choice(page,"MIGraphX wheel version").isDisabled(),true);
  assert.equal(await choice(page,"MIGraphX wheel version").inputValue(),"");
  await exact(page,"3 advanced choices to check in this review.").waitFor();
  await choose(page,"ONNX installation method",1);
  await choose(page,"MIGraphX wheel version",2);
  await choose(page,"Installer environment",1);
  await page.getByRole("textbox",{name:"Environment name"}).pressSequentially("vision-lab");
  if (evidence) {
    await choice(page,"ONNX installation method").focus();
    await advanced(page).screenshot({path:join(evidence,engine+"-selected.png")});
  }
  await disclosure(page).focus();
  await page.keyboard.press("Enter");
  assert.equal(await advanced(page).evaluate(node=>node.open),false);
  await exact(page,"4 advanced choices to check in this review.").waitFor();

  const request={kind:"install",target:{kind:"named",name:"vision-lab"},options:{
    onnxMethod:"migraphx",onnxVersion:"1.27.1",vllmVersionLag:0,vllmMinAgeDays:30}};
  assert.equal((await readCalls(page)).length,1,"UI choices do not query or execute anything");
  await page.evaluate(()=>window.outcome="legacy");
  await review(page);
  await plan(page).getByRole("heading",{name:"Manual install with this CLI",exact:true}).waitFor();
  await plan(page).getByText("rusty-stack install --env vision-lab",{exact:true}).waitFor();
  await plan(page).getByText("Your advanced choices remain in Desktop. The manual command does not pass them.",{exact:true}).waitFor();
  assert.equal(await plan(page).getByRole("alert").count(),0);
  assert.equal(await plan(page).getByRole("button",{name:"Open terminal"}).count(),0);
  assert.equal(await plan(page).getByRole("button",{name:"Close",exact:true}).evaluate(node=>node===document.activeElement),true);
  const manual=plan(page).locator(".advanced-install-recovery");
  const manualSteps=manual.locator("details > summary");
  assert.equal(await manual.locator("details[open]").count(),0);
  await manual.getByText("cargo install rusty-stack --locked",{exact:true}).waitFor({state:"hidden"});
  await manualSteps.nth(0).focus();
  await page.keyboard.press("Enter");
  await manual.getByText(/If you cannot confirm it, cancel and update the CLI first/).waitFor();
  await page.keyboard.press("Tab");
  assert.equal(await manualSteps.nth(1).evaluate(node=>node===document.activeElement),true);
  await page.keyboard.press("Space");
  await manual.getByText("cargo install rusty-stack --locked",{exact:true}).waitFor();
  assert.equal(await plan(page).getByRole("button",{name:"Open terminal"}).count(),0);
  if (evidence) await plan(page).screenshot({path:join(evidence,engine+"-manual-recovery.png")});
  if (process.env.AXE_CORE) {
    const violations=await page.evaluate(async()=>(await axe.run(document.querySelector("dialog[open]"))).violations.map(item=>item.id));
    assert.deepEqual(violations,[]);
  }
  assert.deepEqual((await readCalls(page)).at(-1),{name:"preview_host_action",request});
  await page.keyboard.press("Escape");
  await exact(page,"4 advanced choices to check in this review.").waitFor();
  assert.equal(await button(page,"Review install plan").evaluate(node=>node===document.activeElement),true);

  await page.evaluate(()=>window.outcome="unsafeLegacy");
  await review(page);
  await plan(page).getByRole("alert").getByText(/did not return the exact install plan/).waitFor();
  assert.equal(await plan(page).getByRole("heading",{name:"Manual install with this CLI"}).count(),0);
  assert.equal(await plan(page).getByRole("button",{name:"Open terminal"}).count(),0);
  await page.keyboard.press("Escape");

  await page.evaluate(()=>window.outcome="mismatch");
  await review(page);
  await plan(page).getByRole("alert").getByText(/did not return the exact advanced plan/).waitFor();
  assert.equal(await plan(page).getByRole("button",{name:"Open terminal"}).count(),0);
  await page.keyboard.press("Escape");

  await page.evaluate(()=>window.outcome="ready");
  await review(page);
  await plan(page).getByText("rusty-stack install --env vision-lab --reviewed-target --onnx-method migraphx --onnx-version 1.27.1 --vllm-version-lag 0 --vllm-min-age-days 30",{exact:true}).waitFor();
  await plan(page).getByRole("button",{name:"Cancel"}).click();
  assert.equal((await readCalls(page)).some(call=>call.name==="open_host_terminal"),false);
  await review(page);
  await plan(page).getByRole("button",{name:"Open terminal"}).click();
  await exact(page,"Terminal handoff reported no launcher error. Follow the prompts in your terminal, then run verification here.").waitFor();
  assert.deepEqual((await readCalls(page)).at(-1),{name:"open_host_terminal",request,confirmed:true,target:{kind:"linux"}});
  assert.equal(await exact(page,"4 advanced choices to check in this review.").count(),0);
  assert.equal(await button(page,"Review install plan").evaluate(node=>node===document.activeElement),true);
  await review(page);
  await plan(page).getByText("rusty-stack install --env vision-lab --reviewed-target",{exact:true}).waitFor();
  assert.deepEqual((await readCalls(page)).at(-1),{name:"preview_host_action",request:{kind:"install",target:{kind:"named",name:"vision-lab"}}});
  await page.keyboard.press("Escape");

  await disclosure(page).click();
  await choose(page,"vLLM minimum release age",1);
  await exact(page,"1 advanced choice to check in this review.").waitFor();
  await button(page,"Clear advanced choices").focus();
  await page.keyboard.press("Enter");
  const cleared=button(page,"Clear advanced choices");
  assert.equal(await cleared.evaluate(node=>node===document.activeElement),true);
  assert.equal(await choice(page,"vLLM minimum release age").inputValue(),"");
  await choose(page,"vLLM minimum release age",1);
  await page.evaluate(()=>window.setScope("linux",false));
  assert.equal(await choice(page,"vLLM minimum release age").isDisabled(),true);
  await cleared.click();
  assert.equal(await choice(page,"vLLM minimum release age").inputValue(),"");
  await page.evaluate(()=>window.setScope("linux",true));
  await choose(page,"vLLM minimum release age",1);
  await page.evaluate(()=>window.setScope("wsl2",false));
  assert.equal(await choice(page,"vLLM minimum release age").inputValue(),"");
  assert.equal(await choice(page,"vLLM minimum release age").isDisabled(),true);
  await page.evaluate(()=>window.setScope("wsl2",true));
  assert.equal(await choice(page,"vLLM minimum release age").isDisabled(),false);
  await choose(page,"vLLM minimum release age",1);
  await page.evaluate(()=>window.reenter());
  assert.equal(await advanced(page).evaluate(node=>node.open),false);
  assert.equal(await exact(page,"1 advanced choice to check in this review.").count(),0);
  assert.deepEqual(errors,[]);
  await page.close();

  const compact=await openPage(600);
  await testLayout(compact,"compact");
  await compact.close();
  if (engine==="chromium") {
    const forcedColors=await openPage(600,{forcedColors:"active"});
    await testLayout(forcedColors,"compact-forced-colors");
    await forcedColors.close();
  }
  const largeText=await openPage(600);
  await largeText.evaluate(()=>document.documentElement.style.fontSize="200%");
  await testLayout(largeText,"large-text");
  await largeText.close();
  console.log(`Advanced installer paired groups, keyboard guides, exact reviews, legacy recovery, scope reset, and layout passed (${engine})`);
} finally {
  await browser.close();
  await new Promise(resolve=>server.close(resolve));
}
