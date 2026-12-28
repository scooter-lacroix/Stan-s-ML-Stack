import assert from "node:assert/strict";
import {createServer} from "node:http";
import {readFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {fixtureBrowserOptions} from "./chromium-sandbox.mjs";
const require=createRequire(import.meta.url);
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||"playwright");
const html='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Preferences fixture</title><link rel="stylesheet" href="/app.css"><link rel="stylesheet" href="/preferences.css"></head><body><main id="view"></main><p id="fixture-announcement" aria-live="polite"></p><section data-report-stream="output" aria-label="Output fixture"><pre class="output">Raw log line</pre></section><script type="module" src="/fixture.mjs"></script></body></html>';
const fixture='import {createPreferences} from "./preferences.mjs";const view=document.querySelector("#view");const context={platform:"windows",sandbox:"native",target:localStorage.getItem("fixture-target")||"native",canChangeTarget:true}; const guide={"windows-native":{step:2,skipped:true,finished:false},wsl2:{step:1,skipped:false,finished:false}};for(const scope of Object.keys(guide))guide[scope]=JSON.parse(localStorage.getItem("fixture-guide-"+scope))??guide[scope];const updateGuide=(scope,next)=>{guide[scope]=next;try{if(window.denyGuideStorage)throw Error("denied");localStorage.setItem("fixture-guide-"+scope,JSON.stringify(next));return "saved";}catch{return "sessionOnly";}}; const calls=[];const app=createPreferences({storage:{getItem:key=>localStorage.getItem(key),setItem:(...args)=>{if(window.denyStorage)throw Error("denied");localStorage.setItem(...args);}},getContext:()=>({...context,cli:{verify:true,benchmark:true,install:true}}),setRuntimeTarget:value=>{if(!context.canChangeTarget)return false;context.target=value; localStorage.setItem("fixture-target",value);calls.push(["target",value]);return true;},getGuide:scope=>guide[scope],resetGuide:scope=>{calls.push(["reset-guide",scope]);return updateGuide(scope,{step:0,skipped:false,finished:false});},restoreGuide:(scope,prior)=>{calls.push(["restore-guide",scope]);return updateGuide(scope,prior);},openGuide:scope=>calls.push(["open-guide",scope]),announce:message=>document.querySelector("#fixture-announcement").textContent=message});for(const type of ["click","change","input","submit","keydown"])view.addEventListener(type,e=>app.handle(e)); app.mount(view);window.fixture={defaults:scope=>app.defaultsFor(scope),snapshot:()=>app.snapshot(),context,guide,calls,refresh:()=>app.mount(view)};';
const files=new Set(["app.css","preferences.css","preferences.mjs","text.mjs","workbench.mjs","reports.mjs"]);
const server=createServer(async(req,res)=>{
  const file=req.url.slice(1);
  try {
    if (!file) return res.writeHead(200,{"content-type":"text/html"}).end(html);
    if (file==="fixture.mjs") return res.writeHead(200,{"content-type":"text/javascript"}).end(fixture);
    if (!files.has(file)) return res.writeHead(404).end();
    const content=await readFile(new URL("../../ui/"+file,import.meta.url));
    res.writeHead(200,{"content-type":file.endsWith(".css")?"text/css":"text/javascript"}).end(content);
  } catch { res.writeHead(500).end(); }
});
await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
const browser=await chromium.launch(fixtureBrowserOptions());
try {
  const page=await browser.newPage({viewport:{width:1200,height:900}});
  await page.goto("http://127.0.0.1:"+server.address().port+"/#preferences");
  const button=name=>page.getByRole("button",{name,exact:true});
  const select=name=>page.getByLabel(name,{exact:true});
  const choose=async(name,key)=>{
    const selectBox=select(name);
    await selectBox.focus();
    await selectBox.press(key);
  };
  await page.getByRole("heading",{level:1,name:"Preferences"}).waitFor();
  const hostActions=()=>page.evaluate(()=>window.fixture.calls);
  assert.deepEqual(await hostActions(),[]);
  assert.equal(await page.getByLabel("Verification mode").count(),0,"No fake CLI defaults on native Windows.");
  assert.notEqual(await button("Review reset").evaluate(node=>getComputedStyle(node).transitionProperty),"none");
  await choose("Motion","End");
  assert.equal(await page.locator("html").getAttribute("data-preference-motion"),"reduced");
  assert.equal(await button("Review reset").evaluate(node=>getComputedStyle(node).transitionProperty),"none");
  assert.equal(await select("Motion").evaluate(node=>node===document.activeElement),true);
  await choose("CLI report text","End");
  assert.equal(await page.locator("pre.output").evaluate(node=>getComputedStyle(node).whiteSpace),"pre");
  await choose("Runtime target","End");
  await choose("Verification mode","ArrowDown");
  await choose("Benchmark to preselect","End");
  assert.deepEqual(await page.evaluate(()=>fixture.defaults("wsl2")),{verifyMode:"enhanced",benchmarkName:"gemm",installTarget:{kind:"managedGlobal"}});
  await choose("Install environment","End");
  const name=page.getByLabel("Default environment name");
  assert.equal(await name.evaluate(node=>node===document.activeElement),true);
  await name.fill("Draft_While_Editing");
  await choose("Benchmark to preselect","Home");
  assert.equal(await select("Install environment").inputValue(),"named");
  assert.equal(await name.isVisible(),true,"An unrelated settings write does not hide the named draft.");
  assert.equal(await name.inputValue(),"Draft_While_Editing");
  assert.equal(await select("Benchmark to preselect").evaluate(node=>node===document.activeElement),true);
  assert.deepEqual(await page.evaluate(()=>fixture.defaults("wsl2").installTarget),{kind:"managedGlobal"});
  await choose("Benchmark to preselect","End");
  await name.fill("../not-a-name");
  await button("Apply environment").click();
  assert.equal(await name.evaluate(node=>node.validity.valid),false);
  await name.fill("global");
  await button("Apply environment").click();
  assert.equal(await name.evaluate(node=>node.validity.valid),false);
  await name.fill("Previously_Saved");
  await button("Apply environment").click();
  assert.deepEqual(await page.evaluate(()=>fixture.defaults("wsl2").installTarget),{kind:"named",name:"Previously_Saved"});
  await name.fill("Team_One-2");
  await name.press("Home");
  await name.press("Shift+ArrowRight");
  await page.evaluate(()=>{window.fixture.guide.wsl2.step=2;window.fixture.refresh();});
  assert.deepEqual(await name.evaluate(node=>[node===document.activeElement,node.selectionStart,node.selectionEnd]),[true,0,1],
    "A passive replacement preserves the keyboard edit range as well as the named draft.");
  await page.keyboard.press("Tab");
  const apply=button("Apply environment");
  assert.equal(await apply.evaluate(node=>node===document.activeElement),true);
  await page.evaluate(()=>{
    const previous=document.activeElement;
    window.fixture.guide.wsl2.step=3;
    window.fixture.refresh();
    if(previous.isConnected)throw Error("Expected a new mounted form after the passive update.");
  });
  assert.equal(await name.inputValue(),"Team_One-2");
  assert.equal(await apply.evaluate(node=>node===document.activeElement),true,"The replaced Apply control keeps keyboard focus.");
  assert.deepEqual(await page.evaluate(()=>fixture.defaults("wsl2").installTarget),{kind:"named",name:"Previously_Saved"});
  await page.keyboard.press("Enter");
  assert.deepEqual(await page.evaluate(()=>fixture.defaults("wsl2").installTarget),{kind:"named",name:"Team_One-2"});
  await page.evaluate(()=>{window.fixture.guide.wsl2.step=1;window.fixture.refresh();});
  assert.deepEqual(await page.evaluate(()=>fixture.defaults("linux").installTarget),{kind:"managedGlobal"});
  await page.reload();
  assert.equal(await select("Runtime target").inputValue(),"wsl2");
  assert.equal(await select("Benchmark to preselect").inputValue(),"gemm");
  assert.equal(await name.inputValue(),"Team_One-2");
  await name.fill("Do_Not_Carry");
  await choose("Runtime target","Home");
  assert.equal(await name.count(),0,"The named form is unavailable on native Windows.");
  await choose("Runtime target","End");
  assert.equal(await name.inputValue(),"Team_One-2","Changing scope discards the unsubmitted name, not the saved default.");
  await page.reload(); // Start the Reset/Undo checks with a fresh fixture log.
  await button("Restart this guide").focus();
  await page.keyboard.press("Enter");
  assert.equal(await button("Cancel").evaluate(node=>node===document.activeElement),true);
  await page.keyboard.press("Escape");
  assert.equal(await button("Restart this guide").evaluate(node=>node===document.activeElement),true);
  assert.deepEqual(await hostActions(),[]);
  const guideReceipt=page.locator("#pref-guide-notice");
  const guideValue=page.locator(".preferences-group").filter({
    has:page.getByRole("heading",{name:"Guided setup",exact:true})
  }).locator(".preferences-value");
  const guideOwner=button("Restart this guide");
  const ownsFocus=locator=>locator.evaluate(node=>node===document.activeElement);
  const guideState=()=>page.evaluate(()=>[fixture.guide.wsl2.step,
    JSON.parse(localStorage.getItem("fixture-guide-wsl2"))?.step,
    fixture.guide["windows-native"].step, fixture.context.target]);
  async function restartGuideWithKeyboard(){
    await guideOwner.press("Enter");
    assert.equal(await ownsFocus(button("Cancel")),true);
    await page.keyboard.press("Tab");
    assert.equal(await ownsFocus(button("Restart guide")),true);
    await page.keyboard.press("Enter");
    assert.equal(await ownsFocus(guideOwner),true,"Restart hands focus back to the exact Guide entry.");
  }
  async function undoGuideWithKeyboard(){
    await button("Undo guide restart").press("Enter");
    assert.equal(await ownsFocus(guideOwner),true,"Undo hands focus back to the exact Guide entry.");
  }
  await restartGuideWithKeyboard();
  assert.deepEqual(await guideState(),[0,0,2,"wsl2"]);
  assert.equal(await guideValue.textContent(),"Step 1.");
  await undoGuideWithKeyboard();
  assert.deepEqual(await guideState(),[1,1,2,"wsl2"]);
  assert.equal(await guideReceipt.textContent(),"Previous guide progress was restored and saved on this device.");
  assert.equal(await guideReceipt.getAttribute("role"),null,"Only the shared announcer speaks the outcome.");

  await page.evaluate(()=>{window.denyGuideStorage=true;});
  await restartGuideWithKeyboard();
  const sessionReset="This guide was reset to step one for this session only. Reopening Rusty Stack may return to the last saved step.";
  assert.equal(await guideReceipt.textContent(),sessionReset);
  assert.equal(await page.locator("#fixture-announcement").textContent(),sessionReset);
  assert.equal(await guideValue.textContent(),"Step 1.");
  assert.deepEqual(await guideState(),[0,1,2,"wsl2"]);
  assert.equal(await page.locator(".preferences-status").textContent(),"","A guide-only denial is not a preference storage failure.");
  await button("Undo guide restart").waitFor();
  await page.reload();
  assert.equal(await guideValue.textContent(),"Step 2.","Reopening after denied Restart loads the last durable checkpoint.");
  assert.deepEqual(await guideState(),[1,1,2,"wsl2"]);
  assert.equal(await guideReceipt.count(),0,"An old session receipt is not replayed.");
  assert.equal(await button("Undo guide restart").count(),0,"Undo remains session-local.");

  // First restart successfully, then deny only the separate Undo write.
  await restartGuideWithKeyboard();
  assert.deepEqual(await guideState(),[0,0,2,"wsl2"]);
  await page.evaluate(()=>{window.denyGuideStorage=true;});
  await undoGuideWithKeyboard();
  const sessionUndo="Previous guide progress was restored for this session. Rusty Stack could not save the restore.";
  assert.equal(await guideReceipt.textContent(),sessionUndo);
  assert.equal(await page.locator("#fixture-announcement").textContent(),sessionUndo);
  assert.deepEqual(await guideState(),[1,0,2,"wsl2"]);
  await page.reload();
  assert.equal(await guideValue.textContent(),"Step 1.","Reopening after denied Undo retains the successfully stored restart.");
  assert.deepEqual(await guideState(),[0,0,2,"wsl2"]);
  assert.equal(await guideReceipt.count(),0);
  await button("Review reset").click();
  await button("Restore defaults").click();
  assert.equal(await select("Runtime target").inputValue(),"wsl2");
  assert.equal(await select("Motion").inputValue(),"system");
  assert.equal(await select("Verification mode").inputValue(),"core");
  assert.deepEqual(await guideState(),[0,0,2,"wsl2"],"Resetting ordinary preferences leaves the durable guide checkpoint unchanged.");
  await button("Undo last preference change").click();
  assert.equal(await select("Verification mode").inputValue(),"enhanced");
  await page.evaluate(()=>{window.denyStorage=true;});
  await choose("Motion","Home");
  await page.getByText("Storage unavailable. Your changes apply for this session only.",{exact:true}).waitFor();
  await page.reload();
  assert.equal(await select("Motion").inputValue(),"reduced","Do not claim denied writes survived restart.");
  await page.emulateMedia({reducedMotion:"reduce",forcedColors:"active"});
  await choose("Motion","Home");
  assert.equal(await button("Review reset").evaluate(node=>getComputedStyle(node).transitionProperty),"none",
    "System mode still honors the real OS reduced-motion media query.");
  await page.setViewportSize({width:300,height:650});
  assert.equal(await page.locator("body").evaluate(node=>node.scrollWidth<=document.documentElement.clientWidth),true);
  assert.deepEqual(await page.evaluate(()=>fixture.calls),[],"Preferences never dispatch operations.");
  if (process.env.AXE_CORE) {
    await page.addScriptTag({path:process.env.AXE_CORE});
    const audit=await page.evaluate(async()=>{const result=await axe.run();return {violations:result.violations.map(({id})=>id),review:result.incomplete.map(({id})=>id)};});
    assert.deepEqual(audit.violations,[]);
    console.log("300px forced-colors axe:",audit);
  }
  console.log("Preferences browser smoke passed: actual CSS, per-target scope, typed defaults, persistence, validation, reset/Undo and focus.");
} finally {
  await browser.close();
  await new Promise(resolve=>server.close(resolve));
}
