import assert from "node:assert/strict";
import {createServer} from "node:http";
import {readFile} from "node:fs/promises";
import {createRequire} from "node:module";
const require=createRequire(import.meta.url);
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||"playwright");
const html='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Preferences fixture</title><link rel="stylesheet" href="/app.css"><link rel="stylesheet" href="/preferences.css"></head><body><main id="view"></main><p id="fixture-announcement" aria-live="polite"></p><section data-report-stream="output" aria-label="Output fixture"><pre class="output">Raw log line</pre></section><script type="module" src="/fixture.mjs"></script></body></html>';
const fixture='import {createPreferences} from "./preferences.mjs";const view=document.querySelector("#view");const context={platform:"windows",sandbox:"native",target:localStorage.getItem("fixture-target")||"native",canChangeTarget:true}; const guide={"windows-native":{step:2,skipped:true,finished:false},wsl2:{step:1,skipped:false,finished:false}}; const calls=[];const app=createPreferences({storage:{getItem:key=>localStorage.getItem(key),setItem:(...args)=>{if(window.denyStorage)throw Error("denied");localStorage.setItem(...args);}},getContext:()=>({...context,cli:{verify:true,benchmark:true,install:true}}),setRuntimeTarget:value=>{if(!context.canChangeTarget)return false;context.target=value; localStorage.setItem("fixture-target",value);calls.push(["target",value]);return true;},getGuide:scope=>guide[scope],resetGuide:scope=>{calls.push(["reset-guide",scope]);guide[scope]={step:0,skipped:false,finished:false};return true;},restoreGuide:(scope,prior)=>{calls.push(["restore-guide",scope]);guide[scope]=prior;return true;},openGuide:scope=>calls.push(["open-guide",scope]),announce:message=>document.querySelector("#fixture-announcement").textContent=message});for(const type of ["click","change","input","submit","keydown"])view.addEventListener(type,e=>app.handle(e)); app.mount(view);window.fixture={defaults:scope=>app.defaultsFor(scope),snapshot:()=>app.snapshot(),context,guide,calls,refresh:()=>app.mount(view)};';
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
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_BIN||undefined,args:["--disable-dev-shm-usage"]});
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
  await name.fill("../not-a-name");
  await button("Apply environment").click();
  assert.equal(await name.evaluate(node=>node.validity.valid),false);
  await name.fill("global");
  await button("Apply environment").click();
  assert.equal(await name.evaluate(node=>node.validity.valid),false);
  await name.fill("Team_One-2");
  await button("Apply environment").click();
  assert.deepEqual(await page.evaluate(()=>fixture.defaults("wsl2").installTarget),{kind:"named",name:"Team_One-2"});
  assert.deepEqual(await page.evaluate(()=>fixture.defaults("linux").installTarget),{kind:"managedGlobal"});
  await page.reload();
  assert.equal(await select("Runtime target").inputValue(),"wsl2");
  assert.equal(await select("Benchmark to preselect").inputValue(),"gemm");
  assert.equal(await name.inputValue(),"Team_One-2");
  await button("Restart this guide").focus();
  await page.keyboard.press("Enter");
  assert.equal(await button("Cancel").evaluate(node=>node===document.activeElement),true);
  await page.keyboard.press("Escape");
  assert.equal(await button("Restart this guide").evaluate(node=>node===document.activeElement),true);
  assert.deepEqual(await hostActions(),[]);
  await button("Restart this guide").click();
  await button("Restart guide").click();
  assert.deepEqual(await page.evaluate(()=>[fixture.guide.wsl2.step,fixture.guide["windows-native"].step]),[0,2]);
  await button("Undo guide restart").click();
  assert.equal(await page.evaluate(()=>fixture.guide.wsl2.step),1);
  await button("Review reset").click();
  await button("Restore defaults").click();
  assert.equal(await select("Runtime target").inputValue(),"wsl2");
  assert.equal(await select("Motion").inputValue(),"system");
  assert.equal(await select("Verification mode").inputValue(),"core");
  assert.equal(await page.evaluate(()=>fixture.guide.wsl2.step),1);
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
