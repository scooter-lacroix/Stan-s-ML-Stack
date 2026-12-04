// Real renderer and keyboard inputs. The typed bridge fixture never installs software.
import assert from "node:assert/strict";
import {createServer} from "node:http";
import {readFile,mkdir} from "node:fs/promises";
import {createRequire} from "node:module";
import {fixtureBrowserOptions} from "./chromium-sandbox.mjs";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const ui=fileURLToPath(new URL("../../ui/",import.meta.url));
const server=createServer(async (request,response)=>{
  const name=request.url==="/"?"index.html":request.url?.slice(1);
  if (!name || !/^[a-z0-9-]+\.(?:html|mjs|css|svg)$/.test(name)) return response.writeHead(404).end();
  try {
    const body=await readFile(join(ui,name));
    const type={html:"text/html",mjs:"text/javascript",css:"text/css",svg:"image/svg+xml"}[name.split(".").at(-1)];
    response.writeHead(200,{"Content-Type":type,"Content-Security-Policy":"default-src 'self'; object-src 'none'; base-uri 'none'"}).end(body);
  } catch { response.writeHead(404).end(); }
});
const engine=process.env.PLAYWRIGHT_ENGINE||"chromium";
const { [engine]:browserType }=createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright");
const browser=await browserType.launch(fixtureBrowserOptions(engine));
await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
const origin="http://127.0.0.1:"+server.address().port;
const output=process.env.QA_OUTPUT;
const titles=["Choose where to run","Check this PC","Review native setup","Verify and discover software"];
const sdk={id:"hip-sdk",name:"Windows HIP SDK fixture",category:"Foundation",version:"7.2",
  summary:"Native fixture recipe",source:"Publisher fixture",downloadBytes:1200,scope:"Current user only.",
  installLabel:"Install Windows HIP SDK fixture",verification:"Checks the native runtime."};
const target=page=>page.getByRole("combobox",{name:"Execution target",exact:true});
const step=page=>page.getByRole("combobox",{name:/^Guide step [1-4] of 4$/});
const button=(page,name)=>page.getByRole("button",{name,exact:true});
const heading=(page,name)=>page.getByRole("heading",{name,exact:true});
const selectedTitle=page=>page.locator("#guide-step-title");
const calls=page=>page.evaluate(()=>window.guideFixtureCalls);

async function open(width,height,extra={}) {
  const page=await browser.newPage({viewport:{width,height},reducedMotion:"reduce",...extra});
  page.setDefaultTimeout(6000);
  if (process.env.AXE_CORE) await page.addInitScript({path:process.env.AXE_CORE});
  await page.addInitScript(({sdk})=>{
    let wslView=1;
    window.guideFixtureCalls=[];
    window.__TAURI__={core:{Channel:class {},invoke:async (command,request)=>{
      window.guideFixtureCalls.push(command);
      if (command==="startup") return {
        platform:"windows",wslView,sandbox:"native",version:"0.1.0",smokeRequired:false,catalog:[],
        windowsNative:{schema:1,components:[sdk]},runtime:{available:null,detail:"Not checked yet"},
        capabilities:{terminal:false,cargo:false}
      };
      if (command==="ui_ready") return null;
      if (command==="wsl_disconnect") {
        if (request?.wslView!==wslView) throw Error("The Guide did not send the current WSL scope.");
        return new Promise(resolve=>{window.finishGuideDisconnect=()=>{
          delete window.finishGuideDisconnect;
          resolve(++wslView);
        };});
      }
      if (command==="windows_native_discover") return new Promise(resolve=>{
        window.finishGuideDiscovery=()=>resolve({components:[{id:sdk.id,status:"notInstalled",detail:"No fixture version found."}]});
      });
      if (command==="windows_native_apply") throw Error("Guide must not execute a cancelled install: "+request?.id);
      throw Error("Unexpected bridge call: "+command);
    }}};
  },{sdk});
  await page.goto(origin+"/#guide");
  await heading(page,titles[0]).waitFor();
  await target(page).waitFor();
  return page;
}

const focused=locator=>locator.evaluate(node=>node===document.activeElement);
async function measure(page) {
  return page.evaluate(()=>{
    const box=selector=>{
      const node=document.querySelector(selector);
      if (!node) return null;
      const {top,bottom,width,height}=node.getBoundingClientRect();
      return Object.fromEntries(Object.entries({top,bottom,width,height}).map(([key,value])=>[key,Math.round(value*10)/10]));
    };
    return {viewport:[innerWidth,innerHeight],scrollY,overflow:document.documentElement.scrollWidth>innerWidth,
      title:box("#guide-step-title"),instruction:box(".guide-card > p.quiet"),target:box("#windows-execution-target"),
      next:box('.guide-card [data-native-action="step"][data-native-id="1"]')};
  });
}
async function audit(page) {
  if (process.env.AXE_CORE) {
    const violations=await page.evaluate(async()=>(await window.axe.run()).violations.map(
      item=>[item.id,item.nodes.map(node=>node.target)]));
    assert.deepEqual(violations,[]);
  }
}

async function expectJump(page,key,index) {
  const picker=step(page);
  await picker.focus();
  await page.keyboard.press(key);
  await heading(page,titles[index]).waitFor();
  assert.equal(await focused(selectedTitle(page)),true);
  assert.equal(await picker.inputValue(),String(index));
}

try {
  if (output) await mkdir(output,{recursive:true});
  const compact=await open(600,480);
  const positions=await measure(compact);
  console.log(JSON.stringify({engine,positions}));
  if (output) await compact.screenshot({path:join(output,engine+"-windows-guide-600.png")});
  if (!process.env.QA_MEASURE_ONLY) {
    assert.equal(positions.scrollY,0);
    assert.equal(positions.overflow,false);
    for (const key of ["instruction","target","next"]) assert.ok(positions[key].top>=0&&positions[key].bottom<=480,
      key+" must fit before scrolling: "+JSON.stringify(positions));
    assert.equal(await target(compact).inputValue(),"native");
    assert.deepEqual(await step(compact).locator("option").allTextContents(),titles);
    assert.equal(await compact.getByRole("list",{name:"Native Windows guide steps",exact:true}).count(),0);
    assert.deepEqual(await calls(compact),["startup"]);
    await audit(compact);
    await compact.locator("#view").focus();
    for (const locator of [step(compact),button(compact,"Pause guide"),target(compact),button(compact,"Continue")]) {
      await compact.keyboard.press("Tab");
      assert.equal(await focused(locator),true);
    }
    await expectJump(compact,"ArrowDown",1);
    await button(compact,"Check this PC").click();
    await compact.getByText("Checking this PC…",{exact:true}).first().waitFor();
    assert.equal((await calls(compact)).filter(call=>call==="windows_native_discover").length,1);
    await compact.evaluate(()=>window.finishGuideDiscovery());
    await compact.locator(".guide-card").getByText("Native discovery complete",{exact:true}).waitFor();
    await expectJump(compact,"ArrowDown",2);
    await compact.getByRole("button",{name:"Browse native components",exact:true}).waitFor();
    await button(compact,"Install Windows HIP SDK fixture").press("Enter");
    await compact.getByRole("dialog",{name:"Review native install",exact:true}).waitFor();
    await compact.keyboard.press("Escape");
    assert.equal(await focused(button(compact,"Install Windows HIP SDK fixture")),true);
    assert.equal((await calls(compact)).includes("windows_native_apply"),false);
    await expectJump(compact,"End",3);
    await button(compact,"Go to native checks").waitFor();
    await button(compact,"Verify Windows HIP SDK fixture").waitFor();
    await button(compact,"Finish guide").waitFor();
    await expectJump(compact,"Home",0);
    await target(compact).focus();
    await compact.keyboard.press("End");
    await heading(compact,"Choose where your tools run").waitFor();
    assert.equal(await target(compact).inputValue(),"wsl2");
    await compact.waitForFunction(()=>!document.getElementById("windows-execution-target")?.disabled);
    await target(compact).focus();
    await compact.keyboard.press("Home");
    await compact.waitForFunction(()=>typeof window.finishGuideDisconnect==="function");
    await heading(compact,"Choose where your tools run").waitFor();
    assert.equal(await target(compact).inputValue(),"wsl2","Do not present Windows until WSL disconnection is acknowledged.");
    assert.equal(await target(compact).isDisabled(),true);
    await compact.evaluate(()=>window.finishGuideDisconnect());
    await heading(compact,titles[0]).waitFor();
    assert.equal(await target(compact).inputValue(),"native");
    const targetCalls=await calls(compact);
    assert.equal(targetCalls.filter(call=>call==="wsl_disconnect").length,1);
    assert.equal(targetCalls.some(call=>call==="wsl_request_connection"||call==="probe_runtime"),false,
      "Browsing either target must not start or review a guest.");
    // Same second-lesson pause as the installed compact UIA qualification.
    await expectJump(compact,"ArrowDown",1);
    await button(compact,"Pause guide").press("Enter");
    const resume=compact.getByRole("link",{name:"Resume guided setup",exact:true});
    await resume.waitFor();
    assert.equal(await resume.evaluate(link => link.getAttribute("aria-describedby").split(/\s+/).map(
      id=>document.getElementById(id)?.textContent).join(" ")),"2 of 4 steps");
    await resume.focus();
    await compact.keyboard.press("Enter");
    await heading(compact,titles[1]).waitFor();
    assert.equal(await step(compact).inputValue(),"1");
    assert.deepEqual(await calls(compact),targetCalls,"Pausing and resuming only change local Guide progress.");
    await compact.close();

    const narrow=await open(300,480,{deviceScaleFactor:2,...(engine==="chromium"?{forcedColors:"active"}:{})});
    await narrow.evaluate(()=>document.documentElement.style.fontSize="200%");
    // Native selects have a long intrinsic option width. Runner system fonts
    // and a magnified profile must both fit without hiding document overflow.
    for (const family of ["", "DejaVu Sans", "monospace"]) {
      const geometry=await narrow.evaluate(f=>{
        document.documentElement.style.fontFamily=f;
        const b=selector=>document.querySelector(selector).getBoundingClientRect();
        const brand=b(".chrome .brand"), scope=b(".chrome-scope"), box=b(".guide-card"), control=b("#windows-execution-target");
        return {scroll:document.documentElement.scrollWidth,viewport:innerWidth,brand:brand.width,
          overlap:brand.right>scope.left+.5 && scope.right>brand.left+.5 && brand.bottom>scope.top+.5 && scope.bottom>brand.top+.5,
          controlRight:control.right,availableRight:box.right};
      },family);
      assert.ok(geometry.scroll<=geometry.viewport && geometry.brand>0 && !geometry.overlap
        && geometry.controlRight<=geometry.availableRight+.5,JSON.stringify({family,geometry}));
    }
    await narrow.evaluate(()=>document.documentElement.style.fontFamily="");
    assert.equal((await measure(narrow)).overflow,false);
    assert.equal(await target(narrow).inputValue(),"native");
    await expectJump(narrow,"End",3);
    assert.equal((await measure(narrow)).overflow,false);
    await button(narrow,"Finish guide").scrollIntoViewIfNeeded();
    assert.equal(await button(narrow,"Finish guide").isVisible(),true);
    await audit(narrow);
    if (output) await narrow.screenshot({path:join(output,engine+"-windows-guide-300-large-type.png")});
    await narrow.close();

    const wide=await open(1440,900);
    const list=wide.getByRole("list",{name:"Native Windows guide steps",exact:true});
    await list.waitFor();
    assert.equal(await step(wide).count(),0);
    assert.deepEqual(await list.getByRole("button").allTextContents(),titles.map((name,index)=>"0"+(index+1)+name));
    await list.getByRole("button",{name:/Check this PC/}).press("Enter");
    await heading(wide,titles[1]).waitFor();
    assert.equal(await focused(selectedTitle(wide)),true);
    assert.equal(await list.getByRole("button",{name:/Check this PC/}).getAttribute("aria-current"),"step");
    assert.equal((await measure(wide)).overflow,false);
    await audit(wide);
    await wide.close();
    console.log("Windows default guide compact/wide, scopes, and trusted keyboard passed");
  } else await compact.close();
} finally {
  await browser.close();
  await new Promise(resolve=>server.close(resolve));
}
