// Actual bundled Windows-renderer entry point, with an inert typed IPC fixture.
import assert from "node:assert/strict";
import {createServer} from "node:http";
import {readFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {fixtureBrowserOptions} from "./chromium-sandbox.mjs";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const ui=fileURLToPath(new URL("../../ui/",import.meta.url));
const types={html:"text/html",mjs:"text/javascript",css:"text/css",svg:"image/svg+xml"};
const server=createServer(async (request,response)=>{
  const name=request.url==="/"?"index.html":request.url?.slice(1);
  if (!/^[a-z0-9-]+\.(?:html|mjs|css|svg)$/.test(name??"")) return response.writeHead(404).end();
  try {
    const bytes=await readFile(join(ui,name));
    response.writeHead(200,{"Content-Type":types[name.split(".").at(-1)],
      "Content-Security-Policy":"default-src 'self'; object-src 'none'; base-uri 'none'"}).end(bytes);
  } catch { response.writeHead(404).end(); }
});
const engine=process.env.PLAYWRIGHT_ENGINE||"chromium";
const {[engine]:browserType}=createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright");
const browser=await browserType.launch(fixtureBrowserOptions(engine));
await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
const origin="http://127.0.0.1:"+server.address().port;

const source="https://github.com/3zwr1/AMD-NR---OptiScaler/releases/tag/Alpha0.3.5.8.30";
const reason="Launcher 0.3.5.129 is no longer offered in the pinned publisher release. Rusty Stack does not install an unreviewed replacement.";
const launcher={id:"amd-nr-launcher",name:"AMD NR Launcher",category:"Gaming",version:"0.3.5.129",
  source,summary:"Original standalone launcher fixture.",downloadBytes:78_790_064,
  installLabel:"Install original launcher", // Positive label does not override refusal.
  installAvailability:{state:"unavailable",reason},scope:"Per-user launcher only.",
  verification:"Checks original version without launching it."};
const sdk={id:"rocm",name:"AMD ROCm SDK",category:"Foundation",version:"10.2.0",
  source:"https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html",downloadBytes:5_617_984_006,
  installLabel:"Install ROCm SDK",scope:"Per-user SDK only.",verification:"Checks the managed SDK."};
const generation="generation-0123456789ABCDEF";
const location="C:/Fixture/Managed launcher";

async function exercise(width,managed) {
  const page=await browser.newPage({viewport:{width,height:width===600?480:850},reducedMotion:"reduce"});
  const errors=[];
  page.on("pageerror",error=>errors.push(String(error)));
  page.setDefaultTimeout(6000);
  if (process.env.AXE_CORE) await page.addInitScript({path:process.env.AXE_CORE});
  await page.addInitScript(({launcher,sdk,managed,generation,location})=>{
    const calls=window.fixtureCalls=[];
    window.__TAURI__={core:{Channel:class {},invoke:async (command,args)=>{
      switch(command) {
        case "startup":
          return {platform:"windows",sandbox:"native",version:"fixture",smokeRequired:false,
            catalog:[],windowsNative:{schema:1,components:[launcher,sdk]},
            runtime:{available:null,detail:"Not checked yet"},capabilities:{terminal:false,cargo:false}};
        case "windows_native_discover":
          return {components:[managed?{id:launcher.id,status:"present",selectionRevision:"initial",detail:"Managed original release fixture.",
            location,managedGeneration:generation}:{id:launcher.id,status:"notInstalled"},{id:sdk.id,status:"notInstalled"}]};
        case "windows_native_apply": {
          const {id,operation,generation:reviewed,selectionRevision,jobId}=args.request;
          if (!/^[0-9a-f]{32}$/.test(jobId ?? "")) throw Error("Missing native operation ID");
          if (selectionRevision !== (operation==="remove" ? "initial" : undefined))
            throw Error("Wrong active selection revision");
          calls.push(operation==="remove"
            ? {id,operation,generation:reviewed,selectionRevision}
            : {id,operation,generation:reviewed});
          if (!managed||id!==launcher.id||reviewed!==generation||!["verify","remove"].includes(operation))
            throw Error("No installer or unrelated operation may run");
          return {ok:true,managedGeneration:generation,location,detail:"Synthetic maintenance fixture."};
        }
        default: throw Error("Unexpected native fixture call: "+command);
      }
    }}};
  },{launcher,sdk,managed,generation,location});
  try {
    await page.goto(origin+"/#components");
    await page.getByRole("button",{name:"Check this PC",exact:true}).click();
    await page.locator("#library-native-context").getByText("Native discovery complete",{exact:true}).waitFor();
    const row=page.getByRole("button",{name:launcher.name,exact:true});
    await row.click();
    const details=page.getByRole("region",{name:launcher.name,exact:true});
    await details.getByText(reason,{exact:true}).waitFor();
    await details.getByText(source,{exact:true}).waitFor();
    assert.equal(await details.getByRole("button",{name:launcher.installLabel,exact:true}).count(),0);
    assert.equal(await details.locator('[data-native-action="install"]').count(),0);
    assert.equal(await details.getByText("Download size",{exact:true}).count(),0);
    assert.match(await row.innerText(),/Install unavailable/);
    assert.match(await row.innerText(),managed?/Detected/:/Not installed/);
    if (process.env.AXE_CORE) {
      const violations=await page.evaluate(async()=>(await window.axe.run()).violations.map(
        item=>[item.id,item.nodes.map(node=>node.target)]));
      assert.deepEqual(violations,[]);
    }
    const verify=details.getByRole("button",{name:"Verify AMD NR Launcher",exact:true});
    const deactivate=details.getByRole("button",{name:"Deactivate AMD NR Launcher",exact:true});
    assert.equal(await verify.isEnabled(),managed);
    if (managed) {
      await verify.click();
      await details.getByText("Verification passed",{exact:true}).waitFor();
      await deactivate.click();
      const removal=page.getByRole("dialog",{name:"Review native removal"});
      await removal.getByText(generation,{exact:true}).waitFor();
      await removal.getByRole("button",{name:"Deactivate and keep files",exact:true}).click();
      await page.getByRole("region",{name:"Last native operation"}).getByText("Managed installation deactivated",{exact:true}).waitFor();
    } else {
      assert.equal(await deactivate.count(),0);
    }
    await page.getByRole("button",{name:sdk.name,exact:true}).click();
    await page.getByRole("button",{name:sdk.installLabel,exact:true}).click();
    const consent=page.getByRole("dialog",{name:"Review native install"});
    await consent.getByText(sdk.source,{exact:true}).waitFor();
    await page.keyboard.press("Escape");
    await consent.waitFor({state:"hidden"});
    assert.deepEqual(await page.evaluate(()=>window.fixtureCalls),managed?[
      {id:launcher.id,operation:"verify",generation},
      {id:launcher.id,operation:"remove",generation,selectionRevision:"initial"}
    ]:[]);
    assert.deepEqual(errors,[]);
  } finally { await page.close(); }
}

try {
  for (const [width,managed] of [[600,false],[600,true],[1440,false],[1440,true]])
    await exercise(width,managed);
  console.log(engine+": stale launcher cannot be installed; managed launcher maintenance and ROCm review still work (IPC fixture).");
} finally {
  await browser.close();
  await new Promise(resolve=>server.close(resolve));
}
