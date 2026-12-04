// Compare real keyboard input against the unoptimized renderer, not paint or display FPS.
// Usage: PLAYWRIGHT_MODULE=/path/to/playwright CHROMIUM_BIN=/path/to/chrome node desktop/tests/ui/catalog-perf.mjs BASELINE_REF
import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {readFile,readdir} from "node:fs/promises";
import {createServer} from "node:http";
import {createRequire} from "node:module";
import {fixtureBrowserOptions,verifyLinuxChromiumSandbox} from "./chromium-sandbox.mjs";

const [baselineRef,...extra] = process.argv.slice(2);
if (!baselineRef || !/^[A-Za-z0-9][A-Za-z0-9.-]*(?:\/[A-Za-z0-9._-]+)*$/.test(baselineRef) || extra.length) {
  throw new Error("Pass one baseline Git ref that predates the catalog optimization.");
}
const root = new URL("../../../",import.meta.url);
const manifest = JSON.parse(await readFile(new URL("rusty-stack/src/core/fixtures/baseline_manifest.json",root),"utf8"));
const catalog = manifest.components.map(item => ({
  id:item.id, version:item.version, category:item.category, validationTier:item.validation_tier,
  dependencies:item.dependencies ?? [], exclusiveGroup:item.exclusive_group ?? "", minRocmVersion:item.min_rocm_version ?? ""
}));
const safeAsset = name => /^[a-z0-9-]+\.(?:html|css|mjs|svg)$/.test(name);
const baselineFiles=execFileSync("git",["ls-tree","--name-only",baselineRef+":desktop/ui"],{cwd:root,encoding:"utf8"}).trim().split("\n").filter(safeAsset);
const mime={"html":"text/html","css":"text/css","mjs":"text/javascript","svg":"image/svg+xml"};
const assets=new Map();
for (const name of baselineFiles) assets.set("/baseline/"+name,execFileSync("git",["show",baselineRef+":desktop/ui/"+name],{cwd:root}));
for (const file of await readdir(new URL("desktop/ui/",root),{withFileTypes:true})) {
  if (file.isFile()&&safeAsset(file.name)) assets.set("/candidate/"+file.name,await readFile(new URL("desktop/ui/"+file.name,root)));
}
const server = createServer((req,res) => {
  const asset = req.url.endsWith("/") ? req.url + "index.html" : req.url;
  const bytes = assets.get(asset);
  if (!bytes) return res.writeHead(404).end();
  res.writeHead(200,{"Content-Type":mime[asset.split(".").at(-1)],"Content-Security-Policy":"default-src 'self'"}).end(bytes);
});
const {chromium} = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || "playwright");
const browser = await chromium.launch(fixtureBrowserOptions());
try {
  await new Promise((resolve,reject) => server.listen(0,"127.0.0.1",resolve).once("error",reject));
  const pages = new Map();
  async function exercise(page,cycles) {
    for (let i = 0; i < cycles; i++) {
      await page.keyboard.type("ROCm");
      await page.keyboard.press("Control+a");
      await page.keyboard.press("Backspace");
    }
  }
  for (const variant of ["baseline","candidate"]) {
    const page = await browser.newPage({viewport:{width:1180,height:790},reducedMotion:"reduce"});
    pages.set(variant,page);
    await page.addInitScript(catalog => {
      window.__TAURI__ = {core:{invoke: async command => {
        switch (command) {
          case "startup": return {platform:"linux",sandbox:"native",version:"0.4.1",catalog,runtime:{available:null,detail:"Not checked"},capabilities:{}};
          case "probe_runtime": return {target:{kind:"linux"},runtime:{available:true,detail:"Rusty Stack CLI detected."},capabilities:{terminal:true,cargo:true}};
          case "ui_ready": return null;
          default: throw new Error("Unexpected fixture command: " + command);
        }
      }}};
    },catalog);
    await page.goto("http://127.0.0.1:" + server.address().port + "/" + variant + "/#components");
    await page.getByRole("button",{name:"CLI detected"}).waitFor();
  }
  // Verify this fixture browser's owned renderers before keyboard work. This
  // is not a witness for an installed WebView or another browser launch.
  const sandbox=process.platform==="linux"?await verifyLinuxChromiumSandbox(browser):null;
  for (const page of pages.values()) {
    await page.getByRole("searchbox",{name:"Search components"}).focus();
    await exercise(page,4);
    await page.evaluate(() => {
      const counts = {insertedNodes:0,removedNodes:0,visibilityWrites:0};
      const inputMs = [];
      let inputStart = 0;
      const grid = document.getElementById("catalog-list");
      new MutationObserver(records => {
        for (const record of records) {
          if (record.type === "attributes") counts.visibilityWrites++;
          else if (record.target === grid) {
            counts.insertedNodes += record.addedNodes.length;
            counts.removedNodes += record.removedNodes.length;
          }
        }
      }).observe(grid,{childList:true,attributes:true,attributeFilter:["hidden"],subtree:true});
      document.addEventListener("input",event => {
        if (event.target.id === "catalog-search") inputStart = performance.now();
      },true);
      document.addEventListener("input",event => {
        if (event.target.id === "catalog-search") inputMs.push(performance.now() - inputStart);
      });
      window.catalogMeasurements = {counts,inputMs};
    });
  }
  // Alternate blocks to reduce ordering effects. Each input is real browser
  // keyboard dispatch, not a direct call into either renderer.
  for (const variant of ["baseline","candidate","candidate","baseline"]) {
    const page = pages.get(variant);
    await page.bringToFront();
    await exercise(page,16);
  }
  const results = {};
  for (const [variant,page] of pages) {
    const {counts,inputMs} = await page.evaluate(() => window.catalogMeasurements);
    assert.equal(inputMs.length,160);
    inputMs.sort((left,right) => left - right);
    const pct = fraction => inputMs[Math.ceil(inputMs.length * fraction) - 1];
    results[variant] = {...counts,samples:inputMs.length,eventHandlerMs:{p50:pct(.5),p95:pct(.95),p99:pct(.99),max:inputMs.at(-1)}};
  }
  assert.ok(results.baseline.removedNodes > 0,"baseline must reproduce the original tree rebuild");
  assert.equal(results.candidate.removedNodes,0,"filtering must not detach mounted cards");
  assert.equal(results.candidate.insertedNodes,0,"filtering must not recreate mounted cards");
  console.log(JSON.stringify({baselineRef,engine:browser.version(),sandbox,workload:"16 × ROCm then Ctrl+A, Backspace, per block; 2 blocks per variant",results,
    scope:"Headless Chromium input capture-to-bubble only, no layout/paint/compositor or native frame-rate claim"},null,2));
} finally {
  await browser.close();
  server.close();
}

