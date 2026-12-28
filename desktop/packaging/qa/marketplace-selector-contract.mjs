// Actual checked-out Marketplace renderer, reviewed public pointer facts and
// locally simulated typed IPC. No Hub retrieval, native-app claim or model files.
import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {readFile,readdir} from "node:fs/promises";
import {createRequire} from "node:module";
import {join} from "node:path";
import {fileURLToPath} from "node:url";

const here=fileURLToPath(new URL(".",import.meta.url));
const ui=fileURLToPath(new URL("../../ui/",import.meta.url));
const python=(code,input)=>JSON.parse(execFileSync("python3",["-B","-c",code],
  {cwd:here,input:JSON.stringify(input),encoding:"utf8",maxBuffer:65_536}));
const contract=python(`
import json
import marketplace_installed as m
print(json.dumps({"version":m.CONTRACT_VERSION,"repo":m.REPO,"revision":m.REVISION,
  "query":m.QUERY,"filter":m.FILTER_LABEL,"pins":m.VARIANTS}))
`,null);
assert.equal(contract.version,2);
const validate=receipt=>python(`
import json,sys
from marketplace_installed import capacity_receipt, displayed_size, listed_size_matches
sample=json.load(sys.stdin)
print(json.dumps({"capacity":capacity_receipt(sample["capacity"]),
  "rows":[listed_size_matches(read["listed"], pin[1])
          and read["file"]==pin[0] and read["sha256"]=="SHA-256: "+pin[2]
          and read["fileSize"]==displayed_size(pin[1])
          for read,pin in zip(sample["checked"],sample["pins"],strict=True)]}))
`,receipt);
const args=process.env.PLAYWRIGHT_ENGINE||"chromium";
const browser=await createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||"playwright")[args].launch(
  args==="chromium"?{executablePath:process.env.CHROMIUM_BIN||undefined,args:["--disable-dev-shm-usage"]}:{});
const assets=new Map();
for(const file of await readdir(ui)) {
  if(!/^[a-z0-9-]+\.(mjs|css)$/.test(file))continue;
  assets.set("/"+file,{body:await readFile(join(ui,file)),contentType:file.endsWith(".css")?"text/css":"text/javascript"});
}
assets.set("/",{contentType:"text/html",body:`<!doctype html><html lang="en"><head><meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1"><title>Marketplace selector fixture</title>
  <link rel="stylesheet" href="/app.css"><link rel="stylesheet" href="/model-catalog.css">
  <script type="module" src="/driver.mjs"></script></head><body><main id="view" class="view"></main></body></html>`});
assets.set("/driver.mjs",{contentType:"text/javascript",body:`
import {createModelCatalog} from "/model-catalog.mjs";
const {contract, capacity, collide}=window.selectors;
const variants=contract.pins.map(([name,bytes,sha256],index)=>({
  id:"variant-"+String(index+1).repeat(64),label:name.slice(0,-5),format:"gguf",
  bytes,files:[{name,bytes,sha256}],architecture:"qwen2",contextLength:32768,
  downloadable:false,reason:"This architecture is browse-only."
}));
if(collide){
  const a=variants[0];
  variants.push({...a,id:"variant-"+"9".repeat(64),label:"Unrelated fixture size collision",
    bytes:a.bytes+1,files:[{...a.files[0],name:"size-collision.gguf",bytes:a.bytes+1}]});
}
const {repo,revision,query}=contract;
const publicListing={repo,format:"gguf",access:"public",publisher:"bartowski",license:"apache-2.0"};
const nativeVariants=variants.map(v=>({variantId:v.id,weightBytes:v.bytes,
  ramFloorBytes:v.bytes+Math.floor(v.bytes/5)+512*1024*1024,downloadable:false}));
const calls=window.calls=[];
const app=createModelCatalog({channel:()=>({}),invoke(name,args){
  calls.push(name);
  if(name==="model_search"&&args.request.query===query)return {items:[publicListing],truncated:false};
  if(name==="model_inspect"&&args.request.repo===repo)return {...publicListing,revision,variants,truncated:false};
  if(name==="model_compare_variants"&&variants.some(v=>v.id===args.request.variantId))
    return {repo,revision,capacity,packaging:"nativeLinux",variants:nativeVariants};
  if(name==="model_recommend")throw {code:"unverified"};
  if(name==="model_list_owned")return {items:[],nextCursor:null};
  throw Error("Unexpected Marketplace fixture IPC");
}});
const view=document.querySelector("#view");
function route(){app.mount(view,location.hash==="#models"?"models":"marketplace");}
window.addEventListener("hashchange",route);
route();
`});

const origin="http://marketplace-selector-fixture.test";
const expected=[
  {basis:"hostAvailable",planningBytes:32*2**30},
  {basis:"systemAndProcessLimit",planningBytes:6*2**30},
  {basis:"unavailable",planningBytes:null}
];
const getButton=(scope,name)=>scope.getByRole("button",{name,exact:true});
const literal=(scope,name)=>scope.getByText(name,{exact:true});
const withinRow=node=>node.locator("xpath=ancestor::li[1]");
const noReview=async page=>assert.equal(await getButton(page,"Review download").count(),0);
try {
  for(const [index,capacity] of expected.entries()){
    const page=await browser.newPage({viewport:{width:index===1?600:1280,height:900}});
    const refused=[],errors=[];
    const collide=index===1;
    page.on("pageerror",error=>errors.push(error.message));
    await page.addInitScript(data=>{window.selectors=data;},{contract,capacity,collide});
    await page.route("**/*",route=>{
      const target=new URL(route.request().url());
      const asset=target.origin===origin&&assets.get(target.pathname);
      if(!asset){refused.push(target.origin);return route.abort();}
      return route.fulfill({...asset,headers:{"Content-Security-Policy":
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'none'; base-uri 'none'"}});
    });
    await page.goto(origin+"/#marketplace");
    const search=page.getByRole("searchbox",{name:"Search models"});
    await search.fill(contract.query);
    await getButton(page,"Find models").click();
    const listing=page.getByRole("button",{name:new RegExp("^"+contract.repo.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")+"(?: |$)")});
    await listing.click();
    await page.getByRole("heading",{name:contract.repo,exact:true}).waitFor();
    await literal(page,"Publisher, license and pinned source").click();
    await literal(page,contract.revision).waitFor();
    await literal(page,"apache-2.0").waitFor();
    const region=page.getByRole("region",{name:"Variant comparison"});
    let renderedCapacity;
    const checked=[];
    for(const [filename,,sha256] of contract.pins){
      await getButton(region,"Compare variants for this system").click();
      await getButton(region,"Close variant comparison").waitFor();
      const result=region.getByRole("status").filter({hasText:"A GGUF candidate still needs the pinned runtime"});
      await result.waitFor();
      renderedCapacity=await result.innerText();
      const filter=region.getByRole("checkbox",{name:contract.filter,exact:true});
      assert.equal(await filter.isDisabled(),capacity.basis==="unavailable");

      const choose=getButton(region,"Inspect "+filename.slice(0,-5));
      const row=withinRow(choose);
      await literal(row,"Browse only").waitFor();
      assert.equal(await row.getByText(/estimated RAM| download ·/).count(),0);
      const listed=await row.getByText(/ total listed file size$/).innerText();
      if(collide&&checked.length===0)assert.match(listed,/397,808,192 bytes/);
      await choose.click();
      await noReview(page);
      await literal(page,"Pinned file details (1)").click();
      const digest=literal(page,"SHA-256: "+sha256);
      await digest.waitFor();
      const pinRow=withinRow(digest);
      const file=await literal(pinRow,filename).innerText();
      const fileSize=await pinRow.getByText(/ MiB$/).innerText();
      checked.push({listed,file,sha256:await digest.innerText(),fileSize});
    }
    const validation=validate({capacity:renderedCapacity,pins:contract.pins,checked});
    assert.equal(validation.capacity?.basis,capacity.basis);
    assert.deepEqual(validation.rows,[true,true]);
    await page.getByRole("link",{name:"Open model library",exact:true}).click();
    await literal(page,"No managed model files are recorded here. Start by finding a model in the marketplace.").waitFor();
    assert.deepEqual(await page.evaluate(()=>window.calls.filter(command=>command!=="model_recommend")),
      ["model_search","model_inspect","model_compare_variants","model_compare_variants","model_list_owned"]);
    assert.deepEqual(refused,[]);
    assert.deepEqual(errors,[]);
    await page.close();
  }
  console.log(args+": Marketplace selector contract v2 verified in actual renderer for host, host+cgroup, and unknown capacity");
}finally{await browser.close();}
