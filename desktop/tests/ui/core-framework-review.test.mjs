import test from "node:test";
import assert from "node:assert/strict";
import {validFrameworkReview,frameworkReviewPanel} from "../../ui/core-framework-review.mjs";

function fixture(host){
  const linux=host==="linux",rocm=linux?"7.14.1":"10.2.0",torch=linux?"2.12.0":"2.15.0";
  const vision=linux?"0.27.0":"0.29.2",audio=linux?"2.11.0":"2.11.1";
  const candidates=[];
  for(const gpuArch of ["gfx1100","gfx1030"]){
    for(const pythonAbi of linux?["cp312","cp313"]:["cp313"]){
      const abi=pythonAbi+"-"+pythonAbi,visionAbi=linux?abi:"py3-none";
      const wheel=(n,v,a)=>n+"-"+v+"+rocm"+rocm+"-"+a+"-"+(linux?"linux_x86_64":"win_amd64")+".whl";
      const omitted=!linux&&gpuArch==="gfx1030";
      candidates.push({id:host+"-"+gpuArch+"-"+pythonAbi,gpuArch,pythonAbi,rocm,torch,torchvision:vision,torchaudio:audio,
        vendorSupport:omitted?"outsideWindowsFrameworkTable":"architectureListed",
        admission:omitted?"vendorFrameworkMismatch":"unsealedWheelhouse",
        artifactEvidence:"listedUnsealed",installAvailable:false,runtimeVerified:false,hardwareVerified:false,
        artifactNames:[wheel("torch",torch,abi),wheel("torchvision",vision,visionAbi),wheel("torchaudio",audio,visionAbi),
          wheel("amd_torch_device_"+gpuArch,torch,abi),wheel("amd_torchvision_device_"+gpuArch,vision,visionAbi)]});
    }
  }
  return {schema:1,platform:host,reviewedOn:"2026-12-27",catalogRocm:"7.14.1",catalogTorch:"2.13.0",catalogTriton:"3.7.0",
    observedIndex:linux?"https://repo.amd.com/rocm/whl-multi-arch/":"https://stable.repo.amd.com/rocm/pytorch/whl-next/",
    vendorFrameworkTable:"https://rocm.docs.amd.com/en/docs-"+rocm+"/about/release-notes.html#ai-ecosystem-support",
    vendorSetupGuide:"https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html",
    selectorSource:"rocm-"+rocm+".tar.gz",candidates};
}

test("only exact platform and ABI recipe review tuples may be shown; no readiness or installation claim is admitted",()=>{
  for(const host of ["linux","windows"]){
    const good=fixture(host);
    assert.equal(validFrameworkReview(good,host),true);
    assert.equal(validFrameworkReview(good,host==="linux"?"windows":"linux"),false);
    for(const mutate of [
      x=>x.catalogTorch="2.15.0",x=>x.reviewedOn="future",x=>x.selectorSource="/tmp/rocm.tar.gz",
      x=>x.candidates[0].installAvailable=true,x=>x.candidates[0].runtimeVerified=true,x=>x.candidates[0].hardwareVerified=true,
      x=>x.candidates[0].artifactEvidence="verified",x=>x.candidates[0].pythonAbi="cp314",
      x=>x.candidates[0].artifactNames[0]="../fake.whl",x=>x.candidates[0].artifactNames.reverse(),
      x=>x.candidates[1]=x.candidates[0],x=>x.candidates.pop(),
      x=>x.observedIndex="https://unreviewed.invalid/",x=>x.candidates[0].vendorSupport="artifactOnly",
    ]){
      const bad=structuredClone(good);mutate(bad);assert.equal(validFrameworkReview(bad,host),false);
    }
  }
  const win=fixture("windows");
  win.candidates[1].vendorSupport="architectureListed";win.candidates[1].admission="unsealedWheelhouse";
  assert.equal(validFrameworkReview(win,"windows"),false);
  assert.equal(validFrameworkReview(null,"linux"),false);
});

// A tiny DOM-shaped fixture checks the structural/read-only contract. It
// does not claim browser, accessibility technology, or installed app QA.
function node(tag){
 const n={tag,children:[],textContent:"",dataset:{},attrs:{},append(...children){this.children.push(...children);},setAttribute(k,v){this.attrs[k]=v;}};
 return n;
}
function flatten(n){return [n,...n.children.flatMap(flatten)];}
test("review panel provides discrete selectable disclosures and no operation controls",()=>{
  for(const host of ["linux","windows"]){
    const data=fixture(host),panel=frameworkReviewPanel({createElement:node},data,host);
    const nodes=flatten(panel),choices=nodes.filter(n=>n.dataset.frameworkCandidate);
    assert.equal(choices.length,data.candidates.length);
    assert.ok(choices.every(n=>n.tag==="details"&&n.attrs.name==="core-framework-choice"));
    assert.ok(nodes.every(n=>!["button","form","input","a","iframe","script"].includes(n.tag)));
    const text=nodes.map(n=>n.textContent).join(" ");
    assert.match(text,/not a downloaded wheelhouse|not tested/i);
    assert.match(text,/Rusty Llama's pinned release/);
    if(host==="windows")assert.match(text,/does not list gfx1030/);
    else assert.match(text,/did not list 2.13.0/);
    const invalid=frameworkReviewPanel({createElement:node},{schema:1},host);
    assert.match(flatten(invalid).map(n=>n.textContent).join(" "),/No package is offered/);
    assert.equal(flatten(invalid).filter(n=>n.dataset.frameworkCandidate).length,0);
  }
});
