// Review-only AMD framework candidates from the native backend. No invoke,
// download, shell, path, permission or install action is reachable from this panel.
const variants=Object.freeze({
  linux:Object.freeze({rocm:"7.14.1",torch:"2.12.0",vision:"0.27.0",audio:"2.11.0",tag:"linux_x86_64",abis:["cp312","cp313"],
    index:"https://repo.amd.com/rocm/whl-multi-arch/",table:"https://rocm.docs.amd.com/en/docs-7.14.1/about/release-notes.html#ai-ecosystem-support"}),
  windows:Object.freeze({rocm:"10.2.0",torch:"2.15.0",vision:"0.29.2",audio:"2.11.1",tag:"win_amd64",abis:["cp313"],
    index:"https://stable.repo.amd.com/rocm/pytorch/whl-next/",table:"https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html#ai-ecosystem-support"}),
});
const guide="https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html";
const targets=["gfx1100","gfx1030"];
export function validFrameworkReview(review,platform){
  const spec=variants[platform];
  if(!spec||!review||review.schema!==1||review.platform!==platform||
    review.reviewedOn!=="2026-12-27"||review.catalogRocm!=="7.14.1"||review.catalogTorch!=="2.13.0"||
    review.catalogTriton!=="3.7.0"||review.observedIndex!==spec.index||review.vendorFrameworkTable!==spec.table||
    review.vendorSetupGuide!==guide||review.selectorSource!=="rocm-"+spec.rocm+".tar.gz"||
    !Array.isArray(review.candidates)||review.candidates.length!==targets.length*spec.abis.length)return false;
  const ids=new Set();
  for(const c of review.candidates){
    if(!c||!targets.includes(c.gpuArch)||!spec.abis.includes(c.pythonAbi)||
      c.id!==platform+"-"+c.gpuArch+"-"+c.pythonAbi||ids.has(c.id)||
      c.rocm!==spec.rocm||c.torch!==spec.torch||c.torchvision!==spec.vision||c.torchaudio!==spec.audio||
      c.installAvailable!==false||c.runtimeVerified!==false||c.hardwareVerified!==false||c.artifactEvidence!=="listedUnsealed")return false;
    const omitted=platform==="windows"&&c.gpuArch==="gfx1030";
    if(c.vendorSupport!==(omitted?"outsideWindowsFrameworkTable":"architectureListed")||
      c.admission!==(omitted?"vendorFrameworkMismatch":"unsealedWheelhouse"))return false;
    const abi=c.pythonAbi+"-"+c.pythonAbi,visionAbi=platform==="linux"?abi:"py3-none";
    const wheel=(name,v,a)=>name+"-"+v+"+rocm"+spec.rocm+"-"+a+"-"+spec.tag+".whl";
    const expected=[wheel("torch",spec.torch,abi),wheel("torchvision",spec.vision,visionAbi),
      wheel("torchaudio",spec.audio,visionAbi),wheel("amd_torch_device_"+c.gpuArch,spec.torch,abi),
      wheel("amd_torchvision_device_"+c.gpuArch,spec.vision,visionAbi)];
    if(!Array.isArray(c.artifactNames)||c.artifactNames.length!==expected.length||
      !expected.every((file,i)=>c.artifactNames[i]===file))return false;
    ids.add(c.id);
  }
  return true;
}

export function frameworkReviewPanel(doc,review,platform){
  const el=(tag,copy)=>{const node=doc.createElement(tag);if(copy!==undefined)node.textContent=copy;return node;};
  const panel=el("details");panel.className="surface summary";panel.dataset.coreFrameworkReview="";
  panel.append(el("summary","Review AMD PyTorch recipes"));
  if(!validFrameworkReview(review,platform)){
    panel.append(el("p","This build has no verified recipe-review record for this target. No package is offered."));
    return panel;
  }
  panel.append(el("p","Choose a GPU architecture and Python ABI for a separate PyTorch environment. These are dated publisher listings, not a downloaded wheelhouse or a test of this PC."),
    el("p",platform==="linux"?
      "The CLI catalog remains ROCm 7.14.1, PyTorch 2.13.0 and Triton 3.7.0. The selected PyTorch ROCm 7.14 index did not list 2.13.0; AMD documents this separate 7.14.1 / 2.12.0 tuple.":
      "The native ROCm 10.2 SDK and the PyTorch wheel runtime are separate. The Linux CLI catalog is unchanged."),
    el("p","Rusty Llama's pinned release and its ROCm dependency, existing Python environments, drivers and system configuration stay unchanged."));
  for(const c of review.candidates){
    const choice=el("details");choice.dataset.frameworkCandidate=c.id;
    choice.setAttribute("name","core-framework-choice");
    choice.append(el("summary",c.gpuArch+" · "+(c.pythonAbi==="cp312"?"CPython 3.12":"CPython 3.13")+
      " · Torch "+c.torch+" / ROCm "+c.rocm));
    choice.append(el("p",c.vendorSupport==="architectureListed"?
      "AMD lists this architecture for the reviewed generation. Exact GPU model, OS, driver, ABI and loaded libraries need verification.":
      "The publisher lists a gfx1030 device overlay, but AMD does not list gfx1030 for Windows PyTorch 2.15 on ROCm 10.2. Artifact availability does not establish support."),
      el("p",c.admission==="vendorFrameworkMismatch"?"No install route offered because this combination is outside the published framework table.":
        "Installation not available yet: the complete matching binary dependency wheelhouse must be sealed, including a separately built and reviewed runtime selector. No source build will run on your PC."),
      el("p","Readiness: not tested. Existing package records, if present, do not prove that this recipe can import or execute on the selected GPU."));
    const packageList=el("details");packageList.append(el("summary","Exact published package names"));
    const files=el("ul");
    for(const f of c.artifactNames){const item=el("li");item.append(el("code",f));files.append(item);}
    packageList.append(files,el("p","Listed selector source: "+review.selectorSource+". These five binary names are not a complete dependency closure or verified hashes."));
    choice.append(packageList);panel.append(choice);
  }
  const evidence=el("details");evidence.append(el("summary","Verification required before installation or readiness"));
  const steps=el("ol");
  for(const copy of ["Confirm the exact board, operating system, driver and local Python ABI against the vendor support matrix.",
    "Seal the complete immutable wheelhouse with hashes, including the correct device overlay, shared/runtime components and compatible dependencies. Do not use a CPU package or silently change Triton.",
    "Install offline into a new named environment under ordinary user authority after explicit recipe review.",
    "Verify exact mapped AMD runtime libraries, torch.version.hip, the selected GPU, and finite forward/backward numeric results with device synchronization. Import alone is insufficient."]){steps.append(el("li",copy));}
  evidence.append(steps,el("p","Publisher listing reviewed "+review.reviewedOn+": "+review.observedIndex),
    el("p","Vendor framework table: "+review.vendorFrameworkTable),el("p","Vendor setup guide: "+review.vendorSetupGuide));
  panel.append(evidence);
  return panel;
}
