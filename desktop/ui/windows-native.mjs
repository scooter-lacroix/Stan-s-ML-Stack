// Loaded only by the Windows workbench. Recipe IDs are backend verbs, not
// commands, paths or URLs; the Windows engine revalidates every operation.
import {banner,esc,frameDiagnosticsPanel} from "./presentation.mjs";

const guideKey = "rusty-stack.windows-guide.v1";
const graphicsId = "amd-nr-stage";
const directmlId = "onnxruntime-directml";
const installSelfChecks = new Set([directmlId,"mpi4py","wandb"]);
const graphicsBackends = Object.freeze({warp:"WARP (software)",hardware:"Direct3D GPU"});
const imageModes = Object.freeze({
  mix:{label:"Mix detail and colour",instructions:"Windows will ask for the reference image before denoising, the matching already denoised image, and a new output file. The inputs must have identical dimensions, alignment, and colour primaries. A strength of 1 keeps the denoised value; setting both to 1 just copies the denoised image without using a graphics device."},
  transfer:{label:"Change colour encoding",instructions:"Windows will ask for one input image and a new output file. This adjusts the encoding of signed SDR values (−1 to +1); it does not convert colour spaces or tone-map HDR."},
  residual:{label:"Reconstruct correction",instructions:"Windows will ask for the full-resolution base, the lower-resolution base, the matching lower-resolution already corrected image, then a new output file. This applies the difference between the two smaller images to the full-resolution base. It does not perform the original correction or run a neural model. All images must be aligned in linear Rec.709. The smaller images must match each other and be no larger than the full base. Each image allows up to 16,384 pixels per side and 67,108,864 pixels total, with finite signed RGB values from −65,504 to +65,504. The output keeps the full base size and clamps RGB to 0–65,504."},
});
const imageNumbers = Object.freeze({
  mix:{legend:"Mix strengths (0 to 1)",fields:[
    {key:"detail",label:"Denoised brightness",max:1,initial:0.65},
    {key:"colour",label:"Denoised colour",max:1,initial:0.25},
  ]},
  residual:{legend:"Residual reconstruction controls",fields:[
    {key:"strength",label:"Correction strength (0 to 1)",max:1,initial:0.80,hint:"How much of the supplied correction to apply. At 0, output still clamps to the valid RGB range."},
    {key:"limit",label:"Correction limit (0 to 1)",max:1,initial:0.25,hint:"Cap the correction relative to local brightness. At 0, no cap is applied."},
    {key:"fade",label:"Fade (0 to 0.5)",max:0.5,initial:0.02,hint:"Fade the correction near the image edges. At 0, no edge fade is applied."},
  ]},
});
const imageCurves = Object.freeze({
  "srgb-encode":"Linear to sRGB (encode)","srgb-decode":"sRGB to linear (decode)",
  "gamma22-encode":"Linear to gamma 2.2 (encode)","gamma22-decode":"Gamma 2.2 to linear (decode)",
});
const nativeOperationCopy = Object.freeze({
  install:{start:"Installing ",wait:"Requesting the approved install…",success:"Installer reported success",failed:"Install did not finish"},
  verify:{start:"Verifying ",wait:"Running native verification…",success:"Verification passed",failed:"Verification did not pass"},
  remove:{start:"Deactivating ",wait:"Deactivating the selected managed generation…",success:"Managed installation deactivated",failed:"Removal did not finish"},
  image:{start:"Starting the file-only operation for ",wait:"Choose your input and new output in the Windows file dialogs…",success:"New PFM image saved",failed:"Image operation did not finish"},
});
function outcomeTitle(operation,result) {
  const copy=nativeOperationCopy[operation];
  if (result.ok) return copy.success;
  if (result.cancelled) return operation==="image" ? "Image operation canceled" : "Native operation canceled";
  return copy.failed;
}
const steps = ["Choose where to run","Check this PC","Review native setup","Verify and discover software"];
const observedLabels = Object.freeze({
  notChecked:"Not checked",notInstalled:"Not installed",present:"Detected",incomplete:"Needs attention"
});
const text = (value,max=600) => typeof value === "string" ? value.trim().slice(0,max) : "";
const fileBytes = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
function fileLocation(value) {
  return typeof value==="string" && value.length<=4096 && value.trim() && !/[\u0000-\u001F]/u.test(value) ? value : "";
}
const isId = value => typeof value === "string" && /^[a-z0-9][a-z0-9-]{0,63}$/.test(value);
const managedGeneration = value => typeof value === "string" && /^generation-[a-zA-Z0-9]{16}$/.test(value) ? value : "";

function readGuide() {
  const defaults={step:0,skipped:false,finished:false};
  try {
    const raw=localStorage.getItem(guideKey);
    if (!raw || raw.length>150) return defaults;
    const saved=JSON.parse(raw);
    if (!Number.isInteger(saved?.step) || saved.step<0 || saved.step>=steps.length) return defaults;
    return {step:saved.step,skipped:saved.skipped===true,finished:saved.finished===true};
  } catch { return defaults; }
}

function approvedImageKinds(values) {
  // Older approved stage builds only expose the original two operations.
  if (values===undefined || values===null) return ["mix","transfer"];
  if (!Array.isArray(values)) return [];
  return Object.keys(imageModes).filter(kind=>values.includes(kind));
}

function recipesFrom(source) {
  const recipes=new Map();
  if (source?.schema!==1 || !Array.isArray(source.components)) return recipes;
  for (const raw of source.components.slice(0,128)) {
    if (!isId(raw?.id) || recipes.has(raw.id)) continue;
    const name=text(raw.name,100), category=text(raw.category,48);
    if (!name || !category) continue;
    recipes.set(raw.id,{id:raw.id,name,category,search:(name+" "+category+" "+raw.id).toLowerCase(),version:text(raw.version,80),
      summary:text(raw.summary),source:text(raw.source,400),bytes:fileBytes(raw.downloadBytes),
      installLabel:text(raw.installLabel,100),verification:text(raw.verification,400),scope:text(raw.scope,400),
      imageKinds:raw.id===graphicsId ? approvedImageKinds(raw.imageKinds) : [],
      credits:raw.id===graphicsId && typeof raw.credits==="string" && /\S/u.test(raw.credits) ? raw.credits : ""});
  }
  return recipes;
}

function bytesLabel(value) {
  if (value===null) return "Not reported";
  if (value<1024) return value+" B";
  if (value<1024**2) return (value/1024).toFixed(1)+" KiB";
  if (value<1024**3) return (value/1024**2).toFixed(1)+" MiB";
  return (value/1024**3).toFixed(2)+" GiB";
}
const displayError = err => text(typeof err==="string" ? err : err?.message) || "The native request failed. Try again from this PC.";
function action(label,verb,kind="ghost",id="",disabled=false) {
  return '<button type="button" class="button '+kind+'" data-native-action="'+esc(verb)+'"'
    +(id?' data-native-id="'+esc(id)+'"':'')+(disabled?' disabled':'')+'>'+esc(label)+'</button>';
}
const go = (label,route,kind="ghost") => '<button type="button" class="button '+kind+'" data-go="'+route+'">'+label+'</button>';
function heading(area,title,detail) {
  return '<header class="page-head"><p class="eyebrow">'+area+'</p><h1 id="page-title">'+title+'</h1><p>'+detail+'</p></header>';
}
function badge(label,tone="neutral") { return '<span class="badge '+tone+'">'+esc(label)+'</span>'; }

export function createWindowsNativeView({startup,invoke,channel,view,modal,active,render,announce,navigate,targetPicker}) {
  const available=startup?.schema===1 && Array.isArray(startup.components);
  const recipes=recipesFrom(startup);
  const foundations=[...recipes.values()].filter(recipe=>recipe.category.toLowerCase()==="foundation");
  const guide=readGuide();
  let discovery=new Map(),verified=new Map(),query="",loadState="idle",loadError="",revision=0;
  let job=null,latest=null,confirmation=null,mountedRoute=null,filterNodes=[],stageCreditsOpen=false;

  function saveGuide() {
    try { localStorage.setItem(guideKey,JSON.stringify(guide)); }
    catch { /* It is still possible to finish setup in this session. */ }
  }
  function changed(message="") {
    if (!active()) return;
    render();
    if (message) announce(message);
  }
  function info() {
    if (!available) return {title:"Native setup unavailable",detail:"This build does not expose native Windows setup. Existing WSL 2 remains a separate optional target.",tone:"gold"};
    if (loadState==="loading") return {title:"Checking this PC…",detail:"Looking for the approved native components. This does not install anything.",tone:"neutral"};
    if (loadState==="error") return {title:"Native discovery failed",detail:loadError,tone:"gold"};
    if (loadState==="ready") return {title:"Native discovery complete",detail:"Detected components are not necessarily verified. Run an individual verification where available.",tone:"ok"};
    return {title:"Ready to check this PC",detail:"This looks only at Windows (this PC). WSL packages do not count as Windows installations.",tone:"neutral"};
  }
  const mayInstall = recipe => available && Boolean(recipe?.installLabel && recipe.source && recipe.scope);
  const checking = () => loadState==="loading" || Boolean(job);
  function managed(recipe) {
    const finding=discovery.get(recipe?.id);
    return finding?.status==="present" && finding.generation && finding.location ? finding : null;
  }
  function proofKey(recipe,backend) {
    return recipe.id===graphicsId ? recipe.id+":"+backend : recipe.id;
  }
  function clearVerification(recipe) {
    if (recipe.id===graphicsId) {
      for (const backend of Object.keys(graphicsBackends)) verified.delete(proofKey(recipe,backend));
    } else {
      verified.delete(proofKey(recipe));
    }
  }
  function readyGraphics(recipe) {
    if (recipe?.id!==graphicsId || !recipe.verification || !recipe.imageKinds.length) return null;
    const finding=managed(recipe);
    if (!finding) return null;
    const backends=Object.keys(graphicsBackends).filter(backend=>{
      const result=verified.get(proofKey(recipe,backend));
      return result?.ok && result.generation===finding.generation;
    });
    return backends.length ? {...finding,backends} : null;
  }
  const checkButton = () => action(loadState==="loading"?"Checking this PC…":"Check this PC","discover","secondary","",!available||checking());

  async function discover() {
    if (!active() || !available || checking()) return;
    const request=++revision;
    loadState="loading"; loadError=""; changed("Checking this PC.");
    try {
      const report=await invoke("windows_native_discover");
      if (request!==revision || !active()) return;
      if (!Array.isArray(report?.components)) throw Error("The Windows runtime returned an incomplete discovery report.");
      const next=new Map();
      for (const finding of report.components.slice(0,128)) {
        if (!recipes.has(finding?.id) || !Object.hasOwn(observedLabels,finding.status) || finding.status==="notChecked") continue;
        next.set(finding.id,{status:finding.status,detail:text(finding.detail),location:fileLocation(finding.location),
          generation:managedGeneration(finding.managedGeneration)});
      }
      discovery=next;
      verified=new Map(); // A new observation is not a replay of an older verification.
      loadState="ready"; changed("Native Windows discovery complete.");
    } catch (err) {
      if (request!==revision || !active()) return;
      loadError=displayError(err); loadState="error"; changed("Native Windows discovery failed.");
    }
  }
  function deactivate() {
    revision++;
    if (loadState==="loading") loadState="idle";
    mountedRoute=null;
    filterNodes=[];
  }
  function verificationState(recipe) {
    if (recipe.id===graphicsId) {
      const finding=managed(recipe);
      const checks=Object.entries(graphicsBackends).flatMap(([backend,label])=>{
        const result=verified.get(proofKey(recipe,backend));
        if (!result) return [];
        const pass=result.ok && result.generation===finding?.generation;
        const status=pass ? "verified" : result.cancellationRequested ? "check not completed" : "check did not pass";
        return [badge(label+" "+status,pass?"ok":"gold")];
      });
      if (checks.length) return '<span class="native-backend-proofs">'+checks.join(" ")+'</span>';
    }
    const result=verified.get(proofKey(recipe));
    if (result) return result.ok ? badge("Verification passed","ok") :
      badge(result.cancellationRequested?"Verification not completed":"Verification failed","gold");
    const finding=discovery.get(recipe.id);
    if (!finding && latest?.recipe===recipe && latest.operation==="install" && latest.result.ok) return badge("Install reported","gold");
    if (!finding && latest?.recipe===recipe && latest.operation==="remove" && latest.result.ok) return badge("Inactive","neutral");
    const state=finding?.status ?? "notChecked";
    return badge(observedLabels[state],state==="present"?"ok":state==="incomplete"?"gold":"neutral");
  }
  function stageCreditsMarkup() {
    return '<details id="native-stage-credits" class="native-stage-credits"'+(stageCreditsOpen?' open':'')+'>'
      +'<summary id="native-stage-credits-summary">Source and credits</summary>'
      +'<p class="quiet">These credits identify the sources of this separately licensed standalone port. They do not imply endorsement. Original NVIDIA assets, models, weights, and proprietary runtimes are not bundled with this stage.</p>'
      +'<pre id="native-stage-credit-text"></pre></details>';
  }
  function syncStageCredits(details) {
    const body=details?.querySelector("#native-stage-credit-text");
    if (!body || details.open===body.hasChildNodes()) return;
    body.textContent=details.open ? recipes.get(graphicsId).credits : "";
  }
  view.addEventListener("toggle",event=>{
    const node=event.target;
    if (node.id!=="native-stage-credits" || !view.contains(node) || !active()) return;
    stageCreditsOpen=node.open;
    syncStageCredits(node);
  },true);
  function componentCards() {
    if (!available) return '<p class="surface empty">Native Windows setup is not available in this build.</p>';
    if (!recipes.size) return '<p class="surface empty">No approved native components were supplied by this build. Linux and WSL packages are not shown here.</p>';
    return [...recipes.values()].map(recipe => {
      const finding=discovery.get(recipe.id);
      const selected=managed(recipe), graphicsReady=readyGraphics(recipe);
      const result=recipe.id===graphicsId
        ? verified.get(proofKey(recipe,"warp")) ?? verified.get(proofKey(recipe,"hardware"))
        : verified.get(proofKey(recipe));
      const notes=result?.detail || finding?.detail || "Run discovery to see what is present on this PC.";
      const location=result?.location || finding?.location;
      const headingId="native-recipe-"+recipe.id;
      return '<article class="surface component" data-native-card="'+esc(recipe.id)+'" aria-labelledby="'+esc(headingId)+'"><div class="component-head"><div class="component-name">'
        +'<span class="eyebrow">'+esc(recipe.category)+'</span><h2 id="'+esc(headingId)+'">'+esc(recipe.name)+'</h2></div>'+verificationState(recipe)+'</div>'
        +'<p class="quiet">'+esc(recipe.summary)+'</p>'
        +'<p class="facts">'+(recipe.version?'Available recipe '+esc(recipe.version)+'. ':'')+esc(notes)+'</p>'
        +(location?'<p class="facts">Observed location: <code>'+esc(location)+'</code></p>':'')
        +(recipe.verification?'<p class="facts">Verification: '+esc(recipe.verification)+'</p>':'')
        +'<div class="actions">'
        +(mayInstall(recipe)?action(recipe.installLabel,"install","secondary",recipe.id,checking()):'')
        +(recipe.verification?action("Verify "+recipe.name,"verify","ghost",recipe.id,checking()||(recipe.id===graphicsId&&!selected)):'')
        +(recipe.id===graphicsId && recipe.verification?action("Verify Direct3D GPU","verify-hardware","ghost",recipe.id,checking()||!selected):'')
        +(selected?action("Remove "+recipe.name,"remove","ghost",recipe.id,checking()):'')
        +(graphicsReady?action("Use native graphics stage","image","secondary",recipe.id,checking()):'')+'</div>'
        +(recipe.id===graphicsId && recipe.imageKinds.length
          ? '<p class="facts">Verify '+esc(recipe.name)+' runs the WARP software test. Verify a Direct3D GPU separately to use that backend with your PFM images.</p>'
          : recipe.id===graphicsId ? '<p class="facts">This build does not offer file operations for the stage.</p>' : '')
        +(recipe.credits?stageCreditsMarkup():'')+'</article>';
    }).join("")+'<p id="native-catalog-empty" class="surface empty" hidden>No native components match this search.</p>';
  }
  function filter() {
    const term=query.trim().toLowerCase();
    let visible=0;
    for (const node of filterNodes) {
      const item=recipes.get(node.dataset.nativeCard);
      const matches=!term || item.search.includes(term);
      if (node.hidden===matches) node.hidden=!matches;
      if (matches) visible++;
    }
    const empty=view.querySelector("#native-catalog-empty");
    if (empty) empty.hidden=visible>0;
  }
  function reportMarkup() {
    if (job) {
      return '<section class="surface operation" aria-label="Native operation"><p class="quiet" role="status" id="native-job-stage" tabindex="-1"></p>'
        +'<progress aria-label="Native operation progress" hidden></progress><div class="actions">'
        +action("Cancel native operation","cancel","ghost")+'</div></section>';
    }
    if (!latest) return "";
    const {recipe,operation,result}=latest;
    const title=outcomeTitle(operation,result);
    const detail=result.summary || result.detail || "The Windows runtime supplied no further details.";
    return '<section class="native-result" id="native-job-result" aria-label="Last native operation" tabindex="-1">'+banner(title,recipe.name+": "+detail,'',!result.ok&&!result.cancelled)
      +(result.detail && result.summary?'<p class="quiet">'+esc(result.detail)+'</p>':'')
      +(result.location?'<p class="quiet">'+(operation==="remove" && result.ok?"Retained files: ":operation==="image" && result.ok?"New output: ":"Reported location: ")
        +'<code>'+esc(result.location)+'</code></p>':'')
      +(operation==="remove" && result.ok?'<p class="quiet">Files are still on disk. Rusty Stack no longer treats this generation as installed. No space was reclaimed by keeping these files.</p>':'')
      +(operation==="install" && result.ok?'<p class="quiet">'+(installSelfChecks.has(recipe.id)
        ?'The initial install runs a local check before registration. Use Verify to recheck the current installation.'
        :'Installation alone does not verify the runtime or any games. Run the available check before relying on it.')+'</p>':'')+'</section>';
  }
  function updateProgress() {
    if (!job) return;
    const target=view.querySelector("#native-operation");
    const stage=target?.querySelector("#native-job-stage");
    const progress=target?.querySelector("progress");
    const button=target?.querySelector('[data-native-action="cancel"]');
    if (!stage || !progress || !button) return;
    const counts=job.progress;
    const description=job.recipe.name+": "+(counts?.stage || nativeOperationCopy[job.operation].wait);
    if (stage.textContent!==description) stage.textContent=description;
    const determinate=Boolean(counts && Number.isSafeInteger(counts.total) && counts.total>0 &&
      Number.isSafeInteger(counts.done) && counts.done>=0 && counts.done<=counts.total);
    if (determinate) {
      if (progress.max!==counts.total) progress.max=counts.total;
      if (progress.value!==counts.done || !progress.hasAttribute("value")) progress.value=counts.done;
    }
    if (progress.hidden===determinate) progress.hidden=!determinate;
    const cancelLabel=job.canceling?"Cancellation requested":"Cancel native operation";
    if (button.textContent!==cancelLabel) button.textContent=cancelLabel;
    if (button.getAttribute("aria-disabled")!==String(job.canceling)) button.setAttribute("aria-disabled",String(job.canceling));
  }
  function updateOperation() {
    const target=view.querySelector("#native-operation");
    if (target) { target.innerHTML=reportMarkup(); updateProgress(); }
  }
  function checksShell() {
    return heading("RUNTIME & ACTIVITY","Check your workstation.","Inspect this Windows PC. No WSL checks are used for this target.")
      +'<div id="native-checks-content"></div>'+frameDiagnosticsPanel();
  }
  function checksContent() {
    const status=info();
    return banner(status.title,status.detail,checkButton(),loadState==="error")+ '<div id="native-operation"></div>'
      +'<div class="section-title"><h2>Native verification</h2><span class="small-copy">Run a check for an individual component.</span></div>'
      +'<div class="catalog-grid">'+componentCards()+'</div>';
  }
  function overview() {
    const status=info();
    return '<section class="hero" aria-labelledby="page-title"><img class="hero-art" src="./atelier.svg" width="602" height="420" alt="">'
      +'<div class="hero-content"><p class="eyebrow">RUSTY STACK / WORKSPACE</p><h1 id="page-title">Your ML workstation.</h1>'
      +'<p>Set up, inspect, and verify your stack directly on this Windows PC.</p><div class="actions">'
      +go(guide.finished?"Reopen the guide":guide.skipped||guide.step?"Resume guided setup":"Open guided setup","guide","primary")
      +go("Browse native components","components","secondary")+'</div></div><span class="hero-mark" aria-hidden="true">FIG. 01 / COMPUTE MODULE</span></section>'
      +'<div class="dashboard"><section class="surface summary"><div class="summary-head"><h2>Native Windows runtime</h2>'+badge(status.title,status.tone)+'</div>'
      +'<p class="quiet">'+esc(status.detail)+'</p><div class="actions">'+checkButton()+go("View checks","checks")+'</div></section>'
      +'<section class="surface summary"><h2>Execution target</h2>'+targetPicker()
      +'<p class="quiet">Windows-native setup is separate from packages inside WSL 2. Rusty Stack never installs or enables WSL in this flow.</p></section></div>'
      +'<div id="native-operation"></div>';
  }
  function catalog() {
    const status=info();
    return heading("NATIVE COMPONENT LIBRARY","Explore components.","Approved recipes and observations for Windows (this PC). The WSL and Linux catalogs are separate.")
      +'<div class="tool-strip"><div class="search"><label for="catalog-search">Search native components</label>'
      +'<div class="searchbox"><input id="catalog-search" type="search" maxlength="100" value="'+esc(query)+'"'
      +(!recipes.size?' disabled':'')+'></div></div>'+checkButton()+'</div>'
      +'<p class="quiet native-catalog-context">'+esc(status.detail)+'</p><div id="native-operation"></div><div class="catalog-grid">'+componentCards()+'</div>';
  }
  function guideFoundationActions(operation) {
    if (!foundations.length) return "";
    const choices=foundations.map(recipe => {
      const button=operation==="install" && mayInstall(recipe)
        ? action(recipe.installLabel,"install","secondary",recipe.id,checking())
        : operation==="verify" && recipe.verification
          ? action("Verify "+recipe.name,"verify","secondary",recipe.id,checking()) : "";
      return '<li><span><strong>'+esc(recipe.name)+'</strong> '+verificationState(recipe)+'</span>'
        +(button?'<div class="actions">'+button+'</div>':'')+'</li>';
    });
    return '<ul class="native-setup-items" aria-label="Native foundation recipes">'+choices.join("")+'</ul>';
  }
  function guideBody() {
    const status=info();
    switch (guide.step) {
      case 0: return '<p class="quiet">Windows (this PC) runs tools directly in Windows. Choose Existing WSL 2 only if you want to work in a Linux distribution you already set up. Packages from one target do not install into the other.</p>'
        +targetPicker()+'<p class="quiet">The guide does not install drivers, change security settings, or enable Windows features on launch.</p>';
      case 1: return '<p class="quiet">A read-only scan looks for the approved packages this build knows how to check. It does not install drivers or request administrator approval. An unlisted component is not evidence your hardware is unsupported.</p>'
        +banner(status.title,status.detail,checkButton(),loadState==="error");
      case 2: return '<p class="quiet">The native component library lists only recipes this build exposes. Read each recipe’s source, size and install scope before choosing to install. Some ROCm components are separate from framework or driver setup.</p>'
        +'<p class="quiet">An install changes only the per-user location stated in its review. It does not update the system PATH or change security policy. A gaming launcher recipe covers only the publisher’s standalone launcher, not models or games.</p>'
        +guideFoundationActions("install")+'<div class="actions">'+go("Browse native components","components","primary")+'</div>';
      default: return '<p class="quiet">After installation, run verification for the component. It shows only what the native check actually exercised. A detected package or a successful installer does not on its own verify native compute.</p>'
        +guideFoundationActions("verify")+'<div class="actions">'+go("Go to native checks","checks","primary")+'</div>';
    }
  }
  function guideMarkup() {
    return heading("START HERE","Set up your stack.","Follow the native Windows setup in your own time. You can skip or reopen the guide.")
      +'<div class="guide-layout"><ol class="surface guide-steps" aria-label="Native Windows guide steps">'
      +steps.map((step,i) => '<li><button class="step-link" type="button" data-native-action="step" data-native-id="'+i+'"'
        +(i===guide.step?' aria-current="step"':'')+'><span class="step-no">0'+(i+1)+'</span><span>'+step+'</span></button></li>').join("")
      +'</ol><section class="surface guide-card" aria-labelledby="guide-step-title"><p class="step-label">STEP 0'+(guide.step+1)+' / 04</p>'
      +'<h2 id="guide-step-title" tabindex="-1">'+steps[guide.step]+'</h2>'+guideBody()
      +'<div id="native-operation"></div><div class="actions">'
      +(guide.step?action("Back","step","ghost",String(guide.step-1)):"")
      +(guide.step<steps.length-1?action("Continue","step","primary",String(guide.step+1)):action("Finish guide","finish","primary"))
      +action("Skip for now","skip")+'</div></section></div>';
  }
  function mount(route) {
    if (route==="checks") {
      view.querySelector("#native-checks-content").innerHTML=checksContent();
    } else {
      view.innerHTML=route==="components"?catalog():route==="guide"?guideMarkup():overview();
    }
    mountedRoute=route;
    if (stageCreditsOpen) syncStageCredits(view.querySelector("#native-stage-credits"));
    updateOperation();
    filterNodes=route==="components" ? view.querySelectorAll("[data-native-card]") : [];
    if (route==="components") filter();
  }
  function confirmInstall(recipe,origin) {
    if (!active() || !mayInstall(recipe) || checking() || modal.open) return;
    confirmation={recipe,origin,operation:"install"};
    modal.innerHTML='<h2 id="dialog-title">Review native install</h2><p id="dialog-body">Rusty Stack will request installation on this Windows PC only. Review the exact recipe before continuing.</p>'
      +'<dl class="native-plan"><dt>Component</dt><dd>'+esc(recipe.name)+(recipe.version?' '+esc(recipe.version):'')+'</dd>'
      +'<dt>Publisher source</dt><dd>'+esc(recipe.source)+'</dd><dt>Download size</dt><dd>'+bytesLabel(recipe.bytes)+'</dd>'
      +'<dt>Per-user install scope</dt><dd>'+esc(recipe.scope)+'</dd></dl>'
      +'<p class="quiet">This request does not amend the system PATH or security policy.</p>'
      +(installSelfChecks.has(recipe.id)
        ? '<p class="quiet">Before registering a new installation, Rusty Stack runs this local check: '+esc(recipe.verification)+'</p>'
        : '<p class="quiet">This request does not launch the installed component.</p>')
      +'<div class="actions">'+action("Cancel","close","ghost")+action("Confirm install","apply","primary")+'</div>';
    modal.showModal();
    modal.querySelector('[data-native-action="close"]').focus();
  }
  function framedReview(content,confirmLabel) {
    const controls='<div class="actions">'+action("Cancel","close","ghost")+action(confirmLabel,"apply","primary")+'</div>';
    modal.innerHTML='<div class="native-confirmation-layout"><div class="native-confirmation-review" tabindex="0" role="region" aria-label="Review details">'+content+'</div>'+controls+'</div>';
    modal.showModal();
    modal.querySelector('[data-native-action="close"]').focus({preventScroll:true});
  }
  function confirmDirectmlVerification(recipe,origin) {
    if (!active() || !recipe.verification || checking() || modal.open) return;
    confirmation={recipe,origin,operation:"verify"};
    framedReview('<h2 id="dialog-title">Review DirectML verification</h2><p id="dialog-body">'
      +esc(recipe.verification)+'</p><p class="quiet">This only selects an adapter for the test. Your GPU settings and environment stay unchanged.</p>',
      "Run DirectML check");
  }
  function confirmRemove(recipe,origin) {
    const selected=managed(recipe);
    if (!active() || !selected || checking() || modal.open) return;
    confirmation={recipe,origin,operation:"remove",generation:selected.generation};
    framedReview('<h2 id="dialog-title">Review native removal</h2><p id="dialog-body">Deactivate only the selected Rusty Stack-managed installation on this Windows PC. Its files will be kept in a recoverable folder, not deleted.</p>'
      +'<dl class="native-plan"><dt>Component</dt><dd>'+esc(recipe.name)+'</dd><dt>Managed generation</dt><dd><code>'+esc(selected.generation)+'</code></dd>'
      +'<dt>Current location</dt><dd><code>'+esc(selected.location)+'</code></dd></dl>'
      +'<p class="quiet">Rusty Stack will stop using this generation. Other SDKs and components, games, machine and user PATH, and open shells stay unchanged. Files outside this managed generation are not moved. Files inside it remain on disk in the reported folder, so this does not free disk space.</p>',"Deactivate and keep files");
  }
  function numericControls(kind,visible) {
    const {legend,fields}=imageNumbers[kind];
    return '<fieldset class="native-image-options" data-image-kind="'+kind+'"'+(visible?'':' hidden disabled')+'><legend>'+legend+'</legend>'
      +fields.map(({key,label,max,initial,hint})=>{
        const id="native-image-"+key;
        return '<div class="native-image-field"><label for="'+id+'">'+label+'</label>'
          +'<input type="number" id="'+id+'" min="0" max="'+max+'" step="'+(kind==="mix"?"0.01":"any")+'" value="'+initial+'" required'
          +(hint?' aria-describedby="'+id+'-hint"':'')+'>'
          +(hint?'<small class="quiet" id="'+id+'-hint">'+hint+'</small>':'')+'</div>';
      }).join("")+'</fieldset>';
  }
  function confirmImage(recipe,origin) {
    const selected=readyGraphics(recipe);
    if (!active() || !selected || checking() || modal.open) return;
    const kinds=recipe.imageKinds;
    const initial=kinds[0];
    confirmation={recipe,origin,operation:"image",generation:selected.generation};
    const operands=kinds.map(kind=>kind==="transfer"
      ? '<fieldset class="native-image-options" data-image-kind="transfer"'+(initial===kind?'':' hidden disabled')+'><legend>Transfer curve</legend>'
        +'<select aria-label="Transfer curve">'+Object.entries(imageCurves).map(([key,label])=>'<option value="'+key+'">'+label+'</option>').join("")+'</select></fieldset>'
      : numericControls(kind,initial===kind)).join("");
    framedReview('<h2 id="dialog-title">Use native graphics stage</h2><p id="dialog-body">Run on your own RGB Portable Float Map (.pfm) images. Your inputs stay unchanged; existing files are never overwritten.</p>'
      +'<div class="native-image-options"><div class="native-image-field"><label for="native-image-kind">Operation</label><select id="native-image-kind">'
      +kinds.map(key=>'<option value="'+key+'">'+imageModes[key].label+'</option>').join("")+'</select></div>'
      +'<div class="native-image-field"><label for="native-image-backend">Processing device</label><select id="native-image-backend" aria-describedby="native-image-device-note">'
      +Object.entries(graphicsBackends).map(([backend,label])=>{
        const ready=selected.backends.includes(backend);
        return '<option value="'+backend+'"'+(ready?'':' disabled')+(backend===selected.backends[0]?' selected':'')+'>'
          +label+(ready?'':' (not verified)')+'</option>';
      }).join("")+'</select></div></div>'
      +'<p class="quiet" id="native-image-instructions">'+imageModes[initial].instructions+'</p>'+operands
      +'<p class="quiet" id="native-image-device-note">Only backends verified for this generation can be selected. WARP runs in software. Direct3D GPU uses the verified adapter without software fallback.</p>'
      +'<p class="quiet">PFM stores floating-point RGB and does not carry an embedded colour profile. The stage does not denoise images, run a neural model, or interact with a game.</p>',"Choose PFM files");
  }
  modal.addEventListener("change",event => {
    if (confirmation?.operation!=="image" || event.target.id!=="native-image-kind") return;
    const kind=event.target.value;
    if (!confirmation.recipe.imageKinds.includes(kind)) return;
    for (const panel of modal.querySelectorAll("[data-image-kind]")) {
      const selected=panel.dataset.imageKind===kind;
      panel.hidden=!selected;
      panel.disabled=!selected;
    }
    modal.querySelector("#native-image-instructions").textContent=imageModes[kind].instructions;
  });
  function readImagePlan(recipe,generation) {
    const kind=modal.querySelector("#native-image-kind").value;
    const backend=modal.querySelector("#native-image-backend").value;
    if (!recipe.imageKinds.includes(kind) || !readyGraphics(recipe)?.backends.includes(backend)) return null;
    if (kind==="transfer") {
      const curve=modal.querySelector('[data-image-kind="transfer"] select').value;
      return Object.hasOwn(imageCurves,curve) ? {generation,kind,backend,settings:{curve}} : null;
    }
    const settings={};
    for (const {key,max} of imageNumbers[kind].fields) {
      const input=modal.querySelector("#native-image-"+key);
      const value=input.valueAsNumber;
      if (!input.reportValidity() || !Number.isFinite(value) || value<0 || value>max) return null;
      settings[key]=value;
    }
    return {generation,kind,backend,settings};
  }
  modal.addEventListener("close",() => {
    if (!confirmation || modal.open) return;
    const {origin}=confirmation;
    confirmation=null;
    if (origin.isConnected && active() && document.activeElement===document.body) origin.focus({preventScroll:true});
  });

  async function runNative(recipe,operation,args,command) {
    if (!active() || !available || !recipe || checking()) return;
    const pending={recipe,operation,canceling:false,progress:null};
    job=pending; latest=null;
    changed(nativeOperationCopy[operation].start+recipe.name+".");
    if (document.activeElement===document.body || document.activeElement===view || modal.contains(document.activeElement)) {
      view.querySelector("#native-job-stage")?.focus();
    }
    try {
      const progress=channel();
      progress.onmessage = value => {
        if (job!==pending) return;
        const next={stage:text(value?.stage,120),done:value?.done,total:value?.total};
        const prior=job.progress;
        if (prior?.stage===next.stage && prior.done===next.done && prior.total===next.total) return;
        job.progress=next;
        if (active() && mountedRoute) updateProgress();
      };
      const response=await invoke(command,{...args,progress});
      if (typeof response?.ok!=="boolean") throw Error("The Windows runtime returned an incomplete operation report.");
      const location=fileLocation(response.location);
      const generation=managedGeneration(response.managedGeneration);
      if (response.ok && (operation==="image" || (operation==="verify" && recipe.id===graphicsId))
          && generation!==args.generation) {
        throw Error("The Windows runtime did not confirm the selected generation. Check this PC before trying again.");
      }
      if (response.ok && (operation==="remove" || operation==="image") && !location) {
        throw Error("The Windows runtime did not return the resulting file location. Check the component before retrying.");
      }
      latest={recipe,operation,result:{ok:response.ok,summary:text(response.summary),detail:text(response.detail),location,
        generation,
        cancelled:!response.ok && response.cancelled===true,cancellationRequested:pending.canceling && !response.ok}};
    } catch (err) {
      latest={recipe,operation,result:{ok:false,detail:displayError(err),cancellationRequested:pending.canceling}};
    } finally {
      if (operation==="verify") verified.set(proofKey(recipe,args.backend),latest.result);
      if (operation==="install" || operation==="remove") {
        clearVerification(recipe);
        discovery.delete(recipe.id); // The previous observation can no longer authorize an action.
      }
      const focusWasInJob=view.querySelector("#native-operation")?.contains(document.activeElement);
      job=null;
      changed(outcomeTitle(operation,latest.result)+".");
      // If the operation removed the focused progress/Cancel control, land on
      // its result. Do not steal focus after the user has moved elsewhere.
      if (active() && focusWasInJob) view.querySelector("#native-job-result")?.focus();
    }
  }
  function apply(recipe,operation,generation,backend) {
    if (!recipe) return;
    if (operation==="install" && !mayInstall(recipe)) return;
    const selected=managed(recipe);
    if (operation==="verify" && (!recipe.verification || (recipe.id===graphicsId && !selected))) return;
    if (operation==="remove" && (!selected || selected.generation!==generation)) return;
    const args={id:recipe.id,operation};
    if (operation==="remove") args.generation=generation;
    if (operation==="verify" && recipe.id===graphicsId) {
      if (!Object.hasOwn(graphicsBackends,backend)) return;
      args.generation=selected.generation;
      args.backend=backend;
    }
    void runNative(recipe,operation,args,"windows_native_apply");
  }
  async function cancel() {
    if (!job || job.canceling) return;
    const pending=job;
    job.canceling=true; updateProgress(); announce("Cancellation requested.");
    try {
      if (await invoke("windows_native_cancel")!==true) throw Error("The Windows runtime could not request cancellation.");
    } catch (err) {
      if (job!==pending) return;
      job.canceling=false;
      job.progress={stage:displayError(err)};
      updateProgress(); announce("Unable to cancel the native operation.");
    }
  }
  function handle(verb,id,control,route) {
    if (!active()) return;
    if (verb==="discover") void discover();
    if (verb==="verify" || verb==="verify-hardware") {
      const recipe=recipes.get(id);
      if (verb==="verify" && recipe?.id===directmlId) {
        confirmDirectmlVerification(recipe,control);
      } else if (verb!=="verify-hardware" || recipe?.id===graphicsId) {
        apply(recipe,"verify",undefined,recipe?.id===graphicsId ? (verb==="verify-hardware"?"hardware":"warp") : undefined);
      }
    }
    if (verb==="install") confirmInstall(recipes.get(id),control);
    if (verb==="remove") confirmRemove(recipes.get(id),control);
    if (verb==="image") confirmImage(recipes.get(id),control);
    if (verb==="cancel") void cancel();
    if (verb==="close" && confirmation) modal.close();
    if (verb==="apply" && confirmation && modal.open && modal.contains(control)) {
      const {recipe,operation,generation}=confirmation;
      if (operation==="image") {
        const plan=readImagePlan(recipe,generation);
        if (!plan || readyGraphics(recipe)?.generation!==generation || checking()) return;
        modal.close();
        void runNative(recipe,operation,plan,"windows_native_image");
      } else {
        modal.close();
        apply(recipe,operation,generation);
      }
    }
    if (verb==="step" && route==="guide" && /^[0-3]$/.test(id)) {
      guide.step=Number(id); guide.skipped=false; saveGuide(); changed();
      document.getElementById("guide-step-title").focus();
    }
    if (route==="guide" && (verb==="finish" || verb==="skip")) {
      guide.finished=verb==="finish" || guide.finished; guide.skipped=verb==="skip";
      saveGuide(); navigate("overview"); announce(guide.skipped?"Native guide paused.":"Native guide finished. Installation is separate.");
    }
  }
  return {mount,checksShell,handle,deactivate,info,blocksSwitch:()=>Boolean(confirmation||job),
    input(value) { query=value.slice(0,100); filter(); }};
}
