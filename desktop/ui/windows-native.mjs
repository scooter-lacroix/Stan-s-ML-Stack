import {chapter,controlRoom,guideControls,firstAnswerLink,guideSaveFailure as guideSessionNotice,guideSaveRecovery as guideRecoveryNotice} from "./workbench.mjs";
// Loaded only by the Windows workbench. Recipe IDs are backend verbs, not
// commands, paths or URLs; the Windows engine revalidates every operation.
import {banner,esc,frameDiagnosticsPanel} from "./presentation.mjs";
import {readTemporalSettings,refreshTemporalHelp,temporalControls,temporalMode} from "./temporal-controls.mjs";
import {createLibrary,libraryFacts,libraryMarkup} from "./library-view.mjs";
import {frameworkReviewPanel} from "./core-framework-review.mjs";

const guideKey = "rusty-stack.windows-guide.v1";
const graphicsId = "amd-nr-stage";
const directmlId = "onnxruntime-directml";
const installSelfChecks = new Set([directmlId,"mpi4py","wandb"]);
const graphicsBackends = Object.freeze({warp:"WARP (software)",hardware:"Direct3D GPU"});
const imageModes = Object.freeze({
  mix:{label:"Mix detail and colour",instructions:"Windows will ask for the reference image before denoising, the matching already denoised image, and a new output file. The inputs must have identical dimensions, alignment, and colour primaries. A strength of 1 keeps the denoised value; setting both to 1 just copies the denoised image without using a graphics device."},
  transfer:{label:"Change colour encoding",instructions:"Windows will ask for one input image and a new output file. This adjusts the encoding of signed SDR values (−1 to +1); it does not convert colour spaces or tone-map HDR."},
  residual:{label:"Reconstruct correction",instructions:"Windows will ask for the full-resolution base, the lower-resolution base, the matching lower-resolution already corrected image, then a new output file. This applies the difference between the two smaller images to the full-resolution base. It does not perform the original correction or run a neural model. All images must be aligned in linear Rec.709. The smaller images must match each other and be no larger than the full base. Each image allows up to 16,384 pixels per side and 67,108,864 pixels total, with finite signed RGB values from −65,504 to +65,504. The output keeps the full base size and clamps RGB to 0–65,504."},
  temporal:temporalMode,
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
const nativeOperationSurfaces = new Set(["overview","components","checks","guide"]);
const cancelCopy = Object.freeze({
  idle:"",
  requesting:"Requesting cancellation.",
  accepted:"Cancellation requested. Waiting for the operation to finish.",
  refused:"Windows did not accept the cancellation. Retry cancellation or wait for the result.",
  unconfirmed:"Desktop could not confirm that Windows received the cancellation. Retry cancellation or wait for the result.",
  previousUnconfirmed:"Windows did not accept this retry. The earlier cancellation request remains unconfirmed.",
});
const cancelLocked=state=>state==="requesting"||state==="accepted";
const cancelUnconfirmed=state=>state==="unconfirmed"||state==="previousUnconfirmed";
const mayHaveRequestedCancel=state=>cancelLocked(state)||cancelUnconfirmed(state);
const nativeOperationCopy = Object.freeze({
  install:{start:"Installing ",wait:"Requesting the approved install…",success:"Installer reported success",failed:"Install did not finish",runningLink:"Installing",resultLink:"Install result"},
  verify:{start:"Verifying ",wait:"Running native verification…",success:"Verification passed",failed:"Verification did not pass",runningLink:"Verifying",resultLink:"Verification result"},
  remove:{start:"Deactivating ",wait:"Deactivating the selected managed generation…",success:"Managed installation deactivated",failed:"Deactivation did not finish",runningLink:"Deactivating",resultLink:"Deactivation result"},
  restoreSelection:{start:"Restoring the selection for ",wait:"Checking the original selection receipt…",success:"Selection restored",failed:"Selection recovery could not be confirmed",runningLink:"Restoring selection",resultLink:"Selection recovery result"},
  finishRemoval:{start:"Finishing the removal of ",wait:"Checking the retained removal receipt…",success:"Removal finished",failed:"Removal completion could not be confirmed",runningLink:"Finishing removal",resultLink:"Removal result"},
  finalizeRemovalReceipt:{start:"Finalizing the removal receipt for ",wait:"Checking the already-retained files and receipt…",success:"Removal receipt finalized",failed:"Removal receipt could not be finalized",runningLink:"Finalizing removal receipt",resultLink:"Removal receipt result"},
  image:{start:"Starting the file-only operation for ",wait:"Choose your input and new output in the Windows file dialogs…",success:"New PFM image saved",failed:"Image operation did not finish",runningLink:"Image operation",resultLink:"Image result"},
});
function outcomeTitle(operation,result,kind) {
  const copy=nativeOperationCopy[operation];
  if (result.ok) return kind==="temporal" ? "New temporal result folder saved" : copy.success;
  if (result.cancelled) return operation==="image" ? "Image operation canceled" : "Native operation canceled";
  if (result.selectionInvalidated) return "Component selection changed";
  if (result.retainedAfterFailure) return "Files retained, removal receipt incomplete";
  if (result.installUnconfirmed) return "Install outcome unconfirmed";
  return copy.failed;
}
const steps = ["Choose where to run","Check this PC","Review native setup","Verify and discover software"];
const observedLabels = Object.freeze({
  notChecked:"Not checked",notInstalled:"Not installed",present:"Detected",incomplete:"Needs attention",
  recoveryNeeded:"Recovery needed",recoveryReceiptPending:"Files retained; receipt pending",
  recoveryUnbound:"Older recovery needs attention",recoveryBlocked:"Recovery needs a fresh check"
});
const text = (value,max=600) => typeof value === "string" ? value.trim().slice(0,max) : "";
const fileBytes = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
function fileLocation(value) {
  return typeof value==="string" && value.length<=4096 && value.trim() && !/[\u0000-\u001F]/u.test(value) ? value : "";
}
const isId = value => typeof value === "string" && /^[a-z0-9][a-z0-9-]{0,63}$/.test(value);
const managedGeneration = value => typeof value === "string" && /^generation-[a-zA-Z0-9]{16}$/.test(value) ? value : "";
const isSelectionRevision = value => typeof value==="string" && /^[a-f0-9]{32}$/.test(value);
const isActiveSelectionRevision = value => value==="initial" || isSelectionRevision(value);
const sameOccurrence = (first,second) => Boolean(first&&second&&first.generation===second.generation&&
  isActiveSelectionRevision(first.selectionRevision)&&first.selectionRevision===second.selectionRevision);
const receiptOnlyStatus="recoveryReceiptPending";
const isBoundRecovery = status => status==="recoveryNeeded" || status===receiptOnlyStatus;
const hasRecoveryLocation = status => isBoundRecovery(status) || status==="recoveryUnbound";
const isRecoveryStatus = status => hasRecoveryLocation(status) || status==="recoveryBlocked";
const reviewsOriginalRecovery = operation => operation==="restoreSelection" || operation==="finishRemoval";
const resolvesRemoval = operation => reviewsOriginalRecovery(operation) || operation==="finalizeRemovalReceipt";
const retainsFiles = operation => operation==="remove" || operation==="finishRemoval" || operation==="finalizeRemovalReceipt";
const mutatesSelection = operation => operation==="remove" || resolvesRemoval(operation);

function newNativeJobId() {
  // Use a per-operation ID that remains distinct even after renderer reload.
  let id="";
  for (const byte of crypto.getRandomValues(new Uint8Array(16))) id+=byte.toString(16).padStart(2,"0");
  return id;
}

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
    // An omitted state is the original approved schema-1 offer. A malformed
    // explicit state is not permission to present an Install action.
    const offer=raw.installAvailability;
    const installUnavailable=offer===undefined ? "" :
      (offer?.state==="unavailable" && text(offer.reason)) || "This build has no reviewed download for this recipe.";
    recipes.set(raw.id,{id:raw.id,name,category,search:(name+" "+category+" "+raw.id).toLowerCase(),version:text(raw.version,80),
      summary:text(raw.summary),source:text(raw.source,400),bytes:fileBytes(raw.downloadBytes),
      installUnavailable,installLabel:text(raw.installLabel,100),verification:text(raw.verification,400),scope:text(raw.scope,400),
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
function badge(label,tone="neutral") { return '<span class="badge '+tone+'">'+esc(label)+'</span>'; }

export function createWindowsNativeView({startup,invoke,channel,view,modal,active,render,announce,navigate,targetPicker,canSwitchTarget,currentRoute}) {
  const available=startup?.schema===1 && Array.isArray(startup.components);
  const recipes=recipesFrom(startup);
  const foundations=[...recipes.values()].filter(recipe=>recipe.category.toLowerCase()==="foundation");
  const guide=readGuide();
  const verified=new Map(), recoveryRefresh=new Set(), selectionRecheck=new Set(), installRecheck=new Map();
  let discovery=new Map(),query="",loadState="idle",loadError="",revision=0,recoveryCount=0;
  let job=null,latest=null,confirmation=null,mountedRoute=null,stageCreditsOpen=false;
  let nativeLibrary=null,nativeCategory="",libraryAction="",libraryContext="",mountedGuide=null;
  let guideSessionOnly=false,graphicsNeedsDiscovery=false;
  // A successful scan reports every recipe. Install/deactivation can then
  // invalidate a single observation without invalidating the other recipes.
  const inventoryNeedsRefresh = () => loadState==="ready" && discovery.size!==recipes.size;

  function saveGuide() {
    const wasSessionOnly=guideSessionOnly;
    try { localStorage.setItem(guideKey,JSON.stringify(guide)); guideSessionOnly=false; }
    catch { guideSessionOnly=true; } // The in-session checkpoint still works.
    if(wasSessionOnly===guideSessionOnly)return "";
    return guideSessionOnly?guideSessionNotice:guideRecoveryNotice;
  }
  function guideActionReceipt(outcome,transition) {
    const storage=guideSessionOnly?guideSessionNotice:transition;
    return storage?outcome+" "+storage:outcome;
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
    if (inventoryNeedsRefresh()) return {title:"Native inventory needs a refresh",detail:"A Windows component operation invalidated part of the last check. Other observations are still available in Components.",tone:"gold"};
    if (loadState==="ready" && (recoveryCount || recoveryRefresh.size)) return {title:"Native removal recovery needed",detail:"See Components for recovery evidence and what is safe to do next.",tone:"gold"};
    if (selectionRecheck.size) return {title:"Native selection needs a fresh check",detail:"Use Check this PC before taking another action on affected components.",tone:"gold"};
    if (installRecheck.size) return {title:"Native install needs a fresh check",detail:"Use Check this PC to see the affected component’s current state before taking another action.",tone:"gold"};
    if (loadState==="ready") return {title:"Native discovery complete",detail:"Detected components are not necessarily verified. Run an individual verification where available.",tone:"ok"};
    if (recoveryRefresh.size) return {title:"Native selection needs a fresh check",detail:"Use Check this PC before taking another action on affected components.",tone:"gold"};
    return {title:"Ready to check this PC",detail:"This looks only at Windows (this PC). WSL packages do not count as Windows installations.",tone:"neutral"};
  }
  // This button always opens Checks. Don't lose the running operation and
  // its last receipt on Preferences or the inference routes, where there
  // is no native operation panel. Keep the body discovery status separate.
  function checksButtonInfo(route) {
    const status=info(),offPanel=!nativeOperationSurfaces.has(route);
    let shortcut;
    if (job && (offPanel||job.operation==="image")) {
      shortcut=nativeOperationCopy[job.operation].runningLink;
    } else if (latest && (offPanel||latest.operation==="image") && loadState!=="loading" &&
        (loadState!=="error"||latest.discoveryRevision===revision)) {
      // Preserve a newer scan failure, not a stale one that predates the
      // latest outcome. The native inventory still reports it in the body.
      shortcut=nativeOperationCopy[latest.operation].resultLink;
    }
    if (shortcut) {
      status.title=shortcut+" · Checks";
      // The link identifies progress or a receipt, not a successful result.
      // Leave the discovered inventory's colour on its actual body status.
      status.tone="neutral";
    }
    return status;
  }
  function mayInstall(recipe) {
    if (!available || loadState==="error" || !recipe?.installLabel || recipe.installUnavailable ||
        !recipe.source || !recipe.scope) return false;
    const status=discovery.get(recipe.id)?.status;
    // The installer cannot replace a registered selection. Offer its existing
    // Verify/Deactivate actions instead of a no-op that discards discovery.
    return status!=="present" &&
      !isRecoveryStatus(status) && !recoveryRefresh.has(recipe.id) &&
      !selectionRecheck.has(recipe.id) && !installRecheck.has(recipe.id) &&
      (recipe.id!==graphicsId||!graphicsNeedsDiscovery);
  }
  const checking = () => loadState==="loading" || Boolean(job);
  function managed(recipe) {
    if (loadState!=="ready") return null;
    const finding=discovery.get(recipe?.id);
    return finding?.status==="present" && finding.generation && finding.location ? finding : null;
  }
  function pendingRecovery(recipe,status="recoveryNeeded") {
    const finding=discovery.get(recipe?.id);
    return loadState==="ready" && finding?.status===status ? finding : null;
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
  function invalidateGraphicsOccurrence(recipe,expected) {
    if (!sameOccurrence(managed(recipe),expected)) return;
    clearVerification(recipe);
    discovery.delete(recipe.id);
    graphicsNeedsDiscovery=true;
  }
  function readyGraphics(recipe) {
    if (recipe?.id!==graphicsId || !recipe.verification || !recipe.imageKinds.length) return null;
    const finding=managed(recipe);
    if (!finding) return null;
    const backends=Object.keys(graphicsBackends).filter(backend=>{
      const result=verified.get(proofKey(recipe,backend));
      return result?.ok && sameOccurrence(result,finding);
    });
    return backends.length ? {...finding,backends} : null;
  }
  const checkButton = () => action(loadState==="loading"?"Checking this PC…":"Check this PC","discover","secondary","",!available||checking());

  async function discover() {
    if (!active() || !available || checking()) return;
    const request=++revision;
    verified.clear();
    loadState="loading"; loadError=""; changed("Checking this PC.");
    try {
      const report=await invoke("windows_native_discover");
      if (request!==revision || !active()) return;
      if (!Array.isArray(report?.components) || report.components.length!==recipes.size) throw Error("The Windows runtime returned an incomplete discovery report.");
      const next=new Map();
      let recoveries=0, confirmedInstalls;
      for (const finding of report.components) {
        if (!recipes.has(finding?.id) || next.has(finding.id) || !Object.hasOwn(observedLabels,finding.status) || finding.status==="notChecked") {
          throw Error("The Windows runtime returned an invalid discovery report.");
        }
        const location=fileLocation(finding.location),generation=managedGeneration(finding.managedGeneration);
        const recoveryGeneration=managedGeneration(finding.recoveryGeneration), selectionRevision=finding.selectionRevision;
        const {status}=finding;
        const blocked=status==="recoveryBlocked", installPending=installRecheck.has(finding.id);
        if (installPending && status==="notInstalled" && finding.location!==null) {
          throw Error("The Windows runtime returned an invalid discovery report.");
        }
        if (status==="present"
          ? !location || !generation || !isActiveSelectionRevision(selectionRevision) ||
            finding.recoveryGeneration!==undefined
          : finding.managedGeneration!==undefined || (hasRecoveryLocation(status)
            ? !location || !recoveryGeneration || (isBoundRecovery(status)
              ? !isSelectionRevision(selectionRevision) : selectionRevision!==undefined)
            : finding.recoveryGeneration!==undefined || selectionRevision!==undefined || (blocked && finding.location!==null))) {
          throw Error("The Windows runtime returned an invalid discovery report.");
        }
        if (isRecoveryStatus(status)) recoveries++;
        // A validated recovery observation hands off to the existing recovery
        // gate. An incomplete or blocked scan clears neither install hold.
        if (installPending && (status==="present" || status==="notInstalled" || hasRecoveryLocation(status))) {
          (confirmedInstalls??=[]).push(finding.id);
        }
        next.set(finding.id,{status,detail:text(finding.detail),location,generation,recoveryGeneration,selectionRevision});
      }
      const graphics=next.get(graphicsId);
      if (graphics?.status==="present"||graphics?.status==="notInstalled") graphicsNeedsDiscovery=false;
      for (const [id,finding] of next) {
        // An incomplete scan cannot resolve a selection that requires a fresh check.
        if (finding.status!=="incomplete") selectionRecheck.delete(id);
        if (finding.status==="recoveryBlocked" || (finding.status==="incomplete" && isRecoveryStatus(discovery.get(id)?.status))) {
          recoveryRefresh.add(id);
        } else if (finding.status==="present" || finding.status==="notInstalled" || hasRecoveryLocation(finding.status)) {
          recoveryRefresh.delete(id);
        }
      }
      // Do not clear the fence while processing a partially invalid report.
      if (confirmedInstalls) for (const id of confirmedInstalls) installRecheck.delete(id);
      discovery=next;
      recoveryCount=recoveries;
      loadState="ready";
      changed(recoveryRefresh.size
        ? "Native Windows discovery complete. Selection recovery still needs a check."
        : selectionRecheck.size ? "Native Windows discovery complete. The affected selection still needs a check."
        : installRecheck.size ? "Native discovery could not confirm the affected component’s current state. Check this PC again before retrying."
        : "Native Windows discovery complete.");
    } catch (err) {
      if (request!==revision || !active()) return;
      loadError=displayError(err); loadState="error"; changed("Native Windows discovery failed.");
    }
  }
  function deactivate() {
    revision++;
    loadState="idle"; loadError=""; recoveryCount=0;
    // Switching to WSL discards native evidence, not the need to recheck
    // unresolved recipes on this same Windows PC. Keep only their recipe IDs;
    // an install receipt still needs a fresh check, whether reported or unknown.
    for (const [id,finding] of discovery) if (isRecoveryStatus(finding.status)) recoveryRefresh.add(id);
    discovery.clear(); verified.clear(); latest=null;
    leaveNativeReview();
    leaveRoute();
  }
  function proofsFor(recipe) {
    if (selectionRecheck.has(recipe.id)) return [{label:"Check this PC before taking another action",tone:"gold"}];
    const finding=discovery.get(recipe.id), installCheck=installRecheck.get(recipe.id);
    if (installCheck==="reported" && !isRecoveryStatus(finding?.status)) return [{label:"Install reported",tone:"gold"}];
    if (loadState!=="ready" && finding) return [{label:"Last checked; refresh required",tone:"gold"}];
    if (recipe.id===graphicsId) {
      if(graphicsNeedsDiscovery)return [{label:"Check this PC before verifying the graphics selection",tone:"gold"}];
      const finding=managed(recipe);
      const checks=Object.entries(graphicsBackends).flatMap(([backend,label])=>{
        const result=verified.get(proofKey(recipe,backend));
        if (!result) return [];
        const pass=result.ok && sameOccurrence(result,finding);
        const status=pass ? "verified" : result.cancellationRequested ? "check not completed" : "check did not pass";
        return [{label:label+" "+status,tone:pass?"ok":"gold"}];
      });
      if (checks.length) return checks;
    }
    if (installCheck==="unconfirmed" && !isRecoveryStatus(finding?.status))
      return [{label:"Check this PC before retrying",tone:"gold"}];
    if (recoveryRefresh.has(recipe.id) && !isRecoveryStatus(finding?.status))
      return [{label:"Check this PC before taking another action",tone:"gold"}];
    const result=verified.get(proofKey(recipe));
    if (result) return [{label:result.ok?"Verification passed":result.cancellationRequested?"Verification not completed":"Verification failed",
      tone:result.ok?"ok":"gold"}];
    if (!finding && latest?.recipe===recipe && latest.operation==="remove" && latest.result.ok) return [{label:"Inactive",tone:"neutral"}];
    if (!finding && loadState==="ready") return [{label:"Refresh required",tone:"gold"}];
    const state=finding?.status ?? "notChecked";
    return [{label:observedLabels[state],tone:state==="present"?"ok":state==="incomplete"||isRecoveryStatus(state)?"gold":"neutral"}];
  }
  function verificationState(recipe) {
    const proofs=proofsFor(recipe);
    const markup=proofs.map(({label,tone})=>badge(label,tone)).join(" ");
    return proofs.length===1?markup:'<span class="native-backend-proofs">'+markup+'</span>';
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
  function recoveryAction(recipe,qualified=false) {
    const status=loadState==="ready"?discovery.get(recipe.id)?.status:null;
    if (status==="recoveryUnbound")
      return '<p class="quiet">The original files remain. Rusty Stack cannot restore this older selection or install over it. It will not attempt to finish the removal.</p>';
    if (qualified && (status==="recoveryBlocked" || recoveryRefresh.has(recipe.id)))
      return '<p class="quiet">Check this PC again before taking an action on this component.</p>';
    if (pendingRecovery(recipe,receiptOnlyStatus)) {
      return action("Review removal receipt"+(qualified?" for "+recipe.name:""),
        "review-removal-receipt","secondary",recipe.id,checking());
    }
    return pendingRecovery(recipe)?action("Review selection recovery"+(qualified?" for "+recipe.name:""),
      "restore-selection","secondary",recipe.id,checking()):"";
  }
  function recipeActions(recipe) {
    const selected=managed(recipe), graphicsReady=readyGraphics(recipe);
    return '<div class="actions">'
      +recoveryAction(recipe)
      +(mayInstall(recipe)?action(recipe.installLabel,"install","secondary",recipe.id,checking()):'')
      +(recipe.verification?action("Verify "+recipe.name,"verify","ghost",recipe.id,checking()||!selected):'')
      +(recipe.id===graphicsId && recipe.verification?action("Verify Direct3D GPU","verify-hardware","ghost",recipe.id,checking()||!selected):'')
      +(selected?action("Deactivate "+recipe.name,"remove","ghost",recipe.id,checking()):'')
      +(graphicsReady?action("Use native graphics stage","image","secondary",recipe.id,checking()):'')+'</div>';
  }
  function graphicsNote(recipe) {
    if (recipe.id!==graphicsId) return "";
    return recipe.imageKinds.length
      ? '<p class="facts">Verify '+esc(recipe.name)+' runs the WARP software test. Verify a Direct3D GPU separately to use that backend with your PFM images.</p>'
      : '<p class="facts">This build does not offer file operations for the stage.</p>';
  }
  function verificationRows() {
    if (!available || !recipes.size) return '<p class="empty">No approved native checks are available in this build.</p>';
    return '<ul class="native-verifications" aria-label="Native component checks">'+[...recipes.values()].map(recipe=>{
      const selected=managed(recipe);
      return '<li><div><strong>'+esc(recipe.name)+'</strong>'+verificationState(recipe)
        +'<p class="quiet">'+esc(recipe.verification||"This recipe has no runtime check.")+'</p></div><div class="actions">'
        +(recipe.verification?action("Verify "+recipe.name,"verify","secondary",recipe.id,checking()||!selected):"")
        +(recipe.id===graphicsId&&recipe.verification?action("Verify Direct3D GPU","verify-hardware","ghost",recipe.id,checking()||!selected):"")
        +recoveryAction(recipe,true)
        +'</div></li>';
    }).join("")+'</ul>';
  }
  function disposeLibrary() {
    nativeLibrary?.dispose();
    nativeLibrary=null;
    libraryAction=libraryContext="";
  }
  function filter() {
    if (!nativeLibrary) return;
    const emptyMessage=!available?"Native Windows setup is not available in this build."
      :!recipes.size?"No approved native components were supplied by this build."
      :"No native components match this search or category.";
    nativeLibrary.filter(query,nativeCategory,emptyMessage);
  }
  function libraryItems() {
    return [...recipes.values()].map(recipe=>{
      const labels=proofsFor(recipe).map(proof=>proof.label);
      if (recipe.installUnavailable) labels.push("Install unavailable");
      return {id:recipe.id,title:recipe.name,label:recipe.category,category:recipe.category,
        search:recipe.search,version:recipe.version,status:labels.join(" · "),native:true};
    });
  }
  function nativeRecipeDetails(item) {
    const recipe=recipes.get(item.id);
    const finding=discovery.get(recipe.id), selected=managed(recipe);
    const verifiedResult=recipe.id===graphicsId
      ? verified.get(proofKey(recipe,"warp")) ?? verified.get(proofKey(recipe,"hardware"))
      : verified.get(proofKey(recipe));
    const observed=verifiedResult?.location || finding?.location;
    return '<p class="library-detail-summary">'+esc(recipe.summary)+'</p>'
      +'<ul class="library-proof-list" aria-label="Verification status">'+proofsFor(recipe).map(proof=>
        '<li data-tone="'+esc(proof.tone)+'">'+esc(proof.label)+'</li>').join("")+'</ul>'
      +libraryFacts([["Component ID",recipe.id],["Category",recipe.category],["Recipe version",recipe.version||"Not reported"],
        ["Observation",verifiedResult?.detail || finding?.detail || "Check this PC to discover installed components."],
        [loadState==="ready"?(finding?.status===receiptOnlyStatus?"Retained folder":"Observed location"):"Last known location",observed],
        ["Managed generation",selected?.generation],
        ["Previous managed generation",finding?.recoveryGeneration],
        ["Publisher source",recipe.source],["Fresh install",recipe.installUnavailable],
        ["Download size",recipe.installUnavailable?"":bytesLabel(recipe.bytes)],
        ["Per-user scope",recipe.scope],["Verification",recipe.verification]])
      +recipeActions(recipe)+graphicsNote(recipe)+(recipe.credits?stageCreditsMarkup():'');
  }
  function syncNativeCatalog() {
    const items=libraryItems();
    if (!nativeLibrary) {
      view.innerHTML=libraryMarkup({
        description:"Find approved recipes, inspect local observations, and review changes on this Windows PC.",
        searchLabel:"Search native components",query,
        extras:'<span id="library-native-action"></span>',
        context:'<div id="library-native-context"></div><div id="native-operation"></div>'
          +(startup&&Object.hasOwn(startup,"frameworkReview")?'<div id="native-framework-review"></div>':''),
      });
      const frameworkSlot=view.querySelector("#native-framework-review");
      if(frameworkSlot)frameworkSlot.append(frameworkReviewPanel(view.ownerDocument,startup.frameworkReview,"windows"));
      nativeLibrary=createLibrary(view,nativeRecipeDetails);
      nativeLibrary.replace(items,null);
    } else {
      for (const item of items) nativeLibrary.update(item);
    }
    const actionSlot=view.querySelector("#library-native-action");
    const control=checkButton();
    if (libraryAction!==control) { actionSlot.innerHTML=control; libraryAction=control; }
    const status=info(), infoSlot=view.querySelector("#library-native-context");
    const context=banner(status.title,status.detail,"",loadState==="error");
    if (libraryContext!==context) { infoSlot.innerHTML=context; libraryContext=context; }
    filter();
    nativeLibrary.refreshDetail();
    if (stageCreditsOpen) syncStageCredits(view.querySelector("#native-stage-credits"));
  }
  function reportMarkup() {
    if (job) {
      return '<section class="surface operation" aria-label="Native operation"><p class="quiet" role="status" id="native-job-stage" tabindex="-1"></p>'
        +'<progress aria-label="Native operation progress" hidden></progress><p class="quiet" role="status" aria-atomic="true" id="native-job-cancellation"></p><div class="actions">'
        +action("Cancel native operation","cancel","ghost")+'</div></section>';
    }
    if (!latest) return "";
    const {recipe,operation,result,kind}=latest;
    const title=outcomeTitle(operation,result,kind);
    const detail=result.summary || result.detail || "The Windows runtime supplied no further details.";
    // The shared status announces recovery, uncertain installs and exact stale
    // selections. Keep the visible treatment without a second live announcer.
    const outcome=banner(title,recipe.name+": "+detail,"",!result.ok&&!result.cancelled,
      {alert:!resolvesRemoval(operation)&&!result.selectionInvalidated&&!result.installUnconfirmed});
    const canceledNeedsCheck=result.cancelled && mutatesSelection(operation) &&
      (selectionRecheck.has(recipe.id)||recoveryRefresh.has(recipe.id));
    const recheck=result.retainedAfterFailure || canceledNeedsCheck ? "Check this PC before taking another action"
      : operation==="install" && result.ok && installRecheck.get(recipe.id)==="reported" ? "Check this PC before verifying"
      : result.selectionInvalidated || (result.installUnconfirmed && installRecheck.has(recipe.id)) ||
          (mutatesSelection(operation) && !result.ok && !result.cancelled)
        ? "Check this PC before retrying" : resolvesRemoval(operation) && retainsFiles(operation) && result.ok && selectionRecheck.has(recipe.id)
          ? "Check this PC before installing again" : "";
    return '<section class="native-result" id="native-job-result" aria-label="Last native operation" tabindex="-1">'+outcome
      +(result.detail && result.summary?'<p class="quiet">'+esc(result.detail)+'</p>':'')
      +(result.location?'<p class="quiet">'+(result.retainedAfterFailure || retainsFiles(operation) && result.ok?"Retained files: ":operation==="image" && result.ok?(kind==="temporal"?"New result folder: ":"New output: "):"Reported location: ")
        +'<code>'+esc(result.location)+'</code></p>':'')
      +(retainsFiles(operation) && result.ok?'<p class="quiet">Files are still on disk. Rusty Stack no longer treats this generation as installed. No space was reclaimed or automated restore provided.</p>':'')
      +(recheck?'<div class="actions">'+action(recheck,"discover","secondary","",checking())+'</div>':'')
      +(result.cancellationRequested&&!result.cancelled?'<p class="quiet">Cancellation was requested, but the operation did not confirm cancellation. Check this PC before retrying if the reported outcome is unclear.</p>':'')
      +(operation==="install" && result.ok?'<p class="quiet">'+(installSelfChecks.has(recipe.id)
        ?'The initial install runs a local check before registration. Use Verify to recheck the current installation.'
        :'Installation alone does not verify the runtime or any games. Run the available check before relying on it.')+'</p>':'')+'</section>';
  }
  function currentOperationPanel() {
    const route=currentRoute();
    return active()&&nativeOperationSurfaces.has(route)&&mountedRoute===route?view.querySelector("#native-operation"):null;
  }
  function updateProgress(target) {
    if (!job || !target) return;
    const stage=target.querySelector("#native-job-stage");
    const progress=target.querySelector("progress");
    if (!stage || !progress) return;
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
  }
  function paintCancellation(target,state) {
    const status=target?.querySelector("#native-job-cancellation");
    const button=target?.querySelector('[data-native-action="cancel"]');
    if (!status || !button) return false;
    const message=cancelCopy[state];
    if (status.textContent!==message) status.textContent=message;
    const label=state==="idle"?"Cancel native operation":state==="requesting"?"Requesting cancellation…":
      state==="accepted"?"Cancellation requested":"Retry cancellation";
    if (button.textContent!==label) button.textContent=label;
    const disabled=String(cancelLocked(state));
    if (button.getAttribute("aria-disabled")!==disabled) button.setAttribute("aria-disabled",disabled);
    return true;
  }
  function showCancellation(pending,state) {
    pending.cancelState=state;
    if (!paintCancellation(currentOperationPanel(),state)) announce(cancelCopy[state]);
  }
  function updateOperation() {
    const target=view.querySelector("#native-operation");
    if (target) {
      target.innerHTML=reportMarkup();
      if (job) {
        updateProgress(target);
        paintCancellation(target,job.cancelState);
      }
    }
  }
  function checksShell() {
    return chapter("03","Diagnostics","System checks","Inspect this Windows PC. No WSL checks are used for this target.")
      +'<div id="native-checks-content"></div>'+frameDiagnosticsPanel();
  }
  function checksContent() {
    const status=info();
    return banner(status.title,status.detail,checkButton(),loadState==="error")+ '<div id="native-operation"></div>'
      +'<div class="section-title"><h2>Native verification</h2><span class="small-copy">Run a check for an individual component.</span></div>'
      +verificationRows();
  }
  function overview() {
    const status=info();
    const guideLabel=guide.finished?"Reopen the guide":guide.skipped||guide.step?"Resume guided setup":"Open guided setup";
    let inventory={label:"Not checked yet",detail:"Check this PC to see the state of the native recipes. Discovery does not install or run them."};
    if (inventoryNeedsRefresh()) {
      inventory={label:"Refresh required",detail:"Use Check this PC to see the complete component inventory again."};
    } else if (loadState==="ready") {
      let detected=0,incomplete=0,absent=0;
      for (const finding of discovery.values()) {
        if (finding.status==="present") detected++;
        else if (finding.status==="incomplete" || isRecoveryStatus(finding.status)) incomplete++;
        else if (finding.status==="notInstalled") absent++;
      }
      const items=Array.from(discovery,([id,finding])=>({label:recipes.get(id).name,status:observedLabels[finding.status]}));
      inventory={items,total:items.length,detected,label:detected+" detected",detail:incomplete+" need attention · "+absent+" not installed. Runtime verification is separate from discovery."};
    } else if (loadState==="error") inventory={label:"Discovery unavailable",detail:"The last scan did not complete. Check this PC again before relying on local component state."};
    const activity=latest?{label:outcomeTitle(latest.operation,latest.result,latest.kind),detail:latest.recipe.name+". See the result below for its reported outcome."}
      :loadState==="ready"?{label:"Native discovery completed",detail:"The last full scan inspected "+recipes.size+" native recipe records."}:undefined;
    return controlRoom({target:"Windows (this PC)",runtime:status.title,detail:status.detail,tone:"status-tone "+status.tone,
      source:"Windows native recipes",count:recipes.size+" available recipes",guideLabel,guideStep:guide.step+1,guideTotal:steps.length,
      guideTitle:steps[guide.step],guideStorageNotice:guideSessionOnly?guideSessionNotice:"",
      native:true,guideFinished:guide.finished,showWelcome:!guide.finished&&!guide.skipped&&!guide.step,inventory,activity,primaryMarkup:checkButton(),browseMarkup:go("Browse native components","components","secondary"),targetMarkup:targetPicker()})
      +'<div id="native-operation"></div>';
  }
  function guideFoundationActions(operation) {
    if (!foundations.length) return "";
    const choices=foundations.map(recipe => {
      const recovery=recoveryAction(recipe,true);
      const button=recovery || (operation==="install" && mayInstall(recipe)
        ? action(recipe.installLabel,"install","secondary",recipe.id,checking())
        : operation==="verify" && recipe.verification
          ? action("Verify "+recipe.name,"verify","secondary",recipe.id,checking()||!managed(recipe)) : "");
      return '<li><span><strong>'+esc(recipe.name)+'</strong> '+verificationState(recipe)+'</span>'
        +(button?'<div class="actions">'+button+'</div>':'')+'</li>';
    });
    return '<ul class="native-setup-items" aria-label="Native foundation recipes">'+choices.join("")+'</ul>';
  }
  function guideEvidence(step) {
    if (step===1) {
      const status=info();
      return banner(status.title,status.detail,checkButton(),loadState==="error");
    }
    if (step===2 || step===3) return guideFoundationActions(step===2?"install":"verify");
    return "";
  }
  function guideBody(evidence) {
    switch (guide.step) {
      case 0: return '<p class="quiet">Choose Windows (this PC) to run tools directly in Windows. Use Existing WSL 2 only for a Linux distribution you already set up.</p>'
        +targetPicker()+'<p class="quiet" data-guide-note>Packages stay in the selected target. Opening the guide does not install drivers, change security settings, or enable Windows features.</p>';
      case 1: return '<p class="quiet">A read-only scan looks for the approved packages this build knows how to check. It does not install drivers or request administrator approval. An unlisted component is not evidence your hardware is unsupported.</p>'
        +evidence;
      case 2: return '<p class="quiet">The native component library lists only recipes this build exposes. Read each recipe’s source, size and install scope before choosing to install. Some ROCm components are separate from framework or driver setup.</p>'
        +'<p class="quiet">An install changes only the per-user location stated in its review. It does not update the system PATH or change security policy. A gaming launcher recipe covers only the publisher’s standalone launcher, not models or games.</p>'
        +evidence+'<div class="actions">'+go("Browse native components","components","primary")+'</div>';
      default: return '<p class="quiet">After installation, run verification for the component. It shows only what the native check actually exercised. A detected package or a successful installer does not on its own verify native compute.</p>'
        +evidence+'<div class="actions">'+go("Go to native checks","checks","primary")+'</div>';
    }
  }
  const guideStorageMarkup=()=>'<p id="native-guide-storage" class="quiet">'+guideSessionNotice+'</p>';
  function guideMarkup(evidence) {
    return chapter("04","Field guide","Guided setup","Set up tools on this Windows PC. You can pause and return anytime.")
      +guideControls(steps,guide.step,"native-guide-step",action("Pause guide","skip"))
      +'<div class="guide-layout"><ol class="surface guide-steps" aria-label="Native Windows guide steps">'
      +steps.map((step,i) => '<li><button class="step-link" type="button" data-native-action="step" data-native-id="'+i+'"'
        +(i===guide.step?' aria-current="step"':'')+'><span class="step-no">0'+(i+1)+'</span><span>'+step+'</span></button></li>').join("")
      +'</ol><section class="surface guide-card" aria-labelledby="guide-step-title"'+(guide.step===0?' data-guide-first':'')+'><p class="step-label">STEP 0'+(guide.step+1)+' / 04</p>'
      +'<h2 id="guide-step-title" tabindex="-1">'+steps[guide.step]+'</h2>'
      +(guideSessionOnly?guideStorageMarkup():"")+guideBody(evidence)
      +'<div id="native-operation"></div><div class="actions">'
      +(guide.step?action("Back","step","ghost",String(guide.step-1)):"")
      +(guide.step<steps.length-1?action("Continue","step","primary",String(guide.step+1)):action("Finish guide","finish","primary"))
      +action("Skip for now","skip")+'</div>'
      +(guide.step===steps.length-1?'<p class="first-answer-next">Optional next lesson · '+firstAnswerLink+'</p>':'')
      +'</section></div>';
  }
  function mountGuide() {
    const step=guide.step;
    if (mountedGuide?.step!==step) {
      const evidence=guideEvidence(step);
      view.innerHTML=guideMarkup(evidence);
      mountedGuide={step,evidence,sessionOnly:guideSessionOnly};
      return;
    }
    if(mountedGuide.sessionOnly!==guideSessionOnly) {
      if(guideSessionOnly)view.querySelector("#guide-step-title").insertAdjacentHTML("afterend",guideStorageMarkup());
      else view.querySelector("#native-guide-storage")?.remove();
      mountedGuide.sessionOnly=guideSessionOnly;
    }
    // Background receipts must not replace the current lesson's navigation
    // or native picker. Only the observation and target availability can change.
    if (step===0) {
      const picker=view.querySelector("#windows-execution-target");
      const disabled=!canSwitchTarget();
      if (picker.disabled!==disabled) picker.disabled=disabled;
      return;
    }
    const evidence=guideEvidence(step);
    if (mountedGuide.evidence!==evidence) {
      // Discovery always has a banner. The foundation list is present in
      // both snapshots or neither, since the startup recipe list is fixed.
      view.querySelector(step===1?".guide-card > .banner":".guide-card > .native-setup-items").outerHTML=evidence;
      mountedGuide.evidence=evidence;
    }
  }
  function leaveRoute() {
    disposeLibrary();
    mountedRoute=null;
    mountedGuide=null;
  }
  function mount(route) {
    if (route!=="guide") mountedGuide=null;
    if (route==="components") {
      syncNativeCatalog();
    } else {
      disposeLibrary();
      if (route==="checks") view.querySelector("#native-checks-content").innerHTML=checksContent();
      else if (route==="guide") mountGuide();
      else view.innerHTML=overview();
    }
    mountedRoute=route;
    if (stageCreditsOpen) syncStageCredits(view.querySelector("#native-stage-credits"));
    updateOperation();
  }
  function beginReview(review) {
    if (!active() || modal.open || !ownsReview(review)) return false;
    confirmation=review;
    return true;
  }
  function confirmInstall(recipe,origin,route) {
    if (!mayInstall(recipe) || !beginReview({recipe,origin,route,operation:"install"})) return;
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
  const primaryReviewAction = label => action(label,"apply","primary");
  function framedReview(content,choices) {
    const controls='<div class="actions">'+action("Cancel","close","ghost")+choices+'</div>';
    modal.innerHTML='<div class="native-confirmation-layout"><div class="native-confirmation-review" tabindex="0" role="region" aria-label="Review details">'+content+'</div>'+controls+'</div>';
    modal.showModal();
    modal.querySelector('[data-native-action="close"]').focus({preventScroll:true});
  }
  function confirmDirectmlVerification(recipe,origin,route) {
    const selected=managed(recipe);
    if (!recipe.verification || !selected ||
        !beginReview({recipe,origin,route,operation:"verify",generation:selected.generation})) return;
    framedReview('<h2 id="dialog-title">Review DirectML verification</h2><p id="dialog-body">'
      +esc(recipe.verification)+'</p><p class="quiet">This only selects an adapter for the test. Your GPU settings and environment stay unchanged.</p>',
      primaryReviewAction("Run DirectML check"));
  }
  function confirmRemove(recipe,origin,route) {
    const selected=managed(recipe);
    if (!selected ||
        !beginReview({recipe,origin,route,selection:selected,operation:"remove",generation:selected.generation})) return;
    framedReview('<h2 id="dialog-title">Review native removal</h2><p id="dialog-body">Deactivate only the selected Rusty Stack-managed installation on this Windows PC. Its files will be moved to a retained folder, not deleted. This app cannot restore that installation.</p>'
      +'<dl class="native-plan"><dt>Component</dt><dd>'+esc(recipe.name)+'</dd><dt>Managed generation</dt><dd><code>'+esc(selected.generation)+'</code></dd>'
      +'<dt>Current location</dt><dd><code>'+esc(selected.location)+'</code></dd></dl>'
      +'<p class="quiet">Rusty Stack will stop using this generation. Other SDKs and components, games, machine and user PATH, and open shells stay unchanged. Files outside this managed generation are not moved. Files inside it remain on disk in the reported folder, so this does not free disk space.</p>'
      +'<p class="quiet">Selection recovery applies only if a removal was interrupted before the files moved, not after a completed removal.</p>',primaryReviewAction("Deactivate and keep files"));
  }
  function ownsOperationControl(origin,route) {
    // The requested route can already differ while its old view is mounted.
    return nativeOperationSurfaces.has(route)&&mountedRoute===route&&currentRoute()===route&&
      view.contains(origin)&&!checking()&&!origin.disabled&&!origin.closest("[hidden]");
  }
  function ownsReview({origin,route,recipe,selection,operation}) {
    if(!ownsOperationControl(origin,route))return false;
    if (operation==="image") return sameOccurrence(selection,managed(recipe));
    if (operation==="recoverRemoval") return pendingRecovery(recipe)===selection;
    if (operation==="finalizeRemovalReceipt") return pendingRecovery(recipe,receiptOnlyStatus)===selection;
    return operation!=="remove" || managed(recipe)===selection;
  }
  function leaveNativeReview() {
    if (!confirmation) return;
    confirmation=null;
    if (modal.open) modal.close();
  }
  function reviewInterruptedRemoval(recipe,origin,route) {
    const recovery=pendingRecovery(recipe);
    if (!recovery ||
        !beginReview({recipe,origin,route,selection:recovery,operation:"recoverRemoval",generation:recovery.recoveryGeneration})) return;
    framedReview('<h2 id="dialog-title">Review Windows selection recovery</h2><p id="dialog-body">Removal was interrupted. This generation is inactive, and its files are still in their original location. Choose whether to finish the removal or select it again.</p>'
      +'<dl class="native-plan"><dt>Component</dt><dd>'+esc(recipe.name)+(recipe.version?' '+esc(recipe.version):'')+'</dd>'
      +'<dt>Previous managed generation</dt><dd><code>'+esc(recovery.recoveryGeneration)+'</code></dd>'
      +'<dt>Original location</dt><dd><code>'+esc(recovery.location)+'</code></dd></dl>'
      +'<p class="quiet"><strong>Finish removal and keep files.</strong> Keep this generation inactive and move its folder to retained storage. Nothing is deleted, and Rusty Stack cannot restore the selection after the move.</p>'
      +'<p class="quiet"><strong>Restore selection.</strong> Select this generation again without moving its files. Use Verify separately to check it.</p>'
      +'<p class="quiet">Neither option downloads or runs software, changes PATH, or affects other installations.</p>',
      action("Restore selection","restore-recovery","secondary")+action("Finish removal and keep files","finish-recovery","primary"));
  }
  function reviewRetainedReceipt(recipe,origin,route) {
    const recovery=pendingRecovery(recipe,receiptOnlyStatus);
    if (!recovery || !beginReview({recipe,origin,route,selection:recovery,
      operation:"finalizeRemovalReceipt",generation:recovery.recoveryGeneration})) return;
    framedReview('<h2 id="dialog-title">Review removal receipt</h2>'
      +'<p id="dialog-body">This installation is inactive, and its files have already been moved to the retained folder. Finalizing the receipt does not move or restore them.</p>'
      +'<dl class="native-plan"><dt>Component</dt><dd>'+esc(recipe.name)+'</dd>'
      +'<dt>Previous managed generation</dt><dd><code>'+esc(recovery.recoveryGeneration)+'</code></dd>'
      +'<dt>Retained folder</dt><dd><code>'+esc(recovery.location)+'</code></dd></dl>'
      +'<p class="quiet">Only the removal record changes. Your files stay in the folder shown. Nothing is installed, deleted or run, and PATH and other installations stay unchanged.</p>',
    primaryReviewAction("Finalize removal receipt"));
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
  const imageConfirmLabel = kind => kind==="temporal" ? "Choose temporal files" : "Choose PFM files";
  function confirmImage(recipe,origin,route) {
    const selected=readyGraphics(recipe);
    if (!selected ||
        !beginReview({recipe,origin,route,operation:"image",generation:selected.generation,selection:selected})) return;
    const kinds=recipe.imageKinds;
    const initial=kinds[0];
    const operands=kinds.map(kind=>kind==="temporal" ? temporalControls(initial===kind) : kind==="transfer"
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
      +'<p class="quiet" id="native-image-device-note">Only backends verified for this generation can be selected. WARP runs in software. Direct3D GPU uses the adapter verified in this session, with no software fallback. If that adapter is unavailable, verify again.</p>'
      +'<p class="quiet">PFM stores floating-point RGB and does not carry an embedded colour profile. The stage does not denoise images, run a neural model, or interact with a game.</p>',primaryReviewAction(imageConfirmLabel(initial)));
  }
  modal.addEventListener("change",event => {
    if (confirmation?.operation!=="image") return;
    refreshTemporalHelp(event.target);
    if (event.target.id!=="native-image-kind") return;
    const kind=event.target.value;
    if (!confirmation.recipe.imageKinds.includes(kind)) return;
    for (const panel of modal.querySelectorAll("[data-image-kind]")) {
      const selected=panel.dataset.imageKind===kind;
      panel.hidden=!selected;
      panel.disabled=!selected;
    }
    modal.querySelector("#native-image-instructions").textContent=imageModes[kind].instructions;
    modal.querySelector('[data-native-action="apply"]').textContent=imageConfirmLabel(kind);
  });
  function readImagePlan(recipe,selection) {
    const kind=modal.querySelector("#native-image-kind").value;
    const backend=modal.querySelector("#native-image-backend").value;
    const current=readyGraphics(recipe);
    if (!recipe.imageKinds.includes(kind) || !sameOccurrence(selection,current) || !current.backends.includes(backend)) return null;
    const target={generation:selection.generation,selectionRevision:selection.selectionRevision};
    if (kind==="temporal") {
      const settings=readTemporalSettings(modal);
      return settings ? {...target,kind,backend,settings} : null;
    }
    if (kind==="transfer") {
      const curve=modal.querySelector('[data-image-kind="transfer"] select').value;
      return Object.hasOwn(imageCurves,curve) ? {...target,kind,backend,settings:{curve}} : null;
    }
    const settings={};
    for (const {key,max} of imageNumbers[kind].fields) {
      const input=modal.querySelector("#native-image-"+key);
      const value=input.valueAsNumber;
      if (!input.reportValidity() || !Number.isFinite(value) || value<0 || value>max) return null;
      settings[key]=value;
    }
    return {...target,kind,backend,settings};
  }
  modal.addEventListener("close",() => {
    if (!confirmation || modal.open) return;
    const {origin,route}=confirmation;
    confirmation=null;
    if (active() && mountedRoute===route && currentRoute()===route && view.contains(origin) &&
        !origin.disabled && document.activeElement===document.body) origin.focus({preventScroll:true});
  });

  async function runNative(recipe,operation,args,command) {
    if (!active() || !available || !recipe || checking()) return;
    let id;
    try { id=newNativeJobId(); }
    catch {
      announce("The Windows operation could not be identified. Reopen Rusty Stack and try again.");
      return;
    }
    const recovery=operation==="finalizeRemovalReceipt"?pendingRecovery(recipe,receiptOnlyStatus)
      :reviewsOriginalRecovery(operation)?pendingRecovery(recipe):null;
    const reviewedSelection=operation==="remove"?managed(recipe):recovery;
    const graphicsOperation=recipe.id===graphicsId&&(operation==="verify"||operation==="image");
    const pending={id,recipe,operation,kind:args.kind,cancelState:"idle",progress:null};
    job=pending; latest=null;
    changed(nativeOperationCopy[operation].start+recipe.name+".");
    if (document.activeElement===document.body || document.activeElement===view || modal.contains(document.activeElement)) {
      view.querySelector("#native-job-stage")?.focus();
    }
    let installAttempted=false;
    try {
      const progress=channel();
      progress.onmessage = value => {
        if (job!==pending) return;
        const next={stage:text(value?.stage,120),done:value?.done,total:value?.total};
        const prior=job.progress;
        if (prior?.stage===next.stage && prior.done===next.done && prior.total===next.total) return;
        job.progress=next;
        updateProgress(currentOperationPanel());
      };
      installAttempted=operation==="install";
      const response=await invoke(command,{request:{...args,jobId:pending.id},progress});
      if (typeof response?.ok!=="boolean") throw Error("The Windows runtime returned an incomplete operation report.");
      const location=fileLocation(response.location);
      const generation=managedGeneration(response.managedGeneration);
      let selectionInvalidated=false;
      if (response.invalidatedManagedGeneration!==undefined) {
        if (operation!=="verify" || graphicsOperation || response.ok || response.cancelled!==undefined ||
            response.location!==null || response.managedGeneration!==undefined || response.selectionRevision!==undefined ||
            response.invalidatedSelectionRevision!==undefined || response.invalidatedGraphicsBackend!==undefined ||
            response.invalidatedManagedGeneration!==args.generation) {
          throw Error("The Windows runtime returned inconsistent managed selection evidence.");
        }
        if (managed(recipe)?.generation===args.generation) {
          selectionInvalidated=true;
          clearVerification(recipe);
          discovery.delete(recipe.id);
          selectionRecheck.add(recipe.id);
        }
      }
      if (response.invalidatedSelectionRevision!==undefined) {
        if (!graphicsOperation||response.ok||response.cancelled||location||response.invalidatedGraphicsBackend!==undefined||
            generation!==args.generation||response.invalidatedSelectionRevision!==args.selectionRevision) {
          throw Error("The Windows runtime returned inconsistent graphics selection evidence.");
        }
        invalidateGraphicsOccurrence(recipe,args);
      }
      if (response.invalidatedGraphicsBackend!==undefined) {
        if (operation!=="image" || recipe.id!==graphicsId || response.ok ||
            args.backend!=="hardware" || response.invalidatedGraphicsBackend!=="hardware" ||
            generation!==args.generation) {
          throw Error("The Windows runtime returned inconsistent graphics adapter evidence.");
        }
        const prior=proofKey(recipe,"hardware");
        if (sameOccurrence(verified.get(prior),args)) verified.delete(prior);
      }
      if (response.ok && (operation==="image"||operation==="verify") && generation!==args.generation) {
        if(operation==="image")invalidateGraphicsOccurrence(recipe,args);
        throw Error("The Windows runtime did not confirm the selected generation. Check this PC before trying again.");
      }
      if (response.ok && graphicsOperation && response.selectionRevision!==args.selectionRevision) {
        if(operation==="image")invalidateGraphicsOccurrence(recipe,args);
        throw Error("The Windows runtime did not confirm the reviewed graphics selection. Check this PC and verify it again.");
      }
      if (response.ok && (operation==="remove" || operation==="image") && !location) {
        throw Error("The Windows runtime did not return the resulting file location. Check the component before retrying.");
      }
      let retainedAfterFailure=false;
      if (resolvesRemoval(operation)) {
        const reviewed=recovery && generation===recovery.recoveryGeneration &&
          response.selectionRevision===recovery.selectionRevision && response.cancelled===undefined;
        const matchesLocation=Boolean(location && (operation==="finishRemoval"
          ?location!==recovery?.location:location===recovery?.location));
        if (response.ok && (!reviewed || !matchesLocation)) {
          throw Error(operation==="restoreSelection"?"The Windows runtime did not confirm the reviewed selection and original location."
            :"The Windows runtime did not confirm the reviewed removal attempt and retained location.");
        }
        if (retainsFiles(operation) && !response.ok && (response.location!==null ||
            response.managedGeneration!==undefined || response.selectionRevision!==undefined)) {
          if (!reviewed || !matchesLocation) throw Error("The Windows runtime returned an inconsistent removal completion report.");
          // The exact directory is known, but the receipt did not complete.
          // Never put this path into the bounded error text or infer success.
          retainedAfterFailure=true;
        }
      }
      if (operation==="install" && response.ok &&
          (!location || !generation || response.cancelled!==undefined || response.selectionRevision!==undefined)) {
        throw Error("The Windows runtime did not confirm the installed generation and location.");
      }
      if ((operation==="install" || mutatesSelection(operation)) && response.cancelled===true &&
          (response.ok || response.managedGeneration!==undefined || response.selectionRevision!==undefined || response.location!==null)) {
        throw Error("The Windows runtime returned an inconsistent selection cancellation receipt.");
      }
      latest={recipe,operation,kind:pending.kind,result:{ok:response.ok,summary:text(response.summary),detail:text(response.detail),location,
        installUnconfirmed:installAttempted && !response.ok && response.cancelled!==true,
        generation,selectionInvalidated,retainedAfterFailure,selectionRevision:graphicsOperation&&response.ok?response.selectionRevision:undefined,
        cancelled:!response.ok && response.cancelled===true,
        cancellationRequested:mayHaveRequestedCancel(pending.cancelState) && !response.ok && !selectionInvalidated && !retainedAfterFailure}};
    } catch (err) {
      latest={recipe,operation,kind:pending.kind,result:{ok:false,detail:displayError(err),
        installUnconfirmed:installAttempted,cancellationRequested:mayHaveRequestedCancel(pending.cancelState)}};
    } finally {
      latest.discoveryRevision=revision;
      if (operation==="verify") {
        const selection=managed(recipe);
        if (selection?.generation===args.generation&&(!graphicsOperation||sameOccurrence(selection,args)))
          verified.set(proofKey(recipe,args.backend),latest.result);
      }
      // Reported and uncertain attempts both need a fresh observation. The
      // install receipt itself is not authority for the current selection.
      if (installAttempted && latest.result.ok) installRecheck.set(recipe.id,"reported");
      else if (latest.result.installUnconfirmed) installRecheck.set(recipe.id,"unconfirmed");
      if (installAttempted || (operation==="remove" && !latest.result.cancelled)) {
        clearVerification(recipe);
        discovery.delete(recipe.id); // The previous observation can no longer authorize an action.
        if (operation==="remove" && !latest.result.ok) recoveryRefresh.add(recipe.id);
      }
      if (resolvesRemoval(operation) && !latest.result.cancelled) {
        if (isBoundRecovery(discovery.get(recipe.id)?.status)) recoveryCount--;
        clearVerification(recipe);
        if (operation==="restoreSelection" && latest.result.ok) {
          const {location,generation}=latest.result;
          if(recipe.id===graphicsId)graphicsNeedsDiscovery=false;
          discovery.set(recipe.id,{status:"present",location,generation,selectionRevision:recovery.selectionRevision,
            detail:"Selection restored. Use Verify to check the current files."});
        } else {
          discovery.delete(recipe.id);
          if (latest.result.ok) selectionRecheck.add(recipe.id);
          else recoveryRefresh.add(recipe.id);
        }
      }
      // Windows can confirm cancellation before validating the reviewed
      // selection under its store lease. This request made no changes, but
      // another instance may have changed the selection or recovery meanwhile.
      const recheckCanceledSelection=latest.result.cancelled && reviewedSelection &&
        discovery.get(recipe.id)===reviewedSelection;
      if (recheckCanceledSelection) {
        clearVerification(recipe);
        discovery.delete(recipe.id);
        if (operation==="remove") selectionRecheck.add(recipe.id);
        else {
          recoveryCount--;
          recoveryRefresh.add(recipe.id);
        }
      }
      const recheckNotice=!recheckCanceledSelection?"":operation==="remove"
        ?" Check this PC to see whether this installation is still selected."
        :" Check this PC to see whether this recovery is still current.";
      const focusWasInJob=view.querySelector("#native-operation")?.contains(document.activeElement);
      job=null;
      changed(latest.result.selectionInvalidated ? "Component selection changed. Check this PC before taking another action."
        : outcomeTitle(operation,latest.result,pending.kind)+"."+recheckNotice);
      // If the operation removed the focused progress/Cancel control, land on
      // its result. Do not steal focus after the user has moved elsewhere.
      if (active() && focusWasInJob) view.querySelector("#native-job-result")?.focus();
    }
  }
  function apply(recipe,operation,generation,backend,review) {
    if (!recipe) return;
    if (operation==="install" && !mayInstall(recipe)) return;
    const selected=managed(recipe);
    if (operation==="verify" && (!recipe.verification || !selected || selected.generation!==generation)) {
      announce("Check this PC again before verifying the selected installation.");
      return;
    }
    const args={id:recipe.id,operation};
    if (mutatesSelection(operation)) {
      if (!review || review.operation!==(reviewsOriginalRecovery(operation)?"recoverRemoval":operation) ||
          !ownsReview(review)) return;
      args.selectionRevision=review.selection.selectionRevision;
    }
    if (operation==="verify" || mutatesSelection(operation)) args.generation=generation;
    if (operation==="verify" && recipe.id===graphicsId) {
      if (!Object.hasOwn(graphicsBackends,backend)) return;
      args.backend=backend;args.selectionRevision=selected.selectionRevision;
    }
    void runNative(recipe,operation,args,"windows_native_apply");
  }
  async function cancel() {
    const pending=job;
    if (!pending || cancelLocked(pending.cancelState)) return;
    const earlierUnconfirmed=cancelUnconfirmed(pending.cancelState);
    showCancellation(pending,"requesting");
    let reply;
    try { reply=await invoke("windows_native_cancel",{jobId:pending.id}); }
    catch { /* A dropped reply does not show whether Windows got the request. */ }
    if (job!==pending) return;
    // An affirmative reply only records the request. Terminal ownership and
    // byte progress still belong to the native operation itself.
    showCancellation(pending,reply===true?"accepted":reply===false?
      (earlierUnconfirmed?"previousUnconfirmed":"refused"):"unconfirmed");
  }
  function handle(verb,id,control,route) {
    if (!active()) return;
    if (verb==="discover") void discover();
    if (verb==="verify" || verb==="verify-hardware") {
      const recipe=recipes.get(id);
      if (!ownsOperationControl(control,route)) return;
      if (verb==="verify" && recipe?.id===directmlId) {
        confirmDirectmlVerification(recipe,control,route);
      } else if (verb!=="verify-hardware" || recipe?.id===graphicsId) {
        apply(recipe,"verify",managed(recipe)?.generation,recipe?.id===graphicsId ? (verb==="verify-hardware"?"hardware":"warp") : undefined);
      }
    }
    if (verb==="install") confirmInstall(recipes.get(id),control,route);
    if (verb==="remove" && nativeOperationSurfaces.has(route)) confirmRemove(recipes.get(id),control,route);
    if (verb==="restore-selection" && nativeOperationSurfaces.has(route)) reviewInterruptedRemoval(recipes.get(id),control,route);
    if (verb==="review-removal-receipt" && nativeOperationSurfaces.has(route)) reviewRetainedReceipt(recipes.get(id),control,route);
    if (verb==="image") confirmImage(recipes.get(id),control,route);
    if (verb==="cancel" && currentOperationPanel()?.contains(control)) void cancel();
    if (verb==="close" && confirmation) modal.close();
    const recoveryChoice=verb==="restore-recovery"?"restoreSelection":verb==="finish-recovery"?"finishRemoval":null;
    if ((verb==="apply" || recoveryChoice) && confirmation && modal.open && modal.contains(control)) {
      const review=confirmation;
      if ((review.operation==="recoverRemoval")!==Boolean(recoveryChoice)) return;
      const {recipe,generation}=review,operation=recoveryChoice??review.operation;
      if (!ownsReview(review)) {
        leaveNativeReview();
        if (currentRoute()===review.route) announce(mutatesSelection(operation)
          ? "The reviewed selection changed. Check this PC before trying again."
          : "That review is no longer current. Open the review again before continuing.");
        return;
      }
      if (operation==="image") {
        const plan=readImagePlan(recipe,review.selection);
        if (!plan || checking()) return;
        modal.close();
        void runNative(recipe,operation,plan,"windows_native_image");
      } else {
        modal.close();
        apply(recipe,operation,generation,undefined,review);
      }
    }
    if (verb==="pause-intro" && route==="overview") {
      guide.skipped=true;
      const transition=saveGuide();
      changed(guideActionReceipt("Welcome dismissed. Guided setup remains in navigation.",transition));
      view.focus({preventScroll:true});
    }
    if (verb==="step" && route==="guide" && /^[0-3]$/.test(id)) {
      guide.step=Number(id); guide.skipped=false;
      changed(saveGuide());
      document.getElementById("guide-step-title").focus();
    }
    if (route==="guide" && (verb==="finish" || verb==="skip")) {
      guide.finished=verb==="finish" || guide.finished; guide.skipped=verb==="skip";
      const transition=saveGuide();
      navigate("overview");
      const outcome=guide.skipped?"Native guide paused.":"Native guide finished. Installation is separate.";
      announce(guideActionReceipt(outcome,transition));
    }
  }
  // Preferences adapters: these only change the native walkthrough, never an install.
  function guideState() { return {...guide}; }
  function setGuide(next) {
    if (!next || !Number.isInteger(next.step) || next.step<0 || next.step>=steps.length ||
        typeof next.skipped!=="boolean" || typeof next.finished!=="boolean") return "refused";
    Object.assign(guide,{step:next.step,skipped:next.skipped,finished:next.finished});
    saveGuide();
    return guideSessionOnly?"sessionOnly":"saved";
  }
  return {mount,checksShell,handle,deactivate,info,checksButtonInfo,guideState,setGuide,leaveRoute,leaveNativeReview,blocksSwitch:()=>Boolean(confirmation||job),
    input(value) { query=value.slice(0,100); filter(); },
    category(value) { nativeCategory=value; filter(); }};
}
