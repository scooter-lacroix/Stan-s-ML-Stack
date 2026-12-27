// Run from any directory with: PLAYWRIGHT_MODULE=/path/to/playwright node desktop/tests/ui/smoke.mjs
// Optional: CHROMIUM_BIN=/usr/bin/chromium QA_OUTPUT=/absolute/path FRAME_SAMPLE=1 AXE_CORE=/path/to/axe.min.js
import assert from "node:assert/strict";
import {createServer} from "node:http";
import {mkdir, readFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {fixtureBrowserOptions,verifyLinuxChromiumSandbox} from "./chromium-sandbox.mjs";
import {desktopSampleHost, frameSample, sampleIdle} from "./perf.mjs";
import {verifyFirstFrameActivation,verifyFrameLoader} from "./frame-loader.mjs";
import {monitorReportDigest,verifyReportParts} from "./report-parts.mjs";
import {verifyWslEvidence} from "./wsl-evidence.mjs";
import {verifyHostCheckEvidence} from "./host-check-evidence.mjs";
import {verifyRouteFocus} from "./route-focus.mjs";
import {verifyStableRuntimeViews} from "./runtime-view.mjs";
import {verifyTemporalAdapterRevocation,verifyTemporalStage} from "./temporal-controls.mjs";
import {hostLibraryFilters,verifyLibraryFilterStatus,verifyLibraryReplacement} from "./library-view.mjs";
import {verifyGraphicsSelectionOccurrence,verifyGraphicsVerificationOccurrence,verifyManagedVerificationRediscovery,verifyNativeManagement,verifyNativeReviewHistory,verifyNativeRemovalCompletion,verifyNativeRetainedReceipt,verifyNativeSelectionRecovery,verifyNativeStageCredits,verifyNativeWindows,verifyResidualStage} from "./windows-native-smoke.mjs";
import path from "node:path";
import {fileURLToPath} from "node:url";

const require = createRequire(import.meta.url);
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const here = path.dirname(fileURLToPath(import.meta.url));
const ui = path.resolve(here,"../../ui");
const manifest = JSON.parse(await readFile(path.resolve(here,"../../../rusty-stack/src/core/fixtures/baseline_manifest.json"),"utf8"));
const catalog = manifest.components.map(item => ({
  id:item.id, version:item.version, category:item.category, validationTier:item.validation_tier,
  dependencies:item.dependencies ?? [], exclusiveGroup:item.exclusive_group ?? "", minRocmVersion:item.min_rocm_version ?? ""
}));
const allowed = new Map([
  ["/","index.html"], ["/app.css","app.css"], ["/library.css","library.css"], ["/library-view.mjs","library-view.mjs"], ["/runtime-owner.mjs","runtime-owner.mjs"], ["/core-python-workspace.mjs","core-python-workspace.mjs"], ["/core-inventory.mjs","core-inventory.mjs"], ["/core-framework-review.mjs","core-framework-review.mjs"], ["/app.mjs","app.mjs"], ["/presentation.mjs","presentation.mjs"], ["/text.mjs","text.mjs"], ["/workbench.mjs","workbench.mjs"],
  ["/operations-view.mjs","operations-view.mjs"], ["/operations.css","operations.css"],
  ["/advanced-install.mjs","advanced-install.mjs"], ["/advanced-install.css","advanced-install.css"],
  ["/preferences.mjs","preferences.mjs"], ["/preferences.css","preferences.css"],
  ["/temporal-controls.mjs","temporal-controls.mjs"], ["/terminal-review.mjs","terminal-review.mjs"],
  ["/reports.mjs","reports.mjs"], ["/checks-view.mjs","checks-view.mjs"], ["/mark.svg","mark.svg"]
]);
for (const name of ["local-serve.mjs","first-answer.mjs","first-answer-runtime-check.mjs","runtime-dependency-probe.mjs","rocm-dependency-plan.mjs","model-routes.mjs","model-context-handoff.mjs","model-catalog.mjs","model-catalog.css","text.mjs","workbench.mjs","terminal-review.mjs","host-plan.mjs","preferences.mjs","operations-view.mjs","preferences.css","operations.css","frame-diagnostics.mjs","frame-timing.mjs","windows-native.mjs","temporal-controls.mjs"]) allowed.set("/"+name,name);
const mime = new Map([[".html","text/html"], [".css","text/css"], [".mjs","text/javascript"], [".svg","image/svg+xml"]]);
const server = createServer(async (req,res) => {
  const file = allowed.get(new URL(req.url,"http://127.0.0.1").pathname);
  if (!file) { res.writeHead(404).end(); return; }
  try {
    const bytes = await readFile(path.join(ui,file));
    res.writeHead(200, {"Content-Type":mime.get(path.extname(file)), "Content-Security-Policy":"default-src 'self'; object-src 'none'; base-uri 'none'"}).end(bytes);
  } catch { res.writeHead(500).end(); }
});
await new Promise(resolve => server.listen(0,"127.0.0.1",resolve));
const origin = "http://127.0.0.1:" + server.address().port;
const outputPath = process.env.QA_OUTPUT;
const errors = [];
function contrast(foreground,background) {
  const luminance=rgb=>{
    const channels=rgb.match(/^rgb\((\d+), (\d+), (\d+)\)$/)?.slice(1).map(Number);
    assert.ok(channels,"Expected an opaque sRGB color: "+rgb);
    return channels.reduce((sum,channel,index)=>{
      const v=channel/255;
      return sum+(v<=.04045?v/12.92:((v+.055)/1.055)**2.4)*[.2126,.7152,.0722][index];
    },0);
  };
  const a=luminance(foreground),b=luminance(background);
  return (Math.max(a,b)+.05)/(Math.min(a,b)+.05);
}

const runAll = async () => {
  const browser = await chromium.launch(fixtureBrowserOptions());
  try {
    if (outputPath) await mkdir(outputPath,{recursive:true});
    const screenshot = async (page,name) => {
      if (!outputPath) return;
      await page.evaluate(() => {
        if (matchMedia("(min-width: 791px)").matches) document.querySelector(".workbench-scroll").scrollTop = 0;
        else window.scrollTo(0,0);
      });
      await page.screenshot({path:path.join(outputPath,name + ".png"),fullPage:true,animations:"disabled"});
    };

    const audit = async (page,name) => {
      if (!process.env.AXE_CORE) return;
      const contrastDetails=name==="Actual inventory receipt on Overview" || name==="verification report at 1440";
      const findings = await page.evaluate(async contrastDetails => {
        const result = await window.axe.run();
        const summary={violations:result.violations.map(item=>({id:item.id,nodes:item.nodes.map(node=>({target:node.target,reason:node.failureSummary}))})),
          needsReview:result.incomplete.map(item=>({id:item.id,count:item.nodes.length})),tested:result.passes.length};
        if(contrastDetails){
          // Only these two inert fixtures keep a bounded manual receipt.
          // Do not copy DOM HTML, page text, or unrestricted checker data.
          const nodes=result.incomplete.find(item=>item.id==="color-contrast")?.nodes??[];
          summary.contrastReview={total:nodes.length,targets:nodes.slice(0,24).map(node=>({
            target:node.target.filter(value=>typeof value==="string").slice(0,3).map(value=>value.slice(0,120)),
            checks:[...node.any,...node.all,...node.none].slice(0,3).map(check=>({
              id:check.id.slice(0,64),
              ...Object.fromEntries(["messageKey","fgColor","bgColor","contrastRatio","expectedContrastRatio","fontSize","fontWeight"].flatMap(key=>{
                const value=check.data?.[key];
                if(typeof value==="string")return [[key,value.slice(0,48)]];
                if(Number.isFinite(value))return [[key,value]];
                return [];
              }))
            }))
          }))};
        }
        return summary;
      },contrastDetails);
      assert.deepEqual(findings.violations,[],"axe issues in " + name + ": " + JSON.stringify(findings));
      console.log("axe: " + name + " " + JSON.stringify(findings));
    };
    const newPage = async (options = {}, bridge = {}) => {
      const page = await browser.newPage(options);
      page.on("pageerror",error => errors.push(String(error)));
      if (process.env.AXE_CORE) await page.addInitScript({path:process.env.AXE_CORE});
      if (bridge === null) return page;
      await page.addInitScript(({catalog, config}) => {
        const calls = [];
        let pending;
        let scanRuns = 0;
        let verifyRuns = 0;
        let largeRuns = 0;
        let probeRuns = 0;
        let nativeScans=0, nativeOperation=null, nativeImageRuns=0, wslApproved=false, wslView=23;
        let nativeImageOperation=null;
        const nativeFindings=new Map((config.native?.components ?? []).map(({id})=>[id,
          {id,status:"notInstalled",detail:"Fixture: no local generation was detected."}]));
        for (const finding of config.nativeFindings ?? []) nativeFindings.set(finding.id,finding);
        if(config.rotatedGraphicsSelection)window.restoreSameGraphicsInFixture=()=>{
          const selected=nativeFindings.get("amd-nr-stage");
          if(selected?.status!=="present"||selected.selectionRevision!=="initial"||
            !/^[a-f0-9]{32}$/.test(config.rotatedGraphicsSelection))throw Error("Invalid fixture restoration.");
          nativeFindings.set(selected.id,{...selected,selectionRevision:config.rotatedGraphicsSelection});
        };
        const replacement=config.replacementManagedSelection;
        let formerManagedSelection;
        if (replacement) window.replaceManagedSelectionForFixture=()=>{
          const selected=nativeFindings.get(replacement.id);
          if (selected?.status!=="present" || replacement.id==="amd-nr-stage" ||
              replacement.status!=="present" || selected.managedGeneration===replacement.managedGeneration ||
              !/^generation-[a-zA-Z0-9]{16}$/.test(replacement.managedGeneration))
            throw Error("Invalid fixture selection replacement.");
          formerManagedSelection=selected;
          nativeFindings.set(replacement.id,replacement);
        };
        const validGraphicsRevision=value=>value==="initial"||(typeof value==="string"&&/^[a-f0-9]{32}$/.test(value));
        const staleGraphics=request=>({ok:false,summary:"The reviewed graphics selection changed.",
          detail:"No result was published. Check this PC, then verify a backend for the current installation.",
          location:null,managedGeneration:request.generation,invalidatedSelectionRevision:request.selectionRevision});
        const fixtureSelectionRotated=(selected,request)=>selected?.status==="present" &&
          selected.managedGeneration===request.generation && request.selectionRevision==="initial" &&
          selected.selectionRevision!==request.selectionRevision && selected.selectionRevision===config.rotatedGraphicsSelection;
        let startFails = config.startFails ?? 0;
        let launchFails = config.launchFails ?? 0;
        window.fixtureCalls = calls;
        const nativeJobCalls = [];
        window.fixtureNativeJobCalls = nativeJobCalls;
        const knownNativeJobs = new Set();
        let terminalReceipt;
        window.finishTerminalReceipt = detail => {
          if (!terminalReceipt) throw Error("No terminal launch request is pending.");
          const receipt = terminalReceipt;
          terminalReceipt = undefined;
          receipt.onmessage({detail});
        };
        window.__TAURI__ = {core:{Channel:class {}, invoke: async (command,args) => {
          const nativeStart=command==="windows_native_apply"||command==="windows_native_image";
          const request=nativeStart?args?.request:args;
          if (nativeStart||command==="windows_native_cancel") {
            if (typeof request?.jobId!=="string" || !/^[0-9a-f]{32}$/.test(request.jobId))
              throw Error("Native request has no exact operation ID.");
            if (nativeStart && (knownNativeJobs.has(request.jobId)||nativeOperation||nativeImageOperation))
              throw Error("Native fixture requires one newly identified operation at a time.");
            if (nativeStart) knownNativeJobs.add(request.jobId);
            nativeJobCalls.push([command,request.jobId]);
          }
          calls.push([command, command === "open_host_terminal" ? {request:args.request,confirmed:args.confirmed,target:args.target}
            : nativeStart ? Object.fromEntries(Object.entries(request).filter(([key])=>key!=="jobId")) : args]);
          switch (command) {
            case "startup": {
              if (startFails-- > 0) throw "Fixture startup was unavailable.";
              return {platform:config.platform ?? "linux",wslView:config.platform==="windows"?wslView:undefined,sandbox:config.sandbox ?? "native",version:"0.1.0",smokeRequired:config.smoke !== false,
                catalog:config.emptyCatalog?[]:catalog,windowsNative:config.native, runtime:{available:null,detail:"Not checked yet"},capabilities:{terminal:false,cargo:false}};
            }
            case "ui_ready": return null;
            case "windows_native_discover": {
              ++nativeScans;
              if (nativeScans===1 && config.nativeDiscoverError) throw "Cold fixture discovery failed.";
              if (config.nativeDiscoveryFailureAt===nativeScans) throw "Fixture refresh failed.";
              for (const finding of config.nativeFindingsAt?.[nativeScans]??[]) nativeFindings.set(finding.id,finding);
              const normal=config.native.components.map(({id})=>nativeFindings.get(id)??{id,status:"notInstalled"});
              const result={components:config.malformedNativeDiscoveryAt===nativeScans?[...normal,normal[0]]:normal};
              if (config.deferNativeDiscovery) {
                return new Promise(resolve => {window.finishNativeDiscovery=()=>resolve(result);});
              }
              return result;
            }
            case "windows_native_apply": {
              if (typeof args.progress?.onmessage!=="function" ||
                !config.native?.components.some(item=>item.id===request.id) ||
                !["install","verify","remove","restoreSelection","finishRemoval","finalizeRemovalReceipt"].includes(request.operation)) throw "Invalid native request.";
              const selected=nativeFindings.get(request.id);
              const graphicsVerification=request.id==="amd-nr-stage"&&request.operation==="verify";
              const receiptOnly=request.operation==="finalizeRemovalReceipt";
              if (request.operation==="restoreSelection" || request.operation==="finishRemoval" || receiptOnly) {
                if (Object.keys(request).sort().join(",")!=="generation,id,jobId,operation,selectionRevision" ||
                    selected?.status!==(receiptOnly?"recoveryReceiptPending":"recoveryNeeded") || selected.recoveryGeneration!==request.generation ||
                    selected.selectionRevision!==request.selectionRevision || !/^[a-f0-9]{32}$/.test(request.selectionRevision) ||
                    Object.hasOwn(selected,"managedGeneration") || !/^generation-[a-zA-Z0-9]{16}$/.test(request.generation))
                  throw Error("Fixture recovery must bind only the exact reviewed generation, selection revision, and job.");
                return new Promise(resolve=>{
                  nativeOperation={id:request.jobId,finish:outcome=>{
                    nativeOperation=null;
                    delete window.finishNativeApply;
                    resolve(outcome);
                  }};
                  window.finishNativeApply=()=>{
                    if (request.operation==="finishRemoval" || receiptOnly) {
                      const result=receiptOnly?config.nativeReceiptFinalization:config.nativeFinishRemoval;
                      if (!result) throw Error("Fixture completion needs an explicit outcome.");
                      if (result.managedGeneration===request.generation && result.selectionRevision===request.selectionRevision &&
                          typeof result.location==="string" && (receiptOnly?result.location===selected.location:result.location!==selected.location) &&
                          result.cancelled===undefined) {
                        if (result.ok) nativeFindings.set(request.id,{id:request.id,status:"notInstalled",location:null});
                        else nativeFindings.set(request.id,{...selected,status:"recoveryReceiptPending",location:result.location});
                      }
                      nativeOperation.finish(result);
                      return;
                    }
                    const generation=config.nativeRestoreSelectionMismatch??request.generation;
                    const selectionRevision=config.nativeRestoreRevisionMismatch??request.selectionRevision;
                    if (generation===request.generation && selectionRevision===request.selectionRevision) {
                      nativeFindings.set(request.id,{id:request.id,status:"present",location:selected.location,
                        managedGeneration:generation,selectionRevision,detail:"Selected again; runtime verification has not been run."});
                    }
                    nativeOperation.finish({ok:true,summary:"Fixture registration restored only.",
                      location:selected.location,managedGeneration:generation,selectionRevision});
                  };
                });
              }
              if (request.operation==="remove"
                ? Object.keys(request).sort().join(",")!=="generation,id,jobId,operation,selectionRevision" ||
                  request.selectionRevision!==selected?.selectionRevision
                : graphicsVerification
                  ? Object.keys(request).sort().join(",")!=="backend,generation,id,jobId,operation,selectionRevision" ||
                    !validGraphicsRevision(request.selectionRevision) || !["warp","hardware"].includes(request.backend)
                  : Object.hasOwn(request,"selectionRevision")) throw Error("Unexpected native selection revision.");
              if (graphicsVerification && request.selectionRevision!==selected?.selectionRevision) {
                if (fixtureSelectionRotated(selected,request)) return staleGraphics(request);
                throw Error("Unexpected fixture graphics selection revision.");
              }
              if (request.operation!=="install" && (selected?.status!=="present" || selected.managedGeneration!==request.generation)) {
                if (request.operation==="verify" && !graphicsVerification &&
                    formerManagedSelection?.id===request.id && formerManagedSelection.managedGeneration===request.generation &&
                    selected===replacement) return {ok:false,summary:"The reviewed generation is no longer selected.",
                  detail:"Nothing was run. Check this PC to see the current installation before taking another action.",
                  location:null,invalidatedManagedGeneration:request.generation};
                throw "Fixture generation changed since review.";
              }
              if (config.deferNativeApply) return new Promise((resolve,reject) => {
                nativeOperation={id:request.jobId,finish:outcome=>{
                  nativeOperation=null;
                  delete window.finishNativeApply;
                  delete window.emitNativeProgress;
                  if (request.operation==="install" && outcome==="lost") reject(Error("Fixture lost the install reply."));
                  else resolve(outcome);
                }};
                window.emitNativeProgress=stage=>args.progress.onmessage(stage);
                window.finishNativeApply=outcome=>nativeOperation.finish(outcome??{
                  ok:true,summary:"Fixture loaded the native runtime.",managedGeneration:request.generation,
                  ...(graphicsVerification?{selectionRevision:selected.selectionRevision}:{}),
                });
              });
              if (request.operation==="remove") {
                if (config.nativeRemoveFailure) throw "Fixture selection was superseded before deactivation.";
                nativeFindings.set(request.id,{id:request.id,status:"notInstalled",detail:"No selected managed generation."});
                return {ok:true,summary:"Fixture deactivated just the selected installation.",
                  location:"C:/Users/Fixture/AppData/Local/Rusty Stack/components/"+request.id+"/removed-J9z0V1q2KsA6xp7L"};
              }
              return {ok:true,summary:request.operation==="install"?"Fixture wrote approved per-user files.":"Fixture loaded the native runtime.",
                detail:(request.id==="amd-nr-stage" && request.operation==="verify" && request.backend==="warp" && config.nativeWarpFixtureDetail)
                  || "Fixture only; no real installer or GPU was used.",
                location:selected?.location ?? "C:/Users/Fixture/AppData/Local/Rusty Stack",
                ...(graphicsVerification?{selectionRevision:selected.selectionRevision}:{}),
                managedGeneration:config.nativeVerifyGenerationByBackend?.[request.backend] ??
                  config.nativeVerifyGeneration ?? selected?.managedGeneration};
            }
            case "windows_native_image": {
              const selected=nativeFindings.get("amd-nr-stage");
              if (Object.keys(request).sort().join(",")!=="backend,generation,jobId,kind,selectionRevision,settings" ||
                !validGraphicsRevision(request.selectionRevision) || typeof args.progress?.onmessage!=="function" ||
                selected?.status!=="present" || selected.managedGeneration!==request.generation)
                  throw "Invalid image request.";
              if(selected.selectionRevision!==request.selectionRevision) {
                if(fixtureSelectionRotated(selected,request)) {
                  if(config.graphicsRecoveryAfterRefusal)nativeFindings.set(selected.id,{
                    id:selected.id,status:"recoveryNeeded",location:selected.location,
                    recoveryGeneration:selected.managedGeneration,selectionRevision:selected.selectionRevision,
                    detail:"This inert receipt retained the existing files."
                  });
                  return staleGraphics(request);
                }
                throw "Invalid image request or fixture selection revision.";
              }
              const result=config.nativeImageResults?.[nativeImageRuns++];
              if (!result || nativeImageOperation) throw "Unexpected fixture image request.";
              if (result.defer) return new Promise((resolve,reject)=>{
                const pendingImage={id:request.jobId,requested:false};
                nativeImageOperation=pendingImage;
                window.finishNativeImage=()=>{
                  if (nativeImageOperation!==pendingImage || !pendingImage.requested)
                    throw Error("The fixture requires a pending acknowledged image cancellation.");
                  nativeImageOperation=null;
                  delete window.finishNativeImage;
                  const {defer,error,...outcome}=result;
                  if (error) reject(error);
                  else resolve({...outcome,managedGeneration:outcome.managedGeneration ?? request.generation,
                    ...(outcome.ok?{selectionRevision:outcome.selectionRevision??selected.selectionRevision}:{})});
                };
              });
              if (result.error) throw result.error;
              return {...result,managedGeneration:result.managedGeneration ?? request.generation,
                ...(result.ok?{selectionRevision:result.selectionRevision??selected.selectionRevision}:{})};
            }
            case "windows_native_cancel": {
              const deliver=()=>{
                if (nativeImageOperation?.id===args.jobId) {
                  nativeImageOperation.requested=true;
                  return true;
                }
                if (nativeOperation?.id!==args.jobId) return false;
                nativeOperation.finish(config.nativeCancelResult ?? {ok:false,cancelled:true,location:null,summary:"Native fixture canceled."});
                return true;
              };
              if (config.deferNativeCancel) return new Promise((resolve,reject)=>{
                if (window.finishNativeCancel) throw Error("Only one deferred fixture cancellation at a time.");
                window.finishNativeCancel=(mode="deliver")=>{
                  delete window.finishNativeCancel;
                  if (mode==="lost") {reject(Error("Fixture cancellation acknowledgement was lost."));return null;}
                  if (mode==="refuse") {resolve(false);return false;}
                  const accepted=mode==="acknowledge-only"?
                    nativeOperation?.id===args.jobId||nativeImageOperation?.id===args.jobId:deliver();
                  resolve(accepted);
                  return accepted;
                };
              });
              return deliver();
            }
            case "wsl_request_connection": {
              if (config.platform!=="windows") throw Error("A Linux view cannot review WSL.");
              wslApproved=true;
              return {view:++wslView,approved:true};
            }
            case "wsl_disconnect": wslApproved=false; return ++wslView;
            case "probe_runtime": {
              if (config.platform==="windows"&&!wslApproved) throw Error("Unreviewed guest dispatch.");
              if (config.missing) return {runtime:{available:false,detail:"CLI was not found in the target environment."},capabilities:{terminal:true,cargo:config.cargo ?? true}};
              const detected = {runtime:{available:true,detail:"Rusty Stack is available in the target environment."},capabilities:{terminal:!config.terminalMissing,cargo:true}};
              if (config.deferProbe && ++probeRuns > 1) {
                return new Promise(resolve => { window.finishFixtureProbe = () => resolve(detected); });
              }
              return detected;
            }
            case "run_check": {
              if (config.spawnError) throw {kind:"host",message:config.spawnError};
              if (config.largeStreams) {
                largeRuns++;
                const text = (prefix,character) => prefix + character.repeat(128 * 1024 - prefix.length);
                return {ok:true,exitCode:0,output:text("stdout " + largeRuns + " <script>not executed</script>\r\n","x"),
                  diagnostics:text("stderr " + largeRuns + " <b>not markup</b>\r\n","y")};
              }
              if (args.kind === "scan") {
                if (++scanRuns === 1) return new Promise((resolve,reject) => {
                  pending={resolve,reject};
                  if (config.deferQuickCancel) window.finishQuickScan=()=>{
                    const active=pending;
                    if (!active) throw Error("No pending quick scan fixture.");
                    pending=undefined;
                    delete window.finishQuickScan;
                    active.reject({kind:"canceled",message:"Check canceled."});
                  };
                });
                return {ok:true,diagnostics:"Fixture manifest warning.",exitCode:0,output:JSON.stringify({
                  apply:null,summary:{status:"scan_only",scan_only:true},plan:{summary:{total:2,safe:1,guarded:0,candidate:1,experimental:0,blocked:0},
                    plan:[{component_id:"pytorch",current_version:"2.11.0",proposed_version:"2.13.0",rationale:"Fixture safely upgradeable output",classification:"safe",visible:true},
                      {component_id:"migraphx",current_version:"",proposed_version:"2.12.0",rationale:"Hidden fixture candidate",classification:"candidate",visible:false}]}
                })};
              }
              if (args.kind === "verify") {
                if (config.deferOverviewInventory) return new Promise((resolve,reject)=>{
                  if (window.finishOverviewInventory) throw Error("Only one inventory check can be pending.");
                  if (config.deferQuickCancel) pending={resolve,reject};
                  window.finishOverviewInventory=items=>{
                    delete window.finishOverviewInventory;
                    if (config.deferQuickCancel) {
                      pending=undefined;
                      if (items===null) {
                        reject({kind:"canceled",message:"Check canceled."});
                        return;
                      }
                    }
                    const passed=items.filter(item=>item.installed).length,failed=items.length-passed;
                    resolve({ok:failed===0,exitCode:failed===0?0:1,
                      output:JSON.stringify({mode:"full",items,passed,failed,total:items.length,all_passed:failed===0})});
                  };
                });
                if (++verifyRuns === 1 && !config.preAdmissionCancel) return {ok:false,exitCode:1,output:"Fixture stdout <script>not markup</script>",diagnostics:"Fixture diagnostic <b>not markup</b>"};
                const output = JSON.stringify({mode:"full",items:[{component_id:"rocm",label:"ROCm",installed:true},{component_id:"pytorch",label:"PyTorch",installed:false}],passed:1,failed:1,total:2,all_passed:false});
                return {ok:false,exitCode:1,outputTruncated:verifyRuns === 3, diagnosticsTruncated:verifyRuns === 2,output};
              }
              return {ok:true,exitCode:0,output:"gpu-capability\nmemory-bandwidth"};
            }
            case "run_host_check": {
              if (!config.preAdmissionCancel || args.request?.kind!=="verify" || !wslApproved)
                throw Error("Unexpected or unapproved advanced check fixture.");
              return new Promise((resolve,reject)=>{pending={resolve,reject};});
            }
            case "cancel_check": {
              if (!pending) return false;
              if (config.preAdmissionCancel) {
                pending.reject({target:null,kind:"canceled",message:"Check canceled before starting the host operation."});
                pending=undefined;
                return new Promise(resolve=>{
                  window.finishAdmissionCancel=()=>{delete window.finishAdmissionCancel;resolve(true);};
                });
              }
              if (config.deferQuickCancel) return new Promise((resolve,reject)=>{
                if (window.finishQuickCancel) throw Error("Only one quick cancel fixture may be pending.");
                window.finishQuickCancel=accepted=>{
                  delete window.finishQuickCancel;
                  if (accepted) resolve(true);
                  else reject({message:"Fixture cancellation was refused."});
                };
              });
              if (config.completeBeforeCancel) pending.resolve({ok:true,exitCode:0,output:"Actual result won cancellation race"});
              else pending.reject({kind:"canceled",message:"Check canceled."});
              pending = undefined;
              return true;
            }
            case "preview_host_action": {
              const request=args.request;
              const manual=(request.kind==="install" && (config.missing||config.legacyInstall))
                || (request.kind==="setup" && config.manualSetupReply);
              const command=request.kind==="setup"?"cargo install rusty-stack --locked":request.kind==="install"?
                "rusty-stack install "+(request.target?.kind==="named"?"--env "+request.target.name:"--global"):
                request.kind==="update"?"rusty-stack update "+request.components.join(" "):null;
              if (!command) throw Error("Unexpected preview request");
              const target=config.platform==="windows"?{kind:"wsl2",distribution:"Fixture WSL distro"}:
                config.sandbox==="flatpak"?{kind:"flatpakHost"}:{kind:"linux"};
              return {disposition:manual?"manualOnly":"terminal",
                commands:[command+(request.kind==="install"&&!manual?" --reviewed-target":"")],
                effects:["Fixture represents an interactive host action."],
                cautions:["Review the operation in the terminal."],target:manual?null:target};
            }
            case "open_host_terminal": {
              if (launchFails-- > 0) throw "Fixture terminal is unavailable.";
              if (typeof args.receipt?.onmessage !== "function") throw Error("Missing terminal receipt channel.");
              terminalReceipt = args.receipt;
              if (config.deferTerminalAcknowledgement) return new Promise((_,reject)=>{
                window.rejectFixtureTerminal=()=>{
                  delete window.rejectFixtureTerminal;
                  terminalReceipt=null;
                  reject("Fixture terminal was unavailable when requested.");
                };
              });
              if (!config.deferTerminalReceipt) window.finishTerminalReceipt(config.earlyTerminalDetail ?? null);
              return null;
            }
            default: throw Error("Unknown IPC " + command);
          }
        }}};
        // Real engine contracts identify the exact fixed host, including failed dispatch.
        const invoke=window.__TAURI__.core.invoke;
        window.__TAURI__.core.invoke=async (command,args)=>{
          if (!["probe_runtime","run_check","run_host_check"].includes(command)) return invoke(command,args);
          const target=config.platform==="windows"?{kind:"wsl2",distribution:"Fixture WSL distro"}:
            config.sandbox==="flatpak"?{kind:"flatpakHost"}:{kind:"linux"};
          try {return {...await invoke(command,args),target};}
          catch(e){
            const failure=e&&typeof e==="object"?e:{kind:"host",message:String(e)};
            throw {target,...failure}; // Preserve the native, explicitly null pre-admission target.
          }
        };
      },{catalog,config:bridge});
      return page;
    };

    async function inspectManualGuide(page,command,label) {
      const guideInstall=page.getByRole("button",{name:"Open stack installer",exact:true});
      await guideInstall.focus();
      await page.keyboard.press("Enter");
      const manual=page.getByRole("dialog",{name:"Start the stack installer",exact:true});
      await manual.getByRole("heading",{name:"Manual install with this CLI",exact:true}).waitFor();
      await manual.getByText(command,{exact:true}).waitFor();
      assert.equal(await manual.getByRole("alert").count(),0);
      assert.equal(await manual.getByRole("button",{name:"Open terminal"}).count(),0);
      assert.equal(await manual.getByRole("button",{name:"Close",exact:true}).evaluate(node=>node===document.activeElement),true);
      await audit(page,"Guided setup manual installer: "+label);
      await screenshot(page,"guide-manual-install-"+label);
      await page.keyboard.press("Escape");
      await manual.waitFor({state:"hidden"});
      assert.equal(await guideInstall.evaluate(node=>node===document.activeElement),true);
      assert.equal(await page.evaluate(()=>window.fixtureCalls.some(([name])=>name==="open_host_terminal")),false);
    }

    async function noOverflow(page,route) {
      await page.locator("#page-title").waitFor();
      const dimensions = await page.evaluate(() => ({
        scroll:document.documentElement.scrollWidth, client:document.documentElement.clientWidth
      }));
      assert.ok(dimensions.scroll <= dimensions.client, route + " overflows horizontally: " + JSON.stringify(dimensions));
    }

    // Test actual key/wheel scrolling with both layouts, at the breakpoint
    // and at 2× scale. Physical scale is not an assertion of browser zoom.
    const scrollPage = await newPage({viewport:{width:791,height:610},deviceScaleFactor:2});
    try {
      const jump = async (route,title) => {
        await scrollPage.getByRole("navigation").getByRole("link",{name:route,exact:true}).click();
        await scrollPage.getByRole("heading",{name:title,exact:true}).waitFor();
      };
      const position = () => scrollPage.evaluate(() => ({
        workbench:document.querySelector(".workbench-scroll").scrollTop,
        root:window.scrollY
      }));
      await scrollPage.goto(origin + "/#components");
      await scrollPage.getByRole("button",{name:"CLI detected"}).waitFor();
      if (process.platform === "linux")
        console.log("Owned Chromium renderer sandbox: "+JSON.stringify(await verifyLinuxChromiumSandbox(browser)));
      const chrome = await scrollPage.evaluate(() => {
        const panel = document.querySelector(".workbench-scroll");
        const root = document.scrollingElement;
        return {dpr:devicePixelRatio, chromePosition:getComputedStyle(document.querySelector("header.chrome")).position,
          noHorizontalOverflow:panel.scrollWidth<=panel.clientWidth,
          rootOverflow:getComputedStyle(root).overflowY, rootScrollRange:root.scrollHeight-root.clientHeight,
          workbenchMax:panel.scrollHeight-panel.clientHeight};
      });
      assert.equal(chrome.dpr,2);
      assert.equal(chrome.chromePosition,"static");
      assert.equal(chrome.noHorizontalOverflow,true);
      assert.equal(chrome.rootOverflow,"hidden");
      assert.equal(chrome.rootScrollRange,0);
      assert.ok(chrome.workbenchMax>200);
      await scrollPage.locator("#view").focus();
      await scrollPage.mouse.move(470,520);
      await scrollPage.mouse.wheel(0,140);
      await scrollPage.waitForFunction(() => document.querySelector(".workbench-scroll").scrollTop>0);
      assert.equal((await position()).root,0);
      await scrollPage.keyboard.press("End");
      await scrollPage.waitForFunction(max => Math.abs(document.querySelector(".workbench-scroll").scrollTop-max)<=2,chrome.workbenchMax);
      await scrollPage.mouse.wheel(0,180);
      await scrollPage.evaluate(() => new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))));
      assert.equal((await position()).root,0);

      await jump("Workspace","Control room");
      await jump("Components","Component library");
      assert.deepEqual(await position(),{workbench:0,root:0});
      await scrollPage.mouse.move(470,520);
      await scrollPage.mouse.wheel(0,480);
      await jump("Workspace","Control room");
      await jump("Components","Component library");
      assert.deepEqual(await position(),{workbench:0,root:0});
      await scrollPage.keyboard.press("Tab");
      assert.equal(await scrollPage.evaluate(() => document.activeElement.id),"catalog-search");
      await scrollPage.keyboard.press("Shift+Tab");
      assert.equal(await scrollPage.evaluate(() => document.activeElement.id),"connection");
      await scrollPage.getByRole("searchbox",{name:"Search components"}).fill("core");
      const lastMatch = scrollPage.getByRole("checkbox",{name:"Select llama.cpp for review",exact:true});
      await scrollPage.getByRole("searchbox",{name:"Search components"}).focus();
      for (let n=0; n<2*catalog.length+5; n++) {
        if (await scrollPage.evaluate(() => document.activeElement.dataset.component==="llama-cpp")) break;
        await scrollPage.keyboard.press("Tab");
      }
      assert.equal(await lastMatch.evaluate(input => {
        const box=input.getBoundingClientRect();
        return document.activeElement===input && box.top>=0 && box.bottom<=innerHeight && getComputedStyle(input).outlineWidth==="2px";
      }),true);
      const beforeSelection=await position();
      await scrollPage.keyboard.press("Space");
      assert.equal(await lastMatch.isChecked(),true);
      assert.deepEqual(await position(),beforeSelection);
      await scrollPage.locator(".skip-link").focus();
      await scrollPage.keyboard.press("Enter");
      assert.equal(await scrollPage.evaluate(() => document.activeElement.id),"view");
      assert.deepEqual(await position(),{workbench:0,root:0});

      await scrollPage.setViewportSize({width:395,height:610});
      await noOverflow(scrollPage,"narrow 395 CSS px at 2×");
      assert.equal(await scrollPage.locator(".workbench-scroll").evaluate(panel=>getComputedStyle(panel).overflowY),"visible");
      await scrollPage.mouse.move(310,510);
      await scrollPage.mouse.wheel(0,160);
      await scrollPage.waitForFunction(() => window.scrollY>0);
      assert.equal((await position()).workbench,0);
      await scrollPage.setViewportSize({width:2400,height:1200});
      await noOverflow(scrollPage,"ultrawide catalog");
      assert.equal(await scrollPage.locator(".workbench-scroll").evaluate(panel=>getComputedStyle(panel).overflowY),"auto");
      assert.equal((await position()).root,0);
      await audit(scrollPage,"fixed workbench catalog at 2400 px");
    } finally { await scrollPage.close(); }

    await verifyLibraryReplacement(newPage,origin);

    const guideHandoff=await newPage({viewport:{width:600,height:480},forcedColors:"active"},{smoke:false});
    try {
      const route=name=>guideHandoff.getByRole("navigation",{name:"Workspace",exact:true}).getByRole("link",{name,exact:true});
      const action=name=>guideHandoff.getByRole("button",{name,exact:true});
      const chooser=guideHandoff.getByRole("link",{name:"Choose install environment",exact:true});
      const select=guideHandoff.getByLabel("Installer environment",{exact:true});
      const previewTargets=()=>guideHandoff.evaluate(()=>window.fixtureCalls
        .filter(([name])=>name==="preview_host_action").map(([,args])=>args.request.target));
      const hasDefault=async expected=>{
        const guidance=guideHandoff.locator(".guide-card li").filter({hasText:"uses the install default from Preferences"});
        await guidance.getByText(expected,{exact:true}).waitFor({state:"visible"});
      };
      await guideHandoff.goto(origin + "/#guide");
      await action("CLI detected").waitFor();
      const steps=guideHandoff.getByRole("combobox",{name:/^Guide step [1-4] of 4$/});
      await steps.press("End");
      await hasDefault("Rusty-managed default");
      await chooser.press("Enter");
      await select.waitFor();
      assert.equal(await select.evaluate(node=>{
        const bounds=node.getBoundingClientRect();
        return node===document.activeElement && bounds.top>=0 && bounds.bottom<=innerHeight;
      }),true,"Explicit compact Guide action brings the actual environment control fully into view.");
      assert.deepEqual(await previewTargets(),[],"The Guide link neither previews nor installs anything.");
      await guideHandoff.keyboard.press("End");
      await guideHandoff.getByLabel("Environment name",{exact:true}).fill("Vision_Lab");
      await action("Review install plan").press("Enter");
      const checkReview=guideHandoff.getByRole("dialog",{name:"Review installation",exact:true});
      await checkReview.getByText("rusty-stack install --env Vision_Lab --reviewed-target",{exact:true}).waitFor();
      await checkReview.getByRole("button",{name:"Cancel",exact:true}).press("Enter");
      await route("Guided setup").press("Enter");
      await hasDefault("Rusty-managed default");
      await action("Open stack installer").press("Enter");
      const guideReview=guideHandoff.getByRole("dialog",{name:"Start the stack installer",exact:true});
      await guideReview.getByText("rusty-stack install --global --reviewed-target",{exact:true}).waitFor();
      await guideReview.getByRole("button",{name:"Cancel",exact:true}).press("Enter");
      assert.equal(await guideHandoff.evaluate(()=>localStorage.getItem("rusty-stack.desktop-preferences.v1")),null);
      await route("Preferences").press("Enter");
      await guideHandoff.getByLabel("Install environment",{exact:true}).press("End");
      await guideHandoff.getByLabel("Default environment name",{exact:true}).fill("Vision_Lab");
      await action("Apply environment").press("Enter");
      await route("Guided setup").press("Enter");
      await hasDefault("Vision_Lab");
      await action("Open stack installer").press("Enter");
      await guideReview.getByText("rusty-stack install --env Vision_Lab --reviewed-target",{exact:true}).waitFor();
      await guideReview.getByRole("button",{name:"Cancel",exact:true}).press("Enter");
      assert.deepEqual(await previewTargets(),[{kind:"named",name:"Vision_Lab"},{kind:"managedGlobal"},
        {kind:"named",name:"Vision_Lab"}]);
      assert.equal(await guideHandoff.evaluate(()=>window.fixtureCalls.some(([name])=>name==="open_host_terminal")),false);
      // The true link remains navigable without granting the specialized focus intent.
      await chooser.evaluate(node=>node.click());
      await select.waitFor();
      assert.equal(await guideHandoff.evaluate(()=>document.activeElement.id),"view");
      await guideHandoff.goBack();
      await chooser.waitFor();
      await chooser.press("Enter");
      await select.waitFor();
      assert.equal(await select.evaluate(node=>node===document.activeElement),true);
      await guideHandoff.goBack();
      await chooser.waitFor();
      assert.equal(await guideHandoff.evaluate(()=>document.activeElement.id),"view");
      await guideHandoff.goForward();
      await select.waitFor();
      assert.equal(await guideHandoff.evaluate(()=>document.activeElement.id),"view");
    } finally {await guideHandoff.close();}

    // Even if the inert bridge offers Windows metadata, Linux and Flatpak
    // must not mount its controls or ask for native component state.
    const unselectedWindows={
      native:{schema:1,components:[{id:"hip-fixture",name:"Windows SDK fixture",version:"10.2.0",
        category:"Foundation",summary:"Unused Windows fixture.",source:"Pinned fixture",scope:"Per-user fixture.",
        verification:"Check fixture.",installLabel:"Install fixture SDK",downloadBytes:7}]},
      nativeFindings:[{id:"hip-fixture",status:"recoveryBlocked",location:null,detail:"Unconfirmed Windows removal fixture."}]
    };
    async function assertNoNativeRecovery(page,scope) {
      assert.equal(await page.locator("#view [data-native-action], #view [data-native-card]").count(),0,
        scope+" cannot mount Windows component controls.");
      assert.deepEqual(await page.evaluate(()=>window.fixtureCalls.filter(([name])=>name.startsWith("windows_native_"))),[],
        scope+" cannot call the Windows native bridge.");
    }
    const wide = await newPage({viewport:{width:1440,height:900}},{...unselectedWindows,launchFails:1,deferTerminalReceipt:true});
    let baselineIdle, appIdle;
    if (process.env.FRAME_SAMPLE) baselineIdle = await sampleIdle(browser,wide,2500);
    await wide.goto(origin);
    await wide.getByRole("button",{name:"CLI detected"}).waitFor();
    if (process.env.FRAME_SAMPLE) appIdle = await sampleIdle(browser,wide,2500);
    await noOverflow(wide,"overview 1440");
    await screenshot(wide,"overview-1440");
    await audit(wide,"overview at 1440");
    await wide.setViewportSize({width:1920,height:1080});
    await noOverflow(wide,"overview 1920");
    await screenshot(wide,"overview-1920");
    await wide.setViewportSize({width:1440,height:900});
    await wide.keyboard.press("Tab");
    assert.equal(await wide.evaluate(() => document.activeElement.className),"skip-link");
    await wide.keyboard.press("Enter");
    assert.equal(await wide.evaluate(() => document.activeElement.id),"view");
    await wide.getByRole("navigation").getByRole("link",{name:"Components"}).click();
    await wide.getByRole("heading",{name:"Component library"}).waitFor();
    assert.equal(await wide.locator(".component").count(),catalog.length);
    await assertNoNativeRecovery(wide,"Linux Components");
    const libraryList=wide.getByRole("list",{name:"Components",exact:true});
    assert.equal(await libraryList.getByRole("listitem").count(),22);
    await verifyLibraryFilterStatus(wide,hostLibraryFilters);
    const inspectRocm=libraryList.getByRole("button",{name:"ROCm",exact:true});
    await inspectRocm.focus();
    await wide.keyboard.press("Enter");
    const rocmInspector=wide.getByRole("region",{name:"ROCm",exact:true});
    const rocmHeading=rocmInspector.getByRole("heading",{name:"ROCm",exact:true});
    await rocmHeading.waitFor();
    assert.equal(await rocmHeading.evaluate(node=>node===document.activeElement),true);
    assert.equal(await inspectRocm.getAttribute("aria-expanded"),"true");
    assert.equal(await rocmInspector.evaluate(node=>node.parentNode.className),"library-inspector-dock");
    await rocmInspector.getByText("Bundled Rusty Stack manifest",{exact:true}).waitFor();
    await audit(wide,"wide component library and inspector");
    await screenshot(wide,"library-wide-linux");
    await wide.evaluate(()=>window.libraryInspector=document.getElementById("library-inspector"));
    await wide.setViewportSize({width:600,height:550});
    await wide.waitForFunction(()=>document.getElementById("library-inspector").parentNode.dataset.libraryRow==="rocm");
    assert.equal(await rocmInspector.evaluate(node=>node===window.libraryInspector),true);
    assert.equal(await rocmHeading.evaluate(node=>node===document.activeElement),true);
    await noOverflow(wide,"compact inline component details");
    await audit(wide,"compact inline component details");
    await screenshot(wide,"library-compact-linux");
    await wide.keyboard.press("Escape");
    assert.equal(await inspectRocm.getAttribute("aria-expanded"),"false");
    assert.equal(await inspectRocm.evaluate(node=>node===document.activeElement),true);
    assert.equal(await rocmInspector.count(),0);
    await wide.setViewportSize({width:1440,height:900});
    await audit(wide,"full catalog at 1440");
    await wide.evaluate(() => {
      window.mountedCards = [...document.querySelectorAll("#catalog-list .component")];
    });
    const catalogIdentity = async () => wide.evaluate(() => {
      const cards = [...document.querySelectorAll("#catalog-list .component")];
      return cards.length === window.mountedCards.length
        && cards.every((card,index) => card === window.mountedCards[index]);
    });
    const componentSearch = wide.getByRole("searchbox",{name:"Search components"});
    const searchPaint=await componentSearch.evaluate(input=>{
      const placeholder=getComputedStyle(input,"::placeholder");
      return {foreground:placeholder.color,background:getComputedStyle(input).backgroundColor,opacity:placeholder.opacity};
    });
    assert.equal(searchPaint.opacity,"1");
    assert.ok(contrast(searchPaint.foreground,searchPaint.background)>=4.5,"Normal-palette search hint must meet 4.5:1");
    const updatesReview = wide.getByRole("button",{name:"Review updates"});
    const tritonAlternative = wide.getByRole("checkbox",{name:"Select FlashAttention (Triton) for review",exact:true});
    const ckAlternative = wide.getByRole("checkbox",{name:"Select FlashAttention (CK) for review",exact:true});
    await componentSearch.fill("flashattention");
    await tritonAlternative.focus();
    await wide.keyboard.press("Space");
    assert.equal(await updatesReview.isDisabled(),false);
    await ckAlternative.focus();
    await wide.keyboard.press("Space");
    assert.equal(await ckAlternative.evaluate(control => document.activeElement === control),true);
    const conflict = wide.getByRole("status").getByText(/Deselect all but one option from this group: FlashAttention \(Triton\), FlashAttention \(CK\)\./);
    await conflict.waitFor();
    assert.equal(await updatesReview.getAttribute("aria-describedby"),"selection-conflict");
    assert.equal(await updatesReview.isDisabled(),true);
    await wide.setViewportSize({width:600,height:480});
    await noOverflow(wide,"catalog selection conflict 600");
    await audit(wide,"catalog selection conflict at 600");
    await wide.setViewportSize({width:1440,height:900});
    await wide.getByRole("button",{name:"Clear selection"}).focus();
    await wide.keyboard.press("Tab");
    assert.equal(await wide.evaluate(() => document.activeElement.dataset.libraryOpen),"flash-attn");
    await wide.keyboard.press("Tab");
    assert.equal(await wide.evaluate(() => document.activeElement.dataset.component),"flash-attn");
    assert.equal(await wide.getByRole("dialog").count(),0);
    assert.equal(await wide.evaluate(() => window.fixtureCalls.some(([name]) => name === "open_host_terminal")),false);

    await componentSearch.fill("flashattention (triton)");
    assert.equal(await ckAlternative.count(),0);
    await wide.getByText("2 selected across all filters",{exact:true}).waitFor();
    await wide.getByText("1 selection is hidden by filters.",{exact:true}).waitFor();
    await conflict.waitFor();
    assert.equal(await updatesReview.isDisabled(),true);
    await tritonAlternative.focus();
    await wide.keyboard.press("Space");
    await conflict.waitFor({state:"hidden"});
    assert.equal(await updatesReview.getAttribute("aria-describedby"),null);
    assert.equal(await updatesReview.isDisabled(),false);
    await updatesReview.focus();
    await wide.keyboard.press("Enter");
    await wide.getByText("rusty-stack update flash-attn-ck",{exact:true}).waitFor();
    await wide.keyboard.press("Escape");
    await wide.getByRole("dialog").waitFor({state:"hidden"});
    assert.equal(await wide.evaluate(() => window.fixtureCalls.some(([name]) => name === "open_host_terminal")),false);
    await wide.getByRole("button",{name:"Clear selection"}).click();
    await componentSearch.fill("migraphx");
    assert.equal(await wide.locator(".component:not([hidden])").count(),2);
    assert.equal(await catalogIdentity(),true);
    assert.equal(await wide.getByRole("checkbox",{name:"Select ROCm for review",exact:true}).count(),0);
    await wide.getByRole("combobox",{name:"Category"}).focus();
    await wide.keyboard.press("Tab");
    assert.equal(await wide.evaluate(() => document.activeElement.dataset.libraryOpen),"migraphx");
    await wide.keyboard.press("Tab");
    assert.equal(await wide.evaluate(() => document.activeElement.dataset.component),"migraphx");
    await wide.getByRole("checkbox",{name:"Select MIGraphX Python for review"}).check();
    const actionAnnouncement=await wide.locator("#announcement").textContent();
    await wide.getByRole("combobox",{name:"Category"}).selectOption("Foundation");
    await wide.locator("#catalog-empty").getByText("No components match this search or category.",{exact:true}).waitFor();
    assert.equal(await wide.getByRole("status").and(wide.locator("#library-results-count")).textContent(),"0 of 22 shown");
    assert.equal(await wide.getByRole("checkbox",{name:"Select MIGraphX Python for review"}).count(),0);
    await wide.getByText("1 selected across all filters").waitFor();
    assert.equal(await wide.locator("#library-hidden-selected").textContent(),"1 selection is hidden by filters.");
    assert.equal(await wide.locator("#announcement").textContent(),actionAnnouncement);
    await wide.getByRole("combobox",{name:"Category"}).selectOption("");
    assert.equal(await wide.getByRole("checkbox",{name:"Select MIGraphX Python for review"}).isChecked(),true);
    await wide.locator("#library-hidden-selected").waitFor({state:"hidden"});
    assert.equal(await wide.locator("#announcement").textContent(),actionAnnouncement);
    await wide.getByRole("combobox",{name:"Category"}).selectOption("Foundation");
    await wide.getByRole("searchbox").fill("");
    await wide.getByText("1 selected across all filters").waitFor();
    assert.equal(await catalogIdentity(),true);
    await wide.getByRole("checkbox",{name:"Select ROCm for review",exact:true}).check();
    await screenshot(wide,"components-selected-1440");
    await wide.getByRole("button",{name:"Review updates"}).click();
    await wide.getByRole("dialog",{name:"Review updates in a terminal"}).waitFor();
    assert.equal(await wide.evaluate(() => document.activeElement.textContent),"Cancel");
    await wide.getByText("rusty-stack update rocm migraphx-python",{exact:true}).waitFor();
    await audit(wide,"terminal confirmation dialog at 1440");
    await wide.keyboard.press("Escape");
    await wide.getByRole("dialog").waitFor({state:"hidden"});
    assert.match(await wide.evaluate(() => document.activeElement.textContent),/Review updates/);
    assert.equal(await wide.evaluate(() => window.fixtureCalls.filter(([name]) => name === "open_host_terminal").length),0);
    await wide.getByRole("button",{name:"Review updates"}).click();
    await wide.getByRole("button",{name:"Open terminal"}).click();
    await wide.getByRole("alert").getByText("Fixture terminal is unavailable.").waitFor();
    assert.equal(await wide.getByRole("button",{name:"Review again to retry"}).isDisabled(),true);
    await wide.getByRole("button",{name:"Cancel",exact:true}).click();
    await wide.getByRole("button",{name:"Review updates",exact:true}).click();
    await wide.getByRole("button",{name:"Open terminal"}).click();
    await wide.getByText("Terminal launch requested",{exact:true}).first().waitFor();
    const reviewUpdates = wide.getByRole("button",{name:"Review updates"});
    assert.equal(await reviewUpdates.isDisabled(),true);
    await wide.waitForFunction(() => document.activeElement.id === "view");
    await wide.evaluate(() => window.finishTerminalReceipt("Terminal fixture could not open the display."));
    await wide.getByRole("alert").getByText("Terminal fixture could not open the display.",{exact:true}).waitFor();
    assert.equal(await reviewUpdates.isDisabled(),false);
    assert.equal(await reviewUpdates.evaluate(control => document.activeElement === control),true);
    assert.equal(await catalogIdentity(),true);
    assert.deepEqual(await wide.evaluate(() => window.fixtureCalls.filter(([name]) => name === "open_host_terminal").at(-1)),["open_host_terminal",{request:{kind:"update",components:["rocm","migraphx-python"]},confirmed:true,target:{kind:"linux"}}]);

    await reviewUpdates.click();
    await wide.getByRole("button",{name:"Open terminal"}).click();
    await wide.getByText("Terminal launch requested",{exact:true}).first().waitFor();
    const catalogSearch = wide.getByRole("searchbox",{name:"Search components"});
    await catalogSearch.focus();
    await wide.evaluate(() => window.finishTerminalReceipt("Terminal fixture failed after focus moved."));
    await wide.getByRole("alert").getByText("Terminal fixture failed after focus moved.",{exact:true}).waitFor();
    assert.equal(await catalogSearch.evaluate(control => document.activeElement === control),true);

    await reviewUpdates.click();
    await wide.getByRole("button",{name:"Open terminal"}).click();
    await wide.getByText("Terminal launch requested",{exact:true}).first().waitFor();
    await wide.getByRole("navigation").getByRole("link",{name:"Workspace"}).click();
    await wide.getByRole("heading",{name:"Control room"}).waitFor();
    await wide.evaluate(() => window.finishTerminalReceipt("Terminal fixture failed after navigation."));
    await wide.getByRole("alert").getByText("Terminal fixture failed after navigation.",{exact:true}).waitFor();
    assert.equal(await wide.evaluate(() => document.activeElement.id),"view");
    await wide.getByRole("navigation").getByRole("link",{name:"Components"}).click();
    await wide.getByRole("button",{name:"Clear selection"}).click();
    assert.equal(await wide.getByRole("checkbox",{name:"Select ROCm for review",exact:true}).isChecked(),false);

    await wide.getByRole("navigation").getByRole("link",{name:"Checks"}).click();
    await wide.getByRole("button",{name:"Run update scan"}).click();
    await wide.getByRole("progressbar",{name:"Check in progress"}).waitFor();
    assert.equal(await wide.getByRole("button",{name:"Run benchmark list"}).isDisabled(),true);
    await wide.getByRole("navigation").getByRole("link",{name:"Components"}).click();
    await wide.getByRole("checkbox",{name:"Select ROCm for review",exact:true}).check();
    assert.equal(await wide.getByRole("button",{name:"Review updates"}).isDisabled(),true);
    await wide.getByText("Finish or cancel the current check before opening a terminal.",{exact:true}).waitFor();
    await wide.getByRole("navigation").getByRole("link",{name:"Workspace"}).click();
    await wide.getByRole("heading",{name:"Control room"}).waitFor();
    await wide.getByRole("navigation").getByRole("link",{name:"Checks"}).click();
    await wide.getByRole("button",{name:"Cancel check"}).click();
    await wide.getByText("Cancelled",{exact:true}).waitFor();
    await wide.getByRole("button",{name:"Run installation verification"}).click();
    await wide.getByText("Check failed",{exact:true}).waitFor();
    assert.equal(await wide.locator("#operation pre").count(),0);
    await wide.getByText("Raw CLI output",{exact:true}).click();
    await wide.getByText("CLI diagnostics",{exact:true}).click();
    await wide.getByRole("region",{name:"CLI output"}).waitFor();
    await wide.getByRole("region",{name:"CLI diagnostics"}).waitFor();
    assert.equal(await wide.locator("#operation pre.output script").count(),0);
    assert.match(await wide.getByLabel("CLI output",{exact:true}).textContent(),/not markup/);
    assert.match(await wide.getByLabel("CLI diagnostics",{exact:true}).textContent(),/<b>not markup<\/b>/);
    assert.equal(await wide.locator("#operation pre b").count(),0);
    await wide.getByRole("button",{name:"Run installation verification"}).click();
    await wide.getByText("Components not detected",{exact:true}).waitFor();
    await wide.getByText("1 detected · 1 missing",{exact:true}).waitFor();
    assert.equal(await wide.getByRole("list",{name:"Verified components"}).getByRole("listitem").count(),2);
    await wide.getByText("Raw CLI output",{exact:true}).click();
    await wide.getByLabel("CLI output",{exact:true}).waitFor();
    await wide.getByRole("navigation").getByRole("link",{name:"Workspace"}).click();
    await wide.getByText("1 detected",{exact:true}).waitFor();
    await wide.getByText("View checked tools",{exact:false}).click();
    const inventory=wide.getByRole("list",{name:"Observed tool states"});
    assert.equal(await inventory.getByRole("listitem").count(),2);
    await inventory.getByRole("listitem").filter({hasText:"ROCm"}).getByText("Detected",{exact:true}).waitFor();
    await inventory.getByRole("listitem").filter({hasText:"PyTorch"}).getByText("Not detected",{exact:true}).waitFor();
    const meter=wide.getByRole("meter",{name:"Detected out of checked items"});
    assert.equal(await meter.count(),1);
    assert.deepEqual(await meter.evaluate(node=>[node.min,node.max,node.value,node.getAttribute("aria-valuetext")]),
      [0,2,1,"1 of 2 checked items detected"]);
    const meterGraphic=wide.locator(".inventory-meter svg");
    assert.equal(await meterGraphic.getAttribute("aria-hidden"),"true");
    assert.equal(await meterGraphic.locator("rect").getAttribute("width"),"1");
    await wide.getByRole("button",{name:"Check installed components",exact:true}).focus();
    await wide.keyboard.press("Shift+Tab");
    const ring=await wide.locator(".inventory-details > summary").evaluate(summary=>{
      const style=getComputedStyle(summary), meter=document.querySelector(".inventory-meter svg");
      return {focused:summary===document.activeElement&&summary.matches(":focus-visible"),
        gap:summary.getBoundingClientRect().top-meter.getBoundingClientRect().bottom,
        extent:parseFloat(style.outlineOffset)+parseFloat(style.outlineWidth)};
    });
    assert.ok(ring.focused&&ring.gap>=ring.extent,
      "The keyboard outline must not intersect the painted inventory meter: "+JSON.stringify(ring));

    await screenshot(wide,"overview-observed-inventory");
    await audit(wide,"Actual inventory receipt on Overview");
    await wide.getByRole("navigation").getByRole("link",{name:"Checks"}).click();
    // A trusted click can return before same-document route projection.
    // Prove the actual remounted report before sampling it, even when no
    // screenshot directory is configured on the standard browser job.
    const checks=wide.locator("#view");
    await checks.getByRole("heading",{name:"System checks",exact:true,level:1}).waitFor();
    const reviewReport=checks.getByRole("region",{name:"Installation verification",exact:true});
    await reviewReport.getByText("1 detected · 1 missing",{exact:true}).waitFor();
    assert.equal(await checks.locator("#overview-inventory-items").count(),0);
    assert.equal(await reviewReport.getByRole("list",{name:"Verified components",exact:true}).getByRole("listitem").count(),2);
    assert.equal(await reviewReport.locator("details[open],pre").count(),0,"The reference is the remounted report with raw text closed.");
    await screenshot(wide,"checks-verified-1440");
    await assertNoNativeRecovery(wide,"Linux Checks after navigation");
    await audit(wide,"verification report at 1440");
    await wide.getByRole("button",{name:"Run installation verification"}).click();
    await wide.getByText(/output exceeded the capture limit/).waitFor();
    assert.equal(await wide.getByRole("list",{name:"Verified components"}).count(),0);
    await wide.getByRole("button",{name:"Run update scan"}).click();
    await wide.getByText("1 visible of 2 planned entries",{exact:true}).waitFor();
    const scanResults = wide.getByRole("list",{name:"Visible update entries"});
    assert.equal(await scanResults.getByRole("listitem").count(),1);
    await scanResults.getByText("PyTorch",{exact:true}).waitFor();
    assert.equal(await scanResults.getByText("MIGraphX",{exact:true}).count(),0);
    await wide.getByText("CLI diagnostics",{exact:true}).click();
    await wide.getByRole("region",{name:"CLI diagnostics"}).getByText("Fixture manifest warning.").waitFor();
    await wide.getByRole("button",{name:"Run benchmark list"}).click();
    await wide.getByText("Command finished",{exact:true}).waitFor();
    await wide.getByText("Expand Raw CLI output below to see the available benchmarks. Exit code: 0.",{exact:true}).waitFor();
    assert.equal(await wide.locator("#operation").getByText(/gpu-capability/).count(),0);
    await wide.getByText("Raw CLI output",{exact:true}).click();
    await wide.locator("#operation").getByText(/gpu-capability/).waitFor();
    await screenshot(wide,"checks-output-1440");

    const focusReceipt=await newPage({viewport:{width:1440,height:900},reducedMotion:"reduce"},
      {deferOverviewInventory:true,smoke:false});
    try {
      await focusReceipt.goto(origin+"/#overview");
      await focusReceipt.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
      const nav=focusReceipt.getByRole("navigation",{name:"Workspace",exact:true});
      const view=focusReceipt.locator("#view"), summary=view.locator(".inventory-details > summary");
      const meter=view.getByRole("meter",{name:"Detected out of checked items",exact:true});
      const rocm={component_id:"rocm",label:"ROCm",installed:true};
      const torch={component_id:"pytorch",label:"PyTorch",installed:false};
      const graph={component_id:"migraphx",label:"MIGraphX <fixture> & tools",installed:true};
      const settle=async items=>{
        await focusReceipt.waitForFunction(()=>typeof window.finishOverviewInventory==="function");
        await focusReceipt.evaluate(rows=>window.finishOverviewInventory(rows),items);
      };
      await view.getByRole("button",{name:"Check installed components",exact:true}).press("Enter");
      await settle([rocm,torch]);
      await summary.waitFor();
      assert.equal(await meter.getAttribute("aria-valuetext"),"1 of 2 checked items detected");

      // Start a second read-only check on Checks and use the actual keyboard
      // disclosure on Overview while the new receipt remains pending.
      await nav.getByRole("link",{name:"Checks",exact:true}).press("Enter");
      await view.getByRole("heading",{name:"System checks",exact:true}).waitFor();
      await view.getByRole("button",{name:"Run installation verification",exact:true}).press("Enter");
      await focusReceipt.waitForFunction(()=>typeof window.finishOverviewInventory==="function");
      await nav.getByRole("link",{name:"Workspace",exact:true}).press("Enter");
      await summary.press("Enter");
      assert.equal(await summary.evaluate(node=>{
        window.focusedInventorySummary=node;
        return node.parentElement.open && node.matches(":focus-visible") && node===document.activeElement;
      }),true);
      await settle([rocm,torch,graph]);
      const list=view.getByRole("list",{name:"Observed tool states",exact:true});
      await list.getByText(graph.label,{exact:true}).waitFor();
      assert.equal(await list.locator("fixture").count(),0,"Inventory row labels must remain text.");
      assert.equal(await meter.getAttribute("aria-valuetext"),"2 of 3 checked items detected");
      assert.equal(await view.locator(".inventory-meter rect").getAttribute("width"),"2");
      assert.equal(await summary.evaluate(node=>node===window.focusedInventorySummary &&
        node===document.activeElement && node.matches(":focus-visible") && node.parentElement.open),true,
        "A later receipt must update evidence without replacing the focused Overview disclosure.");
      assert.deepEqual(await focusReceipt.evaluate(()=>window.fixtureCalls.map(([name,args])=>[name,args])),[
        ["startup",undefined],["probe_runtime",undefined],["run_check",{kind:"verify"}],["run_check",{kind:"verify"}]
      ]);
    } finally {await focusReceipt.close();}

    // These surfaces share the typed backend endpoint but use independent
    // controllers. Both must retire their modal without canceling the request.
    for (const guideShortcut of [false,true]) {
      const offRouteHandoff=await newPage({viewport:{width:1000,height:700},reducedMotion:"reduce"},
        {deferTerminalAcknowledgement:true,smoke:false});
      try {
        await offRouteHandoff.goto(origin+"/#preferences");
        const workspace=offRouteHandoff.getByRole("navigation",{name:"Workspace",exact:true});
        const main=offRouteHandoff.locator("#view");
        const returnedTitle=guideShortcut?"Guided setup":"System checks";
        const heading=name=>main.getByRole("heading",{name,exact:true,level:1});
        await heading("Preferences").waitFor();
        await offRouteHandoff.getByRole("button",{name:"CLI detected",exact:true}).waitFor();
        await workspace.getByRole("link",{name:guideShortcut?"Guided setup":"Checks",exact:true}).press("Enter");
        await heading(returnedTitle).waitFor();
        if (guideShortcut) await main.getByRole("button",{name:"Install the stack"}).press("Enter");
        await main.getByRole("button",{name:guideShortcut?"Open stack installer":"Review install plan",exact:true}).press("Enter");
        const original=offRouteHandoff.getByRole("dialog",{name:guideShortcut?"Start the stack installer":"Review installation",exact:true});
        await original.getByText("rusty-stack install --global --reviewed-target",{exact:true}).waitFor();
        const launcher=original.getByRole("button",{name:"Open terminal",exact:true});
        await launcher.waitFor();
        await launcher.press("Enter");
        await offRouteHandoff.waitForFunction(()=>typeof window.rejectFixtureTerminal==="function");
        await offRouteHandoff.goBack();
        await heading("Preferences").waitFor();
        assert.equal(await original.count(),0,"A held terminal acknowledgement must not block a different route with a stale modal.");
        await offRouteHandoff.evaluate(()=>window.rejectFixtureTerminal());
        const title="Terminal launch could not be confirmed";
        const notice=title+"."+(guideShortcut?"":" See System checks for details.");
        await offRouteHandoff.waitForFunction(text=>document.querySelector("#announcement").textContent===text,notice);
        assert.equal(await main.evaluate(node=>node===document.activeElement),true);
        await offRouteHandoff.goForward();
        await heading(returnedTitle).waitFor();
        const reason="Fixture terminal was unavailable when requested.";
        if (guideShortcut) {
          const receipt=main.locator(".spaced-notice");
          await receipt.getByText(title,{exact:true}).waitFor();
          await receipt.getByText(reason,{exact:true}).waitFor();
          assert.equal(await receipt.getByRole("alert").count(),0,"Route return must not replay the live rejection.");
        } else await main.getByText(title+". "+reason,{exact:true}).waitFor();
        assert.equal(await offRouteHandoff.getByRole("dialog").count(),0);
        const calls=await offRouteHandoff.evaluate(()=>window.fixtureCalls);
        assert.deepEqual(calls,[["startup",undefined],["probe_runtime",undefined],
          ["preview_host_action",{request:{kind:"install",target:{kind:"managedGlobal"}}}],
          ["open_host_terminal",{request:{kind:"install",target:{kind:"managedGlobal"}},confirmed:true,target:{kind:"linux"}}]]);
      } finally {await offRouteHandoff.close();}
    }

    const spawnError = "Could not start the host command: fixture process missing.";
    const failedSpawn = await newPage({viewport:{width:900,height:680}},{spawnError,smoke:false});
    await failedSpawn.goto(origin + "/#checks");
    await failedSpawn.getByRole("button",{name:"Run installation verification"}).click();
    await failedSpawn.getByText("Check failed",{exact:true}).waitFor();
    await failedSpawn.getByText("Expand CLI diagnostics below for details. Refresh the runtime or try again.",{exact:true}).waitFor();
    assert.equal(await failedSpawn.getByText("Raw CLI output",{exact:true}).count(),0);
    const failureDiagnostic = failedSpawn.getByRole("region",{name:"CLI diagnostics"});
    assert.equal(await failureDiagnostic.count(),0);
    await failedSpawn.getByText("CLI diagnostics",{exact:true}).focus();
    await failedSpawn.keyboard.press("Enter");
    await failureDiagnostic.waitFor();
    assert.equal(await failureDiagnostic.textContent(),spawnError);
    await failedSpawn.close();

    const quick = await newPage({viewport:{width:600,height:480},forcedColors:"active"},{deferQuickCancel:true,smoke:false});
    await quick.goto(origin + "/#checks");
    const quickStart=quick.getByRole("button",{name:"Run update scan",exact:true});
    await quick.waitForFunction(()=>document.querySelector('[data-check="scan"]')?.disabled===false);
    await quickStart.focus();
    await quick.evaluate(()=>{
      window.quickCheckFocusOrder=[];
      document.addEventListener("focusin",event=>{
        if(window.quickCheckFocusOrder.length<3) window.quickCheckFocusOrder.push(event.target.id);
      });
    });
    await quick.keyboard.press("Enter");
    const quickTitle=quick.locator("#operation-title");
    await quickTitle.waitFor();
    assert.equal(await quickTitle.evaluate(node=>node===document.activeElement),true);
    assert.deepEqual(await quick.evaluate(()=>window.quickCheckFocusOrder),["operation-title"]);
    await quick.keyboard.press("Tab");
    const quickCancel=quick.locator('#operation [data-action="cancel"]');
    assert.equal(await quickCancel.evaluate(node=>node===document.activeElement),true);
    await quickCancel.evaluate(node=>{window.originalQuickCancel=node;});
    const requests=()=>quick.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="cancel_check").length);
    await quick.keyboard.press("Enter");
    assert.equal(await quickCancel.getAttribute("aria-disabled"),"true");
    assert.equal(await quickCancel.textContent(),"Requesting cancellation…");
    assert.equal(await quickCancel.evaluate(node=>node===window.originalQuickCancel&&node===document.activeElement),true);
    await quick.keyboard.press("Enter");
    assert.equal(await requests(),1,"A pending keyboard request cannot be duplicated.");
    await quick.evaluate(()=>window.finishQuickCancel(false));
    await quick.getByText("Fixture cancellation was refused.",{exact:true}).first().waitFor();
    assert.equal(await quickCancel.getAttribute("aria-disabled"),"false");
    assert.equal(await quickCancel.evaluate(node=>node===window.originalQuickCancel&&node===document.activeElement),true);
    await quick.keyboard.press("Enter");
    await quick.evaluate(()=>window.finishQuickCancel(true));
    await quick.getByText("Cancellation requested. Waiting for the check to stop.",{exact:true}).waitFor({state:"attached"});
    assert.equal(await quickCancel.textContent(),"Stopping…");
    assert.equal(await quick.getByText("Cancelled",{exact:true}).count(),0,"Acknowledgement is not an actual canceled result.");
    assert.equal(await requests(),2);
    await quick.evaluate(()=>window.finishQuickScan());
    await quick.getByText("Cancelled",{exact:true}).waitFor();
    assert.equal(await quickTitle.evaluate(node=>node===document.activeElement),true);
    assert.equal(await quickCancel.count(),0);
    await quick.close();

    for (const advanced of [false,true]) {
      const early = await newPage({viewport:{width:600,height:480},forcedColors:"active"},
        {platform:"windows",preAdmissionCancel:true,smoke:false});
      await early.addInitScript(()=>localStorage.setItem("rusty-stack.windows-target.v1","wsl2"));
      await early.goto(origin + "/#checks");
      await early.getByRole("button",{name:"Review WSL connection",exact:true}).press("Enter");
      const quickVerify=early.getByRole("button",{name:"Run installation verification",exact:true});
      await quickVerify.press("Enter");
      await early.getByText("1 detected · 1 missing",{exact:true}).waitFor();
      const start=early.getByRole("button",{name:advanced?"Run verification":"Run update scan",exact:true});
      await start.press("Enter");
      const region=early.locator(advanced?"#host-op-result":"#operation");
      await region.getByRole("button",{name:"Cancel check",exact:true}).press("Enter");
      await region.getByText("Cancelled",{exact:true}).waitFor(); // Terminal result won the request-ACK race.
      assert.match(await early.locator("#announcement").textContent(),/cancel/i);
      assert.equal(await quickVerify.isDisabled(),true,"Do not admit another check while awaiting the exact ACK.");
      await early.evaluate(()=>window.finishAdmissionCancel());
      await early.waitForFunction(()=>document.querySelector('[data-check="verify"]').disabled===false);
      await early.locator('nav a[data-route="overview"]').press("Enter");
      await early.getByText("1 detected",{exact:true}).waitFor();
      assert.deepEqual(await early.evaluate(()=>window.fixtureCalls
        .filter(([name])=>["wsl_request_connection","wsl_disconnect","cancel_check"].includes(name)).map(([name])=>name)),
      ["wsl_request_connection","cancel_check"]);
      await early.close();
    }

    const raced = await newPage({viewport:{width:900,height:680}},{completeBeforeCancel:true,smoke:false});
    await raced.goto(origin + "/#checks");
    await raced.getByRole("button",{name:"Run update scan"}).click();
    await raced.getByRole("button",{name:"Cancel check"}).press("Enter");
    await raced.getByText("Command finished",{exact:true}).waitFor();
    assert.equal(await raced.locator("#operation-title").evaluate(node=>node===document.activeElement),true);
    await raced.getByText("Raw CLI output",{exact:true}).click();
    await raced.getByText("Actual result won cancellation race").waitFor();
    assert.equal(await raced.getByText("Cancelled",{exact:true}).count(),0);
    assert.equal(await raced.evaluate(() => window.fixtureCalls.some(([name]) => name === "ui_ready")),false);
    await raced.close();

    for (const keepFocus of [false,true]) {
      const stale=await newPage({viewport:{width:600,height:480},forcedColors:"active"},{platform:"windows",smoke:false});
      await stale.addInitScript(()=>localStorage.setItem("rusty-stack.windows-target.v1","wsl2"));
      await stale.goto(origin + "/#checks");
      await stale.getByRole("button",{name:"Review WSL connection",exact:true}).press("Enter");
      const start=stale.getByRole("button",{name:"Run verification",exact:true});
      await stale.waitForFunction(()=>{
        const verify=document.querySelector('[data-host-op="verify"]');
        return verify && verify.getAttribute("aria-disabled")!=="true";
      });
      await stale.evaluate(()=>{
        const invoke=window.__TAURI__.core.invoke;
        const reviewed=window.fixtureCalls.findLast(([name])=>name==="probe_runtime")?.[1]?.wslView;
        // Defer one typed read in this inert fixture, not the real host bridge.
        window.__TAURI__.core.invoke=(name,args)=>{
          if (name!=="run_host_check") return invoke(name,args);
          if (window.finishOwnedAdvancedCheck || args.request?.kind!=="verify" || args.request.mode!=="core" ||
              !Number.isSafeInteger(reviewed) || args.wslView!==reviewed) throw Error("Unexpected advanced check fixture request.");
          window.fixtureCalls.push([name,args]);
          return new Promise(resolve=>{
            window.finishOwnedAdvancedCheck=()=>{
              delete window.finishOwnedAdvancedCheck;
              resolve({target:{kind:"wsl2",distribution:"Fixture WSL distro"},ok:true,exitCode:0,output:"Earlier WSL fixture receipt."});
            };
          });
        };
      });
      await start.press("Enter");
      const receipt=stale.locator("#host-op-result");
      const cancel=receipt.getByRole("button",{name:"Cancel check",exact:true});
      await cancel.waitFor();
      await stale.getByRole("button",{name:"Refresh connection",exact:true}).press("Enter");
      await stale.waitForFunction(()=>window.fixtureCalls.filter(([name])=>name==="probe_runtime").length===2 &&
        document.querySelector('[data-action="refresh"]')?.textContent==="Refresh connection");
      const current=keepFocus?stale.getByRole("button",{name:"Measure frame timing",exact:true}):cancel;
      await current.focus();
      assert.equal(await current.evaluate(node=>node===document.activeElement),true);
      await stale.evaluate(()=>window.finishOwnedAdvancedCheck());
      await stale.waitForFunction(()=>document.getElementById("announcement").textContent===
        "The execution target was rechecked. The earlier check result was discarded.");
      await receipt.waitFor({state:"hidden"});
      const destination=keepFocus?current:stale.getByRole("heading",{name:"Diagnostics",exact:true});
      assert.equal(await destination.evaluate(node=>node===document.activeElement),true);
      if (!keepFocus) {
        await stale.keyboard.press("Tab");
        const depth=stale.getByLabel("Check depth",{exact:true});
        assert.equal(await depth.evaluate(node=>node===document.activeElement),true);
      }
      assert.equal(await stale.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="cancel_check").length),0);
      await stale.close();
    }

    const large = await newPage({viewport:{width:1000,height:720}},{largeStreams:true,smoke:false,deferProbe:true});
    await large.goto(origin + "/#checks");
    await large.getByRole("button",{name:"CLI detected"}).waitFor();
    await large.evaluate(() => {
      window.qaStableChrome = ["platform","desktop-version","connection-label"].map(id => document.getElementById(id).firstChild);
      window.qaStableCheck = document.querySelector('[data-check="benchmarks"]');
    });
    const runLarge = large.getByRole("button",{name:"Run benchmark list"});
    const showOutput = large.locator('[data-report-stream="output"] summary');
    const showDiagnostics = large.locator('[data-report-stream="diagnostics"] summary');
    const outputText = large.getByRole("region",{name:"CLI output"});
    const diagnosticsText = large.getByRole("region",{name:"CLI diagnostics"});
    const currentStream = (prefix,character) => prefix + character.repeat(128 * 1024 - prefix.length);
    await runLarge.click();
    await showOutput.waitFor();
    assert.equal(await large.locator("#operation pre").count(),0);
    assert.ok(await large.locator("#operation").textContent().then(text => text.length < 500));
    assert.equal(await large.evaluate(() => {
      return window.qaStableCheck === document.querySelector('[data-check="benchmarks"]')
        && ["platform","desktop-version","connection-label"].every((id,i) => document.getElementById(id).firstChild === window.qaStableChrome[i]);
    }),true,"Stable check controls and static chrome must not be replaced by a result");
    await showOutput.focus();
    await large.keyboard.press("Enter");
    await outputText.waitFor();
    assert.equal(await outputText.textContent(),currentStream("stdout 1 <script>not executed</script>\r\n","x"));
    assert.equal(await diagnosticsText.count(),0);
    await showDiagnostics.focus();
    await large.keyboard.press("Space");
    await diagnosticsText.waitFor();
    assert.equal(await diagnosticsText.textContent(),currentStream("stderr 1 <b>not markup</b>\r\n","y"));
    assert.equal(await large.locator("#operation pre script,#operation pre b").count(),0);
    await large.evaluate(() => {
      window.qaStableDisclosures = Array.from(document.querySelectorAll("#operation pre"));
    });
    await large.getByRole("button",{name:"Refresh connection"}).click();
    await large.getByRole("button",{name:"Detecting CLI…"}).waitFor();
    await showDiagnostics.focus();
    await large.evaluate(() => window.finishFixtureProbe());
    await large.getByRole("button",{name:"CLI detected"}).waitFor();
    assert.equal(await showDiagnostics.evaluate(summary => document.activeElement === summary),true,
      "Completing a background refresh must not move focus from the expanded current report");
    assert.equal(await large.evaluate(() => Array.from(document.querySelectorAll("#operation pre")).every((node,i) =>
      node === window.qaStableDisclosures[i]) && document.querySelectorAll("#operation pre").length === 2),true,
      "Refreshing host status must not rebuild expanded result streams");
    await showOutput.focus();
    await large.keyboard.press("Enter");
    await outputText.waitFor({state:"detached"});
    assert.equal(await showOutput.evaluate(summary => document.activeElement === summary),true);
    await runLarge.click();
    await showOutput.waitFor();
    assert.equal(await large.locator("#operation pre").count(),0);
    await showOutput.focus();
    await large.keyboard.press("Enter");
    await outputText.waitFor();
    assert.equal(await outputText.textContent(),currentStream("stdout 2 <script>not executed</script>\r\n","x"));
    assert.equal(await diagnosticsText.count(),0);
    await large.getByRole("navigation").getByRole("link",{name:"Workspace"}).click();
    await large.getByRole("navigation").getByRole("link",{name:"Checks"}).click();
    await showDiagnostics.waitFor();
    assert.equal(await large.locator("#operation pre").count(),0);
    await showDiagnostics.focus();
    await large.keyboard.press("Enter");
    await diagnosticsText.waitFor();
    assert.equal(await diagnosticsText.textContent(),currentStream("stderr 2 <b>not markup</b>\r\n","y"));
    await large.close();

    const startCalls = await wide.evaluate(() => window.fixtureCalls.length);
    await wide.waitForTimeout(700); // Intentional idle observation interval; not used for synchronization.
    assert.equal(await wide.evaluate(() => window.fixtureCalls.length),startCalls,"idle app must not poll the native bridge");
    assert.equal(await wide.evaluate(() => document.getAnimations().length),0,"idle app must not animate continuously");
    assert.deepEqual(await wide.evaluate(() => window.fixtureCalls.find(([name]) => name === "ui_ready")),["ui_ready",{componentCount:catalog.length}]);
    if (process.env.FRAME_SAMPLE) console.log(JSON.stringify({host:desktopSampleHost(browser),
      idle:{blank:baselineIdle,workspace:appIdle}, frameTimesMs:await frameSample(wide)},null,2));

    await verifyNativeWindows({newPage,origin,audit,screenshot,noOverflow});
    await verifyNativeManagement({newPage,origin,audit,screenshot,noOverflow});
    await verifyNativeSelectionRecovery({newPage,origin,audit,noOverflow});
    await verifyNativeRemovalCompletion({newPage,origin,audit,noOverflow});
    await verifyNativeRetainedReceipt({newPage,origin,audit,noOverflow});
    await verifyManagedVerificationRediscovery({newPage,origin});
    await verifyNativeReviewHistory({newPage,origin});
    await verifyResidualStage({newPage,origin,audit,screenshot,noOverflow});
    await verifyGraphicsSelectionOccurrence({newPage,origin});
    await verifyGraphicsVerificationOccurrence({newPage,origin});
    await verifyTemporalStage({newPage,origin,audit,noOverflow});
    await verifyTemporalAdapterRevocation({newPage,origin});
    await verifyNativeStageCredits({newPage,origin,audit,noOverflow});

    const windows = await newPage({viewport:{width:900,height:650}},{platform:"windows",missing:true,deferTerminalReceipt:true});
    await windows.goto(origin + "/#guide");
    const windowsTarget=windows.getByLabel("Execution target");
    await windowsTarget.waitFor();
    assert.equal(await windowsTarget.inputValue(),"native");
    await windows.getByRole("button",{name:"Native setup unavailable",exact:true}).waitFor();
    assert.equal(await windows.evaluate(()=>window.fixtureCalls.some(([name])=>name==="probe_runtime")),false,
      "Opening the app must not probe WSL");
    await windowsTarget.selectOption("wsl2");
    await windows.getByText("Windows / WSL").waitFor();
    await windows.getByText("wsl --list --verbose",{exact:true}).waitFor();
    await windows.getByText("pwd",{exact:true}).waitFor();
    await windows.getByText("PowerShell",{exact:true}).waitFor();
    await windows.getByRole("button",{name:"Continue"}).click();
    await windows.getByRole("heading",{name:"Connect the Rusty Stack CLI"}).waitFor();
    assert.equal(await windows.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="probe_runtime"||name==="wsl_request_connection").length),0);
    await windows.getByRole("button",{name:"Review WSL connection",exact:true}).click();
    await windows.getByText("rust-lang.org/tools/install/",{exact:true}).waitFor();
    await windows.getByRole("button",{name:"Set up the CLI"}).click();
    await windows.getByText("cargo install rusty-stack --locked",{exact:true}).last().waitFor();
    await windows.getByRole("button",{name:"Open terminal"}).click();
    assert.deepEqual(await windows.evaluate(() => window.fixtureCalls.at(-1)),["open_host_terminal",{request:{kind:"setup"},confirmed:true,target:{kind:"wsl2",distribution:"Fixture WSL distro"}}]);
    await windows.getByRole("button",{name:"Dismiss notice"}).waitFor();
    await windows.getByRole("navigation").getByRole("link",{name:"Workspace"}).click();
    assert.equal(await windowsTarget.isDisabled(),true,"A pending terminal receipt locks the selected host.");
    await windows.evaluate(()=>window.finishTerminalReceipt("The WSL terminal could not open."));
    await windows.getByRole("alert").getByText("The WSL terminal could not open.",{exact:true}).waitFor();
    await windowsTarget.selectOption("native");
    assert.equal(await windows.getByRole("button",{name:"Dismiss notice"}).count(),0,"The prior WSL outcome must not label this Windows PC.");
    assert.equal(await windows.getByText("The WSL terminal could not open.",{exact:true}).count(),0);
    assert.equal(await windows.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="open_host_terminal").length),1,"Retargeting must not retry a prior operation.");
    await windowsTarget.selectOption("wsl2");
    await windows.getByRole("navigation").getByRole("link",{name:"Guided setup"}).click();
    await windows.getByRole("heading",{name:"Connect the Rusty Stack CLI"}).waitFor();
    await windows.getByRole("button",{name:"Skip for now"}).click();
    await windows.getByRole("link",{name:"Resume guided setup"}).waitFor();
    await windows.getByText("Step 2 of 4",{exact:true}).waitFor();
    await windows.getByRole("heading",{name:"Connect the Rusty Stack CLI"}).waitFor();
    await windows.reload();
    await windows.getByRole("link",{name:"Resume guided setup"}).click();
    await windows.getByRole("heading",{name:"Connect the Rusty Stack CLI"}).waitFor();
    assert.equal(await windows.evaluate(()=>window.fixtureCalls.filter(([name])=>name==="probe_runtime"||name==="wsl_request_connection").length),0);
    await windows.getByRole("button",{name:"Review WSL connection",exact:true}).click();
    await windows.getByRole("button",{name:"Refresh connection",exact:true}).waitFor();
    await windows.getByRole("button",{name:"Install the stack",exact:false}).click();
    await inspectManualGuide(windows,"rusty-stack install --global","default");
    await windows.getByRole("button",{name:"Finish guide"}).click();
    await windows.getByRole("link",{name:"Reopen the guide"}).waitFor();
    await windows.getByRole("heading",{name:"Verify what’s installed"}).waitFor();
    await windows.getByText("Finishing the guide does not install the stack.",{exact:false}).waitFor();
    await noOverflow(windows,"guide resume 900");

    const narrow = await newPage({viewport:{width:600,height:480},reducedMotion:"reduce"},{...unselectedWindows,sandbox:"flatpak",terminalMissing:true});
    await narrow.goto(origin);
    await narrow.getByText("Linux / Flatpak").waitFor();
    await noOverflow(narrow,"overview 600");
    await screenshot(narrow,"overview-600");
    const motion = await narrow.getByRole("link",{name:"Browse components"}).evaluate(link => ({
      setting:matchMedia("(prefers-reduced-motion:reduce)").matches, duration:getComputedStyle(link).transitionDuration
    }));
    assert.deepEqual(motion,{setting:true,duration:"0s"});
    await narrow.getByRole("navigation").getByRole("link",{name:"Guided setup"}).click();
    await narrow.getByText(/outside the app sandbox/).waitFor();
    await noOverflow(narrow,"guide 600");
    await screenshot(narrow,"guide-flatpak-600");
    await audit(narrow,"Flatpak guide at 600, reduced motion");
    await narrow.getByRole("navigation").getByRole("link",{name:"Components"}).click();
    await narrow.getByRole("heading",{name:"Component library"}).waitFor();
    await noOverflow(narrow,"catalog 600");
    await assertNoNativeRecovery(narrow,"Flatpak Components");
    await narrow.getByRole("searchbox",{name:"Search components"}).fill("core");
    const offscreenMatch = narrow.getByRole("checkbox",{name:"Select llama.cpp for review"});
    assert.equal(await offscreenMatch.count(),1);
    assert.equal(await offscreenMatch.evaluate(control => control.getBoundingClientRect().top > innerHeight),true);
    await offscreenMatch.focus();
    assert.equal(await offscreenMatch.evaluate(control => document.activeElement === control),true);
    assert.equal(await offscreenMatch.evaluate(control => control.getBoundingClientRect().top < innerHeight),true);
    await narrow.getByRole("searchbox",{name:"Search components"}).fill("");
    await narrow.setViewportSize({width:300,height:440});
    await noOverflow(narrow,"catalog 300 CSS px (600 at 200% equivalent)");
    await narrow.getByRole("navigation").getByRole("link",{name:"Workspace"}).click();
    await narrow.getByRole("heading",{name:"Control room"}).waitFor();
    await noOverflow(narrow,"overview 300 CSS px");
    await screenshot(narrow,"overview-300-css");
    await narrow.getByRole("navigation").getByRole("link",{name:"Checks"}).click();
    await noOverflow(narrow,"checks 300 CSS px");
    await assertNoNativeRecovery(narrow,"Flatpak Checks after navigation");
    await narrow.getByRole("navigation").getByRole("link",{name:"Guided setup"}).click();
    await narrow.getByRole("button",{name:"Continue"}).click();
    await noOverflow(narrow,"guide 300 CSS px");
    await narrow.emulateMedia({forcedColors:"active"});
    await screenshot(narrow,"guide-300-forced-colors");
    await audit(narrow,"guide at 300 CSS px, forced colors");
    await narrow.getByRole("navigation").getByRole("link",{name:"Components",exact:true}).click();
    const forcedSearch = narrow.getByRole("searchbox",{name:"Search components"});
    for (const colorScheme of ["dark","light"]) {
      await narrow.emulateMedia({forcedColors:"active",colorScheme});
      const colors = await forcedSearch.evaluate(input => ({
        placeholder:getComputedStyle(input,"::placeholder").color,
        canvasText:getComputedStyle(document.documentElement).color,
        adjust:getComputedStyle(input).forcedColorAdjust,
        active:matchMedia("(forced-colors: active)").matches
      }));
      assert.equal(colors.active,true);
      assert.equal(colors.adjust,"auto","Search must not opt out of system forced colors");
      assert.equal(colors.placeholder,colors.canvasText,"Search hint must use the system text color");
      const palette=await narrow.locator("#selection-count").evaluate(count=>{
        const root=getComputedStyle(document.documentElement);
        return {text:getComputedStyle(count).color,surface:getComputedStyle(count.closest(".catalog-bar")).backgroundColor,
          canvas:root.backgroundColor,canvasText:root.color};
      });
      assert.equal(palette.surface,palette.canvas,"The selection bar must keep the system surface, not the normal dark fill.");
      assert.equal(palette.text,palette.canvasText);
      const selection=narrow.getByRole("checkbox",{name:"Select ROCm for review",exact:true});
      const atRest=await selection.evaluate(node=>{
        const style=getComputedStyle(node);
        return {appearance:style.appearance,outline:style.outlineWidth,ink:style.outlineColor,
          canvasText:getComputedStyle(document.documentElement).color};
      });
      assert.equal(atRest.appearance,"auto","Keep the native checkbox.");
      assert.equal(atRest.outline,"1px");
      assert.equal(atRest.ink,atRest.canvasText);
      await narrow.locator("#library-row-rocm").focus();
      await narrow.keyboard.press("Tab");
      assert.equal(await selection.evaluate(node=>node===document.activeElement&&node.matches(":focus-visible")&&
        getComputedStyle(node).outlineWidth==="2px"),true,"The system focus ring must supersede the idle boundary.");
      await narrow.keyboard.press("Space");
      assert.equal(await selection.isChecked(),true);
      await narrow.keyboard.press("Space");
      assert.equal(await selection.isChecked(),false);
      await narrow.getByRole("navigation").getByRole("link",{name:"Workspace",exact:true}).click();
      const buttonPaint=await narrow.getByRole("button",{name:"Check installed components",exact:true}).evaluate(node=>{
        const style=getComputedStyle(node),root=getComputedStyle(document.documentElement);
        return {adjust:style.forcedColorAdjust,painting:[style.backgroundColor,style.color],system:[root.backgroundColor,root.color]};
      });
      assert.equal(buttonPaint.adjust,"auto","Do not opt out of user high contrast settings.");
      assert.deepEqual(buttonPaint.painting,buttonPaint.system,"Use a paired system foreground and surface for enabled actions.");
      await narrow.getByRole("navigation").getByRole("link",{name:"Components",exact:true}).click();
    }

    await assertNoNativeRecovery(narrow,"Flatpak Components after remount");
    await narrow.emulateMedia({forcedColors:"none"});
    await narrow.getByRole("navigation").getByRole("link",{name:"Checks",exact:true}).click();
    const destination=narrow.getByLabel("Installer environment");
    await destination.press("End");
    assert.equal(await destination.inputValue(),"named");
    const named=await narrow.getByRole("textbox",{name:"Environment name",exact:true}).evaluate(input=>{
      const inputStyle=getComputedStyle(input),hint=getComputedStyle(input,"::placeholder");
      return {foreground:hint.color,opacity:hint.opacity,fill:inputStyle.backgroundColor,border:inputStyle.borderTopColor,
        canvas:getComputedStyle(document.documentElement).backgroundColor};
    });
    assert.equal(named.opacity,"1");
    assert.ok(contrast(named.foreground,named.fill)>=4.5,"The example in a blank environment field must remain readable.");
    assert.ok(contrast(named.border,named.fill)>=3&&contrast(named.border,named.canvas)>=3,
      "A blank environment field must be identifiable against both its fill and page surface.");

    for (const [width,height,dpr,forcedColors] of [[600,480,1,"none"],[300,480,2,"active"]]) {
      const compactGuide=await newPage({viewport:{width,height},deviceScaleFactor:dpr,forcedColors,reducedMotion:"reduce"});
      await compactGuide.goto(origin);
      await compactGuide.getByRole("navigation").getByRole("link",{name:"Guided setup",exact:true}).click();
      const goTo=compactGuide.getByRole("combobox",{name:"Guide step 1 of 4",exact:true});
      await goTo.waitFor();
      assert.deepEqual(await goTo.locator("option").allTextContents(),["Choose where your tools run","Connect the Rusty Stack CLI","Check before you change","Install the stack"]);
      assert.equal(await compactGuide.getByRole("list",{name:"Guide steps",exact:true}).count(),0);
      const next=compactGuide.getByRole("button",{name:"Continue",exact:true});
      if (width===600) {
        assert.equal(await compactGuide.evaluate(()=>{
          const intro=document.querySelector(".guide-card > p.quiet");
          const next=document.querySelector(".guide-card .actions [data-step='1']");
          const visible=node=>{const r=node.getBoundingClientRect(); return r.top>=0&&r.bottom<=innerHeight;};
          return window.scrollY===0 && intro.textContent.includes("First, open the one that will run your ML tools.")
            && visible(intro) && visible(next);
        }),true,"First terminal instruction and Continue must fit without scrolling at the minimum size");
      }
      await noOverflow(compactGuide,"short Guide at "+width+" CSS px");
      await audit(compactGuide,"short Guide at "+width+" CSS px");
      await compactGuide.keyboard.press("Tab");
      assert.equal(await goTo.evaluate(node=>node===document.activeElement),true);
      await compactGuide.keyboard.press("Tab");
      assert.equal(await compactGuide.getByRole("button",{name:"Pause guide",exact:true}).evaluate(node=>node===document.activeElement),true);
      await compactGuide.keyboard.press("Tab");
      assert.equal(await next.evaluate(node=>node===document.activeElement),true);
      await goTo.focus();
      await compactGuide.keyboard.press("ArrowDown");
      const lesson=compactGuide.getByRole("heading",{name:"Connect the Rusty Stack CLI",exact:true});
      await lesson.waitFor();
      assert.equal(await lesson.evaluate(node=>node===document.activeElement),true);
      await compactGuide.close();
    }

    const manualNamed=await newPage({viewport:{width:600,height:650},reducedMotion:"reduce",forcedColors:"active"},
      {legacyInstall:true,manualSetupReply:true});
    await manualNamed.goto(origin+"/#preferences");
    const defaultEnvironment=manualNamed.getByLabel("Install environment",{exact:true});
    await defaultEnvironment.focus();
    await manualNamed.keyboard.press("End");
    await manualNamed.getByLabel("Default environment name",{exact:true}).pressSequentially("guide-qa");
    await manualNamed.getByRole("button",{name:"Apply environment",exact:true}).click();
    await manualNamed.getByRole("navigation").getByRole("link",{name:"Guided setup",exact:true}).click();
    await manualNamed.getByRole("button",{name:"Install the stack",exact:false}).click();
    await inspectManualGuide(manualNamed,"rusty-stack install --env guide-qa","named");
    assert.deepEqual(await manualNamed.evaluate(()=>window.fixtureCalls.at(-1)),["preview_host_action",{request:{kind:"install",target:{kind:"named",name:"guide-qa"}}}]);
    await manualNamed.getByRole("button",{name:"Connect the Rusty Stack CLI",exact:false}).click();
    await manualNamed.getByRole("button",{name:"Set up the CLI",exact:true}).click();
    const rejectedSetup=manualNamed.getByRole("dialog",{name:"Set up the CLI in a terminal",exact:true});
    await rejectedSetup.getByRole("alert").getByText("The host returned an unexpected plan. Nothing was run.").waitFor();
    assert.equal(await rejectedSetup.getByRole("heading",{name:"Manual install with this CLI"}).count(),0);
    assert.equal(await rejectedSetup.getByRole("button",{name:"Open terminal"}).count(),0);
    await manualNamed.keyboard.press("Escape");
    await manualNamed.close();

    const retried = await newPage({}, {startFails:1});
    await retried.goto(origin + "/#checks");
    await retried.getByRole("alert").getByText("Desktop connection unavailable",{exact:true}).waitFor();
    await retried.getByRole("button",{name:"Refresh connection"}).click();
    await retried.getByRole("button",{name:"Run update scan"}).waitFor();
    assert.equal(await retried.getByRole("button",{name:"Run update scan"}).isDisabled(),false);
    await retried.getByRole("navigation").getByRole("link",{name:"Guided setup"}).click();
    await retried.getByRole("button",{name:"Install the stack",exact:false}).click();
    await retried.getByRole("button",{name:"Open stack installer"}).click();
    await retried.getByRole("dialog",{name:"Start the stack installer"}).getByText("rusty-stack install --global --reviewed-target",{exact:true}).waitFor();
    await retried.getByRole("button",{name:"Open terminal"}).click();
    await retried.getByText("Terminal launch requested",{exact:true}).first().waitFor();
    assert.equal(await retried.getByRole("button",{name:"Open stack installer"}).isDisabled(),false);
    assert.deepEqual(await retried.evaluate(() => window.fixtureCalls.at(-1)),["open_host_terminal",{request:{kind:"install",target:{kind:"managedGlobal"}},confirmed:true,target:{kind:"linux"}}]);

    const early = await newPage({}, {earlyTerminalDetail:"Launcher fixture failed before acknowledgement."});
    await early.goto(origin + "/#guide");
    await early.getByRole("button",{name:"Install the stack",exact:false}).click();
    await early.getByRole("button",{name:"Open stack installer"}).click();
    await early.getByRole("button",{name:"Open terminal"}).click();
    await early.getByRole("alert").getByText("Launcher fixture failed before acknowledgement.",{exact:true}).waitFor();
    assert.equal(await early.getByRole("button",{name:"Open stack installer"}).isDisabled(),false);
    assert.equal(await early.getByText("Terminal launch requested",{exact:true}).count(),0);

    const directInventory=await newPage();
    try {
      await directInventory.goto(origin+"/");
      const check=directInventory.getByRole("button",{name:"Check installed components"});
      await check.click();
      await directInventory.getByText("Check did not pass. See System checks for details.").waitFor();
      await directInventory.getByText("Not checked yet",{exact:true}).waitFor();
      await check.click();
      await directInventory.getByText("1 detected · 1 not detected.").waitFor();
      assert.equal(await directInventory.getByRole("meter").getAttribute("value"),"1");
      await check.click();
      await directInventory.getByText("Check did not pass. See System checks for details.").waitFor();
      assert.equal(await directInventory.getByRole("meter").getAttribute("value"),"1");
      await directInventory.getByText(/This is the last check, not a live inventory/).waitFor();
      assert.deepEqual(await directInventory.evaluate(()=>window.fixtureCalls.filter(([k])=>k==="run_check").map(([,args])=>args.kind)),["verify","verify","verify"]);
    } finally { await directInventory.close(); }
    await verifyWslEvidence({newPage,origin});
    await verifyHostCheckEvidence({newPage,origin});
    await verifyRouteFocus({newPage,origin});
    await verifyStableRuntimeViews(newPage,origin,catalog);
    await verifyFrameLoader(newPage,origin);
    const diagnostics = await newPage({viewport:{width:1180,height:790},reducedMotion:"reduce"});
    try {
      await monitorReportDigest(diagnostics);
      const control = name=>diagnostics.getByRole("button",{name,exact:true});
      const latest = () => diagnostics.getByRole("textbox",{name:"Frame timing JSON",exact:true});
      const links = diagnostics.getByRole("navigation");
      const loadedModules=await verifyFirstFrameActivation(diagnostics,origin);
      await diagnostics.getByText(/never the text you type/).waitFor();
      await diagnostics.evaluate(() => {window.armedFrameButton=document.activeElement;});
      await diagnostics.keyboard.press("Enter");
      await control("Cancel frame capture").waitFor();
      assert.equal(await control("Cancel frame capture").evaluate(node=>
        node===window.armedFrameButton && document.activeElement===node && document.hasFocus()),true);
      const captureMutations=await diagnostics.evaluate(async () => {
        const node=document.getElementById("frame-diagnostics");
        let changed=0;
        const observer=new MutationObserver(records=>{changed+=records.length;});
        observer.observe(node,{subtree:true,childList:true,characterData:true,attributes:true});
        await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
        observer.disconnect();
        return changed;
      });
      assert.equal(captureMutations,0);
      await diagnostics.keyboard.press("Shift+Tab");
      assert.equal(await diagnostics.evaluate(() => document.activeElement!==window.armedFrameButton),true);
      await links.getByRole("link",{name:"Components",exact:true}).focus();
      await diagnostics.keyboard.press("Enter");
      await diagnostics.getByRole("heading",{name:"Component library"}).waitFor();
      const field=diagnostics.getByRole("searchbox",{name:"Search components"});
      await field.focus();
      const privateFixture="do-not-record-this-input";
      await field.dispatchEvent("input");
      await diagnostics.keyboard.type(privateFixture);
      await diagnostics.keyboard.press("Control+a");
      await diagnostics.keyboard.press("Backspace");
      await links.getByRole("link",{name:"Workspace",exact:true}).click();
      await diagnostics.getByRole("heading",{name:"Control room"}).waitFor();
      assert.equal(await diagnostics.getByRole("heading",{name:"Frame timing results"}).count(),0);
      await links.getByRole("link",{name:"Checks",exact:true}).click();
      await diagnostics.getByRole("heading",{name:"Frame timing results",exact:true}).waitFor({timeout:11000});
      await diagnostics.getByText("Capture complete.",{exact:true}).waitFor();
      assert.equal(await latest().count(),0);
      await control("Show frame timing JSON").focus();
      await diagnostics.keyboard.press("Enter");
      assert.equal(await latest().evaluate(node=>node instanceof HTMLTextAreaElement && node.readOnly),true);
      const raw=await latest().inputValue();
      assert.ok(!raw.includes(privateFixture));
      const capture=JSON.parse(raw);
      assert.equal(capture.schemaVersion,1);
      assert.match(capture.captureId,/^[a-f0-9]{24}$/);
      assert.equal(capture.status,"completed");
      assert.equal(capture.requestedDurationMs,8000);
      assert.equal(capture.startRoute,"checks");
      assert.equal(capture.endRoute,"checks");
      assert.equal(capture.full.intervalCount,capture.frameTimestampsMs.length-1);
      assert.equal(capture.coverage.status,"complete");
      assert.equal(capture.coverage.targetEndAtMs,capture.startedAtMs+8000);
      assert.ok(capture.coverage.leadingGapMs<=250);
      assert.equal(capture.coverage.trailingGapMs,0);
      assert.equal(capture.coverage.lastFrameAtMs,capture.frameTimestampsMs.at(-1));
      assert.ok(capture.coverage.lastFrameAtMs>=capture.coverage.targetEndAtMs);
      assert.equal(capture.active.status,"ok");
      assert.equal(capture.active.matchedRouteCount,3);
      const firstAction=capture.events[0];
      assert.deepEqual(firstAction,{id:1,kind:"keyboard",atMs:firstAction.atMs,route:"checks",focused:true,action:"focus-navigation"});
      assert.ok(capture.events.every(event=>event.focused));
      assert.ok(capture.events.some(event=>event.kind==="keyboard" && event.action==="activate"));
      const arrivals=capture.events.filter(event=>event.kind==="route-arrived");
      assert.deepEqual(arrivals.map(event=>event.route),["components","overview","checks"]);
      for(const event of arrivals){
        assert.equal(event.viewFocused,true);
        assert.equal(capture.events[event.requestId-1].targetRoute,event.route);
      }
      assert.equal(capture.events.filter(event=>event.kind==="catalog-edit").length,privateFixture.length+1);
      assert.ok(capture.frameTimestampsMs[capture.active.firstFrameIndex]<=capture.active.fromMs);
      assert.ok(capture.frameTimestampsMs[capture.active.lastFrameIndex]>capture.active.toMs);
      assert.equal(await diagnostics.evaluate(() => window.fixtureCalls.some(([name]) => /frame|diagnostic/.test(name))),false);
      await verifyReportParts(diagnostics,raw,async page=>{
        await audit(page,"frame timing report parts at 300 CSS px");
        if(outputPath) await page.locator("#frame-timing-json-panel").screenshot({path:path.join(outputPath,"frame-report-parts-300.png")});
      });
      if(outputPath) await diagnostics.locator("#frame-diagnostics").screenshot({path:path.join(outputPath,"frame-diagnostics-1180.png")});
      await diagnostics.setViewportSize({width:600,height:480});
      await noOverflow(diagnostics,"frame diagnostics at 600");
      await audit(diagnostics,"local frame results at 600");
      if(outputPath) await diagnostics.locator("#frame-diagnostics").screenshot({path:path.join(outputPath,"frame-diagnostics-600.png")});
      await control("Hide frame timing JSON").click();
      assert.equal(await latest().count(),0);
      await control("Measure frame timing").click();
      await control("Start 8-second capture").click();
      await control("Cancel frame capture").click();
      await diagnostics.getByText(/Capture canceled/).waitFor();
      await control("Show frame timing JSON").click();
      const canceled=JSON.parse(await latest().inputValue());
      assert.equal(canceled.status,"cancelled");
      assert.notEqual(canceled.captureId,capture.captureId);
      assert.equal(await control("Read report in parts").count(),0,"A short report needs only the full editor.");

      await control("Measure frame timing").click();
      await control("Start 8-second capture").click();
      // This headless browser does not blur one page when another is opened.
      // Exercise the adapter with an explicit visibility lifecycle fixture.
      await diagnostics.evaluate(() => {
        Object.defineProperty(document,"hidden",{configurable:true,value:true});
        try {document.dispatchEvent(new Event("visibilitychange"));}
        finally {delete document.hidden;}
      });
      await diagnostics.getByText(/Capture stopped when the window became hidden/).waitFor();
      await control("Show frame timing JSON").click();
      assert.equal(JSON.parse(await latest().inputValue()).status,"hidden");
      assert.deepEqual(loadedModules,["/frame-diagnostics.mjs","/frame-timing.mjs"],"Repeated measurements must not reload diagnostic modules.");
    } finally { await diagnostics.close(); }

    const disconnected = await newPage({},null);
    await disconnected.goto(origin + "/#components");
    await disconnected.getByText("The runtime did not load the component library. Select Refresh connection to try again.",{exact:true}).waitFor();
    await disconnected.getByRole("alert").getByText("Desktop catalog unavailable",{exact:true}).waitFor();
    await disconnected.getByRole("button",{name:"Desktop connection unavailable"}).waitFor();
    assert.equal(await disconnected.locator(".component").count(),0);
    assert.equal(await disconnected.locator("#library-results-count").textContent(),"");
    const emptyCatalog=await newPage({}, {emptyCatalog:true});
    await emptyCatalog.goto(origin+"/#components");
    await emptyCatalog.getByText("No catalog received from the desktop runtime.",{exact:true}).waitFor();
    assert.equal(await emptyCatalog.locator("#library-results-count").textContent(),"");
    assert.equal(await emptyCatalog.getByText("Desktop catalog unavailable",{exact:true}).count(),0);
    assert.deepEqual(errors,[]);
    console.log("UI smoke passed: connected/disconnected/retry, 22 manifest entries, search and category composition, selected terminals, confirmation/focus/Escape, check cancellation, verification failure and structured report, scan summary, raw fallback, diagnostics/truncation, 128 KiB exact lazy streams, stable controls, benchmark output, walkthrough persistence, Windows and Flatpak semantics, one polite Component Library tally across Linux, Windows and consented WSL fixtures, 1920/1440/900/600/300 CSS px, reduced motion, no idle IPC.");
    // A separate exact-head diagnostic, after ordinary smoke assertions.
    // Its optional failures are recorded as such; never turn them into a
    // replacement for the unchanged workbench gate.
    if(process.env.RUSTY_QA_OFFSCREEN_ROWS==="1"){
      const out=process.env.RUSTY_QA_OFFSCREEN_OUTPUT;
      if(out){
        try{
          const {verifyOffscreenRows}=await import("./offscreen-rows.mjs");
          const report=await verifyOffscreenRows(newPage,origin,catalog.map(row=>row.id),out,audit);
          console.log("Optional browser offscreen parity: "+report.status);
        }catch(error){
          const {mkdir,writeFile}=await import("node:fs/promises");
          await mkdir(out,{recursive:true});
          await writeFile(path.join(out,"browser-offscreen-rows.json"),JSON.stringify({
            schema:1,status:"incomplete",sourceCommit:process.env.GITHUB_SHA,scope:"optional browser parity",
            reason:String(error?.message??error).slice(0,1500)
          },null,2)+"\n");
        }
      }
    }
  } finally { await browser.close(); }
};
try { await runAll(); }
finally { await new Promise(resolve => server.close(resolve)); }
