// Opt-in executable QA. Run on a disposable ordinary Windows profile, never a
// workstation with an existing managed version. No upstream installer is run.
import assert from "node:assert/strict";
import {execFile,spawn} from "node:child_process";
import {createHash} from "node:crypto";
import {createReadStream} from "node:fs";
import {lstat,mkdir,mkdtemp,open,readFile,realpath,rm,statfs,writeFile} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {once} from "node:events";
import {fileURLToPath} from "node:url";
import {promisify} from "node:util";
import {reviewedCase,validateInstallDialog,verifiedReceipt,validateRemovalDialog,validateDirectmlVerifyDialog,classifyVerification,loadedHipEvidence} from "./windows-install-qualification-plan.mjs";
import {until,webviewUi} from "./windows-install-qualification-ui.mjs";

const [mode,name,...args] = process.argv.slice(2);
const lockName = new Map([["wandb-offline","wandb"],["directml-hardware","onnxruntime-directml"]]).get(name);
const wheelLock = lockName ? await readFile(new URL(
  "../../engine/src/windows_python/"+lockName+".lock",import.meta.url),"utf8") : null;
const {review,approval} = reviewedCase(name,wheelLock);
async function hashFile(filename) {
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(filename)) hash.update(chunk);
  return hash.digest("hex");
}
async function smallFile(filename,maximum=4096) {
  const item = await lstat(filename);
  assert.ok(item.isFile()&&!item.isSymbolicLink()&&item.size<=maximum,"Unsafe or oversized expected metadata file.");
  const file = await open(filename,"r");
  try {
    const buffer=Buffer.alloc(maximum+1);
    const {bytesRead}=await file.read(buffer,0,buffer.length,0);
    assert.ok(bytesRead<=maximum);
    return buffer.subarray(0,bytesRead).toString("utf8");
  } finally { await file.close(); }
}
const missing = async p => await lstat(p).then(()=>false,error=>{
  if (error.code==="ENOENT") return true;
  throw error;
});
const comparable = p => path.normalize(p).replace(/^\\\\\?\\(?=[A-Za-z]:\\)/,"").toLowerCase();
const same = (a,b) => typeof a==="string" && typeof b==="string"
  && path.isAbsolute(a) && path.isAbsolute(b) && comparable(a)===comparable(b);

async function hostFacts(pwsh,appPath) {
  const {stdout}=await promisify(execFile)(pwsh,["-NoLogo","-NoProfile","-NonInteractive","-File",
    fileURLToPath(new URL("./windows-install-qualification-host.ps1",import.meta.url)),"-ExpectedApp",appPath],
    {timeout:45_000,maxBuffer:32_768,windowsHide:true});
  const facts = JSON.parse(stdout);
  assert.match(facts.localAppData,/^[A-Za-z]:\\/);
  assert.ok(typeof facts.graphics.observed==="boolean" && Array.isArray(facts.graphics.amdDisplay));
  return facts;
}

async function evidenceForGeneration(component,recipe) {
  const pointer = JSON.parse(await smallFile(path.join(component,"current.json")));
  const generation = verifiedReceipt(pointer,recipe);
  const base = path.join(component,generation), payload = path.join(base,"payload");
  for (const directory of [component,base,payload]) {
    const info=await lstat(directory);
    assert.ok(info.isDirectory()&&!info.isSymbolicLink()&&same(directory,await realpath(directory)),
      "The selected generation does not resolve to its exact managed directory.");
  }
  const receiptPath=path.join(base,"installed.json");
  assert.deepEqual(JSON.parse(await smallFile(receiptPath)),pointer);
  const state={generation,version:recipe.version,receiptSha256:await hashFile(receiptPath)};
  if (recipe.id==="rocm") {
    state.fileSha256={};
    state.retainedMarks=[];
    for (const [relative,expected] of Object.entries(recipe.installed)) {
      const file=path.join(payload,relative), info=await lstat(file);
      assert.ok(info.isFile()&&!info.isSymbolicLink()&&same(file,await realpath(file)),"A known SDK file was redirected.");
      assert.equal(await hashFile(file),expected,"A known SDK file did not match its exact reviewed digest.");
      state.fileSha256[relative]=expected;
      if (/\.(?:exe|dll)$/i.test(relative)) {
        const mark=await smallFile(file+":Zone.Identifier");
        assert.match(mark,/^ZoneId=[34]\r?$/m);
        assert.ok(mark.split(/\r?\n/).includes("HostUrl="+recipe.archive),"The reviewed SDK provenance must survive extraction.");
        state.retainedMarks.push(relative);
      }
    }
    assert.match(await smallFile(path.join(payload,".info","version")),/\b10\.2\.0\b/);
  } else {
    const names=["venv/Lib/site-packages/"+recipe.metadata+"/METADATA","venv/pyvenv.cfg"];
    const metadata=await smallFile(path.join(payload,names[0]),256*1024);
    assert.ok(metadata.split(/\r?\n/).includes("Version: "+recipe.version),"The installed wheel version is not the reviewed version.");
    const cfg=await smallFile(path.join(payload,names[1]));
    assert.match(cfg,/^include-system-site-packages\s*=\s*false\r?$/im);
    state.privatePythonEnvironment=true;
  }
  return {base,payload,state,pointer};
}

async function makeLegacyFixture(scratch) {
  const root = path.join(scratch,"synthetic-legacy-sdk-"+process.pid);
  await mkdir(path.join(root,"bin"),{recursive:true});
  const files={
    "bin/amdhip64_7.dll":"Inert legacy SDK collision sentinel, not a DLL or vendor package.\n",
    "path-marker.txt":"Inert process-local PATH witness for qualification only.\n",
  };
  for (const [file,value] of Object.entries(files)) await writeFile(path.join(root,file),value,{flag:"wx"});
  return {root,baseline:await fixtureEvidence(root)};
}
async function fixtureEvidence(root) {
  const fixture={kind:"synthetic non-executable legacy SDK; no registry or persisted PATH writes",sha256:{}};
  for (const file of ["bin/amdhip64_7.dll","path-marker.txt"]) {
    fixture.sha256[file]=await hashFile(path.join(root,file));
  }
  return fixture;
}

const control=(verb,id)=>'[data-native-action="'+verb+'"]'+(id?'[data-native-id="'+id+'"]':"");
const dialogView=ui=>ui.read(()=>{
  const dialog=document.querySelector("dialog[open]");
  if (!dialog) return null;
  const fields=Object.fromEntries([...dialog.querySelectorAll("dt")].map(dt=>[dt.textContent.trim(),dt.nextElementSibling?.textContent.trim()]));
  return {fields,title:dialog.querySelector("#dialog-title")?.textContent.trim(),focus:document.activeElement?.textContent.trim(),
    statement:[...dialog.querySelectorAll("p")].map(p=>p.textContent.trim()).join(" ")};
});
const operationResult=ui=>ui.read(()=>{
  const section=document.querySelector('[aria-label="Last native operation"]');
  return section && {title:section.querySelector(".banner strong")?.textContent.trim(),text:section.textContent.trim(),
    location:section.querySelector("p.quiet code")?.textContent.trim()};
});
const recipeRow=(ui,id)=>ui.read(id=>{
  const row=[...document.querySelectorAll("#catalog-list [data-native-card]")].find(el=>el.dataset.nativeCard===id);
  return row && !row.hidden && {badge:row.querySelector(".library-row-status")?.textContent.trim()};
},id);
const inspectedRecipe=(ui,id)=>ui.read(id=>{
  const row=document.getElementById("library-row-"+id);
  const inspector=document.getElementById("library-inspector");
  if (!inspector || inspector.hidden || row?.getAttribute("aria-expanded")!=="true") return null;
  const facts=Object.fromEntries([...inspector.querySelectorAll("dt")].map(dt=>[dt.textContent.trim(),dt.nextElementSibling?.textContent.trim()]));
  return {location:facts["Observed location"] ?? null,generation:facts["Managed generation"] ?? null};
},id);
const reviewedControl=(verb,id)=>"#library-inspector "+control(verb,id);
const activeJob=ui=>ui.read(()=>Boolean(document.querySelector('[aria-label="Native operation"]')));
async function requireResult(ui,titles,label,timeout,interval) {
  return until(async()=>{
    const result=await operationResult(ui);
    return titles.includes(result?.title) ? result : null;
  },label,timeout,interval);
}
async function discover(ui,id) {
  await ui.click(control("discover"));
  return until(async()=>{
    const found=await recipeRow(ui,id);
    if (!["Detected","Not installed","Needs attention"].includes(found?.badge)) return null;
    const detail=await inspectedRecipe(ui,id);
    if (!detail || (found.badge==="Detected" && (!detail.location || !detail.generation))) return null;
    return {...found,...detail};
  },"native component discovery");
}
async function findRecipe(ui,id) {
  await until(()=>ui.read(()=>document.querySelector("#windows-execution-target")?.value==="native"),"Windows (this PC) default");
  await ui.click('[data-route="components"]');
  await until(()=>ui.read(()=>document.querySelector("#page-title")?.textContent.trim()==="Component library"),"installed component library");
  await ui.click("#catalog-search");
  await ui.type(id);
  await until(()=>ui.read(id=>document.querySelector("#catalog-search")?.value===id,id),"typing the exact recipe ID");
  assert.ok(await recipeRow(ui,id),"The approved native recipe was not shown.");
  await ui.click("#library-row-"+id);
  await until(()=>inspectedRecipe(ui,id),"the selected recipe in the installed native inspector");
}

async function run(appInput,expectedAppHash,outInput,pwshInput) {
  const report={case:name,review,approval,status:"running",stages:[],
    limits:["Actual packaged Windows UI and approved source artifact only.",
      "Synthetic legacy fixture is not a prior AMD installation and is never executed.",
      "ROCm memory readback is not inference. The separate DirectML case is a bounded ONNX fixture only.",
      "No game, RX6000 qualification, driver installation or settings change is asserted."]};
  assert.ok([appInput,outInput,pwshInput].every(p=>path.isAbsolute(p)),"Use exact absolute paths.");
  assert.match(expectedAppHash,/^[a-f0-9]{64}$/i,"Supply the hash of the trusted installed EXE.");
  const appPath=await realpath(appInput), pwsh=await realpath(pwshInput);
  assert.equal(path.basename(appPath).toLowerCase(),"rusty-stack-desktop.exe");
  assert.equal(path.basename(pwsh).toLowerCase(),"pwsh.exe");
  assert.equal(await hashFile(appPath),expectedAppHash.toLowerCase(),"Installed app SHA-256 mismatch.");
  const uninstall=await lstat(path.join(path.dirname(appPath),"uninstall.exe"));
  assert.ok(uninstall.isFile()&&!uninstall.isSymbolicLink(),"Expected side-by-side NSIS uninstaller in already installed directory.");
  const out=path.resolve(outInput);
  await mkdir(out); // Must be a new evidence folder, never overwrite a prior run.
  const save=()=>writeFile(path.join(out,"windows-install-qualification.json"),JSON.stringify(report,null,2)+"\n");
  const witness=async label=>{ report.stages.push({label,at:new Date().toISOString()}); await save(); };
  report.nsis={installedExeSha256:expectedAppHash.toLowerCase(),siblingUninstallerPresent:true};
  const scratch=await mkdtemp(path.join(os.tmpdir(),"rusty-install-qualification-"));
  let session, baseline, local, legacy, component, stage="preflight", actionPending=false;
  const redact=string=>{
    let safe=String(string??"");
    for (const [raw,label] of [[local,"<LocalAppData>"],[scratch,"<qa-scratch>"],[path.dirname(appPath),"<NSIS-install>"]]) {
      if (raw) safe=safe.replace(new RegExp(raw.replace(/[.*+?^${}()|[\]\\]/g,"\\$&"),"gi"),label);
    }
    return safe.slice(0,1400);
  };
  const facts=async label=>{
    const {localAppData,nsisRegistrationMatches,...current}=await hostFacts(pwsh,appPath);
    assert.equal(nsisRegistrationMatches,true,"The exact installed app must be registered under the current-user NSIS Rusty Stack receipt.");
    report.nsis.currentUserRegistrationMatches=nsisRegistrationMatches;
    if (local) assert.ok(same(local,localAppData),"The OS's actual known folder changed.");
    local=localAppData;
    report.host ??= {};
    report.host[label]=current;
    if (baseline) {
      assert.deepEqual(current.pathState,baseline.pathState,"User or machine PATH changed.");
      assert.deepEqual(current.security,baseline.security,"Observed Windows protection policy/state changed or became unavailable.");
      assert.deepEqual(current.graphics,baseline.graphics,"Observed AMD display device or driver state changed.");
    }
    if (legacy) {
      const observed=await fixtureEvidence(legacy.root);
      assert.deepEqual(observed,legacy.baseline,"The unrelated synthetic legacy SDK was modified.");
      report.legacy ??= {order:review.order,processLocalOnly:true,observations:{}};
      report.legacy.observations[label]=observed;
    }
    return current;
  };
  async function launch() {
    const profile=await mkdtemp(path.join(scratch,"webview-"));
    const env={...process.env,WEBVIEW2_USER_DATA_FOLDER:profile,
      WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS:"--remote-debugging-port=0 --remote-debugging-address=127.0.0.1"};
    if (legacy) {
      const names=Object.keys(env);
      const priorPath=env[names.find(name=>name.toUpperCase()==="PATH")]??"";
      for (const key of names) if (["PATH","HIP_PATH","ROCM_PATH"].includes(key.toUpperCase())) delete env[key];
      env.Path=path.join(legacy.root,"bin")+";"+priorPath;
      env.HIP_PATH=legacy.root;
      env.ROCM_PATH=legacy.root;
    }
    const app=spawn(appPath,[],{cwd:path.dirname(appPath),env,stdio:"ignore",windowsHide:false});
    app.on("error",error=>{ report.launchError=redact(error.message); });
    session={app};
    session.ui=await webviewUi(app,profile,pwsh);
    await findRecipe(session.ui,review.recipe.id);
    report.uiWitness ??= [];
    report.uiWitness.push({...session.ui.witness,legacyProcessEnvironment:Boolean(legacy)});
    return session.ui;
  }
  async function closeSession() {
    if (!session) return;
    const {app,ui}=session;
    if (actionPending) {
      try {
        assert.ok(ui,"Cannot confirm the app's pending action over the owned UI transport.");
        if (await activeJob(ui)) {
          await ui.click(control("cancel"));
          await until(async()=>!await activeJob(ui),"native cancellation before cleanup",90_000,500);
        }
        actionPending=false;
      } catch (error) {
        report.cleanup={status:"not-confirmed",detail:redact(error.message),managedFilesUntouchedByHarness:true};
        ui?.close();
        app.unref(); // Do not forcibly interrupt an unconfirmed native operation.
        session=null;
        return;
      }
    }
    ui?.close();
    if (app.pid && app.exitCode===null && app.signalCode===null) {
      const closed=once(app,"exit").catch(()=>{});
      assert.ok(app.kill(),"Could not stop the owned, idle app.");
      await Promise.race([closed,new Promise((_resolve,reject)=>{
        const timeout=setTimeout(()=>reject(new Error("Owned app did not exit.")),15_000);
        timeout.unref();
      })]);
    }
    session=null;
  }

  try {
    baseline=await facts("baseline");
    component=path.join(local,"Rusty Stack","components",review.recipe.id,review.recipe.version);
    assert.ok(await missing(component),"This exact managed version already has files. Use a clean disposable profile; no existing store was touched.");
    if (review.recipe.expandedBytes) {
      const info=await statfs(local,{bigint:true});
      const free=info.bavail*info.bsize;
      const minimum=BigInt(review.recipe.bytes+review.recipe.expandedBytes);
      report.disk={availableBytes:String(free),requiredBytes:String(minimum)};
      if (free<minimum) {
        report.status="blocked-insufficient-disk";
        throw new Error("Insufficient storage for the exact reviewed SDK; no app operation was requested.");
      }
    }
    if (review.device.startsWith("require-") && (!baseline.graphics.observed || baseline.graphics.amdDisplay.length===0)) {
      report.status="blocked-no-observed-amd-display-device";
      throw new Error("The hardware qualification requires an independently observed AMD display device.");
    }
    if (review.order==="legacy-first") legacy=await makeLegacyFixture(scratch);
    await witness("environment observed before any managed operation");
    stage="initial UI and consent";
    let ui=await launch();
    assert.equal((await discover(ui,review.recipe.id)).badge,"Not installed");
    await ui.click(reviewedControl("install",review.recipe.id));
    const consent=await until(()=>dialogView(ui),"native install consent");
    validateInstallDialog(consent,review.recipe);
    report.installConsent=consent;
    await witness("pinned source, displayed size, scope and default Cancel verified before confirmation");
    stage="approved managed install";
    actionPending=true;
    await ui.click("dialog[open] "+control("apply"));
    const install=await requireResult(ui,["Installer reported success","Install did not finish"],"actual managed install result",60*60_000,600);
    actionPending=false;
    report.installResult={title:install.title,text:redact(install.text)};
    if (install.title!=="Installer reported success") {
      assert.ok(await missing(path.join(component,"current.json")),"Blocked install unexpectedly selected a generation.");
      report.status="blocked-managed-install";
      await facts("afterBlockedInstall");
      throw new Error("The installed app reported that the managed install did not finish; see its actual result.");
    }
    const selected=await evidenceForGeneration(component,review.recipe);
    assert.ok(same(install.location,selected.payload),"Reported location differs from the exact published generation.");
    report.installation=selected.state;
    await facts("afterInstall");
    await witness("independent installed receipt, known files and policy evidence passed");

    if (review.order==="managed-first") {
      await closeSession();
      assert.equal(report.cleanup?.status,undefined,"Cannot perform the second order on an app whose shutdown was not confirmed.");
      legacy=await makeLegacyFixture(scratch);
      ui=await launch();
    }
    stage="native verification";
    const found=await discover(ui,review.recipe.id);
    assert.equal(found.badge,"Detected");
    assert.ok(same(found.location,selected.payload));
    assert.equal(found.generation,selected.state.generation);
    actionPending=true;
    await ui.click(reviewedControl("verify",review.recipe.id));
    if (review.recipe.id==="onnxruntime-directml") {
      const consent=await until(()=>dialogView(ui),"first-AMD DirectML verification consent");
      validateDirectmlVerifyDialog(consent);
      await ui.click("dialog[open] "+control("apply"));
    }
    const verification=await requireResult(ui,["Verification passed","Verification did not pass"],"the real native verification result",120_000,350);
    actionPending=false;
    report.verification={title:verification.title,text:redact(verification.text),
      classification:classifyVerification(verification,review.recipe,baseline),modelInference:"not tested"};
    if (report.verification.classification==="allocation-readback") {
      const hip=loadedHipEvidence(verification);
      const expected=path.join(selected.payload,"bin","amdhip64_7.dll");
      if (hip && same(hip.loadedPath,expected) && same(expected,await realpath(expected))
          && await hashFile(expected)===review.recipe.installed["bin/amdhip64_7.dll"]) {
        report.verification.hipRuntime={loadedModule:"bin/amdhip64_7.dll",runtimeVersionCode:hip.runtimeVersionCode,
          sdkVersion:review.recipe.version,exactPathMatchesSelectedGeneration:true,
          sha256:review.recipe.installed["bin/amdhip64_7.dll"]};
      } else {
        report.verification.classification="allocation-reported-but-module-unverified";
      }
    }
    if (report.verification.classification==="directml-fixture-inference-verified") {
      report.verification.modelInference="ONNX fixture verified on AMD DirectML, separate from HIP/ROCm";
    }
    await facts("afterVerify");

    stage="generation-bound removal";
    assert.ok(same((await inspectedRecipe(ui,review.recipe.id)).location,selected.payload));
    const localWitness="rusty-install-qualification-personal-addition.txt";
    const witnessBody="Synthetic personal addition owned by this single qualification run.\n";
    await writeFile(path.join(selected.payload,localWitness),witnessBody,{flag:"wx"});
    const additionSha=await hashFile(path.join(selected.payload,localWitness));
    await ui.click(reviewedControl("remove",review.recipe.id));
    const removalConsent=await until(()=>dialogView(ui),"generation-bound removal consent");
    validateRemovalDialog(removalConsent,review.recipe,selected.state.generation,p=>same(p,selected.payload));
    report.removalConsent={title:removalConsent.title,managedGeneration:removalConsent.fields["Managed generation"]};
    actionPending=true;
    await ui.click("dialog[open] "+control("apply"));
    const removed=await requireResult(ui,["Managed installation deactivated","Deactivation did not finish"],"managed generation deactivation",90_000);
    actionPending=false;
    report.removalResult={title:removed.title,text:redact(removed.text)};
    assert.equal(removed.title,"Managed installation deactivated");
    const recoveryName=selected.state.generation.replace(/^generation-/,"removed-");
    const recovered=path.join(component,recoveryName);
    assert.ok(same(removed.location,recovered)&&same(recovered,await realpath(recovered)),
      "Recovery must report the matching generation's exact managed recovery directory.");
    assert.ok(await missing(path.join(component,"current.json")),"Managed pointer remains active after removal.");
    assert.ok(await missing(selected.base),"The app reported a recovery move without retiring the original directory.");
    const tomb=JSON.parse(await smallFile(path.join(component,recoveryName+".json")));
    assert.deepEqual(tomb,selected.pointer,"The recovery pointer no longer identifies the selected generation.");
    assert.equal(await hashFile(path.join(recovered,"installed.json")),selected.state.receiptSha256,"Recovery receipt was not retained intact.");
    const recoveredPayload=path.join(recovered,"payload");
    assert.equal(await hashFile(path.join(recoveredPayload,localWitness)),additionSha,"Recovery lost a synthetic personal addition.");
    if (review.recipe.installed) {
      for (const [relative,expected] of Object.entries(review.recipe.installed)) {
        const file=path.join(recoveredPayload,relative);
        assert.equal(await hashFile(file),expected,"Recovery lost a known pinned file.");
        if (selected.state.retainedMarks.includes(relative)) {
          assert.match(await smallFile(file+":Zone.Identifier"),/^ZoneId=[34]\r?$/m,"Recovery lost Internet origin marking.");
        }
      }
    }
    report.recovery={directory:recoveryName,generation:selected.state.generation,personalAdditionSha256:additionSha};
    assert.equal((await discover(ui,review.recipe.id)).badge,"Not installed");
    await facts("afterRemoval");
    report.recoveryRetained=true;
    const result=report.verification.classification;
    if (review.device==="require-amd-witness") {
      report.status=result==="allocation-readback" ? "qualified" : "hardware-verification-blocked";
    } else if (review.device==="require-directml-witness") {
      report.status=result==="directml-fixture-inference-verified" ? "qualified" : "hardware-verification-blocked";
    } else if (["offline-run-verified","allocation-readback","no-visible-amd-device-in-probe"].includes(result)) {
      report.status="qualified";
    } else {
      report.status="verification-blocked-after-install-and-recovery";
    }
  } catch (error) {
    if (report.status==="running") report.status="failed-or-unverified";
    report.failure={stage,reason:redact(error.message)};
  } finally {
    await closeSession().catch(error=>{
      report.cleanup={status:"not-confirmed",detail:redact(error.message)};
    });
    if (baseline && !report.host.afterRemoval && !report.host.afterBlockedInstall) {
      await facts("final").catch(error=>{ report.finalSnapshotError=redact(error.message); });
    }
    if (report.cleanup?.status!=="not-confirmed") {
      try { await rm(scratch,{recursive:true,force:true,maxRetries:5,retryDelay:300}); report.cleanup={status:"owned-scratch-removed"}; }
      catch (error) { report.cleanup={status:"not-confirmed",detail:redact(error.message)}; }
    }
    await save();
  }
  const pass=report.status==="qualified" && report.cleanup.status==="owned-scratch-removed";
  console.log("Windows install qualification: "+report.status+" (see windows-install-qualification.json).");
  if (!pass) process.exitCode=2;
}

if (mode==="review") {
  assert.equal(args.length,0);
  console.log(JSON.stringify({review,approval},null,2));
} else {
  assert.equal(mode,"run","First read the exact plan with: review <case>");
  assert.equal(args.length,5,"Use: run <case> <installed desktop EXE> <expected EXE SHA-256> <fresh evidence directory> <pwsh.exe> <approval>");
  assert.equal(args[4],approval,"Read 'review' output and deliberately provide its approval digest.");
  assert.equal(process.platform,"win32","Execution requires an interactive ordinary Windows runner.");
  await run(...args.slice(0,4));
}
