import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {readFile} from "node:fs/promises";
import {test} from "node:test";
import {fileURLToPath} from "node:url";
import {
  reviewedCase,consentQuantity,validateInstallDialog,verifiedReceipt,
  validateRemovalDialog,validateDirectmlVerifyDialog,classifyVerification,loadedHipEvidence,
} from "./windows-install-qualification-plan.mjs";

const legacy = reviewedCase("rocm-legacy-first");
const rocm = legacy.review.recipe;
const run = (...args)=>spawnSync(process.execPath,[fileURLToPath(new URL("./windows-install-qualification.mjs",import.meta.url)),...args],
  {timeout:4000,encoding:"utf8"});

test("reviews bind exact ROCm bytes/source/identity and cases cannot reuse consent",()=>{
  assert.match(legacy.approval,/^[0-9a-f]{64}$/);
  assert.equal(rocm.version,"10.2.0");
  assert.equal(rocm.bytes,5_617_984_006);
  assert.equal(rocm.expandedBytes,16_333_916_110);
  assert.match(rocm.archive,/^https:\/\/stable\.repo\.amd\.com\//);
  assert.equal(rocm.sha256.length,64);
  assert.notEqual(legacy.approval,reviewedCase("rocm-managed-first").approval);
  assert.notEqual(legacy.approval,reviewedCase("rocm-hardware").approval);
  assert.throws(()=>reviewedCase("__proto__"));
  const reviewed=run("review","rocm-legacy-first");
  assert.equal(reviewed.status,0);
  assert.deepEqual(JSON.parse(reviewed.stdout),legacy);
  const denied=run("run","rocm-legacy-first","not-an-app","not-a-hash","not-an-output","not-a-helper",
    reviewedCase("rocm-managed-first").approval);
  assert.notEqual(denied.status,0);
  assert.match(denied.stderr,/deliberately provide its approval digest/);
});

test("small W&B case is source-backed and checked against its complete wheel lock",async()=>{
  const source=await readFile(new URL("../../engine/src/windows_python/wandb.lock",import.meta.url),"utf8");
  const {review,approval}=reviewedCase("wandb-offline",source);
  assert.equal(review.recipe.bytes,29_409_891);
  assert.ok(review.dependencyPins.length>=2);
  assert.equal(review.dependencyPins.reduce((total,{bytes})=>total+bytes,0),review.recipe.bytes);
  assert.notEqual(approval,reviewedCase("wandb-offline",source.split("\n").filter(Boolean).reverse().join("\n")).approval);
  assert.throws(()=>reviewedCase("wandb-offline",source.replace("https://files.pythonhosted.org","http://files.pythonhosted.org")));
});

test("native UI approval requires source, binary/decimal sizes, scope, and default Cancel",()=>{
  const dialog={title:"Review native install",focus:"Cancel",
    fields:{Component:rocm.name+" "+rocm.version,"Publisher source":rocm.source,
      "Download size":consentQuantity(rocm.bytes),"Per-user install scope":
      "Downloads approximately 5.62 GB; unpacked SDK 16.33 GB. Installs under your user’s Local AppData. No machine PATH, security settings, existing SDK or driver is changed."},
    statement:"This request does not amend the system PATH or security policy."};
  assert.equal(dialog.fields["Download size"],"5.23 GiB");
  validateInstallDialog(dialog,rocm);
  assert.throws(()=>validateInstallDialog({...dialog,focus:"Confirm install"},rocm));
  assert.throws(()=>validateInstallDialog({...dialog,fields:{...dialog.fields,"Download size":"5.62 GiB"}},rocm));
  assert.throws(()=>validateInstallDialog({...dialog,fields:{...dialog.fields,"Publisher source":"https://example.test"}},rocm));
});

test("receipts and removal are exact-generation bound and cannot point outside the reviewed location",()=>{
  const generation="generation-0XusDRa5vNG21EI9";
  const pointer={schema:1,id:"rocm",version:"10.2.0",generation};
  assert.equal(verifiedReceipt(pointer,rocm),generation);
  assert.throws(()=>verifiedReceipt({...pointer,generation:"../other"},rocm));
  assert.throws(()=>verifiedReceipt({...pointer,unapproved:"path"},rocm));
  const fields={Component:rocm.name,"Managed generation":generation,"Current location":"exact selected dir"};
  const valid={title:"Review native removal",focus:"Cancel",fields,
    statement:"The files are moved to a retained folder, not deleted. This app cannot restore that installation. Files outside this managed generation are not moved; machine and user PATH remain unchanged; this does not free disk space."};
  validateRemovalDialog(valid,rocm,generation,p=>p==="exact selected dir");
  for (const [required,replaced] of [["cannot restore","can restore"],["are not moved","may be moved"]]) {
    assert.throws(()=>validateRemovalDialog({...valid,statement:valid.statement.replace(required,replaced)},rocm,generation,()=>true));
  }
  assert.throws(()=>validateRemovalDialog(valid,rocm,generation,p=>p==="other"));
  assert.throws(()=>validateRemovalDialog({...valid,fields:{...fields,"Managed generation":"generation-AAusDRa5vNG21EI9"}},rocm,generation,()=>true));
});

test("device absence, masking, policy failure and actual allocation are separate",()=>{
  const noAmd={graphics:{observed:true,amdDisplay:[]}};
  const knownAmd={graphics:{observed:true,amdDisplay:[{version:"31.0"}]}};
  const result=(title,text)=>({title,text});
  const failed=text=>result("Verification did not pass",text);
  assert.equal(classifyVerification(failed("AMD HIP initialization returned 100."),rocm,noAmd),"no-visible-amd-device-in-probe");
  assert.equal(classifyVerification(failed("AMD HIP initialization returned 100."),rocm,knownAmd),"device-unavailable-or-masked");
  assert.equal(classifyVerification(failed("AMD HIP initialization returned 101."),rocm,noAmd),"verification-blocked");
  assert.equal(classifyVerification(failed("The native SDK files match, but organization policy refused the DLL."),rocm,noAmd),"verification-blocked");
  const real="HIP allocation, fill, readback and comparison passed on 1 HIP-reported visible ordinal(s)";
  assert.equal(classifyVerification(result("Verification passed",real),rocm,knownAmd),"allocation-readback");
  assert.equal(classifyVerification(failed(real),rocm,knownAmd),"verification-blocked");
});

test("hardware receipts require compatible visible results, positive version and an attributable loaded path",()=>{
  const loadedPath="C:\\Users\\Test\\Rusty Stack\\bin\\amdhip64_7.dll";
  const text="Loaded HIP module: "+loadedPath+". HIP runtime version code: 70212345.";
  const result={title:"Verification passed",text};
  assert.deepEqual(loadedHipEvidence(result),{loadedPath,runtimeVersionCode:70212345});
  assert.equal(loadedHipEvidence({...result,text:text.replace("70212345","0")}),null);
  assert.equal(loadedHipEvidence({...result,text:text.replace("70212345","999999999999999999999")}),null);
  assert.equal(loadedHipEvidence({...result,title:"Verification did not pass"}),null);
});

test("a separate AMD DirectML fixture cannot stand in for ROCm or CPU inference",async()=>{
  const lock=await readFile(new URL("../../engine/src/windows_python/onnxruntime-directml.lock",import.meta.url),"utf8");
  const direct=reviewedCase("directml-hardware",lock).review.recipe;
  assert.equal(direct.verification,"first-AMD-hardware-in-DXGI-order-without-fallback");
  const promised="Runs a small ONNX test on the first AMD hardware adapter Windows lists, without CPU fallback.";
  const dialog={title:"Review DirectML verification",focus:"Cancel",statement:promised+" Your GPU settings and environment stay unchanged."};
  validateDirectmlVerifyDialog(dialog);
  assert.throws(()=>validateDirectmlVerifyDialog({...dialog,focus:"Run DirectML check"}));
  assert.throws(()=>validateDirectmlVerifyDialog({...dialog,statement:dialog.statement.replace("first","fastest")}));
  assert.throws(()=>validateDirectmlVerifyDialog({...dialog,statement:promised}));
  const install={title:"Review native install",focus:"Cancel",
    fields:{Component:direct.name+" "+direct.version,"Publisher source":direct.source,
      "Download size":consentQuantity(direct.bytes),"Per-user install scope":
      "Requires official x64 CPython 3.13, a working AMD display driver and at least one AMD hardware adapter."},
    statement:"This request does not amend the system PATH or security policy. Before registering a new installation, Rusty Stack runs this local check: "+promised};
  validateInstallDialog(install,direct);
  assert.throws(()=>validateInstallDialog({...install,statement:install.statement.replace(promised,"A GPU is checked.")},direct));
  const exact="ONNX Runtime executed and profiled the expected DirectML kernel on an AMD hardware adapter without CPU fallback.";
  assert.equal(classifyVerification({title:"Verification passed",text:exact},direct,{}),"directml-fixture-inference-verified");
  assert.equal(classifyVerification({title:"Verification passed",text:exact.replace("without","with")},direct,{}),"verification-blocked");
  assert.equal(classifyVerification({title:"Verification passed",text:exact},rocm,{graphics:{}}),"verification-blocked");
});
