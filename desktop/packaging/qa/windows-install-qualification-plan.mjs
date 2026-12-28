import assert from "node:assert/strict";
import {createHash} from "node:crypto";

const rocm = Object.freeze({
  id:"rocm",name:"AMD ROCm SDK",version:"10.2.0",bytes:5_617_984_006,expandedBytes:16_333_916_110,
  source:"https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html",
  archive:"https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-multiarch-10.2.0.tar.gz",
  sha256:"cac6dc4b98cd22308b3a98fb2a19015e895693b90f7a7c51cf943a228130518a",
  installed:Object.freeze({
    ".info/version":"8b5969cf20acfa2ba9f3ebf72ec0f6bc2478cd3b08d7bee4ee37259c83479107",
    "bin/hipInfo.exe":"3e65d379e0a4f8e61feb4bf33a06c42be5f679640c962315cfda819a94503ccd",
    "bin/rocm_kpack.dll":"453b5d4344996b3629eb431d7f89276344dd34a5b94224de61be60d256227e9a",
    "bin/amdhip64_7.dll":"5d88a505027b6a5b1c1ea4d4a76b7a9fa4c866a238679d20bee923f78ed38232",
  }),
});
const wandb = Object.freeze({
  id:"wandb",name:"Weights & Biases",version:"0.30.0",bytes:29_409_891,
  source:"https://pypi.org/project/wandb/0.30.0/",
  wheelLock:"desktop/engine/src/windows_python/wandb.lock",
  metadata:"wandb-0.30.0.dist-info",
});
const directml=Object.freeze({
  id:"onnxruntime-directml",name:"ONNX Runtime (DirectML)",version:"1.24.4",bytes:45_144_382,
  source:"https://pypi.org/project/onnxruntime-directml/1.24.4/",
  wheelLock:"desktop/engine/src/windows_python/onnxruntime-directml.lock",
  metadata:"onnxruntime_directml-1.24.4.dist-info",
  verification:"first-AMD-hardware-in-DXGI-order-without-fallback",
});
const plans = Object.freeze({
  "rocm-legacy-first":Object.freeze({recipe:rocm,order:"legacy-first",device:"observe"}),
  "rocm-managed-first":Object.freeze({recipe:rocm,order:"managed-first",device:"observe"}),
  "rocm-hardware":Object.freeze({recipe:rocm,order:"legacy-first",device:"require-amd-witness"}),
  "wandb-offline":Object.freeze({recipe:wandb,order:null,device:"not-requested"}),
  "directml-hardware":Object.freeze({recipe:directml,order:null,device:"require-directml-witness"}),
});
const release = "Windows install qualification v1";

export function reviewedCase(name, wheelLock = null) {
  assert.ok(Object.hasOwn(plans,name), "Choose one of: " + Object.keys(plans).join(", "));
  const chosen = plans[name];
  let dependencyPins;
  if (chosen.recipe.wheelLock) {
    assert.equal(typeof wheelLock,"string","Read the pinned Python wheel lock before approval.");
    dependencyPins = wheelLock.trim().split(/\r?\n/).map(line => {
      const [packageName,version,filename,size,sha256,source,...tail] = line.split("\t");
      assert.ok(packageName && version && filename && /^\d+$/.test(size)
        && /^[a-f0-9]{64}$/.test(sha256)
        && source?.startsWith("https://files.pythonhosted.org/packages/") && tail.length===0,
      "The reviewed Python lock must have literal PyPI dependency pins.");
      return {packageName,version,filename,bytes:Number(size),sha256,source};
    });
    assert.equal(dependencyPins.reduce((sum,pin)=>sum+pin.bytes,0),chosen.recipe.bytes,
      "The reviewed dependency bytes do not agree with the recipe.");
  }
  const review = {release,name,...chosen,...dependencyPins&&{dependencyPins}};
  return {review,approval:createHash("sha256").update(JSON.stringify(review)).digest("hex")};
}

export function consentQuantity(bytes) {
  const [unit,magnitude] = bytes >= 1024**3 ? ["GiB",1024**3] : ["MiB",1024**2];
  return (bytes/magnitude).toFixed(unit==="GiB"?2:1) + " " + unit;
}

export function validateInstallDialog(dialog, recipe) {
  assert.equal(dialog.title,"Review native install");
  assert.equal(dialog.focus,"Cancel","Consent must default to Cancel.");
  assert.equal(dialog.fields.Component,recipe.name+" "+recipe.version);
  assert.equal(dialog.fields["Publisher source"],recipe.source);
  assert.equal(dialog.fields["Download size"],consentQuantity(recipe.bytes));
  const scope = dialog.fields["Per-user install scope"] ?? "";
  assert.ok(recipe.id==="rocm" ? /5\.62 GB/.test(scope) && /16\.33 GB/.test(scope)
    && /Local AppData/.test(scope) && /No machine PATH, security settings, existing SDK or driver/.test(scope)
    : /official x64 CPython 3\.13/.test(scope) && (recipe.id==="wandb"
      ? /no GPU, administrator rights or account required/.test(scope)
      : /at least one AMD hardware adapter/.test(scope)));
  assert.match(dialog.statement,/does not amend the system PATH or security policy/);
  if (recipe.id==="onnxruntime-directml") {
    assert.match(dialog.statement,/Before registering a new installation/);
    assertDirectmlPolicy(dialog.statement);
  }
}

function assertDirectmlPolicy(statement) {
  assert.match(statement,/small ONNX test on the first AMD hardware adapter Windows lists, without CPU fallback/);
}

export function validateDirectmlVerifyDialog(dialog) {
  assert.equal(dialog.title,"Review DirectML verification");
  assert.equal(dialog.focus,"Cancel","DirectML verification must default to Cancel.");
  assertDirectmlPolicy(dialog.statement);
  assert.match(dialog.statement,/GPU settings and environment stay unchanged/);
}

export function verifiedReceipt(data, recipe) {
  assert.equal(data?.schema,1);
  assert.equal(data?.id,recipe.id);
  assert.equal(data?.version,recipe.version);
  assert.match(data?.generation,/^generation-[0-9A-Za-z]{16}$/);
  assert.deepEqual(Object.keys(data).sort(),["generation","id","schema","version"]);
  return data.generation;
}

export function validateRemovalDialog(dialog,recipe,generation,sameLocation) {
  assert.equal(dialog.title,"Review native removal");
  assert.equal(dialog.focus,"Cancel","Removal must default to Cancel.");
  assert.equal(dialog.fields.Component,recipe.name);
  assert.equal(dialog.fields["Managed generation"],generation);
  assert.ok(sameLocation(dialog.fields["Current location"]), "The UI must confirm the exact selected generation path.");
  assert.match(dialog.statement,/moved to a retained folder, not deleted/);
  assert.match(dialog.statement,/This app cannot restore that installation/);
  assert.match(dialog.statement,/Files outside this managed generation are not moved/);
  assert.match(dialog.statement,/machine and user PATH/);
  assert.match(dialog.statement,/does not free disk space/);
}

export function classifyVerification(result, recipe, host) {
  if (recipe.id==="wandb") {
    return result.title==="Verification passed" && result.text.includes("W&B saved a local offline run without an account or upload.")
      ? "offline-run-verified" : "verification-blocked";
  }
  if (recipe.id==="onnxruntime-directml") {
    return result.title==="Verification passed" && /ONNX Runtime executed and profiled the expected DirectML kernel on an AMD hardware adapter without CPU fallback\./.test(result.text)
      ? "directml-fixture-inference-verified" : "verification-blocked";
  }
  if (result.title==="Verification passed" && /HIP allocation, fill, readback and comparison passed on [1-9]\d* HIP-reported visible ordinal\(s\)/.test(result.text)) {
    return "allocation-readback";
  }
  if (result.title==="Verification did not pass" && host.graphics.observed && host.graphics.amdDisplay.length===0
    && /no visible device|(?:initialization|device enumeration) returned 100\b/i.test(result.text)) {
    return "no-visible-amd-device-in-probe";
  }
  if (result.title==="Verification did not pass" && /no visible device|(?:initialization|device enumeration) returned 100\b/i.test(result.text)) {
    return "device-unavailable-or-masked";
  }
  return "verification-blocked";
}

export function loadedHipEvidence(result) {
  const match=/Loaded HIP module: ([^\r\n]+?)\. HIP runtime version code: ([1-9]\d*)\./.exec(result.text);
  if (!match || result.title!=="Verification passed") return null;
  const runtimeVersionCode=Number(match[2]);
  return Number.isSafeInteger(runtimeVersionCode) ? {loadedPath:match[1],runtimeVersionCode} : null;
}
