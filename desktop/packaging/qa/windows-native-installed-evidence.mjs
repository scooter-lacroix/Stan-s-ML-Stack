import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";

export const requiredNativeRecipes=JSON.parse(await readFile(new URL("./windows-native-expected.json",import.meta.url),"utf8"));
assert.deepEqual(new Set(requiredNativeRecipes.map(item=>item.category)),new Set(["Foundation","Core","Gaming"]));
assert.equal(new Set(requiredNativeRecipes.map(item=>item.id)).size,requiredNativeRecipes.length);

export function validateNativeDefault(observed) {
  assert.equal(observed.route,"NativeDefault");
  assert.equal(observed.target,"Windows (this PC)");
  assert.equal(observed.status,"Ready to check this PC");
  assert.ok(["SelectionPattern","ValuePattern"].includes(observed.selectionMethod),"Native default must be witnessed by an owned target selector.");
  assert.equal(observed.readOnly,true);
  assert.deepEqual(observed.nativeKeys,[],"Native default must be observed before interaction.");
}

export function validateNativeReadOnly(observed) {
  assert.equal(observed.route,"NativeReadOnly");
  assert.equal(observed.target,"Windows (this PC)");
  assert.ok(["SelectionPattern","ValuePattern"].includes(observed.selectionMethod));
  assert.equal(observed.discovery,"Native discovery complete");
  assert.equal(observed.typedFilter,"rocm");
  assert.equal(observed.clearedFilter,true);
  assert.equal(observed.legacyManifestPresent,false);
  assert.equal(observed.installExecuted,false);
  assert.equal(observed.optionalWslExercised,false);
  assert.deepEqual(observed.reviews,requiredNativeRecipes.map(recipe=>({
    id:recipe.id,name:recipe.name,category:recipe.category,source:recipe.source,
    status:"Not installed",review:"opened",cancel:"Escape",confirmed:false
  })), "The actual Foundation, Core and Gaming consent views must show the exact source and be canceled.");
}

export function validateNativeStoreSnapshots(snapshots) {
  for (const label of ["beforeLaunch","beforeActions","afterActions"]) {
    const state=snapshots?.[label];
    assert.ok(typeof state?.rootPresent==="boolean" && state.componentsPresent===false,
      "Ordinary native Windows QA requires an untouched absent managed component store ("+label+").");
    for (const path of [state.userPath,state.machinePath]) {
      assert.ok(path?.present===false || (path?.present===true && ["String","ExpandString"].includes(path.kind) &&
        /^[0-9a-f]{64}$/.test(path.sha256)),"Expected only a read-only fingerprint of the exact PATH value.");
    }
  }
  assert.deepEqual(snapshots.beforeActions,snapshots.beforeLaunch,"Native startup/measurement changed the production store or PATH.");
  assert.deepEqual(snapshots.afterActions,snapshots.beforeActions,"Discovery or canceled native review changed the observed store or PATH.");
}
