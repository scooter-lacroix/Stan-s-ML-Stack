import assert from "node:assert/strict";
import {test} from "node:test";
import {matchesVisible,VisibleProbeError} from "./sysprof-owned-visual.mjs";

test("bounded observed UI distinguishes each submission and actor state",()=>{
  assert.equal(matchesVisible("overview","Your ML\nworkstation."),true);
  assert.equal(matchesVisible("overview","Linux ML workstation"),false);
  assert.equal(matchesVisible("components","COMPONENT LIBRARY\nExplore components.\nBrowse the bundled manifest."),true);
  assert.equal(matchesVisible("components","Explore another app"),false);
  assert.equal(matchesVisible("rail","88 Overview\n<S Components"),true);
  assert.equal(matchesVisible("rail","88 Overview\nChecks"),false);
  assert.equal(matchesVisible("runtime","© CLI detected"),true);
  assert.equal(matchesVisible("runtime","CLI not detected"),false);
  assert.equal(matchesVisible("searchEmpty","Q For example, PyTorch"),true);
  assert.equal(matchesVisible("searchEmpty","Q rocm"),false);
  assert.equal(matchesVisible("searchFiltered","Q rocm"),true);
  assert.equal(matchesVisible("searchFiltered","Q roc"),false);
  assert.equal(matchesVisible("cardsAll","ROCm ROCm SMI PyTorch Triton"),true);
  assert.equal(matchesVisible("cardsFiltered","ROCm ROCm SMI PyTorch Triton"),false);
  assert.equal(matchesVisible("cardsFiltered","ROCm ROCm SMI"),true);
  assert.equal(matchesVisible("cardsFiltered",""),false);
});


test("only fixed marker names survive a blocked appearance receipt",()=>{
  const error=new VisibleProbeError("expected-owned-window-appearance",["overview","a fixture private string"]);
  assert.equal(error.reason,"expected-owned-window-appearance");
  assert.deepEqual(error.missing,["overview"]);
});
