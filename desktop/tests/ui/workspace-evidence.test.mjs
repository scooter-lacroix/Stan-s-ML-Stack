import assert from "node:assert/strict";
import test from "node:test";
import {observedCheck} from "../../ui/workbench.mjs";

const row={label:"Example",installed:true}, parsed={kind:"verify",detected:1,missing:0,items:[row]};
const partial={...parsed,missing:1,items:[row,{label:"Second",installed:false}]};
const seen=(outcome,report,mode="core")=>observedCheck("Verification",outcome,mode,report).inventory;
test("workspace inventory requires exact compatible command, verdict and exit status",()=>{
  assert.equal(seen({ok:true,exitCode:0},parsed).total,1);
  assert.equal(seen({ok:false,exitCode:1},partial,"enhanced").detected,1);
  for (const [outcome,report,mode] of [
    [{ok:true,exitCode:1},partial],[{ok:true,exitCode:0},partial],[{ok:false,exitCode:1},parsed],
    [{ok:false,exitCode:3},partial],[{ok:true},parsed],[{ok:true,exitCode:0,outputTruncated:true},parsed],
    [{ok:true,exitCode:0,cancelled:true},parsed],[{ok:false,exitCode:1,error:{kind:"timeout"}},partial],
    [{ok:true,exitCode:0},parsed,"build"],[{ok:true,exitCode:0},{kind:"verify",items:[],detected:0,missing:0}],
    [{ok:true,exitCode:0},{kind:"scan"}],[{ok:false,exitCode:1},null],
  ]) assert.equal(seen(outcome,report,mode),null);
});
