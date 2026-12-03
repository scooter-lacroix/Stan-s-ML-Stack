import assert from "node:assert/strict";
import test from "node:test";
import {layoutSummary,sameLayout} from "./native-render-isolation.mjs";

test("a missing or ineffective paint condition and a different viewport do not qualify",()=>{
  const before={layout:[1600,960,1100,500,[16,32,44,88]],opacity:["1","1"]};
  const muted={...before,opacity:["0","0"]};
  assert.ok(sameLayout(before,before,false));
  assert.ok(sameLayout(before,muted,true));
  assert.equal(sameLayout(before,before,true),false);
  assert.equal(sameLayout(before,null,true),false);
  assert.equal(sameLayout(before,{},true),false);
  assert.equal(sameLayout(before,{...muted,layout:[1600,959,1100,499,[16,32,44,88]]},true),false);
  assert.equal(sameLayout(before,{...muted,opacity:["0","1"]},true),false);
});
test("summarizes observed fence work without hiding invalid readings or calling zeros free",()=>{
  assert.deepEqual(layoutSummary([4,0,1,0]),{count:4,zero:2,p50:0,p95:4,max:4});
  for (const invalid of [[],[NaN],[Infinity],[-1],Array(21).fill(0)]) {
    assert.equal(layoutSummary(invalid),null);
  }
});
