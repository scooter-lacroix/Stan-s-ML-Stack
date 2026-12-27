import assert from "node:assert/strict";
import {verifiedLocalPlanning} from "../../ui/model-catalog.mjs";

const fileBytes=1_000_000_000, floor=fileBytes+Math.floor(fileBytes/5)+512*1024*1024;
const kv=131072, limit=4096;
const item={variant:{bytes:fileBytes}};
const choices=[512,1024,2048,4096].map(contextTokens=>({contextTokens,
  logicalFp16KvBytes:kv*contextTokens,illustrativeCpuBudgetBytes:floor+kv*contextTokens}));
const plan={declaredContextTokens:limit,contextAmbiguous:false,logicalFp16KvBytesPerToken:kv,
  modelFileBytes:fileBytes,provisionalFileFloorBytes:floor,capacity:{basis:"systemAndProcessLimit",planningBytes:floor+kv*1024},
  choices,largestListedWithinBudget:1024};
assert.deepEqual(verifiedLocalPlanning(plan,item),plan);
const invalid=[
  {...plan,modelFileBytes:fileBytes+1},{...plan,provisionalFileFloorBytes:floor-1},
  {...plan,contextAmbiguous:true},{...plan,declaredContextTokens:1024},
  {...plan,logicalFp16KvBytesPerToken:0},{...plan,logicalFp16KvBytesPerToken:"131072"},
  {...plan,largestListedWithinBudget:4096},{...plan,choices:choices.slice(1)},
  {...plan,choices:[...choices.slice(0,-1),{...choices.at(-1),logicalFp16KvBytes:1}]},
  {...plan,capacity:{basis:"unavailable",planningBytes:1}},
  {...plan,capacity:{basis:"hostAvailable",planningBytes:null}},
  {...plan,capacity:{basis:"not-a-mode",planningBytes:1}},
];
for(const value of invalid)assert.equal(verifiedLocalPlanning(value,item),null);
assert.equal(verifiedLocalPlanning(null,item),null);
assert.equal(verifiedLocalPlanning(plan,{variant:{bytes:fileBytes+1}}),null);
const unknown={...plan,capacity:{basis:"unavailable",planningBytes:null},largestListedWithinBudget:null};
assert.deepEqual(verifiedLocalPlanning(unknown,item),unknown);
const missing={...plan,logicalFp16KvBytesPerToken:null,choices:[],largestListedWithinBudget:null};
assert.deepEqual(verifiedLocalPlanning(missing,item),missing);
const conflict={...missing,declaredContextTokens:null,contextAmbiguous:true};
assert.deepEqual(verifiedLocalPlanning(conflict,item),conflict);
console.log("Verified local model planning projection controls passed.");
