import assert from "node:assert/strict";
import {runQuietTailTrial as clockTrial} from "./quiet-tail-clock.mjs";
import {runQuietTailTrial as baselineTrial} from "./quiet-tail-r2.mjs";

// Optional diagnostic only, never a frame-budget input. The existing
// exact-head native render-isolation opt-in enables it after ordinary QA.
export async function runSearchClearIsolation({open,close,prepare,execute,executeAsync,clear,
  trial=clockTrial,baseline=baselineTrial}) {
  const receipts=[];
  let reference;
  const schedule=[
    ["mutation","all"],["mutation","foundation"],
    ["baseline","all"],["clock","all"],["clock","foundation"],
    ["clock","foundation"],["clock","all"],
    ["clock","foundation"],["clock","all"],["clock","all"],["clock","foundation"],
    ["baseline","all"],
  ];
  for (let index=0;index<schedule.length;index++) {
    const [kind,catalogScope]=schedule[index];
    const receipt={index,kind,catalogScope,setup:null,setupQualified:false,result:null,reason:null};
    receipts.push(receipt);
    try {
      const session=await open();
      const runner=kind==="baseline"?baseline:trial;
      receipt.result=await runner({
        owner:"native-clear-"+index,arm:"clear-only",surface:"product",catalogScope,
        qualifyMutations:kind==="mutation",
        execute,executeAsync,clear,
        prepare:async ()=>{
          const state=await prepare(session,catalogScope);
          receipt.setup=state;
          assert.equal(state.category,catalogScope==="all"?"":"Foundation");
          assert.equal(state.query,"rocm");
          assert.equal(state.focused,true);
          assert.equal(state.tally,"2 of 22 shown");
          assert.equal(state.selectedOrExpanded,false);
          assert.deepEqual(state.visibleIds,["rocm","rocm-smi"]);
          assert.equal(state.rows.length,22);
          assert.equal(new Set(state.rows).size,22);
          const {category,...common}=state;
          if (reference) assert.deepEqual(common,reference,"All and Foundation start in the same viewport, scroll position, field, and row geometry");
          else reference=common;
          receipt.setupQualified=true;
        }
      });
      const qualification=kind==="mutation"?receipt.result?.mutationQualification:
        kind==="baseline"?receipt.result?.tail:receipt.result?.clockEvidence;
      if (qualification?.status!=="qualified") receipt.reason=qualification?.reason??"missing-qualified-result";
    } catch (error) {
      receipt.reason="trial-driver-error: "+String(error?.message??error);
    } finally {
      try { await close(); }
      catch (error) { receipt.reason="session-cleanup-error: "+String(error?.message??error); }
    }
    // No unmatched timing scores if either mutation qualifier or setup fails.
    if(receipt.reason && (kind==="mutation" || !receipt.setupQualified || receipt.reason.startsWith("session-cleanup-error"))) break;
  }
  return {schema:1,status:receipts.length===schedule.length&&receipts.every(r=>!r.reason)?"qualified":"unqualified",
    scope:"diagnostic-only; original frame gate unchanged",protocol:"mutation qualification; baseline R2; clock ABBA/BAAB; baseline R2",
    scheduledTrials:schedule.length,receipts};
}
