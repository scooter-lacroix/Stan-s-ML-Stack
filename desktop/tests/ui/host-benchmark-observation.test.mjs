import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {parseCheckResult} from "../../ui/reports.mjs";

// Shared exact synthetic input set. Native keeps no free-form provider labels;
// compare the same typed metric decisions after dropping those display fields.
const fixtures=JSON.parse(readFileSync(new URL("../../engine/src/host/benchmark_receipt/fixtures.json",import.meta.url),"utf8"));
const sanitized=metrics=>metrics.state==="inventory"?
  {...metrics,devices:metrics.devices.map(({index,memoryGB,computeUnits})=>({index,memoryGb:memoryGB,computeUnits}))}:metrics;

test("native prospective receipt cases retain canonical renderer metric interpretation",()=>{
  for(const row of fixtures) {
    const parsed=parseCheckResult("benchmark",row.report,row.name);
    if (row.nativeOnly) {
      // Native deliberately rejects duplicate object keys. Existing JS
      // last-key behavior is not newly promoted to durable evidence.
      assert.equal(row.expected.state,"unusable",row.id);
      continue;
    }
    if(row.expected.state==="unusable") {assert.equal(parsed,null,row.id);continue;}
    assert.ok(parsed,row.id);
    assert.deepEqual({state:"receipt",reportedSuccess:parsed.success,durationMs:parsed.timeMs,
      metrics:sanitized(parsed.metrics)},row.expected,row.id);
  }
});
