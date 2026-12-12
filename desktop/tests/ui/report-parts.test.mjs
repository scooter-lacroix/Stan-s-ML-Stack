import assert from "node:assert/strict";
import test from "node:test";
import {indexReportParts} from "../../ui/frame-diagnostics.mjs";

test("splits the full original UTF-8 report without splitting even astral scalars",() => {
  for (const scalar of ["é","漢","🧪","\uD800"]) {
    const raw=JSON.stringify({sample:"x".repeat(4084)+scalar+"漢🧪é".repeat(3000)+"\r\n雪"});
    const {offsets,bytes}=indexReportParts(raw);
    const parts=offsets.slice(0,-1).map((start,i)=>raw.slice(start,offsets[i+1]));
    assert.equal(bytes,Buffer.byteLength(raw));
    assert.ok(parts.length>2);
    assert.equal(parts.join(""),raw);
    for (const part of parts) assert.ok(Buffer.byteLength(part)>0 && Buffer.byteLength(part)<=4096);
    assert.deepEqual(Buffer.concat(parts.map(part=>Buffer.from(part))),Buffer.from(raw));
  }
});

test("a full byte boundary does not produce an empty extra part",() => {
  assert.deepEqual(indexReportParts("x".repeat(4096)),{offsets:[0,4096],bytes:4096});
  assert.deepEqual(indexReportParts("x".repeat(4095)+"🧪"),{offsets:[0,4095,4097],bytes:4099});
});
