import assert from "node:assert/strict";
import {constants} from "node:fs";
import {lstat,open} from "node:fs/promises";
import path from "node:path";

export async function assertOnlyReadOnlyProbes(profile, expected) {
  await Promise.all(["home/.mlstack","home/.mlstack_env"].map(filename=>
    assert.rejects(lstat(path.join(profile,filename)),{code:"ENOENT"})));

  // A positive, fresh and still-auditable private channel must show only
  // the exact per-process probe verdicts, with no observed denial.
  const wanted=Buffer.from("legacy-target-schema-rejected\n".repeat(expected),"ascii");
  const audit=await open(path.join(profile,"cargo/bin/cli-audit"),
    constants.O_RDWR|constants.O_NOFOLLOW|constants.O_NONBLOCK);
  try {
    const stat=await audit.stat();
    assert.ok(stat.isFile()&&stat.uid===process.geteuid()&&stat.nlink===1
      &&(stat.mode&0o7777)===0o600&&stat.size===wanted.length,
      "Expected only the exact count of private target-schema receipts.");
    const got=Buffer.alloc(wanted.length+1);
    const {bytesRead}=await audit.read(got);
    assert.equal(bytesRead,wanted.length,"Expected complete bounded read-only receipts.");
    assert.deepEqual(got.subarray(0,bytesRead),wanted,"Only exact legacy target-schema rejections count.");
  } finally { await audit.close(); }
}
