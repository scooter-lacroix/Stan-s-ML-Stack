import assert from "node:assert/strict";
import test from "node:test";
import {execFileSync} from "node:child_process";
import {mkdtemp,readFile,writeFile,rm,lstat} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {fileURLToPath} from "node:url";
const url=name=>fileURLToPath(new URL("./preferences-installed."+name,import.meta.url));
const result=(run)=>{try {run();return null;}catch(error){return error;}};

test("wrapper rejects missing args and checksum mismatch before any artifact runs",async()=>{
  assert.equal(result(()=>execFileSync("bash",[url("sh")],{stdio:"pipe"})).status,2);
  const root=await mkdtemp(path.join(os.tmpdir(),"preferences-test-"));
  try {
    const packagePath=path.join(root,"owned.AppImage"), output=path.join(root,"result.json");
    const marker=path.join(root,"executed");
    await writeFile(packagePath,'#!/bin/sh\ntouch "'+marker+'"\n',{mode:0o700});
    await writeFile(packagePath+".sha256","0".repeat(64)+"  owned.AppImage\n");
    const block=result(()=>execFileSync("bash",[url("sh"),packagePath,"/bin/true",output],{stdio:"pipe"}));
    assert.equal(block.status,2);
    if (process.getuid()!==0) assert.match(block.stderr.toString(),/Package identity check failed/);
    await assert.rejects(lstat(marker),{code:"ENOENT"});
    await assert.rejects(lstat(output),{code:"ENOENT"});
  } finally { await rm(root,{recursive:true,force:true}); }
});
test("direct Node invocation without private runtime/X cannot produce a success receipt",async()=>{
  const root=await mkdtemp(path.join(os.tmpdir(),"preferences-negative-"));
  try {
    const evidence=path.join(root,"report.json");
    const sha="a".repeat(64);
    const block=result(()=>execFileSync(process.execPath,[url("mjs"),path.join(root,"AppRun"),root,sha,evidence],{env:{},stdio:"pipe"}));
    assert.equal(block.status,1);
    const receipt=JSON.parse(await readFile(evidence,"utf8"));
    assert.equal(receipt.status,"unverified");
    assert.equal(receipt.artifactSha256,sha);
    assert.equal(receipt.failure.stage,"validate-private-session");
    assert.equal(JSON.stringify(receipt).includes(root),false);
  } finally { await rm(root,{recursive:true,force:true}); }
});
