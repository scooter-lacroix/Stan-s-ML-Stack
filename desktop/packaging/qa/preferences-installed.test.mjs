import assert from "node:assert/strict";
import test from "node:test";
import {execFileSync} from "node:child_process";
import {copyFile,mkdir,mkdtemp,readFile,writeFile,rm,lstat,chmod,symlink} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {assertOnlyReadOnlyProbes} from "./preferences-cli-evidence.mjs";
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


const LEGACY=Buffer.from(
  "error: unexpected argument '--target-schema' found\n\n"+
  "Usage: rusty-stack-real install [OPTIONS]\n\n"+
  "For more information, try '--help'.\n"
);
const PASSED="legacy-target-schema-rejected\n";

async function guardedFixture(run,{stdout="",stderr=LEGACY,status=2}={}) {
  const root=await mkdtemp(path.join(os.tmpdir(),"preferences-guard-"));
  try {
    const bin=path.join(root,"cargo/bin");
    await mkdir(bin,{recursive:true,mode:0o700});
    await mkdir(path.join(root,"home"),{mode:0o700});
    const guard=path.join(bin,"rusty-stack");
    const audit=path.join(bin,"cli-audit");
    await writeFile(audit,"",{flag:"wx",mode:0o600});
    await copyFile(new URL("./preferences-cli-guard.py",import.meta.url),guard);
    await chmod(guard,0o700);
    await writeFile(path.join(bin,"fake.stdout"),stdout);
    await writeFile(path.join(bin,"fake.stderr"),stderr);
    await writeFile(path.join(bin,"rusty-stack-real"),[
      "#!/bin/sh",
      'bin=${0%/*}',
      'printf "%s\n" "$#" "$@" >> "$bin/forwarded"',
      'if [ "$1" = --version ]; then printf "legacy-version\n"; exit 0; fi',
      '/bin/cat "$bin/fake.stdout"',
      '/bin/cat "$bin/fake.stderr" >&2',
      "exit "+status,
      "",
    ].join("\n"),{mode:0o700});
    await run(root,bin,args=>execFileSync(guard,args,{stdio:"pipe"}),audit);
  } finally { await rm(root,{recursive:true,force:true}); }
}

test("read-only guard forwards exact version and full target parse rejection; preserves streams/status",async()=>{
  await guardedFixture(async(root,bin,cli,audit)=>{
    assert.equal(cli(["--version"]).toString(),"legacy-version\n");
    const check=()=>{
      const err=result(()=>cli(["install","--target-schema"]));
      assert.equal(err.status,2);
      assert.equal(err.stdout.length,0);
      assert.deepEqual(err.stderr,LEGACY);
    };
    check();
    await assertOnlyReadOnlyProbes(root,1);
    await assert.rejects(assertOnlyReadOnlyProbes(root,2));
    check();
    await assertOnlyReadOnlyProbes(root,2);
    assert.equal(await readFile(path.join(bin,"forwarded"),"utf8"),
      "1\n--version\n2\ninstall\n--target-schema\n2\ninstall\n--target-schema\n");
    assert.equal(await readFile(audit,"utf8"),PASSED.repeat(2));
  });
});

test("wrong, truncated or oversized output and wrong status never certify a target probe",async()=>{
  for (const row of [
    {stdout:"unexpected\n"},
    {stderr:Buffer.from("different parse error\n")},
    {stderr:LEGACY.subarray(0,LEGACY.indexOf("\n")+1)},
    {stderr:LEGACY.subarray(0,-1)},
    {stderr:Buffer.concat([LEGACY,Buffer.from("@")])},
    {stderr:Buffer.concat([LEGACY,Buffer.alloc(65_537,65)]),stdout:Buffer.alloc(65_537,66)},
    {status:3},
  ]) {
    await guardedFixture(async(root,_bin,cli,audit)=>{
      const err=result(()=>cli(["install","--target-schema"]));
      assert.equal(err.status,row.status??2);
      assert.deepEqual(err.stdout,Buffer.from(row.stdout??""));
      assert.deepEqual(err.stderr,row.stderr??LEGACY);
      assert.equal(await readFile(audit,"utf8"),"unverified\n");
      await assert.rejects(assertOnlyReadOnlyProbes(root,1));
    },row);
  }
});

test("nearly matching or mutating argv is refused and audited without forwarding or disclosing it",async()=>{
  await guardedFixture(async(root,bin,cli,audit)=>{
    const denied=[
      [],["install"],["install","--global"],["install","--env","QA_Lab2"],
      ["install","--target-schema","--global"],["install","--target-schema","--target-schema"],
      ["install","--options-schema"],["--version","--global"],["install --target-schema"],
      ["--target-schema","install"],["install","--TARGET-SCHEMA"],["install","--target-schema=1"],
      ["install","--target-schema "],["install",""],["update","--scan-only"],["bench","gemm"],
      ["install","--target-schema","\nprivate synthetic text"],
    ];
    for (const args of denied) {
      const err=result(()=>cli(args));
      assert.equal(err.status,192);
      assert.equal(err.stdout.length+err.stderr.length,0);
    }
    await assert.rejects(lstat(path.join(bin,"forwarded")),{code:"ENOENT"});
    assert.equal(await readFile(audit,"utf8"),"denied\n".repeat(denied.length));
    await assert.rejects(assertOnlyReadOnlyProbes(root,1));
  });
});

test("audit evidence refuses changed enum, missing or excess probes, or targeted managed files",async()=>{
  await guardedFixture(async(root,_bin,cli,audit)=>{
    result(()=>cli(["install","--target-schema"]));
    await assertOnlyReadOnlyProbes(root,1);
    for (const filename of ["home/.mlstack","home/.mlstack_env"]) {
      const marker=path.join(root,filename);
      await writeFile(marker,"inert");
      await assert.rejects(assertOnlyReadOnlyProbes(root,1));
      await rm(marker);
    }
    for (const unexpected of ["",PASSED.repeat(2),PASSED+"denied\n","unverified\n",
      Buffer.from(PASSED).map(byte=>byte|128)]) {
      await writeFile(audit,unexpected);
      await assert.rejects(assertOnlyReadOnlyProbes(root,1));
    }
  });
});

test("missing, unwritable or redirected audit cannot forward forbidden argv or pass the check",async()=>{
  await guardedFixture(async(root,bin,cli,audit)=>{
    const external=path.join(root,"not-audit");
    await writeFile(external,PASSED,{mode:0o600});
    const noForward=async()=>{
      assert.equal(result(()=>cli(["install","--global"])).status,192);
      assert.equal(result(()=>cli(["install","--target-schema"])).status,193);
      assert.equal(result(()=>cli(["--version"])).status,193);
      await assert.rejects(assertOnlyReadOnlyProbes(root,1));
      await assert.rejects(lstat(path.join(bin,"forwarded")),{code:"ENOENT"});
    };
    await rm(audit);
    await noForward();
    await writeFile(audit,PASSED,{mode:0o400});
    await noForward();
    await rm(audit);
    await symlink(external,audit);
    await noForward();
    assert.equal(await readFile(external,"utf8"),PASSED);
  });
});
