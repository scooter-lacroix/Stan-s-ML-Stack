// Untimed admission for the route-ablation diagnostic only. No sandbox
// changes, package provisioning, process-wide tracing or extra installed runs.
import assert from "node:assert/strict";
import {readFileSync,realpathSync,statSync} from "node:fs";
import {createHash} from "node:crypto";
import {execFileSync} from "node:child_process";
import os from "node:os";
import path from "node:path";
import {assess} from "./frame-budget.mjs";
import {sampleProcessTree} from "./process-tree.mjs";

const hex=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
const mappedNames=["libjavascriptcoregtk-4.1.so.0","libwebkit2gtk-4.1.so.0"];
const rendererName="WebKitWebProcess";
const sum=(file)=>execFileSync("sha256sum",[file],{timeout:30000,encoding:"utf8"}).split(" ")[0];
function readJson(file) {
  assert.ok(typeof file==="string"&&path.isAbsolute(file),"missing exact stock/ABI witness");
  const stat=statSync(file);
  assert.ok(stat.isFile()&&stat.size>0&&stat.size<=32*1024*1024,"unbounded or missing witness");
  const bytes=readFileSync(file);
  return {value:JSON.parse(bytes.toString("utf8")),sha256:createHash("sha256").update(bytes).digest("hex")};
}
const shapeHost=()=>({os:os.release(),arch:os.arch(),cpu:os.cpus()[0]?.model,logicalCpus:os.availableParallelism()});
export function admitReceipts({stock,abi,mapped,scope,bundleSha,host}) {
  assert.ok(hex(bundleSha)&&abi?.schema===1&&scope?.schema===1,"invalid exact bundle receipt");
  assert.equal(abi.appimage_sha256,bundleSha);
  assert.equal(mapped?.appimage_sha256,bundleSha);
  assert.equal(scope.appimage_sha256,bundleSha);
  assert.ok(scope.host_identity_complete===true&&scope.host?.id==="ubuntu"&&scope.host?.version_id==="26.04"&&scope.host?.architecture==="x86_64",
    "stock ordinary host identity not verified");
  assert.ok(scope.ordinary_launch==="verified"&&scope.eager_linkage_launch==="verified"&&scope.mapped_engine==="verified","stock native launch not verified");
  assert.ok(typeof abi.engine_package_version==="string"&&abi.engine_package_version.length>0&&abi.engine_package_version.length<=128);
  assert.equal(mapped.engine_package_version,abi.engine_package_version);
  assert.equal(mapped.mapped_executable,"usr/bin/rusty-stack-desktop");
  assert.deepEqual(Object.keys(mapped.mapped_engine??{}).sort(),mappedNames);
  for(const name of [...mappedNames,rendererName]){
    const entry=abi.engine?.[name];
    assert.ok(typeof entry?.file==="string"&&entry.file.length>0&&entry.file.length<=4096&&hex(entry.payload_sha256),"missing pinned engine role");
    if(name!==rendererName)assert.equal(mapped.mapped_engine[name].sha256,entry.payload_sha256,"mapped engine digest differs from ABI");
  }
  for(const key of ["os","arch","cpu","logicalCpus"]){
    assert.ok(host[key]!==null&&host[key]!==undefined);
    assert.equal(stock?.host?.[key],host[key],"stock and diagnostic host differ: "+key);
  }
  assert.ok(host.arch==="x64"&&typeof stock.host.webkitUserAgent==="string"&&stock.host.webkitUserAgent.length>0&&stock.host.webkitUserAgent.length<=512);
  const wide=stock.viewports?.find(x=>x.name==="wide")?.actual;
  assert.ok(Number.isInteger(wide?.width)&&Number.isInteger(wide?.height)&&wide.width>=1592&&wide.width<=1608&&wide.height>=912&&wide.height<=1008,"stock wide viewport unavailable");
  // A slow, but otherwise complete stock result remains eligible. The
  // diagnostic does not change or replace this exact existing gate.
  const gate=assess(stock);
  return {viewport:[wide.width,wide.height],userAgent:stock.host.webkitUserAgent,gatePasses:gate.passes};
}
const inside=(root,child)=>child.startsWith(root+path.sep);
function packageFile(root,relative) {
  assert.ok(typeof relative==="string"&&!path.isAbsolute(relative)&&!relative.split("/").includes(".."),"untrusted ABI path");
  const absolute=realpathSync(path.join(root,relative));
  assert.ok(inside(root,absolute)&&statSync(absolute).isFile(),"engine role not in extracted package");
  return absolute;
}
function sameInode(a,b) {
  const x=statSync(a,{bigint:true}),y=statSync(b,{bigint:true});return x.dev===y.dev&&x.ino===y.ino;
}
function statusFacts(pid) {
  const status=readFileSync("/proc/"+pid+"/status","utf8");
  const fields=Object.fromEntries(status.split("\n").map(l=>l.split(/:\s*/,2)).filter(x=>x.length===2));
  const integer=key=>{const n=Number(fields[key]);assert.ok(Number.isSafeInteger(n)&&n>=0);return n;};
  const nspid=String(fields.NSpid??"").trim().split(/\s+/).map(Number);
  assert.ok(nspid.length>0&&nspid[0]===pid&&nspid.every(n=>Number.isSafeInteger(n)&&n>0),"native PID namespace witness unavailable");
  assert.match(fields.CapEff??"",/^[a-fA-F0-9]+$/);
  return {pidDepth:nspid.length,seccomp:integer("Seccomp"),filters:integer("Seccomp_filters"),
    noNewPrivs:integer("NoNewPrivs")===1,capZero:BigInt("0x"+fields.CapEff)===0n,
    mount:statSync("/proc/"+pid+"/ns/mnt").ino,pidns:statSync("/proc/"+pid+"/ns/pid").ino};
}
export function admitMappedEngine(maps,expected,{statFile=file=>statSync(file,{bigint:true}),resolveFile=realpathSync}={}) {
  assert.ok(typeof maps==="string"&&maps.length<2*1024*1024,"unbounded native maps");
  const observed=Object.fromEntries(mappedNames.map(n=>[n,new Set()]));
  for(const line of maps.split("\n")){
    const f=line.match(/^\S+\s+(\S+)\s+\S+\s+([0-9a-f]+):([0-9a-f]+)\s+(\d+)\s+(.+)$/i);
    if(!f||!f[1].includes("x"))continue;
    const deleted=f[5].endsWith(" (deleted)"),mapped=deleted?f[5].slice(0,-10):f[5];
    for(const n of mappedNames)if(path.basename(mapped).match(new RegExp("^"+n.replaceAll(".","\\.")+"(?:\\.\\d+)*$"))){
      assert.ok(!deleted,"deleted executable engine mapping");
      const stat=statFile(expected[n]);
      const major=((stat.dev>>8n)&0xfffn)|((stat.dev>>32n)&0xfffff000n);
      const minor=(stat.dev&0xffn)|((stat.dev>>12n)&0xffffff00n);
      assert.ok(stat.ino===BigInt(f[4])&&major===BigInt("0x"+f[2])&&minor===BigInt("0x"+f[3]),"mapped engine inode differs from exact extracted file");
      observed[n].add(resolveFile(mapped));
    }
  }
  for(const n of mappedNames)assert.deepEqual([...observed[n]],[expected[n]],"owned process did not map exact ABI engine");
  return true;
}
function ownedRenderer(session,expected) {
  const owner=session.pid;
  assert.ok(Number.isInteger(owner)&&owner>0&&sameInode("/proc/"+owner+"/exe",expected.binary),"native owner changed");
  // Actual executable library mappings in the exact owned Tauri process.
  admitMappedEngine(readFileSync("/proc/"+owner+"/maps","utf8"),expected);
  const tree=sampleProcessTree(owner);
  const base=statusFacts(owner),roles=[];
  for(const entry of tree.entries){
    if(entry.pid===owner)continue;
    if(!entry.command.startsWith("WebKitWebProces"))continue;
    assert.ok(sameInode("/proc/"+entry.pid+"/exe",expected[rendererName]),"renderer is not the exact package role");
    const f=statusFacts(entry.pid);
    assert.ok(f.mount!==base.mount&&f.pidns!==base.pidns&&f.pidDepth>base.pidDepth&&
      f.seccomp===2&&f.filters>base.filters&&f.noNewPrivs&&f.capZero,"ordinary renderer confinement not observed");
    roles.push({key:entry.key,depth:f.pidDepth,seccomp:f.seccomp,filters:f.filters,noNewPrivs:f.noNewPrivs,capZero:f.capZero});
  }
  assert.ok(roles.length>=1&&roles.length<=3,"no bounded owned renderer role");
  roles.sort((a,b)=>a.key.localeCompare(b.key));
  const shape=roles.map(({key,...r})=>r).sort((a,b)=>JSON.stringify(a).localeCompare(JSON.stringify(b)));
  return {keys:roles.map(r=>r.key),shape:{ownerSeccomp:base.seccomp,ownerFilters:base.filters,renderers:shape}};
}

export function openRouteProvenance({appRun,env=process.env}) {
  assert.ok(typeof process.getuid==="function"&&process.getuid()>0,"ordinary non-root runner required");
  assert.ok(!("WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS" in env)&&!("WEBKIT_FORCE_SANDBOX" in env),"sandbox override refused");
  assert.match(env.GITHUB_SHA??"",/^[a-f0-9]{40}$/,"exact stock source commit unavailable");
  const stock=readJson(env.RUSTY_QA_ROUTE_STOCK),abi=readJson(env.RUSTY_QA_ROUTE_ABI);
  const map=readJson(env.RUSTY_QA_ROUTE_MAP),scope=readJson(env.RUSTY_QA_ROUTE_SCOPE);
  assert.ok(typeof env.RUSTY_QA_APPIMAGE_BUNDLE==="string"&&path.isAbsolute(env.RUSTY_QA_APPIMAGE_BUNDLE),"exact bundle unavailable");
  const bundleSha=sum(env.RUSTY_QA_APPIMAGE_BUNDLE);
  const host=shapeHost();
  const matched=admitReceipts({stock:stock.value,abi:abi.value,mapped:map.value,scope:scope.value,bundleSha,host});
  const root=realpathSync(path.dirname(appRun)),expected={binary:packageFile(root,"usr/bin/rusty-stack-desktop")};
  for(const n of [...mappedNames,rendererName]){
    expected[n]=packageFile(root,abi.value.engine[n].file);
    assert.equal(sum(expected[n]),abi.value.engine[n].payload_sha256,"extracted engine digest mismatch");
    if(n!==rendererName)assert.equal(expected[n],packageFile(root,map.value.mapped_engine[n].file));
  }
  return {matched,observe:session=>ownedRenderer(session,expected),
    finish(){
      assert.equal(sum(env.RUSTY_QA_APPIMAGE_BUNDLE),bundleSha,"bundle changed during diagnostic");
      assert.deepEqual(shapeHost(),host,"host changed during diagnostic");
    },
    receipt:{sourceCommit:env.GITHUB_SHA,bundleSha256:bundleSha,stockReceiptSha256:stock.sha256,
      abiReceiptSha256:abi.sha256,mappedReceiptSha256:map.sha256,launchScopeSha256:scope.sha256,
      enginePackageVersion:abi.value.engine_package_version,host,matchedStockViewport:matched.viewport,
      stockFrameGatePasses:matched.gatePasses}};
}
