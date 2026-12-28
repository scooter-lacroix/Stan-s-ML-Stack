import {lstat,readFile,readdir,readlink,realpath} from "node:fs/promises";

const expectedComm="WebKitWebProcess".slice(0,15);
export const hostHelperDirs=["/usr/lib","/usr/lib64","/usr/libexec","/usr/lib/x86_64-linux-gnu"]
  .flatMap(parent=>[parent,...["webkit2gtk-4.1","webkitgtk-4.1","webkitgtk-6.0"].map(name=>parent+"/"+name)]);

const fields=(text,key)=>text?.match(new RegExp("^"+key+":[ \\t]*(.*)$","m"))?.[1];
const namespaceId=link=>Number(link?.match(/\[(\d+)\]$/)?.[1])||null;
const presentInt=n=>Number.isSafeInteger(n)&&n>0;
const readText=file=>readFile(file,"utf8").catch(()=>null);

async function procLink(read) {
  try { return {value:await read(),denied:false}; }
  catch(error){return {value:null,denied:["EACCES","EPERM"].includes(error.code)};}
}
export function parseBwrapInfo(text) {
  if(typeof text!=="string"||text.length>4096) return null;
  try {
    const obj=JSON.parse(text);
    if(!obj) return null;
    const record={child:obj["child-pid"],mount:obj["mnt-namespace"],pidNS:obj["pid-namespace"]};
    return Object.values(record).every(presentInt)?record:null;
  } catch {return null;}
}

function specificallyAttests(candidate, record, rows, outer) {
  if (record.mount===outer.mount||record.pidNS===outer.pidNS||
      (candidate.mount!==null&&candidate.mount!==record.mount)||
      (candidate.pidNS!==null&&candidate.pidNS!==record.pidNS)) return false;
  if (record.child===candidate.pid) return candidate.nspid.at(-1)===1;
  // By default bwrap's reported initial child is the PID-1 reaper, not the
  // web executable. Require its exact direct verified descendant.
  const init=rows.get(record.child);
  return candidate.parent===record.child&&init?.comm==="bwrap"&&
    init.nspid.length===candidate.nspid.length&&init.nspid[0]===init.pid&&
    init.nspid.at(-1)===1&&candidate.nspid.at(-1)>1;
}

export function resolveWebProcess({parent,rows,receipts,outer,onlyBundledHelper}) {
  const diagnostics={
    parentExecutableMatched:parent.exeMatched,parentMapsVisible:parent.mapsVisible,
    parentMapsPinnedEngine:parent.mapsPinnedEngine,onlyBundledHelper,
    ownedRoleCount:0,roleExeVisible:0,roleExeMatched:0,roleExeDenied:0,roleNestedNSpid:0,roleMaxNSpidDepth:0,
    roleSeccompVisible:0,roleSeccompMode2:0,roleSeccompAdded:0,roleMountVisible:0,rolePidNamespaceVisible:0,
    roleNestedMount:0,roleNestedPidNamespace:0,bwrapReceiptCount:receipts.length,
    roleMatchingBwrapReceipt:0,qualifiedCount:0
  };
  const roles=[...rows.values()].filter(row=>row.comm===expectedComm);
  diagnostics.ownedRoleCount=roles.length;
  const qualified=[];
  for(const row of roles) {
    const ns=row.nspid.length>=2&&row.nspid[0]===row.pid&&row.nspid.every(presentInt);
    const seccompAdded=row.seccomp===2&&(parent.seccomp===0||
      (Number.isInteger(row.filters)&&Number.isInteger(parent.filters)&&row.filters>parent.filters));
    const visibleNestedMount=row.mount!==null&&row.mount!==outer.mount;
    const visibleNestedPid=row.pidNS!==null&&row.pidNS!==outer.pidNS;
    if(row.exeVisible)diagnostics.roleExeVisible++;
    if(row.exeMatched)diagnostics.roleExeMatched++;
    if(row.exeDenied)diagnostics.roleExeDenied++;
    if(ns)diagnostics.roleNestedNSpid++;
    diagnostics.roleMaxNSpidDepth=Math.max(diagnostics.roleMaxNSpidDepth,row.nspid.length);
    if(row.seccomp!==null)diagnostics.roleSeccompVisible++;
    if(row.seccomp===2)diagnostics.roleSeccompMode2++;
    if(seccompAdded)diagnostics.roleSeccompAdded++;
    if(row.mount!==null)diagnostics.roleMountVisible++;
    if(row.pidNS!==null)diagnostics.rolePidNamespaceVisible++;
    if(visibleNestedMount)diagnostics.roleNestedMount++;
    if(visibleNestedPid)diagnostics.roleNestedPidNamespace++;
    const matched=ns?receipts.filter(receipt=>specificallyAttests(row,receipt,rows,outer)):[];
    if(matched.length===1)diagnostics.roleMatchingBwrapReceipt++;
    const direct=row.exeMatched&&visibleNestedMount&&visibleNestedPid;
    const fallback=onlyBundledHelper&&(row.exeMatched||row.exeDenied)&&matched.length===1;
    if(!ns||!seccompAdded||!row.startTicks||(!direct&&!fallback)) continue;
    // The Linux Sysprof mark records the collector's own getpid():
    // the rightmost NSpid in this procfs view, not the runner-facing PID.
    qualified.push({role:"WebProcess",outerPid:row.pid,collectorPid:row.nspid.at(-1),
      startTicks:row.startTicks,sandboxed:true,verifiedArtifact:true,
      identityMethod:direct?"native-proc":"webkit-bwrap-info"});
  }
  diagnostics.qualifiedCount=qualified.length;
  const parentVerified=parent.exeMatched&&parent.mapsPinnedEngine;
  return {identity:parentVerified&&roles.length===1&&qualified.length===1?qualified[0]:null,diagnostics};
}

const numberField=(text,key)=>{
  const value=fields(text,key);
  return /^\d+$/.test(value??"")?Number(value):null;
};
function readRole(pid,status) {
  return {pid,parent:numberField(status,"PPid"),comm:fields(status,"Name"),
    nspid:(fields(status,"NSpid")??"").trim().split(/[ \t]+/).filter(Boolean).map(Number),
    seccomp:numberField(status,"Seccomp"),filters:numberField(status,"Seccomp_filters")};
}

async function ownedBwrapInfo(parentPid,runtime) {
  const dir=runtime+"/.flatpak";
  const entries=await readdir(dir,{withFileTypes:true}).catch(()=>[]);
  const matching=entries.filter(e=>e.isDirectory()&&new RegExp("^webkit-"+parentPid+"-[0-9]+$").test(e.name));
  if(matching.length>32) return [];
  const result=[];
  for(const e of matching) {
    const file=dir+"/"+e.name+"/bwrapinfo.json";
    const meta=await lstat(file).catch(()=>null);
    if(!meta?.isFile()||meta.uid!==process.getuid()||meta.size>4096) continue;
    const parsed=parseBwrapInfo(await readText(file));
    if(parsed)result.push(parsed);
  }
  return result;
}

export async function verifyOnlyPackagedWebHelper() {
  // GTK3 uses its compiled PKGLIBEXECDIR/helper, with development-build
  // overrides scrubbed by the launcher. Mask the normal host copies.
  for(const dir of hostHelperDirs) {
    try {await lstat(dir+"/WebKitWebProcess");return false;}
    catch(error){if(error.code!=="ENOENT"&&error.code!=="ENOTDIR")return false;}
  }
  return true;
}

export async function inspectWebProcess({pid,app,library,web,onlyBundledHelper,runtime}) {
  const appExe=await procLink(()=>realpath("/proc/"+pid+"/exe"));
  const maps=await readText("/proc/"+pid+"/maps");
  const parentStatus=await readText("/proc/"+pid+"/status");
  const parent={exeMatched:appExe.value===app,mapsVisible:maps!==null,
    mapsPinnedEngine:maps?.split("\n").some(line=>line.endsWith(" "+library))??false,
    seccomp:numberField(parentStatus,"Seccomp"),filters:numberField(parentStatus,"Seccomp_filters")};
  const outer={mount:namespaceId(await readlink("/proc/self/ns/mnt")),
    pidNS:namespaceId(await readlink("/proc/self/ns/pid"))};
  if(!outer.mount||!outer.pidNS) throw Error("private namespace identity unavailable");

  const possible=new Map();
  // /proc is our private PID namespace. Read only ownership metadata and
  // inspect executable/link details solely for descendants of this AppRun.
  for(const name of await readdir("/proc")) {
    if(!/^\d+$/.test(name))continue;
    const status=await readText("/proc/"+name+"/status");
    if(status)possible.set(Number(name),readRole(Number(name),status));
  }
  const rows=new Map();
  for(let changed=true;changed;) {
    changed=false;
    for(const row of possible.values()) {
      if(row.pid===pid||rows.has(row.pid)||(row.parent!==pid&&!rows.has(row.parent)))continue;
      rows.set(row.pid,row);changed=true;
    }
  }
  for(const row of rows.values()) {
    if(row.comm!==expectedComm)continue;
    const proc="/proc/"+row.pid;
    const [exe,mount,pidNS,start]=await Promise.all([
      procLink(()=>realpath(proc+"/exe")),procLink(()=>readlink(proc+"/ns/mnt")),
      procLink(()=>readlink(proc+"/ns/pid")),readText(proc+"/stat")]);
    const ticks=start?.slice(start.lastIndexOf(")") + 2).split(/\s+/)[19];
    Object.assign(row,{exeVisible:exe.value!==null,exeMatched:exe.value===web,exeDenied:exe.denied,
      mount:namespaceId(mount.value),pidNS:namespaceId(pidNS.value),
      startTicks:/^\d+$/.test(ticks??"")?ticks:null});
  }
  return resolveWebProcess({parent,rows,receipts:await ownedBwrapInfo(pid,runtime),outer,onlyBundledHelper});
}
