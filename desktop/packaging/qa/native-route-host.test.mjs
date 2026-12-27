import assert from "node:assert/strict";
import test from "node:test";
import {admitReceipts,admitMappedEngine} from "./native-route-host.mjs";
import {wheelNotches} from "./scroll-trace.mjs";

const trace=()=>({
  observedEvents:Array.from({length:4},()=>["navigation-click:components","navigation-click:overview","overview-reentry","beforeinput","input"]).flat().map((phase,i)=>({phase,at:64+i*24})),
  phaseTrace:{activeFrameBoundariesMs:{first:32,workloadStart:64,workloadEnd:600,last:624},
    fullWorkload:{count:100,percentilesMs:{p50:16,p95:24,p99:26,max:30},above34Ms:0}}
});
function scroll() {
  const before={width:1200,height:640,clientWidth:980,clientHeight:580,maximum:256,top:0,rootY:0,visible:["a","b"],point:{x:280,y:240}};
  const wheels=Array.from({length:wheelNotches},(_,i)=>({at:i*48+3,trusted:true,dy:i%2===0?120:-120,mode:0,overCard:true}));
  const movements=wheels.map((e,i)=>({at:e.at+4,before:i%2===0?0:120,after:i%2===0?120:0}));
  const frames=Array.from({length:wheelNotches*3},(_,i)=>({at:(i+1)*16,delta:16}));
  return {kind:"trusted-x11-wheel",witness:{before,advanced:{...before,top:120,visible:["b","c"]},restored:before},
    trace:{wheels,movements,frames,start:0,finish:frames.at(-1).at,maximum:256,initialTop:0,finalTop:0,focusPreserved:true,rootMoved:false}};
}
function fixture(){
  const bundleSha="a".repeat(64),engine_package_version="2.54.3",host={os:"7.0",arch:"x64",cpu:"fixture",logicalCpus:4};
  const names=["libwebkit2gtk-4.1.so.0","libjavascriptcoregtk-4.1.so.0","WebKitWebProcess"];
  const engine=Object.fromEntries(names.map((n,i)=>[n,{file:"usr/lib/"+n,payload_sha256:String(i+1).repeat(64)}]));
  const mapped_engine=Object.fromEntries(names.slice(0,2).map(n=>[n,{file:engine[n].file,sha256:engine[n].payload_sha256}]));
  return {bundleSha,host,stock:{host:{...host,webkitUserAgent:"fixture",display:":99"},viewports:[{name:"wide",actual:{width:1600,height:960}}],
    pureFrameInteraction:trace(),controls:{simpleInteractive:trace()},scrollInteraction:scroll()},
    abi:{schema:1,appimage_sha256:bundleSha,engine_package_version,engine},
    mapped:{appimage_sha256:bundleSha,engine_package_version,mapped_executable:"usr/bin/rusty-stack-desktop",mapped_engine},
    scope:{schema:1,appimage_sha256:bundleSha,host_identity_complete:true,host:{id:"ubuntu",version_id:"26.04",architecture:"x86_64"},ordinary_launch:"verified",eager_linkage_launch:"verified",mapped_engine:"verified"}};
}
test("exact complete stock evidence may miss the original gate without changing its disposition",()=>{
  const result=admitReceipts(fixture());
  assert.deepEqual(result,{viewport:[1600,960],userAgent:"fixture",gatePasses:false});
});
test("missing stock, ABI mismatch, host changes and incomplete ordinary scope refuse admission",()=>{
  for(const change of [
    f=>f.stock=null,f=>f.stock.scrollInteraction=null,
    f=>f.abi.appimage_sha256="b".repeat(64),f=>f.mapped.engine_package_version="other",
    f=>f.mapped.mapped_engine["libwebkit2gtk-4.1.so.0"].sha256="f".repeat(64),
    f=>delete f.abi.engine.WebKitWebProcess,
    f=>f.scope.mapped_engine="unverified",f=>f.scope.host.version_id="24.04",
    f=>f.host.cpu="different",f=>f.stock.viewports[0].actual.width=1000,
    f=>delete f.stock.host.webkitUserAgent
  ]){const f=fixture();change(f);assert.throws(()=>admitReceipts(f));}
});

test("mapped executable engine rows must have exact actual inode and device, not a matching pathname alone",()=>{
  const a="libwebkit2gtk-4.1.so.0",b="libjavascriptcoregtk-4.1.so.0";
  const expected={[a]:"/fixture/"+a+".2",[b]:"/fixture/"+b+".2"};
  const statFile=file=>({dev:0x0801n,ino:file===expected[a]?101n:102n});
  const resolveFile=file=>file;
  const options={statFile,resolveFile};
  const mapped="1000-2000 r-xp 00000000 08:01 101 "+expected[a]+"\n2000-3000 r-xp 00000000 08:01 102 "+expected[b];
  assert.equal(admitMappedEngine(mapped,expected,options),true);
  for(const altered of [
    mapped.replace("08:01 101","08:01 103"),
    mapped.replace("08:01 101","08:02 101"),
    mapped.replace(expected[a],expected[a]+" (deleted)"),
    mapped.replace(expected[a],"/other/"+a+".2"),
    mapped.split("\n")[0],
    mapped.replace("r-xp","r--p"),
    mapped+"\n3000-4000 r-xp 00000000 08:01 101 "+expected[a]+" (deleted)"
  ])assert.throws(()=>admitMappedEngine(altered,expected,options));
});
