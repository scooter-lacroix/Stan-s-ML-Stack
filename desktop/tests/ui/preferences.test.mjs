import assert from "node:assert/strict";
import test from "node:test";
import {createPreferences,decodePreferences,preferencesKey,scopeFor,validEnvironmentName} from "../../ui/preferences.mjs";

const base={version:1,motion:"system",reportWrap:"wrapped",plans:{}};
const plan={verifyMode:"enhanced",benchmarkName:"memory-bandwidth",installTarget:{kind:"named",name:"Workstation-1"}};
const serialized=value=>JSON.stringify(value);
test("strict bounded schema rejects invalid shape, enum and environment without mutating defaults",()=>{
  assert.deepEqual(decodePreferences(serialized(base)),base);
  const good={...base,motion:"reduced",plans:{linux:plan}};
  assert.deepEqual(decodePreferences(serialized(good)),good);
  for (const value of [[],null,{...base,extra:true},{...base,version:2},{...base,motion:"force"},
    {...base,reportWrap:"html"},{...base,plans:[]},{...base,plans:{"windows-native":plan}},
    {...base,plans:{linux:{...plan,verifyMode:"--enhanced"}}},{...base,plans:{linux:{...plan,benchmarkName:"prototype"}}},
    {...base,plans:{linux:{...plan,installTarget:{kind:"named",name:"../ambient"}}}},
    {...base,plans:{linux:{...plan,installTarget:{kind:"named",name:"Global"}}}},
    {...base,plans:{linux:{...plan,installTarget:{kind:"managedGlobal",name:"ignored"}}}},
    {...base,plans:{linux:{...plan,path:"ignored"}}}]) assert.equal(decodePreferences(serialized(value)),null,serialized(value));
  assert.equal(decodePreferences('{"version":1,'),null);
  assert.equal(decodePreferences(" ".repeat(2049)),null);
});
test("environment normalization is intentionally not performed; backend-compatible ASCII grammar",()=>{
  assert.equal(validEnvironmentName("A"+"1".repeat(63)),true);
  for (const invalid of ["","_bad","-bad","Global","gLoBaL"," leading","trailing ","a.b","a\n","a\r","A\\B","a:b","A".repeat(65),"é",null]) {
    assert.equal(validEnvironmentName(invalid),false,invalid);
  }
});
test("one runtime-scope default never leaks into another; snapshots are independent",()=>{
  assert.equal(scopeFor("linux","flatpak"),"flatpak-host");
  assert.equal(scopeFor("linux","native"),"linux");
  assert.equal(scopeFor("windows","native","wsl2"),"wsl2");
  assert.equal(scopeFor("windows","native","native"),"windows-native");
  assert.equal(scopeFor("macos","native"),null);
  const root={dataset:{}}, writes=[];
  const prefs=createPreferences({root,storage:{getItem:key=>{
    assert.equal(key,preferencesKey);
    return serialized({...base,motion:"reduced",reportWrap:"scroll",plans:{linux:plan}});
  },setItem:(...args)=>writes.push(args)}});
  assert.deepEqual(root.dataset,{preferenceMotion:"reduced",preferenceReportWrap:"scroll"});
  const got=prefs.defaultsFor("linux");
  got.installTarget.name="Mutated";
  assert.deepEqual(prefs.defaultsFor("linux"),plan);
  for (const scope of ["flatpak-host","wsl2","windows-native",null]) {
    assert.deepEqual(prefs.defaultsFor(scope),{verifyMode:"core",benchmarkName:"gpu-capability",installTarget:{kind:"managedGlobal"}});
  }
  assert.equal(writes.length,0,"Opening settings never rewrites storage or takes action.");
});
test("denied or malformed reads keep defaults without silently deleting stored data",()=>{
  for (const getItem of [()=>"{broken",()=>{throw Error("Storage denied");}]) {
    const root={dataset:{}},writes=[];
    const prefs=createPreferences({root,storage:{getItem,setItem:(...args)=>writes.push(args)}});
    assert.deepEqual(prefs.snapshot(),base);
    assert.equal(root.dataset.preferenceMotion,"system");
    assert.equal(writes.length,0);
  }
});
