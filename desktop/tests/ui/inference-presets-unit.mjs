import assert from "node:assert/strict";
import {test} from "node:test";
import {createPresetStorage,makePreset,presetCapacity,presetKey,presetRuntimeError,restoredPreset} from "../../ui/inference-presets.mjs";
const digits=(digit,n)=>digit.repeat(n);
const model={label:"owner/local-model",revision:digits("b",40),variantId:"variant-"+digits("c",64),id:"gguf-"+digits("c",64)};
const artifact={backend:"rustyLlama",state:"available",provenance:{revision:digits("a",40),version:"Pinned runtime",artifactSha256:digits("f",64),verification:"pinnedArtifact"},
  options:[{key:"contextSize",min:1,max:8192},{key:"cpuThreads",min:1,max:8},{key:"gpuLayers",min:0,max:512}]};
function local() {
  let value=null;
  return {getItem(key){assert.equal(key,presetKey);return value;},setItem(key,raw){assert.equal(key,presetKey);value=raw;},
    contents(){return value;}};
}
const preset=(name="Session A",settings={contextSize:2048,gpuLayers:0,cpuThreads:4})=>makePreset(name,artifact,model,settings);
test("explicit save survives fresh storage contexts; no extra fields or cached handles are written",()=>{
  const data=local();
  const first=createPresetStorage(data);
  assert.equal(first.save(preset()),"");
  const raw=JSON.parse(data.contents());
  assert.deepEqual(raw.presets[0].model,{repo:model.label,revision:model.revision,variantId:model.variantId});
  assert.deepEqual(raw.presets[0].settings,{contextSize:2048,gpuLayers:0,cpuThreads:4});
  assert.equal(Object.hasOwn(raw.presets[0],"promptFormat"),false);
  assert.equal(data.contents().includes(model.id),false);
  assert.deepEqual(createPresetStorage(data).read().records,[preset()]);
  assert.match(first.save(preset("session a")),/already used/);
});
test("enforces local record capacity, and explicitly reviewed removal frees a slot",()=>{
  const data=local(),store=createPresetStorage(data);
  for(let index=0;index<presetCapacity;index++)assert.equal(store.save(preset("s"+index)),"");
  const full=data.contents();
  assert.match(store.save(preset("Overflow")),/Remove a preset/);
  assert.equal(data.contents(),full);
  assert.equal(store.remove(preset("s0")),"");
  assert.equal(store.save(preset("Replacement")),"");
  assert.match(store.remove(preset("Replacement",{cpuThreads:3})),/changed after review/);
  assert.equal(store.read().records.length,presetCapacity);
});
test("preserves unknown versions, corrupt records, and write failures",()=>{
  for(const raw of ["broken JSON",JSON.stringify({version:2,presets:[]}),JSON.stringify({version:1,presets:[{...preset(),prompt:"not a preset"}]}),
    JSON.stringify({version:1,presets:[preset(),preset("sESSION a")]}),"a".repeat(13*1024)]){
    const data=local();
    data.setItem(presetKey,raw);
    const fresh=createPresetStorage(data);
    assert.match(fresh.read().error,/could not be read/);
    assert.match(fresh.save(preset()),/not overwritten/);
    assert.match(fresh.remove(preset()),/not overwritten/);
    assert.equal(data.contents(),raw);
  }
  const unavailable=createPresetStorage({getItem:()=>null,setItem:()=>{throw Error("Denied");}});
  assert.match(unavailable.save(preset()),/unavailable/);
  assert.deepEqual(unavailable.read().records,[]);
  assert.equal(preset("<b>Unsafe</b>"),null);
  assert.equal(preset("bad\nname"),null);
  assert.equal(preset("Invalid",{gpuLayers:513}),null);
  assert.equal(preset("Invalid",{argv:["--flag"]}),null);
  assert.equal(preset("Invalid",{promptFormat:"chatMl"}),null);
});
test("read-only name admission shares the final fresh storage rules without reserving or overwriting",()=>{
  let raw=null,writes=0,denied=false;
  const storage=createPresetStorage({
    getItem(){if(denied)throw Error("Denied");return raw;},
    setItem(_key,value){++writes;raw=value;}
  });
  const external=names=>JSON.stringify({version:1,presets:names.map(name=>preset(name))});
  for (const [initial,flag,name,problem] of [
    [external(["Existing"]),false,"eXISTING",/already used/],
    [external(Array.from({length:presetCapacity},(_,i)=>"Choice "+i)),false,"Free name",/slots are used/],
    ["broken JSON",false,"Free name",/could not be read/],
    [null,true,"Free name",/unavailable/],
    [null,false,"<invalid>",/do not identify a valid/]
  ]) {
    raw=initial;denied=flag;
    const check=storage.checkSave(name);
    assert.match(check.error,problem);
    assert.equal(storage.save(preset(name)),check.error);
    assert.equal(raw,initial);
    assert.equal(writes,0);
  }
  raw=null;denied=false;
  assert.equal(storage.checkSave("Racing Name").error,"");
  assert.equal(raw,null);
  raw=external(["racing name"]);
  const revised=raw;
  assert.match(storage.save(preset("Racing Name")),/already used/);
  assert.equal(raw,revised);
  assert.equal(writes,0);
  assert.equal(storage.save(preset("Another name")),"");
  assert.deepEqual(storage.read().records,[preset("racing name"),preset("Another name")]);
  assert.equal(writes,1);
});
test("rejects stale runtime, CPU capacity, target and immutable model identity without substitutes",()=>{
  const input=preset();
  assert.deepEqual(restoredPreset(input,"linux",[artifact],model).settings,preset().settings);
  assert.match(restoredPreset(input,"flatpak",[artifact],model).error,/native Linux/);
  assert.match(restoredPreset(input,"linux",[{...artifact,state:"detected"}],model).error,/exact saved runtime/);
  assert.match(restoredPreset(input,"linux",[{...artifact,provenance:{...artifact.provenance,revision:digits("f",40)}}],model).error,/exact saved runtime/);
  assert.match(restoredPreset(input,"linux",[{...artifact,provenance:{...artifact.provenance,artifactSha256:digits("e",64)}}],model).error,/exact saved runtime/);
  const constrained={...artifact,options:[{key:"contextSize",min:1,max:8192},{key:"gpuLayers",min:0,max:512},{key:"cpuThreads",min:1,max:2}]};
  assert.match(restoredPreset(input,"linux",[constrained],model).error,/CPU thread count/);
  assert.match(restoredPreset(input,"linux",[artifact],{...model,revision:digits("d",40)}).error,/revision and variant/);
  assert.match(restoredPreset(input,"linux",[artifact],{...model,variantId:"variant-"+digits("d",64)}).error,/revision and variant/);
});

test("runtime precheck needs no model and preserves exact numeric choices",()=>{
  const exact=preset("Pinned limits",{contextSize:2048,gpuLayers:0,cpuThreads:8});
  assert.equal(presetRuntimeError(exact,"linux",artifact),"");
  const reduced={...artifact,options:artifact.options.map(option=>option.key==="cpuThreads"?{...option,max:4}:option)};
  assert.match(presetRuntimeError(exact,"linux",reduced),/CPU thread count/);
  assert.match(restoredPreset(exact,"linux",[reduced],null).error,/CPU thread count/,
    "A known invalid runtime option is reported before any model-dependent validation.");
  const mismatched={...reduced,provenance:{...artifact.provenance,artifactSha256:digits("e",64)}};
  assert.match(presetRuntimeError(exact,"linux",mismatched),/exact saved runtime/);
  assert.match(presetRuntimeError(exact,"wsl2",artifact),/native Linux/);
  assert.match(restoredPreset(exact,"linux",[artifact],null).error,/exact saved model/);
  assert.deepEqual(exact.settings,{contextSize:2048,gpuLayers:0,cpuThreads:8});
});
