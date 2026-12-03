import test from "node:test";
import assert from "node:assert/strict";
import {matchesFormat} from "../../ui/model-catalog.mjs";
import {comparisonFacts,renderComparison} from "../../ui/model-compare.mjs";

const zero="variant-"+"0".repeat(64), one="variant-"+"1".repeat(64), revision="1".repeat(40);
const model={repo:"fixture/public",revision,access:"public",license:"apache-2.0",variants:[
  {id:one,label:"Larger & one",bytes:101,downloadable:true,files:[{name:"large/Larger.gguf",bytes:101}]},
  {id:zero,label:"Small <Q>",bytes:4,downloadable:true,files:[{name:"small/Small.gguf",bytes:4}]}
]};
const raw={repo:model.repo,revision,packaging:"nativeLinux",capacity:{basis:"systemAndProcessLimit",planningBytes:20},variants:[
  {variantId:one,weightBytes:101,ramFloorBytes:150,downloadable:true},
  {variantId:zero,weightBytes:4,ramFloorBytes:12,downloadable:true},
]};
const size=x=>x+" bytes";
test("format filters only metadata returned, never assumes a runnable model",()=>{
  assert.ok(matchesFormat({format:"unknown"},"all"));assert.ok(matchesFormat({format:"gguf"},"gguf"));
  assert.ok(!matchesFormat({format:"unknown"},"gguf"));assert.ok(!matchesFormat({format:"safetensors"},"gguf"));
});
test("comparison rejects wrong revisions, duplicate/foreign IDs, sizes and illicit eligibility",()=>{
  for(const change of [
    {revision:"2".repeat(40)}, {capacity:{basis:"unavailable",planningBytes:1}},
    {variants:[raw.variants[0],raw.variants[0]]}, {variants:[{...raw.variants[0],weightBytes:1},raw.variants[1]]},
    {capacity:{basis:"hostAvailable",planningBytes:-1}},{packaging:"unknown"},
    {variants:[{...raw.variants[0],ramFloorBytes:1},raw.variants[1]]},
  ]) assert.throws(()=>comparisonFacts({...raw,...change},model));
  assert.throws(()=>comparisonFacts(raw,{...model,access:"gated"}));
});
test("capacity filters are opt-in, size-only suggestions are escaped and unmeasured targets are not ranked",()=>{
  const facts=comparisonFacts(raw,model);
  assert.equal(facts.rows[0].id,zero);
  const all=renderComparison({facts},size,"all"),within=renderComparison({facts},size,"within");
  assert.match(all,/Small &lt;Q&gt;/);assert.doesNotMatch(all,/Small <Q>/);assert.match(all,/Larger &amp; one/);
  assert.match(within,/Smallest listed file size among the shown variants within this estimate/);
  assert.doesNotMatch(within,/Larger &amp; one/);
  assert.match(all,/estimated available host RAM and visible cgroup headroom was 20 bytes/);
  assert.match(all,/4 bytes total listed file size · 12 bytes estimated RAM/);
  assert.match(all,/Full file sizes are not the amount left to download after local files or resumable data/);
  assert.doesNotMatch(all,/free system RAM|process allowance|bounded subset|data-model-action="(?:review|download)/);
  for(const p of ["offlineFlatpak","noManagedLlamaAdapter"]){
    const limited=renderComparison({facts:comparisonFacts({...raw,packaging:p},model)},size,"all");
    assert.doesNotMatch(limited,/smallest listed file size/i);assert.match(limited,/not a launch option|cannot download/);
  }
  const unknown=renderComparison({facts:comparisonFacts({...raw,capacity:{basis:"unavailable",planningBytes:null}},model)},size,"all");
  assert.match(unknown,/No variant is recommended/);assert.match(unknown,/disabled/);assert.match(unknown,/Larger &amp; one/);
});

test("partial results tell users a smaller omitted listing was not compared",()=>{
  const facts=comparisonFacts(raw,{...model,truncated:true});
  const view=renderComparison({facts},size,"within");
  assert.match(view,/Only a bounded subset of this revision’s variants is shown. Other variants were not compared\./);
  assert.match(view,/Smallest listed file size among the shown variants/);
  const host=comparisonFacts({...raw,capacity:{basis:"hostAvailable",planningBytes:20}},model);
  assert.match(renderComparison({facts:host},size,"all"),/Estimated available host RAM was 20 bytes\. Cgroup headroom was not included/);
});

test("same-size variants are not ranked and ambiguous names retain escaped native identities",()=>{
  const duplicate=(id,path)=>({id,label:"Same <Q>",bytes:4,downloadable:true,files:[{name:path,bytes:4}]});
  const tiedRaw={...raw,variants:raw.variants.map(row=>({...row,weightBytes:4,ramFloorBytes:12}))};
  const tied={...model,variants:[duplicate(one,"path-b/Same.gguf"),duplicate(zero,'path-a/&"Same.gguf')]};
  const view=renderComparison({facts:comparisonFacts(tiedRaw,tied)},size,"within");
  assert.match(view,/2 shown variants share the smallest listed file size within this estimate \(4 bytes\)\. Compare their pinned files; none is preferred\./);
  assert.doesNotMatch(view,/Smallest listed file size among/);
  assert.ok(view.includes('<strong>Same &lt;Q&gt; — path-a/&amp;&quot;Same.gguf</strong>'));
  assert.ok(view.includes('data-model-id="'+zero+'" aria-label="Inspect Same &lt;Q&gt; — path-a/&amp;&quot;Same.gguf"'));
  assert.ok(view.includes('data-model-id="'+one+'" aria-label="Inspect Same &lt;Q&gt; — path-b/Same.gguf"'));
  const samePath={...model,variants:[duplicate(one,"PATH/Same.gguf"),duplicate(zero,"path/Same.gguf")]};
  const fallback=renderComparison({facts:comparisonFacts(tiedRaw,samePath)},size,"all");
  for(const id of [one,zero])assert.ok(fallback.includes('aria-label="Inspect Same &lt;Q&gt; — '+id+'"'));
  const distinctEligible={...tiedRaw,variants:[tiedRaw.variants[0],{...tiedRaw.variants[1],ramFloorBytes:21}]};
  assert.match(renderComparison({facts:comparisonFacts(distinctEligible,tied)},size,"all"),
    /Smallest listed file size among the shown variants within this estimate: Same &lt;Q&gt; — path-b\/Same.gguf/);
});

test("unknown browse metadata and an occupied capacity worker do not misreport a result",()=>{
  const browse={...model,variants:[model.variants[0],
    {...model.variants[1],files:[{name:"small/Small.gguf",bytes:0}],bytes:0,downloadable:false}]};
  const report={...raw,variants:[raw.variants[0],{...raw.variants[1],weightBytes:0,downloadable:false}]};
  const view=renderComparison({facts:comparisonFacts(report,browse)},size,"all");
  assert.match(view,/Full listed file size unavailable<\/p><small>Browse only/);
  assert.doesNotMatch(view,/0 bytes total listed file size/);
  const busy=renderComparison({error:"busy"},size,"all");
  assert.match(busy,/Another local memory check is still running\. Refresh after it finishes\. No file was selected\./);
  assert.match(busy,/data-model-action="compare-refresh"/);
  assert.doesNotMatch(busy,/smallest|compare-select|download/i);
});

test("exact byte counts are used only when unequal file sizes round to the same label",()=>{
  const entries=[
    {id:zero,label:"Model A",bytes:909_901},
    {id:one,label:"Model B",bytes:909_902},
    {id:"variant-"+"2".repeat(64),label:"Model C",bytes:2_000_000}
  ];
  const snapshot={...model,variants:entries.map(v=>({...v,files:[{name:v.id+".gguf",bytes:v.bytes}],downloadable:true}))};
  const report={...raw,capacity:{basis:"hostAvailable",planningBytes:2_500_000},variants:entries.map(v=>({
    variantId:v.id,weightBytes:v.bytes,ramFloorBytes:v.bytes+10_000,downloadable:true
  }))};
  const rounded=bytes=>bytes<1_000_000?"0.9 MB":bytes<2_500_000?"2.0 MB":"2.5 MB";
  const exact=bytes=>rounded(bytes)+" ("+bytes+" bytes)";
  const view=renderComparison({facts:comparisonFacts(report,snapshot)},rounded,"all",exact);
  assert.ok(view.includes("0.9 MB (909901 bytes) total listed file size"));
  assert.ok(view.includes("0.9 MB (909902 bytes) total listed file size"));
  assert.ok(view.includes("2.0 MB total listed file size"));
  assert.doesNotMatch(view,/2.0 MB \(2000000 bytes\)/);
  assert.match(view,/Smallest listed file size among the shown variants within this estimate: Model A \(0.9 MB \(909901 bytes\)\)/);
  assert.doesNotMatch(view,/variants share the smallest/);
});
