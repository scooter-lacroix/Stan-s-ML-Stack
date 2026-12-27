import {chapter} from "./workbench.mjs";
import {esc} from "./text.mjs";
import {verifiedContextHint,verifiedOptimizationHint} from "./model-context-handoff.mjs";

export const matchesFormat=(item,filter)=>filter==="all"||item.format===filter;
const publishers = Object.freeze({any:"All publishers",unsloth:"Unsloth",bartowski:"bartowski"});
const starterSearch=Object.freeze({query:"SmolLM2-135M-Instruct-GGUF",publisher:"bartowski"});
const routes = new Set(["models","marketplace"]);
const tabs = new Set(["installed","downloads"]);
const formats = Object.freeze({gguf:"GGUF",safetensors:"Safetensors",unknown:"Format not reported"});
const accessLabels = Object.freeze({public:"Public",gated:"Requires publisher access",unverified:"Access not confirmed"});
const storageNames=Object.freeze({appLocalData:"This app’s Windows Local AppData",appUserData:"This app’s Linux user data"});
const phases = Object.freeze({downloading:"Downloading files",verifying:"Checking file integrity",complete:"Finalizing local record"});
const cancelFeedback=Object.freeze({
  accepted:"Cancel requested; waiting for the runtime.",
  refused:"The runtime did not accept cancellation. The transfer may already be finishing.",
  unknown:"Cancellation could not be confirmed. The transfer may still be running.",
  refusedAfterUnknown:"The runtime did not accept this retry. The earlier cancellation request is still unconfirmed."
});
const failures = Object.freeze({
  cancelled:"Download canceled. Review the same files again to check whether a saved partial can resume.",
  verifyCancelled:"File check canceled. No new verification was recorded.",
  verifyDeadline:"The file check reached its time limit. No new verification was recorded.",
  integrity:"A file did not match its reviewed digest. It cannot be used. Review the pinned source and try again.",
  format:"A file is not the reviewed GGUF format. It cannot be used here.",
  offlineSandbox:"This offline Flatpak does not connect to Hugging Face. Use the native Linux package for online discovery and downloads.",
  network:"The connection stopped. Review the same files again to check whether they can resume.",
  gated:"The publisher restricts access. Desktop cannot request access or accept the publisher’s terms for you.",
  access:"Public access to these files could not be confirmed. Desktop does not send credentials.",
  diskSpace:"There is not enough free storage. Free space or choose a smaller variant, then review again.",
  identity:"The approved file or source changed. Inspect the repository and review the exact revision again.",
  redirect:"The source returned a download location outside the allowed providers. Nothing was accepted from it.",
  rangeNotVerified:"The server did not prove the requested resumable range. Review the exact files again.",
  reviewRequired:"Open the exact file variant and review it again before proceeding.",
  rateLimit:"Hugging Face is limiting requests. Wait and then try again.",
  browseOnly:"This listing can be inspected but cannot be managed as a local download.",
  query:"Enter a shorter model name or choose a publisher. Search text is limited to 96 UTF-8 bytes.",
  busy:"Finish or cancel the active model operation first.",
  storage:"The private model store could not be read safely. No existing model was overwritten."
});
const planningLabels=Object.freeze({hostAvailable:"Estimated available host RAM",systemAndProcessLimit:"Estimated available RAM within visible cgroup limits",unavailable:"Planning RAM (limits not measured)"});
const memoryComparisons = Object.freeze({unverified:"No capacity measurement",
  belowEstimate:"Reported capacity is below the estimated floor",
  aboveEstimate:"Reported capacity meets the estimated floor; fit is still unverified"});
const runtimeLabels = Object.freeze({
  unverifiedFormat:"The current metadata does not establish a managed GGUF variant.",
  rustyLlamaCandidate:"Candidate for the verified Rusty Llama runtime. This model has not been run.",
  rustyLlamaNotVerified:"Rusty Llama was not verified for this session. Check runtime setup before trying this model."
});
const listLimit = 128;
const ownedPageSize = 24;
const legacyOwnedLimit = 512;
const repoPattern = /^[a-zA-Z0-9][\w.-]{0,95}\/[a-zA-Z0-9][\w.-]{0,95}$/u;
const revisionPattern = /^[a-f0-9]{40}$/u;
const shaPattern = /^[a-f0-9]{64}$/u;
const verifyIdPattern = /^[a-f0-9]{32}$/u;
const handlePattern = /^gguf-[a-f0-9]{64}$/u;
const reviewPattern = /^review-[a-f0-9]{64}$/u;
const variantPattern = /^variant-[a-f0-9]{64}$/u;
const contexts = Object.freeze([512,1024,2048,4096,8192,16384,32768]);
const defaultContextTokens=4096;
const byteCount = value=>Number.isSafeInteger(value)&&value>=0;
const cleanText = (value,max=160) => typeof value==="string" && value.length<=max
  && !/[\p{Cc}\u202a-\u202e\u2066-\u2069]/u.test(value) ? value.trim() : "";
function size(value) {
  if (!byteCount(value)) return "Not measured";
  if (value < 1024) return value+" B";
  for (const [base,unit] of [[1024**4,"TiB"],[1024**3,"GiB"],[1024**2,"MiB"],[1024,"KiB"]]) {
    if (value>=base) return (value/base).toFixed(value/base<10?2:1)+" "+unit;
  }
}
const exactSize = value=>byteCount(value)&&value>=1024 ? size(value)+" ("+value.toLocaleString()+" bytes)" : size(value);
function requireFacts(condition) {
  if (!condition) throw new Error("Invalid model facts");
}
function identity(value) {
  const repo=cleanText(value?.repo,193);
  requireFacts(repoPattern.test(repo));
  const namespace=repo.split("/")[0];
  const publisher=namespace==="unsloth"||namespace==="bartowski"?namespace:"other";
  requireFacts(value.publisher==null||value.publisher===publisher);
  return {repo,publisher,namespace,license:cleanText(value.license,100)||null};
}
function listing(value) {
  const base=identity(value);
  return {...base,format:Object.hasOwn(formats,value.format)?value.format:"unknown",
    access:Object.hasOwn(accessLabels,value.access)?value.access:"unverified",
    downloads:byteCount(value.downloads)?value.downloads:null};
}
function asset(value) {
  requireFacts(variantPattern.test(value?.id??"")&&value?.format==="gguf"&&byteCount(value.bytes)
    &&Array.isArray(value.files)&&value.files.length<=64);
  const files=value.files.map(file=>{
    const name=cleanText(file?.name,240);
    requireFacts(name&&!name.includes("\\") && name.split("/").every(segment=>segment&&segment!=="."&&segment!=="..")
      &&byteCount(file.bytes));
    return {name,bytes:file.bytes,sha256:shaPattern.test(file.sha256??"")?file.sha256:null};
  }).sort((a,b)=>a.name<b.name?-1:a.name>b.name?1:0);
  const pinned=files.length>0&&files.every(file=>file.sha256!==null)
    &&new Set(files.map(file=>file.name)).size===files.length
    &&files.reduce((bytes,file)=>bytes+file.bytes,0)===value.bytes;
  return {id:value.id,label:cleanText(value.label,160)||value.id,format:"gguf",bytes:value.bytes,
    quantization:cleanText(value.quantization,65)||null,files,pinned,
    downloadable:value.downloadable===true&&pinned,reason:cleanText(value.reason,220),
    architecture:cleanText(value.architecture,65),contextLength:byteCount(value.contextLength)?value.contextLength:null,
    parameters:byteCount(value.parameters)?value.parameters:null};
}
function inspected(value,repo) {
  const base=listing(value);
  requireFacts(base.repo===repo&&revisionPattern.test(value.revision??"")&&Array.isArray(value.variants)
    &&value.variants.length<=listLimit);
  const variants=value.variants.map(asset);
  requireFacts(new Set(variants.map(file=>file.id)).size===variants.length);
  return {...base,revision:value.revision,baseModel:cleanText(value.baseModel,193),variants,truncated:value.truncated===true};
}
function owned(value) {
  const base=identity(value);
  requireFacts(handlePattern.test(value.handle??"")&&revisionPattern.test(value.revision??""));
  const variant=asset(value.variant);
  requireFacts(base.license&&variant.pinned&&value.handle==="gguf-"+variant.id.slice(8)
    &&(value.integrity==="verified"||value.integrity==="notChecked"));
  return {...base,handle:value.handle,revision:value.revision,variant,integrity:value.integrity};
}
// A local planning witness is optional: older/non-Linux file-check replies
// remain valid file proofs. Do not accept an inconsistent or stale estimate.
export function verifiedLocalPlanning(value,item) {
  if (!value||typeof value!=="object"||Array.isArray(value)||!item?.variant||
    value.modelFileBytes!==item.variant.bytes||!byteCount(value.modelFileBytes)) return null;
  const floor=value.modelFileBytes+Math.floor(value.modelFileBytes/5)+512*1024*1024;
  const limit=value.declaredContextTokens,kv=value.logicalFp16KvBytesPerToken,cap=value.capacity;
  if(!byteCount(floor)||value.provisionalFileFloorBytes!==floor||
    !(limit===null||Number.isInteger(limit)&&limit>0&&limit<=2147483647)||
    typeof value.contextAmbiguous!=="boolean"||(value.contextAmbiguous&&limit!==null)||
    !(kv===null||byteCount(kv)&&kv>0)||
    !cap||typeof cap!=="object"||Array.isArray(cap)||typeof cap.basis!=="string"||!Object.hasOwn(planningLabels,cap.basis)||
    !(cap.basis==="unavailable"?cap.planningBytes===null:byteCount(cap.planningBytes))||
    !Array.isArray(value.choices))return null;
  const expected=limit!==null&&kv!==null&&!value.contextAmbiguous
    ?contexts.filter(n=>n<=limit):[];
  if(value.choices.length!==expected.length)return null;
  let largest=null;const choices=[];
  for(const [index,tokens] of expected.entries()){
    const raw=value.choices[index],logical=kv*tokens,budget=floor+logical;
    if(!byteCount(logical)||!byteCount(budget)||!raw||raw.contextTokens!==tokens||
      raw.logicalFp16KvBytes!==logical||raw.illustrativeCpuBudgetBytes!==budget)return null;
    if(cap.planningBytes!==null&&budget<=cap.planningBytes)largest=tokens;
    choices.push({contextTokens:tokens,logicalFp16KvBytes:logical,illustrativeCpuBudgetBytes:budget});
  }
  if(value.largestListedWithinBudget!==largest)return null;
  return {declaredContextTokens:limit,contextAmbiguous:value.contextAmbiguous,
    logicalFp16KvBytesPerToken:kv,modelFileBytes:value.modelFileBytes,provisionalFileFloorBytes:floor,
    capacity:{basis:cap.basis,planningBytes:cap.planningBytes},choices,largestListedWithinBudget:largest};
}


function localPlanningMarkup(plan,handle=null) {
  if(!plan)return "";
  const limit=plan.declaredContextTokens===null?(plan.contextAmbiguous?"Conflicting declaration":"Not declared in verified GGUF")
    :plan.declaredContextTokens.toLocaleString()+" tokens";
  const cap=plan.capacity.planningBytes;
  const rows=plan.choices.length?facts(plan.choices.map(row=>[
    row.contextTokens.toLocaleString()+" tokens",
    "Raw FP16 K/V "+size(row.logicalFp16KvBytes)+" · budget "+size(row.illustrativeCpuBudgetBytes)+" · "+
    (cap===null?"Unknown reading":row.illustrativeCpuBudgetBytes>cap?"Above reading":"Within reading")
    +(handle?'<div><button type="button" class="button ghost" data-model-action="plan-context" data-model-id="'+esc(handle)
      +'" data-model-context="'+row.contextTokens+'">Review '+row.contextTokens+' tokens in Services</button></div>':"")])):"";
  return facts([["Declared GGUF context",esc(limit)],["Verified model file bytes",size(plan.modelFileBytes)],
    [planningLabels[plan.capacity.basis],size(cap)]])
    +'<p class="quiet">From that file check and one local memory reading taken at the time. The declared context is not tested runtime capacity.</p>'
    +(plan.logicalFp16KvBytesPerToken!==null?'<p>Logical FP16 K/V for one stream: '+size(plan.logicalFp16KvBytesPerToken)
        +' per token, all declared layers.</p>':'<p>Complete uniform attention geometry could not be established. Context memory planning is unavailable.</p>')
    +(rows?'<p><strong>Illustrative CPU planning, not measured fit</strong></p>'+rows:"")
    +(plan.largestListedWithinBudget!==null?'<p>Largest listed context within the illustrative budget: <strong>'+plan.largestListedWithinBudget.toLocaleString()
      +' tokens</strong>. This is not a fit guarantee or a launch setting.</p>'
      :rows&&cap!==null?'<p>None of the listed choices is within the illustrative budget for this reading.</p>':"")
    +'<p class="quiet">The provisional budget adds 20% and 512 MiB to file bytes plus raw FP16 K/V. Files are not resident RAM. Alignment, allocator peaks, cache precision, runtime settings, GPU offload and actual generation are untested. Recheck before launch; nothing was applied.</p>';
}

function ownedPage(value,cursor) {
  const legacy=Array.isArray(value);
  const raw=legacy ? value : value?.items;
  requireFacts(Array.isArray(raw)&&raw.length<=(legacy?legacyOwnedLimit:ownedPageSize));
  const items=raw.map(owned);
  requireFacts(new Set(items.map(item=>item.handle)).size===items.length);
  if (legacy) {
    items.sort((a,b)=>a.handle<b.handle?-1:a.handle>b.handle?1:0);
    const remaining=cursor ? items.filter(item=>item.handle>cursor) : items;
    const page=remaining.slice(0,ownedPageSize);
    return {items:page,next:remaining.length>ownedPageSize?page.at(-1).handle:null,
      legacyLimit:items.length===legacyOwnedLimit};
  }
  requireFacts(items.every((item,index)=>item.handle>(index===0?(cursor??""):items[index-1].handle)));
  const next=value.nextCursor;
  requireFacts(next===null || items.length===ownedPageSize&&next===items.at(-1).handle);
  return {items,next,legacyLimit:false};
}
function sameAsset(left,right) {
  return left.id===right.id&&left.bytes===right.bytes&&left.files.length===right.files.length
    &&left.files.every((file,index)=>{
      const other=right.files[index];
      return file.name===other.name&&file.sha256===other.sha256&&file.bytes===other.bytes;
    });
}
function sameOwnedRecord(left,right) {
  return left===right || left.handle===right.handle&&left.repo===right.repo&&left.revision===right.revision&&
    left.license===right.license&&sameAsset(left.variant,right.variant);
}
// Compare only after an explicit local file verification. A download-only
// receipt has no planning field. A checked record may have unknown or
// malformed planning metadata, which is never turned into an estimate.
function comparisonEvidence(item,proof) {
  if(!verifiedOptimizationHint(item)||proof?.status!=="verified"||
     !Object.hasOwn(proof,"localPlanning")||!proof.item)return null;
  try {if(!sameOwnedRecord(proof.item,item))return null;}
  catch{return null;}
  return {item,proof};
}
const comparisonLimit=4;
const allowanceMiB=1024**2;
export function hypotheticalAllowance(text) {
  if(text==="")return {kind:"none",bytes:null};
  if(typeof text!=="string"||!/^[1-9][0-9]{0,9}$/u.test(text)||String(Number(text))!==text||
     !byteCount(Number(text)*allowanceMiB))return {kind:"invalid",bytes:null};
  return {kind:"manual",bytes:Number(text)*allowanceMiB};
}
export function commonContextPlanning(entries,tokens,manual) {
  if(!Array.isArray(entries)||entries.length<2||entries.length>comparisonLimit||!contexts.includes(tokens))return null;
  const evidence=entries.map(entry=>comparisonEvidence(entry?.item,entry?.proof));
  if(evidence.some(row=>!row)||new Set(evidence.map(row=>row.item.handle)).size!==evidence.length)return null;
  const allowance=hypotheticalAllowance(manual);
  return {contextTokens:tokens,allowance,rows:evidence.map(({item,proof})=>{
    const plan=verifiedLocalPlanning(proof.localPlanning,item);
    const choice=plan?.choices.find(row=>row.contextTokens===tokens);
    const reason=!plan?"planningUnavailable":plan.contextAmbiguous?"ambiguousContext":
      plan.declaredContextTokens===null?"unknownContext":tokens>plan.declaredContextTokens?"aboveDeclaredContext":
      !choice?"unknownGeometry":null;
    return {item,declaredContextTokens:plan?.declaredContextTokens??null,reason,
      logicalFp16KvBytes:choice?.logicalFp16KvBytes??null,
      illustrativeCpuBudgetBytes:choice?.illustrativeCpuBudgetBytes??null,
      allowanceRelation:choice&&allowance.kind==="manual"
        ?choice.illustrativeCpuBudgetBytes<=allowance.bytes?"withinAllowance":"aboveAllowance":null};
  })};
}
// State belongs to the exact current page/visit; no saved comparison, runtime
// choice, capacity read or IPC is associated with these controls.
export function createCommonContextSelection() {
  let entries=[],selected=new Set(),context="",manual="";
  function reset() {selected.clear();context="";manual="";}
  function reconcile(current) {
    let next=Array.isArray(current)&&current.length<=ownedPageSize
      ?current.map(row=>comparisonEvidence(row?.item,row?.proof)).filter(Boolean):[];
    if(next.length<2||new Set(next.map(row=>row.item.handle)).size!==next.length)next=[];
    const changed=entries.length!==next.length||entries.some((row,index)=>
      row.item!==next[index].item||row.proof!==next[index].proof);
    if(changed){reset();entries=next;}
    return changed;
  }
  function toggle(handle,checked) {
    if(typeof checked!=="boolean"||!entries.some(row=>row.item.handle===handle))return false;
    if(checked){if(selected.size>=comparisonLimit&&!selected.has(handle))return false;selected.add(handle);}
    else selected.delete(handle);
    return true;
  }
  function chooseContext(raw) {
    if(typeof raw!=="string"||(raw!==""&&(!contexts.includes(Number(raw))||String(Number(raw))!==raw)))return false;
    context=raw;return true;
  }
  function setManual(raw) {if(typeof raw!=="string")return false;manual=raw;return true;}
  return {reconcile,toggle,chooseContext,setManual,retire(){entries=[];reset();},
    snapshot(){
      const chosen=entries.filter(row=>selected.has(row.item.handle));
      return {entries:entries.slice(),selected:new Set(selected),context,manual,
        allowance:hypotheticalAllowance(manual),report:commonContextPlanning(chosen,Number(context),manual)};
    }};
}
const comparisonReasonLabels=Object.freeze({
  planningUnavailable:"No usable verified context planning receipt.",
  ambiguousContext:"Conflicting declared context; context memory planning unavailable.",
  unknownContext:"No declared context in the verified files; context memory planning unavailable.",
  aboveDeclaredContext:"Selected context exceeds the declared GGUF context.",
  unknownGeometry:"Complete uniform attention geometry could not be established."
});
export function commonContextMarkup(report) {
  if(!report)return "";
  return '<h3>Illustrative memory at '+report.contextTokens.toLocaleString()+' tokens</h3>'+
    '<p class="quiet">Each row is from its own exact file check. Earlier memory readings are not used or compared. No ranking, measured fit or runtime recommendation.</p>'+
    '<ul class="model-common-context-results">'+report.rows.map(row=>{
      const item=row.item;
      const label=row.reason?'<p class="model-warn">'+esc(comparisonReasonLabels[row.reason])+'</p>':
        facts([["Logical FP16 K/V",exactSize(row.logicalFp16KvBytes)],
          ["Illustrative CPU budget",exactSize(row.illustrativeCpuBudgetBytes)],
          ...(row.allowanceRelation?[["Manual allowance",row.allowanceRelation==="withinAllowance"?"Budget within your hypothetical allowance":"Budget above your hypothetical allowance"]]:[])]);
      return '<li data-model-common-result="'+esc(item.handle)+'"><h4>'+esc(item.repo)+'</h4>'+
        '<p>'+esc(item.variant.label)+'</p>'+
        facts([["Verified file bytes",exactSize(item.variant.bytes)],
          ["Declared GGUF context",row.declaredContextTokens===null?"Not established":row.declaredContextTokens.toLocaleString()+" tokens"],
          ["Pinned revision",code(item.revision)],["Model handle",code(item.handle)]])+label+'</li>';
    }).join("")+'</ul>'+
    '<p class="quiet">The illustrative CPU budget uses the existing file-byte floor (file bytes + floor of 20% + 512 MiB) plus raw FP16 K/V for one stream and all declared layers. Actual resident weights, allocator peaks, cache precision, GPU offload, runtime settings and generation are untested. Your optional allowance is a hypothetical number, not a RAM reading. Nothing is selected for launch or applied.</p>';
}
function commonContextShell() {
  return '<details id="model-common-context" class="model-common-context" hidden>'+
    '<summary>Compare verified models at a context</summary>'+
    '<p>Choose two to four models on this page with an exact file check recorded this session. Select one listed context to compare the planning evidence; nothing will run.</p>'+
    '<fieldset><legend>Models to compare (2–4)</legend><div id="model-common-options"></div></fieldset>'+
    '<div class="model-common-fields"><div><label for="model-common-tokens">Common context</label>'+
    '<select id="model-common-tokens"><option value="">Choose a context</option>'+
    contexts.map(n=>'<option value="'+n+'">'+n.toLocaleString()+' tokens</option>').join("")+'</select></div>'+
    '<div><label for="model-common-allowance">Hypothetical allowance (MiB, optional)</label>'+
    '<input id="model-common-allowance" type="text" inputmode="numeric" maxlength="10" autocomplete="off" aria-describedby="model-common-allowance-note">'+
    '<p id="model-common-allowance-note">Enter your own positive whole number, not measured RAM.</p></div></div>'+
    '<p id="model-common-status" role="status"></p><div id="model-common-result"></div></details>';
}

function reviewFacts(value,target) {
  const base=identity(value);
  const variant=asset(value.variant);
  requireFacts(typeof value.reviewId==="string"&&reviewPattern.test(value.reviewId)&&base.repo===target.repo
    &&value.revision===target.revision&&base.license===target.license&&base.publisher===target.publisher
    &&variant.pinned&&sameAsset(variant,target.variant)&&byteCount(value.requiredBytes)
    &&byteCount(value.resumableBytes)&&value.resumableBytes<=variant.bytes
    &&byteCount(value.freeBytes)&&Object.hasOwn(storageNames,value.storageScope)&&typeof value.owned==="boolean");
  return {...value,...base,variant};
}

const action=(label,key,style="ghost",id="")=>'<button type="button" class="button '+style+'" data-model-action="'+key+'"'
  +(id?' data-model-id="'+esc(id)+'"':'')+'>'+esc(label)+'</button>';
const facts=items=>'<dl class="model-facts">'+items.map(([label,content])=>'<div><dt>'+esc(label)+'</dt><dd>'+content+'</dd></div>').join("")+'</dl>';
const code=value=>'<code>'+esc(value)+'</code>';
const publisherLabel=value=>esc(value.namespace)+(value.publisher!=="other"?' <span class="model-proof">Recognized HF namespace</span>':'');
const scopeCost=asset=>size(asset.bytes);
const failure=(error,fallback)=> typeof error?.code==="string"&&Object.hasOwn(failures,error.code)
  ? failures[error.code] : fallback;
function filesMarkup(variant) {
  if (!variant.files.length) return "";
  return '<details class="model-file-list"><summary>Pinned file details ('+variant.files.length+')</summary><ul>'
    +variant.files.map(file=>'<li><strong>'+esc(file.name)+'</strong><span>'+size(file.bytes)+'</span>'
      +(file.sha256?'<code>SHA-256: '+esc(file.sha256)+'</code>':'<p>SHA-256 not supplied</p>')+'</li>').join("")
    +'</ul></details>';
}
function shell(route) {
  const marketplace=route==="marketplace";
  return chapter(marketplace?"07":"06","Local models",marketplace?"Model marketplace":"Model library",
    marketplace?"Find model weights on Hugging Face. Review exact files before storing them locally."
      :"Use verified downloads or resume a transfer. Storage does not start a model.")
    +'<div class="model-catalog" data-model-route="'+route+'">'
    +(marketplace?'<form class="model-search" data-model-search><div><label for="model-search-query">Search models</label>'
      +'<input type="search" id="model-search-query" name="query" maxlength="96" autocomplete="off" placeholder="e.g. Qwen or Llama"></div>'
      +'<div><label for="model-publisher">Publisher</label><select id="model-publisher" name="publisher">'
      +Object.entries(publishers).map(([id,label])=>'<option value="'+id+'">'+label+'</option>').join("")
      +'</select></div><button class="button primary" type="submit">Find models</button></form>'
      +'<details class="model-file-list" data-model-starter hidden><summary>Small instruction model example</summary>'
      +'<p>Look for '+code(starterSearch.publisher+"/"+starterSearch.query)+' and compare the <strong>Q4_K_M</strong> GGUF file. Review the current license, exact files and storage. A small download does not prove the model fits or runs here.</p>'
      +action("Fill example search","fill-starter","secondary")+'</details>'
      +'<div class="model-cross"><a href="#models">Open model library</a><span>Browsing does not download model files.</span></div>'
      +'<section class="model-columns" aria-label="Marketplace results and model details">'
      +'<div class="model-index" id="model-search-results-region" role="region" aria-labelledby="model-search-heading"><header><h2 id="model-search-heading">Search results</h2>'
      +'<p id="model-search-scope" hidden>Submitted search: <bdi id="model-submitted-query"></bdi> · <span id="model-submitted-publisher"></span></p>'
      +'<div id="model-format-controls" hidden><label for="model-format-filter">Runtime file format</label><select id="model-format-filter"><option value="all">All formats</option><option value="gguf">GGUF</option><option value="safetensors">SafeTensors</option><option value="unknown">Not reported</option></select><small>Filters these results only. GGUF is the Rusty Llama format; SafeTensors is browse only. A Hub tag does not prove that a model runs.</small></div><p id="model-search-status" role="status"></p></header><div id="model-results"></div></div>'
      +'<section class="model-inspector" aria-labelledby="model-details-title" id="model-inspector">'
      +'<header class="model-inspector-head"><p class="eyebrow" id="model-inspector-eyebrow">Model files</p>'
      +'<h2 id="model-details-title" tabindex="-1">Compare a model</h2></header>'
      +'<div class="model-back" hidden>'+action("Back to search results","back")+'</div>'
      +'<div id="model-inspector-body"></div></section></section>'
      :'<div class="model-tabs" role="group" aria-label="Library views">'
      +action("Installed","installed","secondary")+action("Downloads","downloads","secondary")
      +'<a href="#marketplace">Browse marketplace</a></div><section class="model-index" aria-labelledby="model-library-title">'
      +'<header><h2 id="model-library-title" tabindex="-1"></h2><p id="model-store-status" role="status"></p><p id="model-launch-unavailable" class="model-target-note" hidden></p></header>'+commonContextShell()+'<div id="model-library-results"></div></section>')
    +'<section class="model-transfer" id="model-transfer" aria-label="Current model transfer" hidden></section>'
    +'<dialog class="model-review" aria-labelledby="model-review-title" aria-describedby="model-review-intro">'
    +'<h2 id="model-review-title" tabindex="-1">Review model download</h2>'
    +'<p id="model-review-intro">Compare the declared license, exact files and storage requirements before approving.</p>'
    +'<div id="model-review-body"></div>'
    +'<div class="model-review-actions actions"><button type="button" class="button ghost" data-model-action="close-review" autofocus>Cancel</button>'
    +'<button type="button" class="button primary" data-model-action="approve-download" hidden>Download approved files</button></div></dialog></div>';
}

/** Route-scoped UI with a single event-driven native transfer across routes. */
export function createModelCatalog({invoke,channel,announce=()=>{},launchModel,optimizeModel,openLibrary,onActivitySettled=()=>{}}={}) {
  let mounted=null,search=null,inspect=null,operation=null,last=null,approval=null,verification=null;
  const proofs=new Map();
  const commonSelection=createCommonContextSelection(),commonResultMarkup=new WeakMap();
  let commonAvailable=false;
  let installedVisit=null;
  let starterAvailable=false,historyAvailable=false,optimizationAvailable=false,measureVisit=null;
  let launchAvailability=launchModel?true:null,launchReason="";
  const planningMarkupByBody=new WeakMap();
  let query="",publisher="any",tab="installed",results=null,searchError="",table=[],store="idle",storeAttempt=null;
  let libraryPage={cursor:null,history:[],next:null,legacyLimit:false},libraryRetry=null,libraryRefresh=null;
  let selected=null,details=null,variantId="",estimate=null,contextChoice=null;
  let formatFilter="all",comparison=null,capacityFilter="all",compareTools=null;
  const safeCall = (name,args)=>Promise.resolve().then(()=>invoke(name,args));
  const find = selector=>mounted?.node.querySelector(selector);
  const isMarketplace=()=>mounted?.route==="marketplace";
  const ownsMount=()=>mounted!==null&&mounted.hash===location.hash;
  const ownsInstalled=()=>ownsMount()&&mounted.route==="models"&&tab==="installed";
  const currentAsset = ()=>details?.variants.find(variant=>variant.id===variantId);
  const transferBusy = ()=>Boolean(operation||verification);
  const refreshingInstalled=()=>tab==="installed"&&libraryRefresh==="pending";
  const savedModel=()=>last?.kind==="ready"?last.item:null;
  function visibleOwnedModel(handle) {
    if (!ownsMount()||mounted.route!=="models") return null;
    if (tab==="installed") return store==="ready"?table.find(item=>item.handle===handle):null;
    const saved=savedModel();
    return saved?.handle===handle?saved:null;
  }
  function modelProof(item) {
    const proof=proofs.get(item.handle);
    return proof&&sameOwnedRecord(proof.item,item)?proof:null;
  }
  function write(selector,markup) { const node=find(selector); if (node) node.innerHTML=markup; }
  function note(selector,text) { const node=find(selector); if (node&&node.textContent!==text) node.textContent=text; }
  function setHidden(selector,value) { const node=find(selector); if (node&&node.hidden!==value) node.hidden=value; }
  function setDisabled(selector,value) { const node=find(selector); if (node&&node.disabled!==value) node.disabled=value; }


  function comparisonCurrent() {
    return commonAvailable&&ownsInstalled()&&store==="ready"&&!storeAttempt&&libraryRefresh===null&&!transferBusy();
  }
  function retireCommonContext() {
    commonSelection.retire();
    const panel=find("#model-common-context");
    if(!panel||panel.hidden&&!panel.open)return;
    // Only hand off focus owned by this retiring control on the current page.
    if(!panel.hidden&&ownsInstalled()&&panel.contains(document.activeElement))
      find("#model-library-title")?.focus({preventScroll:true});
    panel.open=false;panel.hidden=true;
    write("#model-common-options","");
    write("#model-common-result","");
    const result=find("#model-common-result");
    if(result)commonResultMarkup.delete(result);
    note("#model-common-status","");
  }
  function renderCommonContext() {
    const panel=find("#model-common-context");
    if(!panel)return;
    if(!comparisonCurrent()){retireCommonContext();return;}
    const changed=commonSelection.reconcile(table.map(item=>({item,proof:modelProof(item)})));
    const state=commonSelection.snapshot();
    if(!state.entries.length){retireCommonContext();return;}
    if(changed||panel.hidden){
      if(!panel.hidden&&panel.contains(document.activeElement))
        panel.querySelector("summary")?.focus({preventScroll:true});
      panel.open=false;panel.hidden=false;
      write("#model-common-options",state.entries.map(({item})=>
        '<label class="model-common-option"><input type="checkbox" data-model-common-choice="'+esc(item.handle)+'">'+
        '<span><strong>'+esc(item.repo)+'</strong> · '+esc(item.variant.label)+
        '<small>Model '+esc(item.handle)+'</small></span></label>').join(""));
    }
    const options=find("#model-common-options");
    for(const checkbox of options.querySelectorAll("[data-model-common-choice]")){
      const checked=state.selected.has(checkbox.dataset.modelCommonChoice);
      if(checkbox.checked!==checked)checkbox.checked=checked;
      const disabled=!checked&&state.selected.size===comparisonLimit;
      if(checkbox.disabled!==disabled)checkbox.disabled=disabled;
    }
    const select=find("#model-common-tokens"),allowance=find("#model-common-allowance");
    if(select.value!==state.context)select.value=state.context;
    if(allowance.value!==state.manual)allowance.value=state.manual;
    const invalid=String(state.allowance.kind==="invalid");
    if(allowance.getAttribute("aria-invalid")!==invalid)allowance.setAttribute("aria-invalid",invalid);
    note("#model-common-status",state.selected.size+" of 4 models selected."
      +(state.selected.size<2?" Choose at least two.":!state.context?" Choose a common context.":"")
      +(state.allowance.kind==="invalid"?" Enter a positive whole MiB amount within the supported integer range, or leave it blank. No allowance comparison is shown.":""));
    const result=find("#model-common-result"),markup=commonContextMarkup(state.report);
    if(commonResultMarkup.get(result)!==markup){
      result.innerHTML=markup;commonResultMarkup.set(result,markup);
    }
  }
  function onCommonClick(event) {
    const panel=find("#model-common-context"),options=find("#model-common-options"),target=event.target;
    if(!options?.contains(target))return false;
    // A script's checkbox click() has an untrusted click but can cause the
    // browser to emit trusted input/change notifications by default. Cancel
    // untrusted activation here, including a label's forwarded activation.
    if(!event.isTrusted||!panel?.open||panel.hidden||!comparisonCurrent()){
      event.preventDefault();return true;
    }
    const choice=[...options.querySelectorAll("[data-model-common-choice]")].find(input=>input===target);
    // A genuine label click may use normal browser forwarding to its input.
    if(!choice)return false;
    if(choice.disabled||!commonSelection.toggle(choice.dataset.modelCommonChoice,choice.checked)){
      event.preventDefault();return true;
    }
    renderCommonContext();return true;
  }
  function onCommonChange(event) {
    const panel=find("#model-common-context"),input=event.target;
    if(!panel?.open||panel.hidden||!comparisonCurrent()||!panel.contains(input))return false;
    const options=find("#model-common-options");
    // A checkbox notification corroborates/render-syncs the already admitted
    // click; its trusted flag alone never authorizes a model selection.
    if([...options.querySelectorAll("[data-model-common-choice]")].includes(input)){
      renderCommonContext();return true;
    }
    if(!event.isTrusted)return false;
    if(input===find("#model-common-tokens"))commonSelection.chooseContext(input.value);
    else if(input===find("#model-common-allowance"))commonSelection.setManual(input.value);
    else return false;
    renderCommonContext();return true;
  }

  function resultsMarkup(shown) {
    if (search) return '<p class="model-empty">Searching the Hugging Face catalog…</p>';
    if (searchError) return '<p class="model-empty model-warn">'+esc(searchError)+'</p>';
    if (!results) return '<p class="model-empty">Search by model name or choose a publisher. Inspect a result to compare formats, download size, and access.</p>';
    if (!results.items.length) return '<p class="model-empty">No models matched. Try a shorter name or another publisher.</p>';
    if(!shown.length)return '<p class="model-empty">None of these results has that reported format. Choose all formats to see the original list.</p>';
    return '<ul class="model-results">'+shown.map(item=>'<li><button class="model-result" type="button" data-model-action="inspect" data-model-id="'+esc(item.repo)
      +'" aria-controls="model-inspector" aria-expanded="'+(selected===item.repo)+'"><strong>'+esc(item.repo)
      +'</strong><span>'+publisherLabel(item)+' · '+formats[item.format]+'</span><span>'+esc(accessLabels[item.access])
      +(item.downloads===null?'':' · '+item.downloads.toLocaleString()+' downloads')+'</span></button></li>').join("")+'</ul>';
  }
  function renderResults() {
    if (!isMarketplace()) return;
    const shown=results?.items.filter(item=>matchesFormat(item,formatFilter))??[];
    const submitted=Boolean(search||searchError||results);
    setHidden("#model-search-scope",!submitted);
    const area=find("#model-search-results-region");
    if(submitted){
      note("#model-submitted-query",query?"“"+query+"”":"Any model name");
      note("#model-submitted-publisher",publishers[publisher]);
      if (area&&!area.hasAttribute("aria-describedby")) area.setAttribute("aria-describedby","model-search-scope");
    } else if (area?.hasAttribute("aria-describedby")) area.removeAttribute("aria-describedby");
    setHidden("#model-format-controls",!results?.items.length);
    const selector=find("#model-format-filter");
    if(selector&&selector.value!==formatFilter)selector.value=formatFilter;
    const status=search?"Searching…":searchError?"Search unavailable.":results&&formatFilter!=="all"
      ? shown.length+" of "+results.items.length+" returned listings match this format.":results
      ? results.items.length+" model"+(results.items.length===1?"":"s")+(results.truncated?" shown · refine your search":" found"):"";
    note("#model-search-status",status);
    write("#model-results",resultsMarkup(shown));
  }
  function detailMarkup() {
    if (!selected) return '<p>Choose a result for pinned file variants, access, and an estimated memory budget.</p>';
    if (inspect) return "<p>Checking source details…</p>";
    if (!details) return '<p class="model-warn">Model details are unavailable. Search again or retry the source.</p>'
      +action("Retry model details","inspect","secondary",selected);
    const d=details;
    return (d.variants.length?'<div class="model-variant-control"><label for="model-variant">File variant</label><select id="model-variant">'
        +d.variants.map(v=>'<option value="'+esc(v.id)+'"'+(variantId===v.id?' selected':'')+'>'+esc(v.label)+' · '+size(v.bytes)+'</option>').join("")
        +'</select></div>'+(d.variants.length>1?'<section class="model-comparison" aria-label="Variant comparison"><button class="button secondary" type="button" data-model-action="compare" aria-expanded="false" aria-controls="model-comparison-result">Compare variants for this system</button><div id="model-comparison-result"></div></section>':"")+'<div id="model-variant-detail"></div>':
        '<p class="model-warn">This repository has no managed GGUF variant with known files in this view.</p>')
      +'<details class="model-file-list model-source"><summary>Publisher, license and pinned source</summary>'
      +facts([["Publisher",publisherLabel(d)],["Declared license",esc(d.license||"Not declared")],
        ["Pinned revision",code(d.revision)],["Access",esc(accessLabels[d.access])],
        ...(d.baseModel?[["Card base model",esc(d.baseModel)]]:[])])+'</details>'
      +(d.truncated?'<p class="small-copy">Only a bounded set of variants is shown. Refine your search to compare other repositories.</p>':"");
  }
  function canReview(model,variant) {
    return model?.access==="public"&&Boolean(model.license&&variant?.downloadable);
  }
  // User intent follows one verified repository revision, not the current
  // dropdown instance or any particular quantized file in that revision.
  function contextBelongsTo(model) {
    return Boolean(contextChoice&&model&&contextChoice.repo===model.repo&&contextChoice.revision===model.revision);
  }
  function preferredContext() {
    return contextBelongsTo(details)?contextChoice.tokens:defaultContextTokens;
  }
  function estimateSelection() {
    if (!isMarketplace()) return null;
    const variant=currentAsset(), contextTokens=preferredContext();
    if (!variant||find("#model-variant")?.value!==variant.id||find("#model-context")?.value!==String(contextTokens)) return null;
    return {model:details,variant,contextTokens};
  }
  function sameEstimate(old,current) {
    return Boolean(old&&current&&old.model===current.model&&old.variant===current.variant&&old.contextTokens===current.contextTokens);
  }
  function renderVariant() {
    const variant=currentAsset();
    if (!variant) return;
    const contextTokens=preferredContext(), keepContextOpen=find("#model-context-tools")?.open===true;
    const available=canReview(details,variant);
    const reason=details.access==="gated"?failures.gated
      : details.access!=="public"?"Public file access could not be confirmed."
      : !details.license?"No model license is declared. This download is not available here."
      : !variant.pinned?"Not every file has an exact size and SHA-256 digest. This download is not available here."
      : variant.reason||"This variant cannot be downloaded through Desktop.";
    write("#model-variant-detail",
      '<section class="model-fit" aria-labelledby="model-fit-heading"><header><h3 id="model-fit-heading">Hardware fit</h3><span id="model-fit-context"></span></header>'
      +'<div id="model-estimate-result" role="status"></div></section>'
      +(available?'<div class="actions model-detail-actions">'+action("Review download","review","primary")
        +'<span>Public · '+esc(details.license)+'</span></div>':'<p class="model-warn">'+esc(reason)+'</p>')
      +'<details class="model-file-list" id="model-context-tools"'+(keepContextOpen?' open':'')+'><summary>Context, memory assumptions and runtime</summary>'
      +'<p>Estimates are not compatibility checks. Choose a context length to update this planning view.</p>'
      +'<div class="model-estimate"><div><label for="model-context">Context length</label><select id="model-context">'
      +contexts.map(count=>'<option value="'+count+'"'+(count===contextTokens?" selected":"")+'>'+count.toLocaleString()+" tokens</option>").join("")
      +'</select></div>'+action("Estimate memory","estimate","secondary")+'</div><div id="model-estimate-explained"></div>'
      +facts([["Format","GGUF"],...(variant.architecture?[["Architecture",esc(variant.architecture)]]:[]),
        ...(variant.parameters?[["Declared parameters",variant.parameters.toLocaleString()]]:[]),
        ...(variant.contextLength?[["Reported model context",variant.contextLength.toLocaleString()+" tokens"]]:[])])+'</details>'
      +filesMarkup(variant));
    renderEstimate();
    renderTransfer();
  }
  function renderDetails() {
    if (!isMarketplace()) return;
    // Metadata may arrive after Tab has moved to Back. Keep the named
    // heading and that control mounted; only replace the model's body.
    note("#model-details-title",selected??"Compare a model");
    note("#model-inspector-eyebrow",details?"Hugging Face":"Model files");
    setHidden(".model-back",!selected);
    write("#model-inspector-body",detailMarkup());
    renderVariant();
    updateComparison();
  }
  function updateSelectedResult() {
    for (const node of find("#model-results")?.querySelectorAll("[data-model-id]")??[]) {
      const expanded=String(node.dataset.modelId===selected);
      if(node.getAttribute("aria-expanded")!==expanded)node.setAttribute("aria-expanded",expanded);
    }
  }
  function renderEstimate() {
    if (!isMarketplace()) return;
    const variant=currentAsset();
    if (!variant) return;
    const shown=estimateSelection(), receipt=sameEstimate(estimate,shown)?estimate:null;
    const report=receipt?.value;
    const suffix=receipt?.pending?"Checking…":"Unknown";
    note("#model-fit-context",shown?shown.contextTokens.toLocaleString()+" tokens · Estimate, not tested":"Estimate · not tested");
    const label=(key,value)=>'<div><dt>'+esc(key)+'</dt><dd>'+esc(value)+'</dd></div>';
    const quant=variant.quantization||"Not reported";
    const fit=label("Quantization",quant)+label("Model storage",size(variant.bytes))
      +label("CPU RAM estimate",report?size(report.estimatedRamFloorBytes):suffix)
      +label("Full GPU offload estimate",report?size(report.estimatedFullOffloadVramFloorBytes):suffix);
    let message=report?runtimeLabels[report.runtime]:receipt?.error||"No runtime or GPU capability is inferred from file size.";
    if(report?.ram==="belowEstimate"||report?.vram==="belowEstimate")message="Reported capacity is below at least one estimate. You can still review this download. "+message;
    write("#model-estimate-result",'<dl class="model-fit-grid">'+fit+'</dl><p class="model-fit-caption">'+esc(message)+'</p>');
    if(!report){write("#model-estimate-explained","");return;}
    write("#model-estimate-explained",facts([[planningLabels[report.planningBasis],size(report.availableRamBytes)+" · "+esc(memoryComparisons[report.ram])],
      ["Dedicated VRAM",size(report.dedicatedVramBytes)+" · "+esc(memoryComparisons[report.vram])]])
      +'<details class="model-file-list"><summary>How this estimate was made</summary><ul>'
      +report.notes.map(note=>'<li><p>'+esc(note)+'</p></li>').join("")+'</ul></details>');
  }

  function updateComparison() {
    if(!isMarketplace())return;
    const panel=find("#model-comparison-result");
    if(panel){
      if(compareTools)panel.innerHTML=compareTools.renderComparison(comparison,size,capacityFilter,exactSize);
      else if(comparison?.pending)panel.textContent="Opening the local comparison…";
      else if(comparison?.error)panel.innerHTML='<p role="status">The comparison view could not open. No file was selected.</p>'+action("Retry comparison","compare-refresh","secondary");
      else panel.replaceChildren();
    }
    const trigger=find('[data-model-action="compare"]');
    if(trigger){trigger.setAttribute("aria-expanded",String(Boolean(comparison)));trigger.textContent=comparison?"Close variant comparison":"Compare variants for this system";}
  }
  async function compareVariants() {
    const model=details,anchor=currentAsset();
    if(!isMarketplace()||!model||model.variants.length<2||!anchor||comparison?.pending)return;
    const ticket={pending:true};
    comparison=ticket;capacityFilter="all";updateComparison();
    try {
      // Opening Models or Marketplace does not fetch or retain the comparison
      // module. A departed or superseded view never starts a late native read.
      compareTools??=await import("./model-compare.mjs");
      if(comparison!==ticket||details!==model||!isMarketplace())return;
      const raw=await safeCall("model_compare_variants",{request:{variantId:anchor.id}});
      if(comparison!==ticket||details!==model||!isMarketplace())return;
      comparison={facts:compareTools.comparisonFacts(raw,model)};
    } catch(reason) {
      if(comparison!==ticket)return;
      comparison={error:reason?.code==="busy"?"busy":"unavailable"};
    }
    updateComparison();
  }
  function selectVariant(id,select) {
    if (id===variantId||!details?.variants.some(v=>v.id===id)) return;
    select.value=id;
    variantId=id;estimate=null;
    renderVariant();void readEstimate();
  }
  function chooseCompared(id) {
    const rows=comparison?.facts?.rows;
    if(!rows?.some(row=>row.id===id)||!details?.variants.some(v=>v.id===id))return;
    const select=find("#model-variant");
    if(!select)return;
    selectVariant(id,select);
    comparison=null;capacityFilter="all";updateComparison();select.focus();
  }

  function localBytes() {
    const total=table.reduce((sum,item)=>sum+item.variant.bytes,0);
    return byteCount(total)?size(total):"Not measured";
  }
  function measureMarkup(handle) {
    return '<p class="quiet">Compare previous measured workloads for these exact files with the illustrative planning figures above.</p>'+
      '<p data-model-history-status role="status"></p><div class="actions">'+action("Load past measurements","read-measured-history","secondary",handle)+'</div>';
  }
  function clearModelHistory() {
    const old=measureVisit;
    measureVisit=null;
    if(!old)return;
    old.controller?.unmount();
    if(!old.root.isConnected)return;
    const focused=old.root.contains(document.activeElement);
    old.root.innerHTML=measureMarkup(old.item.handle);
    if(focused&&document.activeElement===document.body)
      old.root.closest("[data-model-local-planning]")?.querySelector("summary")?.focus({preventScroll:true});
  }
  function ownsMeasure(visit) {
    return measureVisit===visit&&mounted===visit.mount&&ownsMount()&&historyAvailable&&
      !refreshingInstalled()&&!transferBusy()&&visit.root.isConnected&&
      visibleOwnedModel(visit.item.handle)===visit.item&&modelProof(visit.item)===visit.proof&&
      visit.root.closest("[data-model-owned]")?.dataset.modelOwned===visit.item.handle;
  }
  async function readModelHistory(handle,button) {
    const item=visibleOwnedModel(handle),proof=item&&modelProof(item),root=button.closest("[data-model-past-benchmarks]");
    if(!historyAvailable||!item||item.variant.bytes<=0||proof?.status!=="verified"||!proof.localPlanning||
       !root||root.hidden||!root.closest("[data-model-local-planning]")?.open||
       root.closest("[data-model-owned]")?.dataset.modelOwned!==handle||
       !mounted.node.contains(button)||button.disabled||refreshingInstalled()||transferBusy())return;
    clearModelHistory();
    const visit=measureVisit={item,proof,root,mount:mounted,controller:null};
    button.setAttribute("aria-disabled","true");
    root.querySelector("[data-model-history-status]").textContent="Opening past measurements…";
    try{
      // No runtime/evaluation/history controller or IPC is needed to browse
      // models or verify files. Only this explicit read loads history tools.
      const [history,tuning]=await Promise.all([import("./tuning-history.mjs"),import("./inference-tuning.mjs")]);
      if(!ownsMeasure(visit))return;
      if(!root.closest("[data-model-local-planning]")?.open){clearModelHistory();return;}
      visit.controller=history.createTuningHistory({invoke,validateReport:tuning.validHistoricalReport,
        renderReport:tuning.renderModelHistoricalReport,model:{handle:item.handle,bytes:item.variant.bytes},
        ownsView:()=>ownsMeasure(visit)});
      visit.controller.mount(root,"verified-model-history",true);
    }catch{
      if(!ownsMeasure(visit))return;
      clearModelHistory();
      root.querySelector("[data-model-history-status]").textContent="Past measurements could not be opened. Retry the read; nothing was started.";
    }
  }
  function card(item) {
    return '<li class="model-owned" data-model-owned="'+item.handle+'"><div><h3>'+esc(item.repo)+'</h3><p>'+esc(item.variant.label)+' · '
      +scopeCost(item.variant)+' · '+esc(item.license||"License not declared")+'</p></div>'
      +'<details><summary>Show pinned file record</summary>'
      +facts([["Source","Hugging Face"],["Revision",code(item.revision)],["Model handle",code(item.handle)]])+filesMarkup(item.variant)+'</details>'
      +'<p data-model-integrity role="status"></p><details data-model-local-planning hidden><summary>Verified context planning</summary><div data-model-local-planning-body></div>'
      +'<section data-model-past-benchmarks hidden aria-label="Past benchmark measurements">'+measureMarkup(item.handle)+'</section></details>'
      +'<div class="actions">'+action("Verify files","verify","secondary",item.handle)
      +(launchModel?action("Choose for Services","choose","primary",item.handle):"")
      +(optimizeModel?action("Optimize settings","optimize","secondary",item.handle):"")+'</div></li>';
  }
  function renderProofs(restoreChooseFocus=false) {
    if(mounted?.route!=="models"||mounted.hash!==location.hash)return;
    const locked=transferBusy(),refreshing=refreshingInstalled();
    const rows=find("#model-library-results")?.querySelectorAll("[data-model-owned]")??[];
    const saved=tab==="downloads"?savedModel():null;
    for (const [index,row] of rows.entries()) {
      const handle=row.dataset.modelOwned;
      const item=tab==="installed"?table[index]:saved;
      const proof=item?.handle===handle?modelProof(item):null;
      const status=row.querySelector("[data-model-integrity]");
      const checking=verification?.handle===handle;
      const cancel=checking?verification.cancel:null;
      const message=checking?(verification.cancelError
        ||(cancel==="accepted"?"Cancel requested. Waiting for the file check to finish."
          :cancel==="pending"?"Requesting cancellation…":"Checking every stored file…"))
        :proof?.status==="verified"?"Files verified this session."
        :proof?.status==="error"?proof.message:"Files not checked this session.";
      if (status.textContent!==message) status.textContent=message;
      const planning=row.querySelector("[data-model-local-planning]"),body=row.querySelector("[data-model-local-planning-body]");
      const modelPlan=proof?.status==="verified"?proof.localPlanning:null;
      const measurements=row.querySelector("[data-model-past-benchmarks]");
      if(measureVisit?.root===measurements&&!ownsMeasure(measureVisit))clearModelHistory();
      const showMeasurements=Boolean(modelPlan&&historyAvailable);
      if(measurements.hidden===showMeasurements)measurements.hidden=!showMeasurements;
      const measureButton=measurements.querySelector('[data-model-action="read-measured-history"]');
      const measureDisabled=String(locked||refreshing||measureVisit?.root===measurements);
      if(measureButton&&measureButton.getAttribute("aria-disabled")!==measureDisabled)measureButton.setAttribute("aria-disabled",measureDisabled);
      const planMarkup=localPlanningMarkup(modelPlan,launchModel?handle:null);
      const restorePlanningFocus=!modelPlan&&!planning.hidden&&planning.contains(document.activeElement);
      if(planning.hidden!==!modelPlan)planning.hidden=!modelPlan;
      if(!modelPlan&&planning.open)planning.open=false;
      if(planningMarkupByBody.get(body)!==planMarkup){
        const focus=body.contains(document.activeElement);
        body.innerHTML=planMarkup;planningMarkupByBody.set(body,planMarkup);
        if(focus&&modelPlan)planning.querySelector("summary").focus({preventScroll:true});
      }
      for(const action of body.querySelectorAll('[data-model-action="plan-context"]')){
        const disabled=String(locked||refreshing||launchAvailability!==true);
        if(action.getAttribute("aria-disabled")!==disabled)action.setAttribute("aria-disabled",disabled);
      }
      const button=row.querySelector('[data-model-action="verify"],[data-model-action="cancel-verify"]');
      if(restorePlanningFocus)button.focus({preventScroll:true});
      const actionName=checking?"cancel-verify":"verify";
      if(button.dataset.modelAction!==actionName)button.dataset.modelAction=actionName;
      const label=checking?(cancel==="accepted"?"Cancel requested…"
        :cancel==="pending"?"Requesting cancellation…":"Cancel file check"):"Verify files";
      if(button.textContent!==label)button.textContent=label;
      const ariaDisabled=String(checking?Boolean(cancel):locked||refreshing);
      if(button.getAttribute("aria-disabled")!==ariaDisabled)button.setAttribute("aria-disabled",ariaDisabled);
      const choose=row.querySelector('[data-model-action="choose"]');
      if (choose) {
        const hidden=launchAvailability!==true||proof?.status!=="verified";
        const restore=restoreChooseFocus&&hidden&&!choose.hidden&&document.activeElement===choose;
        if(choose.hidden!==hidden)choose.hidden=hidden;
        if(choose.disabled!==locked)choose.disabled=locked;
        const unavailable=String(locked||refreshing);
        if(choose.getAttribute("aria-disabled")!==unavailable)choose.setAttribute("aria-disabled",unavailable);
        if(restore)button.focus({preventScroll:true});
      }
      const optimize=row.querySelector('[data-model-action="optimize"]');
      if(optimize){
        const hidden=!optimizationAvailable||proof?.status!=="verified"||!verifiedOptimizationHint(item);
        if(hidden&&!optimize.hidden&&document.activeElement===optimize)button.focus({preventScroll:true});
        if(optimize.hidden!==hidden)optimize.hidden=hidden;
        const unavailable=String(locked||refreshing);
        if(optimize.getAttribute("aria-disabled")!==unavailable)optimize.setAttribute("aria-disabled",unavailable);
      }
    }
    renderCommonContext();
    // Keep reading controls available during a transfer, but never replace
    // an active check's Cancel control or overlap an automatic page read.
    const busy=String(refreshing||Boolean(verification));
    for(const button of find("#model-library-results")?.querySelectorAll(
      '[data-model-action="next-page"],[data-model-action="previous-page"],[data-model-action="refresh-current"]')??[]){
      if(button.getAttribute("aria-disabled")!==busy)button.setAttribute("aria-disabled",busy);
    }
  }

  function renderLaunchAvailability() {
    const unavailable=launchAvailability===false&&(tab==="installed"||Boolean(savedModel()));
    if(unavailable)
      note("#model-launch-unavailable",launchReason||"Files can be verified here. Managed inference is not available on this target.");
    setHidden("#model-launch-unavailable",!unavailable);
  }
  function setLaunchAvailability(value,ownsFocus,reason="") {
    const changed=value!==launchAvailability;
    if(!changed&&reason===launchReason)return;
    launchAvailability=value;launchReason=reason;
    renderLaunchAvailability();
    if(changed)renderProofs(ownsFocus&&value!==true);
  }

  function libraryRecovery() {
    if (store!=="error"||!libraryRetry) return null;
    const {cursor,history}=libraryPage;
    // Keep only the cursor, not a failed page or its old actions. The
    // recovery must read the previously loaded page again before showing it.
    if (cursor!==libraryRetry.cursor) return {cursor,history,label:"Return to last loaded page"};
    if (history.length) return {cursor:history.at(-1),history:history.slice(0,-1),label:"Try previous library page"};
    return null;
  }

  function libraryMarkup() {
    if (tab==="downloads") {
      if (operation) return '<p class="model-empty">A transfer is active. Its progress and cancel control are below.</p>';
      if (!last) return '<p class="model-empty">No transfers in this session. In Marketplace, review the same pinned variant to check whether a saved partial can resume.</p>';
      if (last.kind==="ready") return '<div class="model-download-last"><p>Verified model files were saved in this session.</p>'
        +'<ul class="model-results">'+card(last.item)+'</ul><div class="actions">'
        +action("Show installed models","installed","secondary")+'</div></div>';
      return '<div class="model-download-last"><h3>'+esc(last.target.repo)+'</h3><p>'+esc(last.message)+'</p>'
        +'<div class="actions">'+action("Review resume","resume","secondary")+'</div></div>';
    }
    if (store==="loading") return '<p class="model-empty">Checking your local model library…</p>';
    if (store==="superseded") return '<div class="actions model-retry">'+action("Retry local library","refresh","secondary")+'</div>';
    if (store==="error") {
      const recovery=libraryRecovery();
      return '<p class="model-empty model-warn">The local model library could not be read.</p>'
        +'<div class="actions model-retry">'+action("Retry local library","refresh","secondary")
        +(recovery?action(recovery.label,"recover-library-page","ghost"):"")+'</div>';
    }
    const {history,next,legacyLimit}=libraryPage;
    const pager=(history.length||next)?'<nav class="model-page-actions actions" aria-label="Model library pages">'
      +(history.length?action("Previous page","previous-page","secondary"):"")
      +(next?action("Next page","next-page","secondary"):"")+'</nav>':"";
    const legacyNote=legacyLimit?'<p class="model-empty model-warn">The older backend returned its library limit. Update Desktop to see the complete library.</p>':"";
    const results=table.length?'<ul class="model-results">'+table.map(card).join("")+'</ul>'
      :'<p class="model-empty">'+(history.length?"No more models on this page. Return to the previous page."
        :"No managed model files are recorded here. Start by finding a model in the marketplace.")+'</p>';
    return pager+legacyNote+results+'<div class="actions">'+action("Refresh library","refresh-current","ghost")+'</div>';
  }
  function renderLibraryStatus() {
    if (mounted?.route!=="models") return;
    if(tab==="installed"&&store==="superseded"){
      note("#model-store-status","An earlier library read is no longer current. Retry to check your library.");return;
    }
    if(tab!=="installed"||store!=="ready"){note("#model-store-status","");return;}
    const page="Page "+(libraryPage.history.length+1)+" · "+table.length+" models shown · "+localBytes()+" in listed files";
    const refresh=libraryRefresh==="pending"?" · Refreshing the first page after download."
      :libraryRefresh==="error"?" · The model was saved, but the first page could not be refreshed. Use Refresh library to retry."
      :libraryRefresh==="superseded"?" · An earlier read is no longer current. Use Refresh library to check again.":"";
    note("#model-store-status",page+refresh);
  }
  function renderLibrary() {
    if (mounted?.route!=="models") return;
    clearModelHistory();
    for (const group of tabs) find('[data-model-action="'+group+'"]').setAttribute("aria-pressed",String(tab===group));
    note("#model-library-title",tab==="installed"?"Installed models":"Downloads this session");
    renderLaunchAvailability();
    write("#model-library-results",libraryMarkup());
    renderLibraryStatus();
    renderProofs();
  }
  function libraryControls(row) {
    // Disclosures and owned actions retain their order during a page refresh.
    // The file-check button keeps its identity while stopping.
    return [...row.querySelectorAll("summary"),row.querySelector('[data-model-action="verify"],[data-model-action="cancel-verify"]'),
      row.querySelector('[data-model-action="choose"]'),row.querySelector('[data-model-action="optimize"]')];
  }
  function captureLibraryView(previous) {
    const results=find("#model-library-results");
    const active=document.activeElement;
    const items=new Map(previous.map(item=>[item.handle,item]));
    const rows=new Map();
    for (const row of results?.querySelectorAll("[data-model-owned]")??[]) {
      const item=items.get(row.dataset.modelOwned);
      if(!item)continue;
      const open=[...row.querySelectorAll("details")].map(detail=>detail.open);
      const focus=libraryControls(row).indexOf(active);
      const planFocus=row.contains(active)&&active?.dataset?.modelAction==="plan-context"?active.dataset.modelContext:null;
      if(open.includes(true)||focus!==-1||planFocus!==null)rows.set(item.handle,{item,open,focus,planFocus});
    }
    return {mount:mounted,active:results?.contains(active)?active:null,
      refresh:active===results?.querySelector('[data-model-action="refresh-current"]'),rows};
  }
  function restoreLibraryView(saved) {
    if(!saved||mounted!==saved.mount||tab!=="installed")return;
    const items=new Map(table.map(item=>[item.handle,item]));
    let target=saved.refresh?find('[data-model-action="refresh-current"]'):null;
    for (const row of find("#model-library-results")?.querySelectorAll("[data-model-owned]")??[]) {
      const prior=saved.rows.get(row.dataset.modelOwned),item=items.get(row.dataset.modelOwned);
      if(!prior||!item||item.repo!==prior.item.repo||item.revision!==prior.item.revision||
         item.license!==prior.item.license||!sameAsset(item.variant,prior.item.variant))continue;
      row.querySelectorAll("details").forEach((detail,index)=>{if(prior.open[index])detail.open=true;});
      if(prior.planFocus!==null)target=[...row.querySelectorAll('[data-model-action="plan-context"]')].find(action=>
        action.dataset.modelContext===prior.planFocus&&action.getAttribute("aria-disabled")!=="true")??
        row.querySelector("[data-model-local-planning] > summary");
      else if(prior.focus!==-1)target=libraryControls(row)[prior.focus];
    }
    // Only reclaim focus that this exact replacement retired. An outside
    // move (even a synchronous one during replacement) gets no handoff.
    const active=document.activeElement;
    if(!saved.active||(active!==saved.active&&active!==document.body))return;
    if(!target||target.disabled||target.closest("[hidden]"))target=find("#model-library-title");
    target?.focus({preventScroll:true});
  }
  const cancelLocked=job=>job.cancelPending||job.cancelReply==="accepted";
  const cancelLabel=job=>job.cancelReply&&job.cancelReply!=="accepted"?"Retry cancellation":"Cancel download";
  function transferStage(job) {
    if(job.cancelPending)return "Waiting for cancellation…";
    if(job.cancelReply==="accepted")return cancelFeedback.accepted;
    const stage=job.tick?phases[job.tick.stage]:"Preparing download";
    return job.cancelReply?stage+". "+cancelFeedback[job.cancelReply]:stage;
  }
  function transferMarkup(job) {
    const tick=job.tick;
    const progress = tick?'<progress aria-label="Download bytes" max="'+tick.totalBytes+'" value="'+tick.bytes+'"></progress>'
      :'<progress aria-label="Download bytes"></progress>';
    return '<h2>'+esc(job.target.repo)+'</h2><p id="model-transfer-stage" role="status">'+esc(transferStage(job))+'</p>'
      +'<div id="model-transfer-progress">'+progress+'</div><p id="model-transfer-bytes" class="small-copy">'
      +(tick?size(tick.bytes)+" of "+size(tick.totalBytes)+(tick.resumedBytes?" · "+size(tick.resumedBytes)+" resumed":""):"")+'</p>'
      +'<button type="button" class="button secondary" data-model-action="cancel" aria-disabled="'
      +cancelLocked(job)+'">'+cancelLabel(job)+'</button>';
  }
  function renderTransfer() {
    const panel=find("#model-transfer");
    if (!panel) return;
    const saved=isMarketplace()&&!operation&&openLibrary?savedModel():null;
    const content=operation??saved;
    panel.hidden=!content;
    if (mounted.transfer!==content) {
      panel.setAttribute("aria-label",saved?"Verified model download":"Current model transfer");
      if(operation) panel.innerHTML=transferMarkup(operation);
      else if(saved) panel.innerHTML='<h2>Verified model saved</h2>'
        +'<p>'+esc(saved.repo)+' · '+esc(saved.variant.label)+'</p>'
        +'<p>File verification does not test whether the model runs.</p>'
        +action("Open download receipt","open-receipt","primary",saved.handle);
      else panel.replaceChildren();
    }
    mounted.transfer=content;
    setDisabled('[data-model-action="review"]',transferBusy());
    setDisabled('[data-model-action="resume"]',transferBusy());
  }
  function renderProgress(job) {
    if (job!==operation||!mounted||mounted.hash!==location.hash) return;
    renderTransfer();
    const tick=job.tick;
    const progress=find("#model-transfer-progress progress");
    if (tick&&progress) {
      if (progress.max!==tick.totalBytes) progress.max=tick.totalBytes;
      if (!progress.hasAttribute("value")||progress.value!==tick.bytes) progress.value=tick.bytes;
      note("#model-transfer-bytes",size(tick.bytes)+" of "+size(tick.totalBytes)+(tick.resumedBytes?" · "+size(tick.resumedBytes)+" resumed":""));
    }
    note("#model-transfer-stage",transferStage(job));
  }
  function renderCancellation(job) {
    if(!mounted||mounted.hash!==location.hash)return false;
    renderProgress(job);
    // Keep the same possible focus owner; change its accessible name and
    // admission only on a Cancel transition, not on every byte count.
    const cancel=find('[data-model-action="cancel"]');
    const disabled=String(cancelLocked(job)),label=cancelLabel(job);
    if (cancel&&cancel.getAttribute("aria-disabled")!==disabled) cancel.setAttribute("aria-disabled",disabled);
    if (cancel&&cancel.textContent!==label) cancel.textContent=label;
    const status=mounted.transfer===job?find("#model-transfer-stage"):null;
    return Boolean(status?.isConnected&&!status.closest('[hidden],[inert],[aria-hidden="true"]'));
  }

  async function readLibrary(target={cursor:null,history:[],focus:false}) {
    if (!ownsInstalled()||storeAttempt||verification) return;
    retireCommonContext();
    clearModelHistory();
    const started={};
    const focusMount=target.focus?mounted:null;
    const hadPage=store==="ready",retain=target.keepPage===true&&hadPage;
    const visit=installedVisit;
    const current=()=>visit===installedVisit&&ownsInstalled();
    const superseded=()=>{
      store=hadPage?"ready":"superseded";
      libraryRefresh=hadPage?"superseded":null;
    };
    storeAttempt=started;
    libraryRetry=target;
    let saved=null;
    if(retain){
      libraryRefresh="pending";
      renderLibraryStatus();renderProofs();
    } else {
      libraryRefresh=null;
      store="loading";
      renderLibrary();
    }
    try {
      // The route can depart after queuing, before the actual Invoke.
      const raw=await Promise.resolve().then(()=>storeAttempt===started&&current()
        ?invoke("model_list_owned",{request:{cursor:target.cursor}}):started);
      if (storeAttempt!==started) return;
      if(raw===started||!current()){superseded();return;}
      const page=ownedPage(raw,target.cursor);
      const recent=savedModel(), recentProof=recent?modelProof(recent):null;
      for (const item of page.items) {
        const proof=proofs.get(item.handle);
        if (proof&&!sameOwnedRecord(proof.item,item)) proofs.delete(item.handle);
      }
      if (recentProof?.status==="verified") {
        const listed=page.items.find(item=>item.handle===recent.handle);
        // An off-page record is not missing. Only an admitted page whose
        // sorted range covers this handle can contradict the saved receipt.
        const covers=!page.legacyLimit && (!target.cursor||recent.handle>target.cursor) &&
          (!page.next||recent.handle<=page.next);
        if (listed?!sameOwnedRecord(recent,listed):covers) {
          proofs.set(recent.handle,{status:"error",item:recent,
            message:"The library no longer confirms this exact saved record. Verify the files before choosing it."});
        }
      }
      if(retain)saved=captureLibraryView(table);
      table=page.items;
      libraryPage={cursor:target.cursor,history:target.history,next:page.next,legacyLimit:page.legacyLimit};
      libraryRefresh=null;store="ready";
    } catch {
      if (storeAttempt!==started) return;
      if(!current())superseded();
      else if(retain)libraryRefresh="error";
      else store="error";
    } finally {
      if (storeAttempt===started) {
        storeAttempt=null;
        if(ownsInstalled()){
          if(retain){
            if(saved){renderLibrary();restoreLibraryView(saved);}
            else {renderLibraryStatus();renderProofs();}
          } else {
            renderLibrary();
            if(focusMount===mounted&&current()&&document.activeElement===document.body) {
              find(store==="error"?'[data-model-action="refresh"]':"#model-library-title")?.focus();
            }
          }
        }
      }
    }
  }
  function syncSearchAction() {
    const button=find('[data-model-search] button[type="submit"]'), disabled=String(Boolean(search));
    if (button&&button.getAttribute("aria-disabled")!==disabled) button.setAttribute("aria-disabled",disabled);
  }
  async function searchMarket(request) {
    if (search) return;
    query=request.query;
    publisher=request.publisher;
    const started={};
    search=started;
    results=null; searchError=""; selected=null; details=null; inspect=null; estimate=null; contextChoice=null;
    comparison=null;capacityFilter="all";
    renderResults(); renderDetails();
    // Pending is not a disabled native control: keyboard users can stay on
    // the action and retry without finding it again. Submission stays gated.
    syncSearchAction();
    try {
      const found=await safeCall("model_search",{request});
      if (search!==started) return;
      requireFacts(Array.isArray(found?.items)&&found.items.length<=listLimit);
      const items=found.items.map(listing);
      requireFacts(new Set(items.map(item=>item.repo)).size===items.length);
      results={items,truncated:found.truncated===true};
    } catch (error) {
      if (search===started) searchError=failure(error,"The catalog could not be searched. Check your connection and try again.");
    } finally {
      if (search===started) {
        search=null;
        renderResults();
        syncSearchAction();
      }
    }
  }
  async function seeModel(repo) {
    if (!results?.items.some(item=>item.repo===repo)) return;
    const started={};
    const selectionChanged=selected!==repo;
    selected=repo; inspect=started; details=null; variantId=""; estimate=null;
    if (selectionChanged) contextChoice=null;
    comparison=null;capacityFilter="all";
    if (selectionChanged) updateSelectedResult();
    renderDetails();
    find("#model-details-title")?.focus();
    try {
      const raw=await safeCall("model_inspect",{request:{repo}});
      if (inspect!==started) return;
      details=inspected(raw,repo);
      if (!contextBelongsTo(details)) contextChoice=null;
      variantId=(details.variants.find(v=>canReview(details,v))??details.variants[0])?.id??"";
    } catch { /* A malformed or inaccessible source is unavailable. */ }
    finally {
      if (inspect===started) {
        inspect=null;renderDetails();
        if(currentAsset()&&isMarketplace())void readEstimate();
      }
    }
  }
  async function readEstimate() {
    const selection=estimateSelection();
    if (!selection||estimate?.pending&&sameEstimate(estimate,selection)) return;
    const {variant,contextTokens}=selection;
    // Distinct attempts stay distinct even after A → B → A. The receipt
    // also carries the exact inspected objects for projection on remount.
    const started={...selection,pending:true};
    estimate=started;renderEstimate();
    try {
      const value=await safeCall("model_recommend",{request:{variantId:variant.id,contextTokens}});
      if (estimate!==started) return;
      requireFacts(value?.contextTokens===contextTokens&&value.weightsBytes===variant.bytes
        &&byteCount(value.estimatedRamFloorBytes)&&byteCount(value.estimatedFullOffloadVramFloorBytes)
        &&Object.hasOwn(planningLabels,value.planningBasis)
        &&(value.planningBasis==="unavailable"?value.availableRamBytes===null:byteCount(value.availableRamBytes))
        &&Object.hasOwn(memoryComparisons,value.ram)&&Object.hasOwn(memoryComparisons,value.vram)
        &&Object.hasOwn(runtimeLabels,value.runtime)&&Array.isArray(value.notes)&&value.notes.length<=12);
      started.value={...value,notes:value.notes.map(note=>cleanText(note,420)).filter(Boolean)};
    } catch(failure) {
      if (estimate===started) started.error=failure?.code==="busy"?"Another local memory check is still running. Choose Estimate memory to retry.":"A hardware estimate could not be obtained. You can still compare file size.";
    } finally {
      if (estimate===started) {started.pending=false;renderEstimate();}
    }
  }

  function reviewMarkup(receipt) {
    return facts([["Publisher",publisherLabel(receipt)],["Declared license",esc(receipt.license)],
      ["Pinned revision",code(receipt.revision)],["Size of pinned files",exactSize(receipt.variant.bytes)],
      ["Storage location",esc(storageNames[receipt.storageScope])],["Free storage",size(receipt.freeBytes)],["Space needed for this download",size(receipt.requiredBytes)]])
      +(receipt.resumableBytes?'<p>A matching local partial uses '+size(receipt.resumableBytes)
        +'. The downloader revalidates it before resuming; it may restart if the source changed.</p>':"")
      +filesMarkup(receipt.variant)
      +(receipt.owned?'<p role="status">These exact files are already in your model library.</p>'
        :'<label class="model-consent"><input type="checkbox" id="model-download-consent"> I reviewed the source, declared license and size and approve this download.</label>')
      +(byteCount(receipt.freeBytes)&&receipt.requiredBytes>receipt.freeBytes?'<p class="model-warn">Not enough free storage. No download will start.</p>':"");
  }
  function closeApproval() {
    const previous=approval;
    approval=null;
    if (!previous) return;
    if (previous.modal.open) previous.modal.close();
    if (previous.origin?.isConnected&&document.activeElement===document.body) previous.origin.focus({preventScroll:true});
  }
  async function review(target,origin) {
    if (transferBusy()||approval||!mounted||!target?.variant.pinned) return;
    const modal=find("dialog");
    const active={target,origin,modal,receipt:null};
    approval=active;
    note("#model-review-title","Review model download");
    write("#model-review-body",'<p role="status">Checking pinned files and available storage…</p>');
    setHidden('[data-model-action="approve-download"]',true);
    setDisabled('[data-model-action="approve-download"]',true);
    modal.showModal();
    find('[data-model-action="close-review"]').focus();
    try {
      const {repo,revision,variant}=target;
      const response=await safeCall("model_review_download",{request:{repo,revision,variantId:variant.id}});
      if (approval!==active) return;
      const receipt=reviewFacts(response,target);
      active.receipt=receipt;
      active.canDownload=!receipt.owned&&receipt.freeBytes>=receipt.requiredBytes;
      note("#model-review-title","Review "+repo);
      write("#model-review-body",reviewMarkup(receipt));
      setHidden('[data-model-action="approve-download"]',!active.canDownload);
    } catch (error) {
      if (approval===active) write("#model-review-body",'<p role="alert" class="model-warn">'
        +esc(failure(error,"Could not verify the exact files and storage. Nothing was downloaded."))+'</p>');
    }
  }
  async function startTransfer() {
    const active=approval;
    const consent=find("#model-download-consent");
    if (!ownsMount()||!active?.modal.open||!active.canDownload||!consent?.checked||transferBusy()) return;
    const {receipt,target}=active;
    const job={target,reviewId:receipt.reviewId,tick:null,cancelPending:false,cancelReply:null};
    operation=job;last=null;
    closeApproval();
    renderTransfer();renderLibrary();
    find("#model-transfer")?.scrollIntoView({block:"nearest"});
    announce("Model download requested.");
    let refreshOpenLibrary=false;
    try {
      const progress=channel();
      progress.onmessage=value=>{
        if (operation!==job||value?.reviewId!==job.reviewId||!Object.hasOwn(phases,value.stage)||!byteCount(value.bytes)||!byteCount(value.resumedBytes)
            ||value.totalBytes!==target.variant.bytes||!value.totalBytes||value.bytes>value.totalBytes||value.resumedBytes>value.bytes) return;
        job.tick={stage:value.stage,bytes:value.bytes,totalBytes:value.totalBytes,resumedBytes:value.resumedBytes};
        renderProgress(job);
      };
      const raw=await safeCall("model_download",{request:{reviewId:job.reviewId,confirmed:true},progress});
      const saved=owned(raw);
      requireFacts(saved.repo===target.repo&&saved.revision===target.revision&&saved.license===target.license
        &&saved.integrity==="verified"&&sameAsset(saved.variant,target.variant));
      proofs.set(saved.handle,{status:"verified",item:saved});
      storeAttempt=null;
      last={kind:"ready",item:saved};
      // A new handle can sort before the current cursor. Keep an already
      // open page usable until its replacement first page is verified.
      refreshOpenLibrary=ownsInstalled()&&store==="ready";
      if(!refreshOpenLibrary){store="idle";libraryRefresh=null;}
      announce("Verified model files saved.");
    } catch (error) {
      const message=failure(error,"The download did not finish. Review the same pinned files to check for a resumable partial.");
      last={kind:"incomplete",target,message};
      announce(message);
    } finally {
      if (operation===job) {
        const visible=ownsMount()?mounted:null;
        const priorFocus=document.activeElement;
        const cancelWasFocused=visible?.transfer===job&&find("#model-transfer")?.contains(priorFocus);
        operation=null;
        if(visible){
          renderTransfer();
          if(refreshOpenLibrary)void readLibrary({cursor:null,history:[],keepPage:true});
          else if(ownsInstalled()){
            if(store==="idle")void readLibrary();
            else renderProofs(); // A failed or cancelled transfer did not replace the stored page.
          } else renderLibrary();
          // The exact mounted transfer may release focus when its control is
          // removed, but a raw route departure cannot trigger a handoff.
          if(cancelWasFocused&&mounted===visible&&ownsMount()&&
              (document.activeElement===priorFocus||document.activeElement===document.body)){
            (visible.route==="models"?find('[data-model-action="downloads"]')
              :find('[data-model-action="open-receipt"]')??find('[data-model-action="review"]')??find("#model-details-title"))?.focus({preventScroll:true});
          }
        }
        onActivitySettled();
      }
    }
  }
  async function cancelTransfer() {
    const job=operation;
    if (!job||cancelLocked(job)) return;
    job.cancelPending=true;renderCancellation(job);
    const accepted=await Promise.resolve().then(()=>operation===job
      ?invoke("model_cancel_download",{reviewId:job.reviewId}):null).catch(()=>null);
    if(operation!==job)return;
    const earlierUnknown=job.cancelReply==="unknown"||job.cancelReply==="refusedAfterUnknown";
    job.cancelReply=accepted===true?"accepted":accepted===false
      ?earlierUnknown?"refusedAfterUnknown":"refused":"unknown";
    job.cancelPending=false;
    // The current transfer panel owns the announcement whenever it can show
    // this exact job. Departing, off-route or hidden panels cannot announce it.
    if(!renderCancellation(job))
      announce(cancelFeedback[job.cancelReply]+" Open Model Library to see the current transfer.");
  }
  async function requestVerificationCancel(run) {
    const accepted=await Promise.resolve().then(()=>verification===run
      ?invoke("model_cancel_verify",{id:run.id}):null).catch(()=>null);
    if(verification!==run)return;
    if(accepted===true)run.cancel="accepted";
    else {
      run.cancel=null;
      if(accepted===false) {
        run.cancelError=run.cancelUncertain?"The runtime did not accept this retry. The earlier cancellation request could not be confirmed."
          :"The runtime did not accept cancellation. The file check may already be finishing.";
      } else {
        // A retry can reject its own request, not disprove an earlier stop.
        run.cancelUncertain=true;
        run.cancelError="The cancellation request could not be confirmed. Try Cancel again.";
      }
    }
    renderProofs();
  }
  function cancelVerification(abandon=false) {
    const run=verification;
    if(!run||(abandon&&run.abandoned))return;
    run.abandoned||=abandon;
    if(run.cancel)return;
    run.cancel="pending";run.cancelError="";
    renderProofs();
    // Pressing Cancel and receiving the ID can happen in either order.
    // Only the second event dispatches this pending request.
    if(run.id)void requestVerificationCancel(run);
  }
  function leaveVerifiedView() {
    retireCommonContext();
    clearModelHistory();
    cancelVerification(true);
  }
  async function verifyFiles(handle) {
    const item=visibleOwnedModel(handle);
    if (!item||refreshingInstalled()||transferBusy()) return;
    retireCommonContext();
    clearModelHistory();
    // Reuse the visit's disposal signal without retaining its detached DOM.
    const visit=mounted.events.signal, originTab=tab;
    const run={handle,id:null,cancel:null,cancelUncertain:false,cancelError:"",abandoned:false};
    const ownsResult=()=>verification===run&&!run.abandoned&&!visit.aborted&&
      mounted?.events.signal===visit&&originTab===tab&&visibleOwnedModel(handle)===item;
    verification=run;
    proofs.delete(handle);
    renderProofs();renderTransfer();
    try {
      const events=channel();
      events.onmessage=value=>{
        if(verification!==run||run.id||typeof value?.id!=="string"||!verifyIdPattern.test(value.id))return;
        run.id=value.id;
        if(run.cancel==="pending")void requestVerificationCancel(run);
      };
      const raw=await safeCall("model_verify",{handle,events});
      // The hash changes before the route's unmount event can abandon this read.
      if(!ownsResult())return;
      const checked=owned(raw);
      // The exact result belongs to this Invoke, not to the independently
      // delivered ID used only for canceling the active native read.
      // Its owned row already announces the outcome; do not publish it twice.
      requireFacts(checked.integrity==="verified"&&sameOwnedRecord(checked,item));
      if(run.cancel||run.cancelUncertain) {
        // Only a definite refusal with no earlier uncertainty permits this
        // run's exact success to unlock Services after a stop request.
        const message=run.cancel==="accepted"?"The file check finished before cancellation took effect. Verify again to use its result."
          :run.cancelUncertain?"The file check finished, but cancellation could not be confirmed. Verify again to use its result."
          :"The file check finished before cancellation was confirmed. Verify again to use its result.";
        proofs.set(handle,{status:"error",item,message});
      } else {
        proofs.set(handle,{status:"verified",item,localPlanning:verifiedLocalPlanning(raw.localPlanning,checked)});
      }
    } catch (error) {
      if(!ownsResult())return;
      const message=failure(error,"Stored files could not be verified. Inspect the pinned source before downloading again.");
      proofs.set(handle,{status:"error",item,message});
    } finally {
      if (verification===run) {
        verification=null;
        if(mounted?.hash===location.hash){renderProofs();renderTransfer();}
        onActivitySettled();
      }
    }
  }
  function localLaunch(handle,button) {
    const item=visibleOwnedModel(handle);
    if(!item||!mounted.node.contains(button)||button.hidden||button.disabled||
      launchAvailability!==true||!launchModel||refreshingInstalled()||transferBusy()||
      modelProof(item)?.status!=="verified")return;
    // Check the current route and target synchronously with the verified choice.
    try { launchModel({handle:item.handle}); }
    catch { announce("This verified model could not be selected for Services. Refresh your local library."); }
  }
  function localOptimize(handle,button) {
    const item=visibleOwnedModel(handle);
    if(!item||!optimizationAvailable||!optimizeModel||refreshingInstalled()||transferBusy()||
       modelProof(item)?.status!=="verified"||!mounted.node.contains(button)||button.hidden||button.disabled||
       button.getAttribute("aria-disabled")==="true"||button.closest("[data-model-owned]")?.dataset.modelOwned!==handle)return;
    const hint=verifiedOptimizationHint(item);
    if(!hint)return;
    try{optimizeModel(hint);}
    catch{announce("This verified model could not be sent to Benchmark & Tune. Refresh your local library.");}
  }
  function planContext(handle,button) {
    const item=visibleOwnedModel(handle),proof=item&&modelProof(item);
    if(!item||proof?.status!=="verified"||!launchModel||launchAvailability!==true||
       refreshingInstalled()||transferBusy()||!mounted.node.contains(button)||
       button.hidden||button.disabled||button.getAttribute("aria-disabled")==="true"||
       button.closest("[data-model-owned]")?.dataset.modelOwned!==handle||
       !button.closest("[data-model-local-planning]")?.open)return;
    const tokens=Number(button.dataset.modelContext);
    if(String(tokens)!==button.dataset.modelContext)return;
    const contextHint=verifiedContextHint(item,proof.localPlanning,tokens);
    if(!contextHint)return;
    try{launchModel({handle,contextHint});}
    catch{announce("This planning choice could not be sent to Services. Recheck the local model.");}
  }
  function onClick(event) {
    if(onCommonClick(event))return;
    if (!event.isTrusted) return;
    const button=event.target instanceof Element&&event.target.closest("[data-model-action]");
    if (!button||button.getAttribute("aria-disabled")==="true") return;
    const action=button.dataset.modelAction,id=button.dataset.modelId;
    if (tabs.has(action)) {
      if(action!==tab){
        leaveVerifiedView();
        tab=action;installedVisit=tab==="installed"?{}:null;
      }
      renderLibrary();if(tab==="installed"&&store==="idle") void readLibrary();return;
    }
    switch (action) {
      case "fill-starter": {
        if (!starterAvailable||!ownsMount()||!isMarketplace()||!button.closest("[data-model-starter]")?.open) break;
        const input=find("#model-search-query");
        input.value=starterSearch.query;
        find("#model-publisher").value=starterSearch.publisher;
        // Only fill the draft. The ordinary Find models action submits it.
        input.focus();
        break;
      }
      case "open-receipt":
        if(ownsMount()&&isMarketplace()&&!operation&&savedModel()?.handle===id&&find("#model-transfer")?.contains(button)){
          tab="downloads";openLibrary();
        }
        break;
      case "inspect":void seeModel(id);break;
      case "compare":
        if(comparison){comparison=null;capacityFilter="all";updateComparison();}else void compareVariants();
        break;
      case "compare-refresh":
        // The result panel is replaced while reading. Keep keyboard focus on
        // its persistent disclosure; do not reclaim focus after an async reply.
        if(document.activeElement===button)find('[data-model-action="compare"]')?.focus({preventScroll:true});
        void compareVariants();break;
      case "compare-select":chooseCompared(id);break;
      case "back": {
        const result=[...find("#model-results").querySelectorAll("[data-model-id]")]
          .find(button=>button.dataset.modelId===selected);
        (result??find("#model-search-query"))?.focus();
        break;
      }
      case "estimate":void readEstimate();break;
      case "refresh":void readLibrary({...libraryRetry,cursor:libraryRetry?.cursor??null,history:libraryRetry?.history??[],focus:true});break;
      case "recover-library-page": {
        if (mounted?.route!=="models"||mounted.hash!==location.hash||tab!=="installed") break;
        const recovery=libraryRecovery();
        if (recovery) void readLibrary({cursor:recovery.cursor,history:recovery.history,focus:true});
        break;
      }
      case "refresh-current":
        if(store==="ready") {
          if(libraryRefresh==="error")void readLibrary(libraryRetry);
          else void readLibrary({cursor:libraryPage.cursor,history:libraryPage.history,focus:true});
        }
        break;
      case "previous-page":{
        const {history}=libraryPage;
        if (store==="ready"&&history.length) void readLibrary({cursor:history.at(-1),history:history.slice(0,-1),focus:true});
        break;
      }
      case "next-page":{
        const {cursor,history,next}=libraryPage;
        if (store==="ready"&&next) void readLibrary({cursor:next,history:[...history,cursor],focus:true});
        break;
      }
      case "verify":void verifyFiles(id);break;
      case "cancel-verify":if(verification?.handle===id)cancelVerification();break;
      case "choose":localLaunch(id,button);break;
      case "optimize":localOptimize(id,button);break;
      case "plan-context":planContext(id,button);break;
      case "read-measured-history":void readModelHistory(id,button);break;
      case "review": {
        const variant=currentAsset();
        if (canReview(details,variant)) void review({...details,variant},button);
        break;
      }
      case "resume":if(last?.kind==="incomplete") void review(last.target,button);break;
      case "close-review":closeApproval();break;
      case "approve-download":void startTransfer();break;
      case "cancel":void cancelTransfer();break;
    }
  }
  function onChange(event) {
    if(onCommonChange(event))return;
    if (!event.isTrusted) return;
    if(event.target.id==="model-format-filter") {
      const next=event.target.value;
      if(!["all","gguf","safetensors","unknown"].includes(next))return;
      formatFilter=next;
      if(selected&&!results?.items.some(item=>item.repo===selected&&matchesFormat(item,next))) {
        selected=null;details=null;inspect=null;variantId="";estimate=null;contextChoice=null;comparison=null;
        renderDetails();
      }
      renderResults();return;
    }
    if(event.target.id==="model-within-budget"&&comparison?.facts?.capacity!=null) {
      capacityFilter=event.target.checked?"within":"all";updateComparison();
      find("#model-within-budget")?.focus({preventScroll:true});return;
    }
    if (event.target.id==="model-download-consent") {
      setDisabled('[data-model-action="approve-download"]',!approval?.canDownload||!event.target.checked);
    } else if (event.target===find("#model-variant")) {
      selectVariant(event.target.value,event.target);
    } else if (event.target===find("#model-context")&&details) {
      const tokens=Number(event.target.value);
      if (!contexts.includes(tokens)||tokens===preferredContext()) return;
      contextChoice={repo:details.repo,revision:details.revision,tokens};
      estimate=null;void readEstimate();
    }
  }
  function onInput(event) {
    if(event.isTrusted&&event.target===find("#model-common-allowance"))onCommonChange(event);
  }
  function onSubmit(event) {
    if (!event.target.matches("[data-model-search]")) return;
    event.preventDefault();
    if (!event.isTrusted||search||event.target!==find("[data-model-search]")) return;
    const values=new FormData(event.target);
    const candidate=values.get("query");
    const normalized=cleanText(candidate,96);
    if (typeof candidate!=="string"||candidate.trim()!==normalized||new TextEncoder().encode(normalized).length>96) {
      note("#model-search-status",failures.query);
      return;
    }
    const request={query:normalized,publisher:values.get("publisher")};
    if (Object.hasOwn(publishers,request.publisher)) void searchMarket(request);
  }
  function unmount() {
    if (!mounted) return;
    const prior=mounted;
    leaveVerifiedView();
    closeApproval();
    comparison=null;capacityFilter="all";
    mounted=null;installedVisit=null;
    prior.events.abort();
  }
  return {
    mount(node,route) {
      if (!routes.has(route)||mounted?.node===node&&mounted.route===route) return;
      unmount();
      const events=new AbortController(), options={signal:events.signal};
      mounted={node,route,events,transfer:null,hash:location.hash};
      installedVisit=route==="models"&&tab==="installed"?{}:null;
      node.innerHTML=shell(route);
      for (const [name,handler] of [["click",onClick],["change",onChange],["input",onInput],["submit",onSubmit]]) node.addEventListener(name,handler,options);
      // Native close events may be queued after a subsequent keypress. Release
      // the exact open review synchronously on Escape; a delayed close from
      // an older review must never consume the new review or its confirmation.
      find("dialog").addEventListener("cancel",event=>{event.preventDefault();closeApproval();},options);
      find("dialog").addEventListener("close",()=>{if (approval&&!approval.modal.open) closeApproval();},options);
      if (route==="marketplace") {
        setHidden("[data-model-starter]",!starterAvailable);
        find("#model-search-query").value=query;
        find("#model-publisher").value=publisher;
        syncSearchAction();
        renderResults();renderDetails();
      } else {
        renderLibrary();
        if (!storeAttempt&&store==="idle") void readLibrary();
      }
      renderTransfer();
      if (operation) renderProgress(operation);
    },
    unmount,
    cancelVerification:leaveVerifiedView,
    setLaunchAvailability,
    setOptimizationAvailable(value){
      const next=value===true;
      if(next===optimizationAvailable)return;
      optimizationAvailable=next;renderProofs();
    },
    setLocalComparisonAvailable(value){
      commonAvailable=value===true;renderCommonContext();
    },
    setHistoryAvailable(value){
      const next=value===true;
      if(next===historyAvailable)return;
      historyAvailable=next;
      if(!next)clearModelHistory();
      renderProofs();
    },
    setStarterAvailable(value){
      starterAvailable=value===true;
      setHidden("[data-model-starter]",!starterAvailable);
    },
    busy:transferBusy
  };
}
