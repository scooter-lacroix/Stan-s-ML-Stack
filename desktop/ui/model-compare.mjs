// Read-only Marketplace decisions. These are not service launch or download
// permissions; both retain their own native verification and confirmation.
import {esc} from "./text.mjs";

const bases=new Set(["hostAvailable","systemAndProcessLimit","unavailable"]);
const packages=new Set(["nativeLinux","offlineFlatpak","noManagedLlamaAdapter"]);
const validBytes=n=>Number.isSafeInteger(n)&&n>=0;

function comparisonLabels(rows) {
  const labels=new Map();
  for(const row of rows){
    const key=row.label.toLowerCase();
    if(!labels.has(key))labels.set(key,[]);
    labels.get(key).push(row);
  }
  for(const group of labels.values()){
    if(group.length===1)continue;
    const paths=new Map();
    for(const {path} of group){
      if(!path)continue;
      const key=path.toLowerCase();
      paths.set(key,(paths.get(key)||0)+1);
    }
    for(const row of group)
      row.disambiguator=row.path&&paths.get(row.path.toLowerCase())===1?row.path:row.id;
  }
}

const displayName=r=>r.disambiguator?r.label+" — "+r.disambiguator:r.label;

// Keep file sizes compact unless a rounded label would conceal a real difference.
function fileSizeLabels(rows,size,exactSize) {
  const labels=new Map();
  const counts=new Map();
  for(const row of rows){
    if(!row.hasListedSize||labels.has(row.bytes))continue;
    const rounded=size(row.bytes);
    labels.set(row.bytes,rounded);
    counts.set(rounded,(counts.get(rounded)||0)+1);
  }
  return bytes=>{
    const rounded=labels.get(bytes);
    return counts.get(rounded)>1?exactSize(bytes):rounded;
  };
}

export function comparisonFacts(raw,model) {
  if(raw?.repo!==model.repo||raw.revision!==model.revision||!packages.has(raw.packaging)
    ||!bases.has(raw.capacity?.basis)||!Array.isArray(raw.variants)||raw.variants.length!==model.variants.length)
    throw Error("Mismatched variant comparison");
  const capacity=raw.capacity.planningBytes;
  if(raw.capacity.basis==="unavailable"?capacity!==null:!validBytes(capacity))throw Error("Invalid capacity");
  const native=new Map(raw.variants.map(row=>[row.variantId,row]));
  if(native.size!==model.variants.length)throw Error("Duplicate comparison identity");
  const rows=model.variants.map(v=>{
    const row=native.get(v.id);
    if(!row||row.weightBytes!==v.bytes||!validBytes(row.ramFloorBytes)||row.ramFloorBytes<v.bytes
      ||typeof row.downloadable!=="boolean"
      ||(row.downloadable&&!(v.downloadable&&model.access==="public"&&model.license)))
      throw Error("Inconsistent variant");
    const hasListedSize=v.files.length>0&&v.files.every(file=>file.bytes>0);
    if(row.downloadable&&!hasListedSize)throw Error("Missing managed file sizes");
    return {id:v.id,label:v.label,path:v.files[0]?.name,bytes:v.bytes,
      hasListedSize,floor:row.ramFloorBytes,managed:row.downloadable};
  }).sort((a,b)=>a.bytes-b.bytes||(a.id<b.id?-1:a.id>b.id?1:0));
  comparisonLabels(rows);
  return {packaging:raw.packaging,basis:raw.capacity.basis,capacity,rows,truncated:model.truncated===true};
}

export function renderComparison(state,size,filter,exactSize=size) {
  const refresh='<button type="button" class="button ghost" data-model-action="compare-refresh">Refresh capacity snapshot</button>';
  if(!state)return "";
  if(state.pending)return '<p role="status">Reading local capacity for this revision…</p>';
  if(state.error==="busy")return '<p role="status">Another local memory check is still running. Refresh after it finishes. No file was selected.</p>'+refresh;
  if(state.error)return '<p role="status">The comparison could not be verified. Compare individual files or refresh the snapshot. No file was selected.</p>'+refresh;
  const {capacity,basis,packaging,rows,truncated}=state.facts;
  const within=r=>r.managed&&capacity!==null&&r.floor<=capacity;
  const candidates=rows.filter(within);
  const smallest=candidates[0];
  const ties=smallest?candidates.reduce((count,row)=>count+(row.bytes===smallest.bytes?1:0),0):0;
  const choice=filter==="within"?candidates:rows;
  const fileSize=fileSizeLabels(rows,size,exactSize);
  const select=r=>'<button type="button" class="button ghost model-choice" data-model-action="compare-select" data-model-id="'+esc(r.id)+'" aria-label="Inspect '+esc(displayName(r))+'">Inspect</button>';
  const limit=basis==="unavailable"?"A reliable local memory allowance was not available. No variant is recommended from a capacity guess."
    :basis==="systemAndProcessLimit"?"The lower of estimated available host RAM and visible cgroup headroom was "+size(capacity)+"."
    :"Estimated available host RAM was "+size(capacity)+". Cgroup headroom was not included.";
  const stage=packaging==="nativeLinux"?"A GGUF candidate still needs the pinned runtime and a successful load. This does not test either."
    :packaging==="offlineFlatpak"?"This offline Flatpak cannot download or run the managed service.":"This desktop package has no qualified native Rusty Llama inference adapter. A file comparison is not a launch option.";
  const suggestion=smallest&&packaging==="nativeLinux"
    ?ties===1?"Smallest listed file size among the shown variants within this estimate: "+displayName(smallest)
      +" ("+fileSize(smallest.bytes)+"). This is not a quality or speed ranking."
      :ties+" shown variants share the smallest listed file size within this estimate ("+fileSize(smallest.bytes)
      +"). Compare their pinned files; none is preferred."
    :capacity!==null&&!smallest?"No shown managed variant fell within this estimate. You can still inspect the shown files.":"";
  const row=r=>{
    const listed=r.hasListedSize?fileSize(r.bytes)+" total listed file size":"Full listed file size unavailable";
    const ram=r.managed?" · "+size(r.floor)+" estimated RAM":"";
    const status=!r.managed?"Browse only":capacity===null?"Capacity not measured"
      :r.floor>capacity?"Above the planning estimate":"Within the planning estimate";
    return '<li><div><strong>'+esc(displayName(r))+'</strong><p>'+esc(listed+ram)
      +'</p><small>'+esc(status)+'</small></div>'+select(r)+'</li>';
  };
  return '<p class="small-copy" role="status">'+esc(limit)+' '+esc(stage)+'</p>'
    +(truncated?'<p class="small-copy">Only a bounded subset of this revision’s variants is shown. Other variants were not compared.</p>':"")
    +(suggestion?'<p class="model-comparison-tip">'+esc(suggestion)+'</p>':"")
    +'<label class="model-capacity-filter"><input type="checkbox" id="model-within-budget"'+(filter==="within"?' checked':'')
    +(capacity===null?' disabled':'')+'> Show only managed variants within the estimate</label>'
    +(choice.length?'<ul class="model-compare-rows" aria-label="Compared file variants">'+choice.map(row).join("")+'</ul>'
      :'<p>No matching variants. Clear the filter to inspect all files.</p>')
    +'<p class="small-copy">Full file sizes are not the amount left to download after local files or resumable data. A planning floor includes file bytes and provisional runtime headroom. It does not measure VRAM, context buffers, offload or actual fit. Above-estimate files are not blocked.</p>'+refresh;
}
